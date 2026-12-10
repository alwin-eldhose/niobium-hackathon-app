# FleetGuard — encrypted predictive maintenance for robot fleets

Warehouse and factory robots stream telemetry that reveals a facility's throughput, layout
bottlenecks and failure rates. Operators won't send it to outside maintenance vendors or
insurers. FleetGuard lets a vendor score every robot's failure risk **on encrypted telemetry**
on the Niobium Fog: the operator keeps the key, the vendor keeps its model, and the insurer
receives one fleet-level number.

## Results (real Niobium Fog runs, trained model)

| Run | Robots | Wall time | Twin parity (max \|logit drift\|) |
|---|---|---|---|
| CPU (plain OpenFHE) | 200 | 0.7 s | ~1e-6 ✅ |
| Local simulator (`fhetch_sim`) | 200 | 1.2 s | ~1e-6 ✅ |
| **Fog (FPGA)**, job `d024413f-9b99-4f9f-b76c-27fdafc8b24e` | 200 | **6.1 s** | **1.1e-7** ✅ |

Batch scaling on the Fog (`data/bench.json`): one CKKS ciphertext holds 32,768 slots, one robot per slot.

| Robots | Wall time | Per robot |
|---|---|---|
| 1 | 3.10 s | 3,097 ms |
| 200 | 2.99 s | 15.0 ms |
| 4,096 | 3.73 s | 0.91 ms |
| 32,768 | 3.17 s | **0.097 ms** |

Wall time is end to end from the server's side: upload of ~31 MB of ciphertext, replay on the
Fog, and the result coming back. The first run of a session also includes job provisioning.

## Model (Role B)

`model/train.py` simulates 20,000 robot-windows across 10 health features (motor current RMS,
motor temp slope, bearing vibration RMS, vibration kurtosis, battery max temp, battery temp slope,
voltage sag, IMU drift rate, LIDAR dropout rate, torque ripple) with a latent degradation level and
two failure modes (mechanical, electrical), then fits a degree-2 logistic regression with no cross
terms on z-scored features. Holdout AUC **0.87**. The demo fleet is 200 robots (170 healthy,
20 drifting, 10 near failure by construction); the model flags 10 high-risk and 8 gray-zone robots,
Fleet Risk Index 6/100 (share of robots with p > 0.5).

## How it works

```
Operator (holds secret key)            Niobium Fog (vendor's model)          Insurer
standardize 10 features per robot  ->  logit = b + Σ wᵢ·fᵢ + sᵢ·fᵢ²     ->   (nothing)
encrypt: 10 ciphertexts, 1 robot/slot  on ciphertexts, depth 2, no bootstrap
decrypt logits, sigmoid, thresholds <- one encrypted ciphertext of logits
work orders (p ≥ 0.75), escalations (0.40–0.75)
Fleet Risk Index = 100·share(p > 0.5)     ------------------------------------>   one number
```

- **Scheme:** CKKS, ring dimension 65,536 (required by the Niobium hardware), multiplicative
  depth 2, scaling 42 bits. Evaluated as `fᵢ·(wᵢ + sᵢ·fᵢ)` so each feature costs one
  plaintext multiply and one ciphertext multiply.
- **Non-linear steps stay on the client:** sigmoid and thresholds run after decryption, so the
  circuit has no approximated comparisons and matches the plaintext twin to ~1e-6.
- **Twin:** `data/reference_scores.csv` is the same model in plaintext; `fhe/compare.py`
  checks every run against it (tolerance 1e-3).

## Privacy model

| Party | Holds | Sees | Never sees |
|---|---|---|---|
| **Fleet operator** | CKKS secret key, raw telemetry | Its own per-robot risk scores | Vendor's model internals (in a deployment where weights stay server-side) |
| **Maintenance vendor (Fog server)** | Model weights | Ciphertexts and the fact that N ≤ 32,768 robots were scored | Any telemetry value, any robot's score, which robots are failing |
| **Insurer** | — | One Fleet Risk Index and % high-risk | Per-robot scores, telemetry, routes, throughput |

**Who is protected:** fleet operators (trade secrets in telemetry: throughput, seasonal surges,
layout bottlenecks, failure rates) and, indirectly, their customers.

**Honest limitations:**
- The batch size is visible to the server (pad to a fixed size to hide fleet size).
- Model weights are plaintext on the server; the operator learns scores, from which a
  determined operator could try to infer weights over many queries.
- The insurer trusts the operator's reported index. In production the operator would attach a
  signed or zero-knowledge digest of the batch and the Fog result so the index can't be faked.
- `HEStd_NotSet` security level: demo parameters chosen for the hardware's ring dimension, not
  a production security review.

## Run it

Everything FHE runs on the event VM through `vm.sh` (see `SETUP.md`):

```bash
./vm.sh "./run.sh cpu"     # plain OpenFHE
./vm.sh "./run.sh sim"     # record + local fhetch_sim replay
./vm.sh "./run.sh fog"     # record + replay on the Niobium Fog  -> data/scores.csv, data/fog_run.json
./vm.sh "./bench.sh"       # batch scaling on the Fog            -> data/bench.json
```

Demo UI (on your laptop):

```bash
python3 -m venv .venv && .venv/bin/pip install streamlit pandas numpy
./vm.sh --pull run/keys/ct_f0.bin             # optional: show real ciphertext bytes
.venv/bin/streamlit run orchestrator/app.py
```

## Layout

| Path | What |
|---|---|
| `fhe/` | C++ client (keygen + encrypt), server (encrypted circuit, Fog-instrumented), decrypt |
| `orchestrator/` | ingest → batch → dispatch → decide → act pipeline and the Streamlit demo |
| `orchestrator/CONTRACTS.md` | File contracts between data/model, FHE and orchestrator |
| `model/` | Telemetry simulator and degree-2 logistic model trainer (Role B) |
| `data/` | Fleet batch, model, plaintext reference, decrypted Fog scores, run records |

Regenerate the data and model with `.venv/bin/python model/train.py`, then `./vm.sh "./run.sh fog"`.

**Limitations we say out loud:** telemetry is simulated, not from a real fleet; the model is a
degree-2 polynomial, not deep learning; vendor weights are visible to the hardware operator.

## Demo

- **Slides** (with the 3-minute script in the speaker notes): https://claude.ai/artifact/4WLYWmCn4Y3U3FnLc9syut
- **Live UI:** `.venv/bin/streamlit run orchestrator/app.py`, three panels (operator, Fog, decisions)
  plus the Fog batch-scaling chart.
- **Script:** 0:00 the question and who is protected · 0:30 live UI and thermal-spike toggle ·
  1:30 twin parity · 2:00 batch size 1 vs 32,768 · 2:30 privacy model and limitations.
- **Fallback:** if the Fog queue is slow on stage, `./vm.sh "./run.sh sim"` runs the same circuit
  on the local simulator; the saved Fog run stays in `data/fog_run.json`.
