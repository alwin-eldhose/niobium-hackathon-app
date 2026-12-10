# FleetGuard — encrypted predictive maintenance for robot fleets

Warehouse and factory robots stream telemetry that reveals a facility's throughput, layout
bottlenecks and failure rates. Operators won't send it to outside maintenance vendors or
insurers. FleetGuard lets a vendor score every robot's failure risk **on encrypted telemetry**
on the Niobium Fog: the operator keeps the key, the vendor keeps its model, and the insurer
receives one fleet-level number.

## Results (real Niobium Fog runs)

| Run | Robots | Wall time | Twin parity (max \|logit drift\|) |
|---|---|---|---|
| CPU (plain OpenFHE) | 200 | 0.74 s | 1.0e-6 ✅ |
| Local simulator (`fhetch_sim`) | 200 | 1.16 s | 1.1e-6 ✅ |
| **Fog (FPGA)**, job `1afa31a9-eed0-4abe-bd25-699f299f6b54` | 200 | 11.2 s first run | 1.1e-6 ✅ |

Batch scaling on the Fog (`data/bench.json`): one CKKS ciphertext holds 32,768 slots, one robot per slot.

| Robots | Wall time | Per robot |
|---|---|---|
| 1 | 5.75 s | 5,752 ms |
| 200 | 3.31 s | 16.5 ms |
| 4,096 | 3.11 s | 0.76 ms |
| 32,768 | 3.13 s | **0.095 ms** |

Wall time is end to end from the server's side: upload of ~31 MB of ciphertext, replay on the
Fog, and the result coming back. The first run of a session includes job provisioning.

## How it works

```
Operator (holds secret key)            Niobium Fog (vendor's model)          Insurer
standardize 10 features per robot  ->  logit = b + Σ wᵢ·fᵢ + sᵢ·fᵢ²     ->   (nothing)
encrypt: 10 ciphertexts, 1 robot/slot  on ciphertexts, depth 2, no bootstrap
decrypt logits, sigmoid, thresholds <- one encrypted ciphertext of logits
work orders (p ≥ 0.75), escalations (0.40–0.75)
Fleet Risk Index = 100·mean(p)     ------------------------------------>   one number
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
| `data/` | Fleet batch, model, plaintext reference, decrypted Fog scores, run records |

`data/` currently holds a synthetic 200-robot fleet (170 healthy, 20 gray-zone drift,
10 critical) and a placeholder degree-2 model; replace `batch_standardized.csv`,
`model.json` and `reference_scores.csv` with the trained model and rerun `./run.sh fog`.
