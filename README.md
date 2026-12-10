# FleetGuard — encrypted predictive maintenance for robot fleets

**Would you send your fleet's telemetry to your insurer?**

Warehouse robots, AMRs and drones stream motor, battery and IMU telemetry that reveals fleet size,
utilization and failure rates. Operators won't hand that to outside maintenance vendors or insurers.
FleetGuard lets a vendor score every robot's failure risk **on encrypted telemetry** on the Niobium
Fog™: the operator keeps the key, the vendor's model runs on ciphertext, and the insurer receives one
fleet-level number.

## Results (real Niobium Fog™ runs)

Every row ran on the Fog and was checked against the plaintext twin (`data/runs/`).

| Batch | Scenario | Wall time | Per robot | Max logit drift vs twin | Fog job |
|---|---|---|---|---|---|
| N = 1 | baseline | 3.71 s | 3,713 ms | 1.1e-8 | `b437ab85…` |
| N = 50 | baseline | 3.35 s | 67 ms | 1.2e-7 | `f8cc09b4…` |
| N = 200 | baseline | 7.81 s | 39 ms | 9.7e-8 | `c5307227…` |
| N = 200 | thermal spike on R042 | 6.00 s | 30 ms | 1.2e-7 | `52ee033d…` |

Decisions (work order / review / healthy) agree with the plaintext twin for every robot in every run.

**Batch scaling** (`./bench.sh`, `data/bench.json`): one CKKS ciphertext holds 32,768 slots, one robot
per slot, so total wall time stays about flat as the fleet grows.

| Robots | Wall time | Per robot |
|---|---|---|
| 1 | 3.10 s | 3,097 ms |
| 200 | 2.99 s | 15.0 ms |
| 4,096 | 3.73 s | 0.91 ms |
| 32,768 | 3.17 s | **0.097 ms** |

Wall time is end to end from the server side: ~31 MB of ciphertext up, replay on the Fog, the result
back. Runs vary by a few seconds with job provisioning and the queue.

## How it works

```
Fleet operator (secret key)              Niobium Fog™ (vendor model)          Insurer
10 health features per robot window  ->  logit = b + Σ wᵢ·zᵢ + sᵢ·zᵢ²   ->    (nothing)
z-score, encrypt: 1 robot per slot       on ciphertext, depth 2
decrypt · sigmoid · thresholds       <-  1 ciphertext of encrypted logits
  p > 0.75       work order (mock CMMS)
  0.45–0.75      human review queue
Fleet Risk Index = 100 · share(p > 0.5)  --------------------------------->  one number
```

- **Scheme:** CKKS, ring dimension 65,536 (required by the Niobium hardware), multiplicative depth 2,
  42-bit scaling, no bootstrapping. Evaluated as `zᵢ·(wᵢ + sᵢ·zᵢ)`: one plaintext and one ciphertext
  multiply per feature.
- **Packing:** 10 feature ciphertexts in (one robot per slot), 1 ciphertext of logits out.
- **Comparisons stay off the Fog:** sigmoid and thresholds run after decryption, so the circuit has
  no approximated comparisons and matches the plaintext twin to ~1e-7.
- **Model:** `model/train.py` simulates 20,000 robot-windows (two failure modes, mechanical and
  electrical) and fits a degree-2 logistic regression with no cross terms. Holdout AUC **0.87**.
  Features: motor current RMS, motor temp slope, bearing vibration RMS, vibration kurtosis, battery max
  temp, battery temp slope, voltage sag, IMU drift rate, LIDAR dropout rate, torque ripple.
- **Insurer tiers:** index < 15 → Tier A (12% discount), < 25 → Tier B (6%), else Tier C.

## Privacy model

| Party | Holds | Sees | Never sees |
|---|---|---|---|
| **Fleet operator** (client) | Secret key, raw telemetry | Raw telemetry, individual scores, work orders | Nothing hidden from it |
| **AI maintenance vendor** (Fog™) | Public evaluation keys, model weights | Ciphertext only | Telemetry, scores, which robots are failing |
| **Robotics insurer** | No keys | One aggregate Fleet Risk Index | Any per-robot data or robot IDs |

**Who is protected:** the fleet operator, whose telemetry is competitive intelligence (throughput,
utilization, failure rates) and pricing leverage for an insurer.

**Limitations we say out loud**
- Telemetry is simulated, not from a real fleet; the model is a degree-2 polynomial, not deep learning.
- Vendor model weights are plaintext on the server, visible to the hardware operator.
- The batch size is visible to the server (pad to a fixed size to hide it).
- The insurer trusts the operator's reported index; production would need attestation or verifiable
  decryption.
- `HEStd_NotSet`: demo parameters for the hardware's ring dimension, not a production security review.

## Demo: Glass-Box orchestrator

```bash
./demo.sh          # creates .venv on first run, opens http://localhost:8501
```

Press **🎬 Start demo tour**: six steps (Meet FleetGuard → operator → thermal spike on R042 → vendor view →
insurer view → correctness and scale). Each **Next →** sets up the screen and shows what to say.
Outside the tour, the dashboard is fully click-through:

- **Three steps:** ① fleet size (N = 1 / 50 / 200) · ② 🔥 thermal spike on robot R042 ·
  ③ run mode (**Saved Fog™**, **Live Fog™**, **Plaintext twin**). **🚀 Dispatch to Fog™** runs a
  live encrypted job (live mode only, ~10–60 s).
- **👁️ View as:** switch between **Glass box** (all parties side by side), **Operator**, **Fog vendor**
  and **Insurer**. Each view shows only what that party can see: the vendor sees ciphertext bytes and
  🔒 slots, the insurer sees only the Fleet Risk Index and tier.
- **KPI cards** (Glass box / Operator): robots per batch, Fog™ wall time, twin parity, insurer index.
- **Click a robot** in the operator table to see its failure risk and top risk drivers; raw readings
  fold out below.
- **Actions:** top work orders as cards, the rest and the parity details in pop-ups, plus the human
  review queue.
- **📊 Benchmark & threat model** (collapsed): per-robot time at N = 1 / 50 / 200 and the threat matrix.

**Saved Fog™** (the default) replays the real Fog executions in `data/runs/`, so the demo works even if
the Fog queue is slow. Slides with the 3-minute script in the speaker notes:
https://claude.ai/artifact/4WLYWmCn4Y3U3FnLc9syut

**3-minute script:** 0:00 the question and who is protected · 0:30 toggle the thermal spike, then switch
"View as" Operator → Fog vendor → Insurer · 1:30 twin parity card and top-5 table · 2:00 open Benchmark: N = 1 vs 200
vs 32,768 · 2:30 threat model and limitations.

## Run the encrypted pipeline

FHE builds and runs on the event VM through `vm.sh` (see `SETUP.md`):

```bash
./vm.sh "./run.sh cpu"                      # plain OpenFHE
./vm.sh "./run.sh sim"                      # record + local fhetch_sim replay
./vm.sh "./run.sh fog"                      # record + replay on the Niobium Fog™
./vm.sh "./bench.sh"                        # batch scaling on the Fog → data/bench.json
.venv/bin/python orchestrator/runs.py fog 200 1   # one demo config (mode, N, spike) → data/runs/
.venv/bin/python model/train.py             # regenerate the simulated fleet and model
```

Each run decrypts to `data/scores.csv` and checks parity against the plaintext twin (`fhe/compare.py`,
tolerance 1e-3). If a run aborts after `fog submit`, check `./vm.sh "fog list | sed -n 1,6p"` and
`fog cancel <id>`.

## Layout

| Path | What |
|---|---|
| `fhe/` | C++ client (keygen + encrypt), server (encrypted circuit, Fog-instrumented), decrypt, parity check |
| `model/` | Telemetry simulator and degree-2 logistic model trainer |
| `orchestrator/app.py` | Glass-Box interactive dashboard |
| `orchestrator/pipeline.py` | ingest → dispatch → decide → act, policy thresholds, insurer index |
| `orchestrator/runs.py` | Builds demo batches, dispatches them encrypted, saves Fog executions |
| `orchestrator/CONTRACTS.md` | File contracts between model, FHE and orchestrator |
| `data/` | Fleet batch, model, plaintext reference, Fog scores, run records, `runs/` saved executions |
| `run.sh`, `bench.sh` | End-to-end run (cpu / sim / fog) and the batch-scaling benchmark |
