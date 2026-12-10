# FleetGuard — encrypted predictive maintenance for robot fleets

> **An AI vendor predicts which robots will fail, without ever seeing the fleet's data.**
> Built on OpenFHE (CKKS) and run on the Niobium Fog™ FPGA.


## One-page summary

**Problem.** Warehouse robots, AMRs and drones stream motor, battery and IMU telemetry. Predictive
maintenance on that data prevents breakdowns, but the telemetry also reveals fleet size, utilization and
failure rates. Operators won't hand it to an outside AI vendor, and certainly not to their insurer, so the
fleets that would benefit most get no predictive maintenance.

**Solution.** The operator encrypts its telemetry and keeps the only key. The vendor's failure model runs
**on the ciphertext** on the Niobium Fog™, and only encrypted scores come back. The operator decrypts them
and gets per-robot risk and automatic work orders. The insurer receives **one fleet-level number**, the
Fleet Risk Index, and nothing about any single robot.

| Judging criterion | What FleetGuard shows |
|---|---|
| **Business / real-world value** | Fewer unplanned breakdowns (work orders before failure), a model vendor that can sell to privacy-sensitive fleets, and an insurer that can price risk without collecting telemetry. Three parties, each better off. |
| **Novelty** | One encrypted pass serves three parties with three different views. The whole fleet shares the same ciphertexts, so cost per robot falls from 3.1 s (1 robot) to **0.097 ms** (32,768 robots in 3.2 s). The model was designed for the circuit (depth 2, no bootstrapping, nonlinear steps after decryption), so the Fog matches plaintext to ~1e-7. |
| **Runs on the Fog** | Every result below is a real Fog™ job (job IDs listed), and each one matches the plaintext twin: max logit drift ~1e-7, every work-order / review / healthy decision identical. |
| **Privacy model** | **Who:** the fleet operator. **What, from whom:** raw telemetry, robot IDs and per-robot risk are hidden from the AI vendor and the insurer. **Why:** that data is competitive intelligence and grounds for repricing insurance; without protection it is never shared. |

## Architecture

```mermaid
flowchart LR
    subgraph OP["🏭 Fleet operator (holds the secret key)"]
        T["Robot telemetry<br/>10 features per robot window"] --> E["z-score + encrypt<br/>CKKS, 1 robot per slot"]
        D["Decrypt logits<br/>sigmoid + thresholds"] --> WO["🛠️ Work order (p > 0.75)<br/>🟡 Human review (0.45–0.75)"]
        D --> IDX["Fleet Risk Index<br/>= 100 · share(p > 0.5)"]
    end
    subgraph FOG["☁️ Niobium Fog™ FPGA (AI vendor's model)"]
        M["logit = b + Σ zᵢ·(wᵢ + sᵢ·zᵢ)<br/>depth 2, every robot at once"]
    end
    subgraph INS["🛡️ Insurer (no keys)"]
        P["One number<br/>tier + discount derived from it"]
    end
    E -- "10 ciphertexts (31 MB) + eval key (11 MB)" --> M
    M -- "1 result ciphertext (1.1 MB)" --> D
    IDX -- "Fleet Risk Index" --> P
```

## Results (real Niobium Fog™ runs)

Every row ran on the Fog and was checked against the plaintext twin (`data/runs/`, and `data/fog_run.json` for the padded run).

| Batch | Scenario | Wall time | Per robot | Max logit drift vs twin | Fog job |
|---|---|---|---|---|---|
| N = 1 | baseline | 3.71 s | 3,713 ms | 1.1e-8 | `b437ab85…` |
| N = 1 | thermal spike on R042 | 3.72 s | 3,718 ms | 1.3e-7 | `1ebe841a…` |
| N = 50 | baseline | 3.35 s | 67 ms | 1.2e-7 | `f8cc09b4…` |
| N = 50 | thermal spike on R042 | 3.37 s | 67 ms | 1.2e-7 | `804f3828…` |
| N = 200 | baseline | 6.53 s | 33 ms | 1.1e-7 | `f8252dbe…` |
| N = 200 | baseline, **padded client** | 6.23 s | 31 ms | 1.3e-7 | `d28b21df…` |
| N = 200 | thermal spike on R042 | 6.00 s | 30 ms | 1.2e-7 | `52ee033d…` |

Each row is a single Fog run. The padded-client row is the first run after the client began padding to 32,768 slots; the other rows were encrypted before that change. Wall time covers upload, Fog compute and the result download, and the first
run of a session also includes Fog provisioning. Runs differ by a few seconds from queue and network variance,
so the table does not show an effect of batch size. The scaling measurement is the benchmark below.

Decisions (work order / review / healthy) agree with the plaintext twin for every robot in every run.

**Batch scaling** (`./bench.sh`, `data/bench.json`): one CKKS ciphertext holds 32,768 slots, one robot
per slot. Each size is a single run. Total wall time stays in the 3–4 s range while the cost per robot falls.

| Robots | Wall time | Per robot |
|---|---|---|
| 1 | 3.10 s | 3,097 ms |
| 200 | 2.99 s | 15.0 ms |
| 4,096 | 3.73 s | 0.91 ms |
| 32,768 | 3.17 s | **0.097 ms** |

Wall time is end to end from the client's `run.sh` timer. Data sent up is 10 feature ciphertexts (31 MB,
3.1 MB each) plus an ~11 MB evaluation key (`mk.bin`, the relinearization key the server needs for the
encrypted × encrypted multiply). That key is uploaded with each job and is included in the wall time. Data
returned is one 1.1 MB result ciphertext.

## How it works

The data flow is the [architecture diagram](#architecture) above.

- **Scheme:** CKKS, ring dimension 65,536 (required by the Niobium hardware), multiplicative depth 2,
  42-bit scaling, no bootstrapping. Evaluated as `zᵢ·(wᵢ + sᵢ·zᵢ)`: one plaintext and one ciphertext
  multiply per feature.
- **Packing:** 10 feature ciphertexts in (one robot per slot), 1 ciphertext of logits out.
- **Security parameters:** N = 65,536 and Q = 57 + 42 + 42 = 141 bits. The HE Standard's 128-bit limit at this N
  is log₂QP ≤ 1,747 (uniform ternary secret, per OpenFHE's `stdlatticeparms.cpp`), and the key-switching modulus adds to QP. `HEStd_NotSet` only pins the hardware ring size;
  it is not a security review.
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
| **Robotics insurer** | No keys | One aggregate Fleet Risk Index (the tier is derived from this number alone) | Any per-robot data or robot IDs |

**Who is protected:** the fleet operator, whose telemetry is competitive intelligence (throughput,
utilization, failure rates) and pricing leverage for an insurer.

**Limitations we say out loud**
- Telemetry is simulated, not from a real fleet; the model is a degree-2 polynomial, not deep learning.
- Vendor model weights are plaintext on the server, visible to the hardware operator.
- The batch size may be visible to the server. The client now pads every batch to 32,768 slots
  (`fhe/client.cpp`), so the ciphertext shape no longer depends on N. This is verified on the Fog
  (N = 200, 6.23 s, drift 1.3e-7, job `d28b21df…`, `data/fog_run.json`); the other results-table rows were encrypted before this change.
- The model weights (`data/model.json`) sit on the operator's side in this repo so the plaintext twin can
  run. In a real deployment they stay with the vendor.
- The insurer trusts the operator's reported index; production would need attestation or verifiable
  decryption.
- Security: N = 65,536 and Q = 141 bits, against the HE Standard 128-bit classical limit of log₂QP ≤ 1,747 (OpenFHE `stdlatticeparms.cpp`). This is
  not a production security review.

## Demo: four-view trust-boundary dashboard

```bash
./demo.sh          # creates .venv on first run, opens http://localhost:8501
```

Pick a view from the top bar. Each view shows only what that party can see:

- **🏭 Warehouse Operator** (holds the secret key): fleet health and automated actions, top robots by
  status, and raw telemetry with out-of-range readings highlighted against the model's normal range.
- **☁️ AI Vendor (Niobium Fog™)**: ciphertext only. Payload inspection shows the redacted fields next to the
  encrypted bytes it actually receives.
- **🛡️ Robotics Insurer**: one Fleet Risk Index, its tier and discount, as the JSON payload it receives.
- **🔬 Judge Proof: Parity & Speed**: plaintext-twin parity, batch scaling, and the privacy limits.

Operator controls: **🔥 Simulate Thermal Spike on Robot #42**, fleet size **N = 1 / 50 / 200**, and
**🚀 Encrypt & Run Fleet Health Check on Fog™** (a live encrypted run, roughly 10–60 s). By default the
dashboard replays the saved Fog executions in `data/runs/`, so the demo still works if the Fog queue is slow.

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
| `orchestrator/app.py` | Four-view trust-boundary dashboard (Operator / AI Vendor / Insurer / Judge Proof) |
| `orchestrator/pipeline.py` | ingest → dispatch → decide → act, policy thresholds, insurer index |
| `orchestrator/runs.py` | Builds demo batches, dispatches them encrypted, saves Fog executions |
| `orchestrator/CONTRACTS.md` | File contracts between model, FHE and orchestrator |
| `data/` | Fleet batch, model, plaintext reference, Fog scores, run records, `runs/` saved executions |
| `run.sh`, `bench.sh` | End-to-end run (cpu / sim / fog) and the batch-scaling benchmark |
