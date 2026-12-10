# FleetGuard: encrypted predictive maintenance for robot fleets

> **An AI vendor predicts which robots will fail, without ever seeing the fleet's data.**
> Built on OpenFHE (CKKS) and run on the Niobium Fog™ FPGA.

## One-page summary

**Problem.** Warehouse robots, AMRs and drones stream motor, battery and vibration telemetry. Predictive
maintenance on that data prevents breakdowns, but the telemetry also reveals the fleet's size,
utilization and failure rates. Operators won't hand it to an outside AI vendor, and certainly not to
their insurer. So the fleets that would benefit most get no predictive maintenance at all.

**Solution.** The operator encrypts its telemetry and keeps the only key. The vendor's failure model
runs **on the ciphertext** on the Niobium Fog™, and only encrypted scores come back. The operator
decrypts them and gets per-robot risk and automatic work orders. The insurer receives **one fleet-level
risk number** and a premium tier, and nothing about any single robot.

| Judging criterion | What FleetGuard shows |
|---|---|
| **Business / real-world value** | Fewer unplanned breakdowns (work orders before failure), a model vendor that can sell to privacy-sensitive fleets, and an insurer that can price risk without collecting telemetry. Three parties, each better off. |
| **Novelty** | One encrypted pass gives three parties three different views. The whole fleet shares one ciphertext, so cost per robot falls from 3.1 s (1 robot) to **0.097 ms** (32,768 robots in 3.2 s). The model was designed for the circuit (depth 2, no bootstrapping), so the Fog matches plaintext to ~1e-7. |
| **Runs on the Fog** | Every result below is a real Fog™ job (job IDs listed), and every one matches the plaintext twin: max logit error ~1e-7, 200/200 decisions identical. |
| **Privacy model** | **Who:** the fleet operator. **What, from whom:** raw telemetry, robot IDs and per-robot risk are hidden from the AI vendor and the insurer. **Why:** that data is competitive intelligence and grounds for repricing insurance; without protection it is never shared. |

## Architecture

```mermaid
flowchart LR
    subgraph OP["🔑 Fleet operator (holds the secret key)"]
        T["Robot telemetry<br/>10 features per robot"] --> E["Standardize + encrypt<br/>CKKS, 1 robot per slot"]
        D["Decrypt scores<br/>sigmoid + thresholds"] --> WO["🛠️ Work orders (p > 0.75)<br/>🟡 Human review (0.45–0.75)"]
        D --> IDX["Fleet Risk Index<br/>= share of robots with p > 0.5"]
    end
    subgraph FOG["☁️ Niobium Fog™ FPGA: AI vendor's model"]
        M["logit = b + Σ zᵢ·(wᵢ + sᵢ·zᵢ)<br/>depth 2, all robots at once"]
    end
    subgraph INS["🏦 Insurer (no keys)"]
        P["Risk index + premium tier"]
    end
    E -- "10 ciphertexts (~31 MB)" --> M
    M -- "1 ciphertext of encrypted scores" --> D
    IDX -- "one number" --> P
```

| Party | Holds | Sees | Never sees |
|---|---|---|---|
| 🔑 Fleet operator | Secret key, raw telemetry | Telemetry, per-robot scores, work orders | (nothing hidden from it) |
| ☁️ AI vendor on the Fog™ | Evaluation keys, model weights | Ciphertext only | Telemetry, robot IDs, scores, which robots are failing |
| 🏦 Insurer | No keys | One Fleet Risk Index and tier | Any per-robot data, robot IDs, fleet size |

## Results: real Niobium Fog™ runs

Each row is a Fog job, decrypted and checked against the plaintext twin (`fhe/compare.py`, tolerance 1e-3).
Wall time is measured around `fog submit`: ciphertext upload, encrypted compute on the FPGA and download.

| Robots | Scenario | Wall time | Per robot | Max error vs twin | Fog job |
|---|---|---|---|---|---|
| 1 | normal | 3.71 s | 3,713 ms | 1.1e-8 | `b437ab85` |
| 50 | normal | 3.35 s | 67 ms | 1.2e-7 | `f8cc09b4` |
| 200 | normal | 6.53 s | 33 ms | 1.1e-7 | `f8252dbe` |
| 200 | thermal spike on R042 | 6.00 s | 30 ms | 1.2e-7 | `52ee033d` |

**Scaling** (`./bench.sh`): one ciphertext has 32,768 slots, so wall time stays flat as the fleet grows.

| Robots | 1 | 200 | 4,096 | 32,768 |
|---|---|---|---|---|
| Wall time | 3.10 s | 2.99 s | 3.73 s | **3.17 s** |
| Per robot | 3,097 ms | 15 ms | 0.91 ms | **0.097 ms** |

Fog timings vary by a few seconds from run to run with the queue and the network.

**The demo event:** robot R042 overheats (battery and motor temperature climb). Scored again on the Fog,
its failure risk goes from **5% to 92%**, and a thermal-inspection work order is filed automatically.

## Demo in one command

```bash
./demo.sh        # creates .venv on first run and opens the dashboard
```

Press **🎬 Start demo tour** and click **Next →** through six steps, about 3 minutes in all. Each step
sets up the screen and shows what to say:

1. Meet FleetGuard: the problem and the privacy model
2. The operator holds the key: every robot's risk, click one to see why
3. Something goes wrong: thermal spike on R042, 5% to 92%, work order filed
4. What the vendor sees: ciphertext bytes only
5. What the insurer sees: one number
6. Correct, and it scales: 200/200 match, 32,768 robots in ~3 s

Outside the tour, **👁️ View as** switches between Glass box, Operator, Fog vendor and Insurer. **Saved
Fog™** replays the real runs in `data/runs/` so the demo never waits on the queue; **Live Fog™**
dispatches a fresh encrypted job. Slides: https://claude.ai/artifact/4WLYWmCn4Y3U3FnLc9syut

## How it works

- **Scheme:** CKKS, ring dimension 65,536 (required by the Niobium hardware), multiplicative depth 2,
  42-bit scaling, no bootstrapping.
- **Circuit:** `zᵢ·(wᵢ + sᵢ·zᵢ)` per feature, summed with a bias: one plaintext and one ciphertext
  multiply per feature. 10 feature ciphertexts in, 1 ciphertext of logits out.
- **Nonlinear steps stay with the operator:** sigmoid and thresholds run after decryption, so the
  circuit needs no approximated comparisons and matches the plaintext twin to ~1e-7.
- **Model:** degree-2 logistic regression (squared terms, no cross terms) trained on 20,000 simulated
  robot-windows with mechanical and electrical failure modes. Holdout AUC **0.87**.
- **Policy:** p > 0.75 work order, 0.45–0.75 human review. Insurer tier A (index < 15, 12% discount),
  B (< 25, 6%), else C.

## Limitations

- Telemetry is simulated, not from a real fleet; the model is a degree-2 polynomial.
- Vendor model weights are plaintext on the server, so the hardware operator can see them.
- The batch size is visible to the server (pad to a fixed size to hide it).
- The insurer trusts the operator's reported index; production would add attestation or verifiable
  decryption.
- `HEStd_NotSet`: demo parameters for the hardware's ring dimension, not a production security review.

## Run the encrypted pipeline

FHE builds and runs on the event VM through `vm.sh` (see `SETUP.md`):

```bash
./vm.sh "./run.sh cpu"     # plain OpenFHE on CPU
./vm.sh "./run.sh sim"     # Fog simulator
./vm.sh "./run.sh fog"     # real Niobium Fog™; decrypts and checks parity vs the twin
./vm.sh "./bench.sh"       # batch scaling on the Fog → data/bench.json
.venv/bin/python orchestrator/runs.py fog 200 1   # one demo config (N, spike) → data/runs/
.venv/bin/python model/train.py                   # regenerate the simulated fleet and model
```

| Path | What |
|---|---|
| `fhe/` | C++ client (keygen + encrypt), server (Fog-instrumented circuit), decrypt, parity check |
| `model/` | Telemetry simulator and model trainer |
| `orchestrator/` | Dashboard (`app.py`), pipeline and policy, demo-run dispatcher, file contracts |
| `data/` | Fleet batch, model, plaintext reference, saved Fog runs (`runs/`), benchmark |
| `run.sh`, `bench.sh`, `demo.sh` | End-to-end run, scaling benchmark, dashboard launcher |
