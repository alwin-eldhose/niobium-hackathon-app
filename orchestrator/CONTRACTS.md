# FleetGuard file contracts

All files live in `data/`. Role B (model) writes the inputs, Role A (FHE) writes `scores.csv`,
Role C (orchestrator/UI) reads everything.

| File | Written by | Columns / keys |
|---|---|---|
| `batch_standardized.csv` | B | `robot_id`, then the 10 features in `model.json` `feature_names` order. **Already z-scored** with `scaler_mean`/`scaler_std` (the operator standardizes before encryption, so the Fog never divides). |
| `model.json` | B | `feature_names` (10), `weights` (10), `square_weights` (10), `bias`, `scaler_mean` (10), `scaler_std` (10) |
| `reference_scores.csv` | B | `robot_id`, `logit` — plaintext model output, the twin to compare against |
| `scores.csv` | A | `robot_id`, `logit` — decrypted output of the encrypted run on the Fog |
| `fog_run.json` (optional) | A | `{"n_robots", "wall_time_s", "fog_job_id", "ciphertext_bytes"}` for the UI's timing panel |

Encrypted circuit (per robot, one robot per slot):
`logit = bias + Σ weights[i]·f[i] + Σ square_weights[i]·f[i]²` (depth 2, no cross terms).

Decided on the client after decryption (never on the Fog):
- `p = sigmoid(logit)`
- `p ≥ 0.75` → **high risk**: maintenance work order
- `0.45 ≤ p < 0.75` → **gray zone**: human escalation
- `p < 0.45` → healthy
- Insurer receives only one number: `FleetRiskIndex = 100 · share(p > 0.5)`. The underwriting tier is derived from that number alone: A < 15 (12% discount), B < 25 (6%), else C. No other value is sent.
