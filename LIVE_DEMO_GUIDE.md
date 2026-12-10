# FleetGuard — Live Demo Guide & Status Quo Briefing

## 1. The Status Quo: What's Broken Today?

Warehouse operators run hundreds of autonomous mobile robots (AMRs), where a single unplanned line stoppage can cost **~$260,000/hour**. Today, operators face a three-way trust deadlock:

1. **Predictive maintenance is blocked by data secrecy.**  
   Third-party AI vendors have the best failure-prediction models, but running them requires streaming raw motor, battery, and IMU telemetry to the vendor's cloud. That telemetry reveals shift utilization, order volume, warehouse throughput, and breakdown rates—sensitive competitive intelligence operators refuse to share.
2. **Usage-based insurance is a stalemate.**  
   Insurers want to offer lower premiums to well-maintained fleets, but operators will not hand over per-robot failure logs that insurers could use to hike renewal rates or dispute claims. Safe fleets end up overpaying flat rates.
3. **Standard encryption (AES / TLS) does not solve this.**  
   - **Encryption in transit (TLS)** protects data while moving over the network.  
   - **Encryption at rest (AES-256)** protects data while sitting on a disk or in a database.  
   - **The gap — data *in use*:** The moment the AI vendor needs to run its model on the telemetry, it **must decrypt the data into plaintext in memory**. Once decrypted, the vendor (or anyone who compromises their server) can read, log, or leak every sensor reading.
   - **Why FHE is required:** Fully Homomorphic Encryption (CKKS) lets the AI vendor compute its risk polynomial **directly on encrypted ciphertexts** on the Niobium Fog™ FPGA. The vendor never holds the secret key and never sees plaintext telemetry—even while computing on it.

---

## 2. Live Demo Flow (Interactive with Judges)

1. **Tab 1 — 🏭 Warehouse Operator (The Hook + Live Judge Test)**
   - Explain the status quo (~$260k/hr stoppage, why AES/TLS fails during compute, why FHE is needed).
   - Open **🧪 Live Judge Test — Inject Custom Fault on Any Robot & Run on Fog™**.
   - Ask a judge: *"Pick any robot ID from R000 to R199, and let's crank up its motor and battery temperature."*
   - Click **🚀 Encrypt & Run Custom Fault on Fog™** (~6–15 s live on Niobium Fog™).
   - Show the judge's chosen robot jump to **#1** in the Top-5 Work Orders table with a fresh Fog job ID, and scroll to **Raw Sensor Telemetry Sample** showing the red/amber out-of-range highlights that never leave the warehouse.
2. **Tab 2 — ☁️ AI Vendor (Niobium Fog™)**
   - Show that the server evaluated all 200 robots on 10 CKKS ciphertexts in ~6 seconds.
   - Scroll to **🔍 Incoming Server Payload Inspection**: every operational field is `[REDACTED / ENCRYPTED CIPHERTEXT]`; the vendor only sees raw hex bytes.
3. **Tab 3 — 🛡️ Robotics Insurer**
   - Show the two-way API split:
     - **Inbound Request from Operator:** literally **one number** (`fleet_risk_index`).
     - **Underwriting Quote Returned by Insurer:** the insurer's own policy engine returns `tier` (Tier A) and `premium_discount_pct` (12%).
4. **Tab 4 — 🔬 Judge Proof: Parity & Speed**
   - **Twin Parity:** 200/200 decisions identical to the plaintext twin, max logit drift `~1.2e-7`.
   - **SIMD Batch Scaling:** CKKS ring dimension `N = 65,536` gives `N/2 = 32,768` slots per ciphertext—amortized cost drops from `3.1 s` (1 robot) to **0.097 ms/robot** (32,768 robots).
   - **Honest Boundaries:** vendor weights are plaintext on the server, threshold routing runs client-side after decryption, and production signs the aggregate insurer payload to prevent spoofing.

---

## 3. Pitch Voiceover Script (with FHE vs. AES/TLS Explanation)

> **0:00 – 0:25 | Status Quo & Why FHE**  
> "Warehouse operators run hundreds of autonomous robots where one unplanned line stoppage can cost around $260,000 an hour. They want third-party AI predictive maintenance and usage-based insurance, but streaming raw telemetry exposes their shift utilization, order volume, and failure rates. Standard encryption—TLS in transit and AES at rest—doesn't solve this, because the AI vendor still has to decrypt the data in memory to run its model. FleetGuard uses Fully Homomorphic Encryption on Niobium's Fog so third-party AI scores the entire fleet directly on ciphertext."
>
> **0:25 – 0:58 | Warehouse Operator (Live Judge Test)**  
> "We're logged in as the Warehouse Operator, the only party holding the secret key. Instead of a canned demo, we can pick any robot ID, inject custom motor and battery faults, and dispatch a live encrypted batch of 200 robots to Niobium's Fog. Because only we hold the private key, our orchestrator decrypts the scores locally, immediately dispatches a maintenance work order for that robot, and keeps the raw out-of-range sensor readings strictly inside the warehouse."
>
> **0:58 – 1:25 | AI Vendor (Niobium Fog™)**  
> "Switching to the AI Vendor on Niobium's Fog: the server receives 10 encrypted CKKS ciphertexts and evaluates our depth-2 risk polynomial across all 200 robots in about 6 seconds. In the Incoming Server Payload Inspection table below, every operational field—robot IDs, temperatures, voltages, and failure flags—is completely redacted. The vendor only ever sees raw hexadecimal ciphertext."
>
> **1:25 – 1:50 | Robotics Insurer**  
> "Next, the Robotics Insurer. On the left, the operator's inbound API request sends literally one aggregate number: a Fleet Risk Index of 7.0 out of 100. On the right, the insurer's own underwriting engine returns Tier A and a 12 percent premium discount—without ever seeing a single robot score or breakdown log."
>
> **1:50 – 2:35 | Judge Proof: Parity, Speed & Boundaries**  
> "Finally, the cryptographic proof. Twin Parity confirms our decrypted Fog scores match the plaintext twin on 200 out of 200 decisions, with a max logit drift of \(1.2 \times 10^{-7}\). Because CKKS with ring dimension 65,536 packs 32,768 robots into a single ciphertext, amortized wall time drops to 30 milliseconds per robot at 200 robots, and 0.097 milliseconds per robot at 32,768 robots. At the bottom, our Privacy Model matrix states our boundaries openly: vendor weights sit in plaintext on the server, threshold routing runs client-side after decryption, and production signs the aggregate insurer payload so operators can't spoof their score. Thank you!"
