# FleetGuard — Demo Script (v2)

**Target length:** ~2 min 30 sec (matches `FleetGuard_Demo_v2.mp4`)  
**Default demo state:** `N = 200` robots, Saved Fog™ (`52ee033d…` for thermal spike)

---

### 0:00 – 0:24 | The Problem & Hook
*Visual: Start on **Tab 1 — 🏭 Warehouse Operator** (baseline view, N = 200).*

> "Warehouse operators run hundreds of autonomous robots where one unplanned line stoppage can cost around $260,000 an hour. They want third-party AI predictive maintenance and usage-based insurance, but streaming raw telemetry exposes their shift utilization, order volume, and failure rates. FleetGuard lets third-party AI score the entire fleet on Niobium's Fog while raw sensor data stays encrypted."

---

### 0:24 – 0:58 | Warehouse Operator View
*Visual: Click **🔥 Simulate Thermal Spike on Robot #42**. Scroll to the Top-5 Work Orders table, then down to **📡 Raw Sensor Telemetry Sample (Local Client Only)**.*

> "We're logged in as the Warehouse Operator, the only party holding the secret key. Let's click Simulate Thermal Spike on Robot 42 across a batch of 200 robots scored on the Fog. Because only we hold the private key, our orchestrator decrypts the scores locally, dispatches a maintenance work order for Robot 42 in the top-priority table, and unlocks a 12 percent insurance discount. Scrolling down to the local telemetry table, you can see the raw motor, battery, and vibration readings that never leave the warehouse, with out-of-range values highlighted in red and amber against normal operating thresholds."

---

### 0:58 – 1:26 | AI Vendor / Niobium Fog™ View
*Visual: Click **Tab 2 — ☁️ AI Vendor (Niobium Fog)**. Scroll down to **🔍 Incoming Server Payload Inspection**.*

> "Now let's switch to the AI Vendor on Niobium's Fog. The server receives 10 encrypted CKKS ciphertexts, pure cryptographic noise, and evaluates our depth-2 risk polynomial across all 200 robots in 6 seconds. Looking at the Incoming Server Payload Inspection table below, every operational field—robot IDs, motor temperature, battery voltage, and failure flags—is completely redacted. The vendor only ever sees raw hexadecimal ciphertext bytes."

---

### 1:26 – 1:51 | Robotics Insurer View
*Visual: Click **Tab 3 — 🛡️ Robotics Insurer**. Scroll down to **📨 Insurer API JSON Payload Received**.*

> "Next, let's click the Robotics Insurer tab. The insurer receives just one aggregate number: a Fleet Risk Index of 7.0 out of 100, qualifying for Tier A and a 12 percent discount. In the Insurer API JSON Payload below, you can see the exact three fields transmitted—the risk index, discount percentage, and tier—with all per-robot scores, duty cycles, and breakdown logs stripped out."

---

### 1:51 – 2:38 | Judge Proof: Parity, Speed & Threat Model
*Visual: Click **Tab 4 — 🔬 Judge Proof: Parity & Speed**. Scroll smoothly through the **Plaintext Twin Parity** table, the **SIMD Batch Scaling** bar chart, and the **Privacy Model & Boundaries** table.*

> "Finally, let's open Judge Proof: Parity and Speed. First, the Twin Parity table confirms our decrypted Fog scores match the plaintext twin on 200 out of 200 decisions, with a max logit drift of \(1.2 \times 10^{-7}\). Next, the SIMD Batch Scaling chart shows amortized wall time dropping to 30 milliseconds per robot at 200 robots, and 0.097 milliseconds per robot at 32,768 robots. At the bottom, the Privacy Model table summarizes what each party holds, sees, and never sees, alongside our honest boundaries: vendor model weights sit in plaintext on the server, threshold routing runs client-side after decryption, and in production the insurer payload is signed so operators cannot spoof their score. Thank you!"
