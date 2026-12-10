"""FleetGuard Glass-Box demo UI.  Run:  .venv/bin/streamlit run orchestrator/app.py"""
import json, os, pathlib, sys
import pandas as pd
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pipeline as pl

st.set_page_config(page_title="FleetGuard", layout="wide")
st.title("FleetGuard — encrypted predictive maintenance for robot fleets")
st.caption("The operator keeps the key. The Fog scores encrypted telemetry. "
           "The insurer sees one fleet-level number.")

if not (pl.DATA / "batch_standardized.csv").exists():
    import make_placeholder_data
    make_placeholder_data.main()
r = pl.run()
meta, model = r["meta"], r["model"]
if model.get("_placeholder"):
    st.warning("Placeholder data and model: replace data/ with Role B's files.")
if meta["source"] == "fog":
    st.success(f"Scores decrypted from a real Niobium Fog run (job {meta.get('fog_job_id','')}).")
elif meta["source"] in ("cpu", "sim"):
    st.info(f"Scores from the encrypted {meta['source'].upper()} run, not yet the Fog.")
else:
    st.info("Scores come from the plaintext stand-in. Drop Role A's decrypted Fog output "
            "into data/scores.csv to switch to the encrypted run.")

op, fog, act = st.columns([1.2, 1, 1.2])

# ---- Operator view: plaintext, never leaves the operator --------------------
with op:
    st.subheader("1 · Operator (plaintext, on-prem)")
    batch = r["batch"].copy()
    spike = st.toggle("Inject thermal spike on R007", value=False)
    if spike:
        for col in ("f2", "f3", "f5"):  # motor temp slope, bearing vibration, battery max temp
            if col in batch.columns:
                batch.loc[batch.robot_id == "R007", col] += 4.0
        r["decided"] = pl.decide(pl.plaintext_score(batch, model)) if meta["source"] != "fog" else r["decided"]
        r["work_orders"], r["escalations"], r["insurer"] = pl.act(r["decided"])
        if meta["source"] == "fog":
            st.caption("Spike is shown on the plaintext twin; re-run on the Fog to score it encrypted.")
    labels = dict(zip([f"f{i}" for i in range(1, 11)], ["motor I RMS", "motor temp slope", "bearing vib", "vib kurtosis",
              "battery max T", "battery T slope", "voltage sag", "IMU drift", "LIDAR dropout", "torque ripple"]))
    st.dataframe(batch.rename(columns=labels).round(2), height=360, hide_index=True)
    st.caption(f"{len(batch)} robots × {len(model['feature_names'])} standardized features, "
               "encrypted with the operator's CKKS key before upload.")

# ---- Fog view: what the server actually sees --------------------------------
with fog:
    st.subheader("2 · The Fog (sees only ciphertext)")
    ct_path = os.environ.get("FLEETGUARD_CT") or str(pl.DATA.parent / "run/keys/ct_f0.bin")
    if ct_path and pathlib.Path(ct_path).exists():
        raw = pathlib.Path(ct_path).read_bytes()
        st.code(raw[:256].hex(" ", 2), language=None)
        st.caption(f"First 256 bytes of {pathlib.Path(ct_path).name} "
                   f"({len(raw)/1e6:.1f} MB ciphertext).")
    else:
        st.code(os.urandom(256).hex(" ", 2), language=None)
        st.caption("Illustrative bytes. Set FLEETGUARD_CT to a real ciphertext file "
                   "(e.g. ct_batch.bin) to show the actual upload.")
    c1, c2 = st.columns(2)
    wall = meta.get("wall_time_s")
    n = meta.get("n_robots", len(r["decided"]))
    c1.metric("Wall time", f"{wall:.2f} s" if wall else "—")
    c2.metric("Per robot", f"{1000*wall/n:.1f} ms" if wall else "—")
    drift = r["max_drift"]
    st.metric("Twin parity: max |logit drift|", f"{drift:.1e}" if drift is not None else "—",
              delta="match" if drift is not None and drift < 1e-3 else None)
    st.caption("Circuit: bias + Σ wᵢ·fᵢ + Σ sᵢ·fᵢ² (depth 2). "
               "Sigmoid and thresholds run on the operator side after decryption.")
    if meta.get("server_seconds"):
        st.caption(f"Encrypted compute + transfer on the Fog: {meta['server_seconds']:.2f} s · "
                   f"{meta.get('ciphertext_bytes', 0)/1e6:.0f} MB of ciphertext in, one ciphertext out.")
    if meta.get("fog_job_id"):
        st.caption(f"Fog job: {meta['fog_job_id']}")

# ---- Decisions: operator actions + insurer's single number ------------------
with act:
    st.subheader("3 · Decisions (after decryption)")
    d = r["decided"]
    a, b, c = st.columns(3)
    a.metric("High risk", int((d.tier == "high").sum()))
    b.metric("Gray zone", int((d.tier == "gray").sum()))
    c.metric("Healthy", int((d.tier == "healthy").sum()))
    st.markdown("**Maintenance work orders**")
    st.dataframe(pd.DataFrame(r["work_orders"]), height=170, hide_index=True)
    st.markdown("**Human escalations**")
    st.dataframe(pd.DataFrame(r["escalations"]), height=140, hide_index=True)
    ins = r["insurer"]
    st.markdown("**Insurer receives only this**")
    st.metric("Fleet Risk Index", f"{ins['fleet_risk_index']} / 100",
              delta=f"{ins['premium_discount_pct']}% premium discount" if ins["premium_discount_pct"] else "no discount",
              delta_color="normal")
    st.caption(f"{ins['pct_high_risk']}% of {ins['n_robots']} robots high risk. "
               "No per-robot scores, routes or telemetry. In production the operator "
               "attaches a signed digest of the batch so the index can't be faked.")

# ---- Batch scaling on the Fog ------------------------------------------------
bench_path = pl.DATA / "bench.json"
if bench_path.exists():
    st.divider()
    st.subheader("Batch scaling on the Fog: same ciphertexts, more robots")
    b = pd.DataFrame(json.loads(bench_path.read_text()))
    b["per_robot_ms"] = (1000 * b.wall_time_s / b.n_robots).round(3)
    c1, c2 = st.columns([1, 1.4])
    c1.dataframe(b.rename(columns={"n_robots": "Robots", "wall_time_s": "Wall time (s)",
                                   "server_seconds": "Fog run (s)", "per_robot_ms": "Per robot (ms)"}),
                 hide_index=True)
    c2.bar_chart(b.assign(Robots=b.n_robots.astype(str)).set_index("Robots")["per_robot_ms"],
                 y_label="ms per robot")
    st.caption("One CKKS ciphertext holds 32,768 slots, one robot per slot, so the Fog does the "
               "same work for 1 robot or a whole fleet; wall time includes upload and replay.")
