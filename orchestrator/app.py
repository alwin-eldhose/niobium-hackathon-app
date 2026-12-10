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
if meta["source"] != "fog":
    st.info("Scores come from the plaintext stand-in. Drop Role A's decrypted Fog output "
            "into data/scores.csv to switch to the encrypted run.")

op, fog, act = st.columns([1.2, 1, 1.2])

# ---- Operator view: plaintext, never leaves the operator --------------------
with op:
    st.subheader("1 · Operator (plaintext, on-prem)")
    batch = r["batch"].copy()
    spike = st.toggle("Inject thermal spike on R007", value=False)
    if spike:
        for col in ("motor_temp_c", "battery_temp_c", "bearing_vibration_rms"):
            if col in batch.columns:
                batch.loc[batch.robot_id == "R007", col] += 4.0
        r["decided"] = pl.decide(pl.plaintext_score(batch, model)) if meta["source"] != "fog" else r["decided"]
        r["work_orders"], r["escalations"], r["insurer"] = pl.act(r["decided"])
        if meta["source"] == "fog":
            st.caption("Spike is shown on the plaintext twin; re-run on the Fog to score it encrypted.")
    st.dataframe(batch.round(2), height=360, hide_index=True)
    st.caption(f"{len(batch)} robots × {len(model['feature_names'])} standardized features, "
               "encrypted with the operator's CKKS key before upload.")

# ---- Fog view: what the server actually sees --------------------------------
with fog:
    st.subheader("2 · The Fog (sees only ciphertext)")
    ct_path = os.environ.get("FLEETGUARD_CT")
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
