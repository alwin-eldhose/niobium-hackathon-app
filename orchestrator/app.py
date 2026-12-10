"""FleetGuard Glass-Box orchestrator: single-screen demo.  Run:  .venv/bin/streamlit run orchestrator/app.py"""
import json, pathlib, sys
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pipeline as pl
import runs as rn

st.set_page_config(page_title="FleetGuard", page_icon="🤖", layout="wide")
st.markdown("""<style>
.block-container {padding-top:3.2rem; padding-bottom:1rem; max-width:1500px;}
h4 {font-size:1.15rem !important; margin-bottom:0.3rem !important;}
.pill {display:inline-block; padding:4px 12px; border-radius:999px; background:#E3F4F1; color:#0E5C52;
       font-weight:600; font-size:0.85rem; margin:2px 4px 2px 0;}
.badge {display:inline-block; padding:4px 12px; border-radius:6px; background:#1E3A4C; color:#E8F1F4;
        font-weight:600; font-size:0.85rem;}
.lock {color:#B3261E; font-weight:700;}
</style>""", unsafe_allow_html=True)

MODEL = json.loads((pl.DATA / "model.json").read_text())
NAMES = MODEL.get("feature_names") or ["motor current RMS", "motor temp slope", "bearing vibration RMS",
                                       "vibration kurtosis", "battery max temp", "battery temp slope", "voltage sag",
                                       "IMU drift rate", "LIDAR dropout rate", "torque ripple"]
SHOW_FEATS = ["f2", "f3", "f7", "f5", "f10"]          # columns the operator table shows
GROUPS = {"f1": "Motor", "f2": "Thermal", "f3": "Bearing", "f4": "Bearing", "f5": "Thermal", "f6": "Thermal",
          "f7": "Battery", "f8": "Sensor", "f9": "Sensor", "f10": "Drivetrain"}
GRAY_LO = pl.GRAY

# ------------------------------------------------------------------ top control bar
st.markdown("## 🤖 FleetGuard")
st.caption("Encrypted maintenance orchestration for robot fleets on the Niobium Fog™")
if "spike" not in st.session_state:
    st.session_state.spike = False
c1, c2, c3, c4 = st.columns([1, 1.5, 1.6, 1.1], vertical_alignment="bottom")
n = c1.selectbox("Batch size", rn.SIZES, index=rn.SIZES.index(200), format_func=lambda x: f"N = {x} robots")
if c2.button(("✅ Clear thermal spike" if st.session_state.spike else "🔥 Simulate Thermal Spike on Robot #42"),
             width="stretch"):
    st.session_state.spike = not st.session_state.spike
    st.rerun()
spike = st.session_state.spike
MODES = {"Live Fog™": "Live Fog™ run", "Saved Fog™": "Saved Fog™ execution", "Plaintext twin": "Local plaintext twin"}
mode = MODES[c3.radio("Run mode", list(MODES), index=1, horizontal=True)]
dispatch = c4.button("🚀 Dispatch to Fog™", type="primary", width="stretch",
                     disabled=mode != "Live Fog™ run")

if dispatch:
    with st.status(f"Dispatching N = {n} robots to the Niobium Fog™…", expanded=True) as status:
        st.write("① Operator: standardize, encrypt (CKKS, one robot per slot)")
        st.write("② Fog™: vendor model on ciphertext · ③ Operator: decrypt, twin check")
        ok, log = rn.dispatch("fog", n, spike)
        status.update(label="Fog™ run complete ✅" if ok else "Fog™ run failed: showing the saved execution",
                      state="complete" if ok else "error", expanded=not ok)
        if not ok:
            st.code(log[-1500:], language=None)

# ------------------------------------------------------------------ data for this configuration
saved = rn.saved(n, spike)
if mode == "Local plaintext twin" or saved is None:
    batch = rn.build_batch(n, spike)
    scores = batch[["robot_id", "window_id"]].copy()
    scores["logit"] = rn.twin_logits(batch, MODEL)
    ref, run = scores.copy(), {}
    source = "twin"
    if saved is None and mode != "Local plaintext twin":
        st.warning("No saved Fog™ execution for this configuration yet: showing the plaintext twin. "
                   "Switch to Live Fog™ run and press Dispatch.")
else:
    batch, scores, ref, run = saved["batch"], saved["scores"], saved["reference"], saved["run"]
    source = "fog"

decided = pl.decide(scores, pl.HIGH, GRAY_LO)
wo, esc, insurer = pl.act(decided)
if spike:  # the robot just triggered on stage leads the work orders
    wo = sorted(wo, key=lambda o: o["robot_id"] != rn.SPIKE_ROBOT)
both = scores.merge(ref, on=["robot_id", "window_id"], suffixes=("_fog", "_twin"))
drift = float((both.logit_fog - both.logit_twin).abs().max()) if source == "fog" else None
twin_tier = pl.decide(ref, pl.HIGH, GRAY_LO).set_index("robot_id").tier
agree = int((decided.set_index("robot_id").tier == twin_tier).sum())
n1 = rn.saved(1, spike) or rn.saved(1, not spike)
n1_wall = n1["run"]["wall_time_s"] if n1 else None

if source == "fog":
    st.caption(f"Showing Fog™ job `{run.get('fog_job_id')}` · N = {n} · "
               f"{'thermal spike on R042' if spike else 'baseline fleet'} · "
               f"{'just dispatched' if dispatch else 'saved execution artifact'}")
else:
    st.caption("Local plaintext twin: same model, no encryption, for side-by-side comparison.")

# ------------------------------------------------------------------ 4 KPI cards
k1, k2, k3, k4 = st.columns(4)
with k1, st.container(border=True):
    st.metric("Fleet size batched", f"{n} robot{'s' if n > 1 else ''}")
    st.caption("1 SIMD batch · 10 ciphertexts in, 1 out")
with k2, st.container(border=True):
    wall = run.get("wall_time_s")
    st.metric("Total wall time", f"{wall:.2f} s" if wall else "— plaintext")
    st.caption((f"{1000 * wall / n:,.1f} ms / robot amortized"
                + (f" · N = 1 takes {n1_wall:.2f} s" if n1_wall else "")) if wall else "No encryption in twin mode")
with k3, st.container(border=True):
    st.metric("Plaintext twin parity", f"{drift:.1e}" if drift is not None else "—")
    st.caption(f"Max logit drift · decisions agree {agree}/{n}" if drift is not None else "Twin compared with itself")
with k4, st.container(border=True):
    st.metric("Insurer Fleet Risk Index", f"{insurer['fleet_risk_index']:g} / 100")
    st.caption(f"Tier {insurer['tier']} — {insurer['premium_discount_pct']}% discount eligible"
               if insurer["premium_discount_pct"] else f"Tier {insurer['tier']} — no discount")

# ------------------------------------------------------------------ 3-column glass box
col1, col2, col3 = st.columns([1.25, 1.1, 1.15])

with col1:
    st.markdown("#### ① Fleet Operator (client)")
    st.markdown('<span class="badge">🔑 Holds secret key · Standardized & encrypted locally</span>',
                unsafe_allow_html=True)
    tbl = decided.merge(batch, on=["robot_id", "window_id"]).sort_values("p_fail", ascending=False)
    if spike:
        tbl = pd.concat([tbl[tbl.robot_id == rn.SPIKE_ROBOT], tbl[tbl.robot_id != rn.SPIKE_ROBOT]])
    SHORT = {"f2": "Temp slope", "f3": "Bearing vib", "f5": "Batt max T", "f7": "V sag"}
    rename = dict(SHORT, robot_id="Robot", p_fail="Risk")
    view = tbl[["robot_id", "p_fail"] + list(SHORT)].rename(columns=rename)

    def hl(row):
        on = spike and row["Robot"] == rn.SPIKE_ROBOT
        return ["background-color:#FBD9B5; font-weight:600" if on else ""] * len(row)

    st.dataframe(view.style.apply(hl, axis=1).format(precision=2), height=380, hide_index=True,
                 width="stretch",
                 column_config={"Robot": st.column_config.TextColumn(width="small"),
                                "Risk": st.column_config.ProgressColumn("Risk", min_value=0.0, max_value=1.0,
                                                                        format="%.2f", width="small")})
    st.caption("Feature values are z-scores of each robot's telemetry window (10 features; 4 shown)"
               + (". 🔥 R042: +4σ motor temp slope, battery max temp and battery temp slope." if spike else "."))

with col2:
    st.markdown("#### ② Niobium Fog™ (vendor)")
    st.markdown('<span class="pill">CKKS</span><span class="pill">Degree-2 poly</span><span class="pill">Depth 2</span>'
                '<span class="pill">SIMD packed</span><span class="pill">N = 65,536</span>', unsafe_allow_html=True)
    st.markdown("**Payload inspector**")
    if source == "fog" and run.get("ciphertext_in"):
        cin, cout = run["ciphertext_in"], run["ciphertext_out"]
        st.caption(f"⬆️ In: ct_f0.bin · {cin['bytes'] / 1e6:.1f} MB (one of 10 feature ciphertexts)")
        wrap = lambda h: "\n".join(h[i:i + 40] for i in range(0, 120, 40)) + " …"
        st.code(wrap(cin["hex"]), language=None)
        st.caption(f"⬇️ Out: ct_result.bin · {cout['bytes'] / 1e6:.1f} MB (all {n} encrypted logits)")
        st.code(wrap(cout["hex"]), language=None)
        st.caption("No sensor values, no robot IDs: the server sees only this.")
    else:
        st.info("Plaintext twin mode: nothing is encrypted or sent.")
    st.markdown("**Twin parity · top 5 robots by risk**")
    top = both.merge(decided[["robot_id", "p_fail"]], on="robot_id").sort_values("p_fail", ascending=False).head(5)
    st.dataframe(pd.DataFrame({"Robot": top.robot_id, "Fog™ logit": top.logit_fog.round(6),
                               "Twin logit": top.logit_twin.round(6),
                               "|Δ|": (top.logit_fog - top.logit_twin).abs().map("{:.1e}".format)}),
                 hide_index=True, height=215)

with col3:
    st.markdown("#### ③ Actions & Insurer")
    st.markdown(f"**🛠️ Auto-scheduled work orders** · risk > {pl.HIGH:.2f}")
    w, s = np.array(MODEL["weights"]), np.array(MODEL["square_weights"])
    zb = batch.set_index("robot_id")
    if wo:
        for i, o in enumerate(wo[:5]):
            z = zb.loc[o["robot_id"], [f"f{j}" for j in range(1, 11)]].to_numpy(dtype=float)
            top2 = np.argsort(-(w * z + s * z * z))[:2]
            kind = " & ".join(dict.fromkeys(GROUPS[f"f{j + 1}"] for j in top2))
            st.markdown(f"`WO-{904 + i}` **{o['robot_id']}** — {kind} inspection · p = {o['p_fail']:.2f}  \n"
                        f"<small>auto-pushed to mock CMMS ✔</small>", unsafe_allow_html=True)
        if len(wo) > 5:
            st.caption(f"+ {len(wo) - 5} more work orders")
    else:
        st.caption("None this cycle.")
    st.markdown(f"**👤 Human escalation queue** · {GRAY_LO:.2f}–{pl.HIGH:.2f}")
    st.markdown(f"{len(esc)} robot{'s' if len(esc) != 1 else ''} flagged for supervisor review"
                + (": " + ", ".join(e["robot_id"] for e in esc[:8]) if esc else ""))
    with st.container(border=True):
        st.markdown("**🏦 Insurer portal**")
        st.markdown("<span class='lock'>🔒 Per-robot telemetry & IDs stripped</span>", unsafe_allow_html=True)
        st.metric("Fleet Risk Index", f"{insurer['fleet_risk_index']:g} / 100")
        st.caption(f"Tier {insurer['tier']} · {insurer['premium_discount_pct']}% premium discount eligible · "
                   f"share of robots with risk > {pl.INSURER_CUTOFF:.1f}")

# ------------------------------------------------------------------ bottom: benchmark & threat model
with st.expander("📊 Benchmark & Threat Model", expanded=False):
    b1, b2 = st.columns([1.2, 1])
    with b1:
        rows = [(m, rn.saved(m, False)) for m in rn.SIZES]
        bench = pd.DataFrame([{"Batch": f"N = {m}", "ms per robot": 1000 * r["run"]["wall_time_s"] / m,
                               "wall time (s)": r["run"]["wall_time_s"]} for m, r in rows if r])
        if len(bench):
            st.markdown("**Per-robot wall time on the Fog™** (real runs)")
            st.bar_chart(bench.set_index("Batch")["ms per robot"], height=260, y_label="ms per robot")
            extra = ""
            big = pl.DATA / "bench.json"
            if big.exists():
                last = json.loads(big.read_text())[-1]
                extra = (f" At N = {last['n_robots']:,} (a full ciphertext) it is "
                         f"{1000 * last['wall_time_s'] / last['n_robots']:.3f} ms per robot.")
            st.caption("Total wall time stays about flat as N grows, because SIMD packing puts the whole "
                       "fleet in the same ciphertexts." + extra)
    with b2:
        st.markdown("**Threat model**")
        st.table(pd.DataFrame([
            ["Fleet Operator", "Secret key", "Raw telemetry, individual scores, work orders"],
            ["AI Maintenance Vendor (Fog™)", "Public eval keys + model weights", "Encrypted noise only"],
            ["Robotics Insurer", "No keys", "One aggregate fleet score only"],
        ], columns=["Party", "Holds", "Sees"]).set_index("Party"))
        st.caption("Stated openly: simulated telemetry · degree-2 model · vendor weights visible to the hardware "
                   "operator · the insurer trusts the operator's reported index.")
