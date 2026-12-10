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
.block-container {padding-top:3rem; padding-bottom:1rem; max-width:1440px;}
h4 {font-size:1.1rem !important; margin:0 0 .4rem 0 !important;}
.pill {display:inline-block; padding:3px 10px; border-radius:999px; background:#E3F4F1; color:#0E5C52;
       font-weight:600; font-size:.8rem; margin:0 4px 4px 0;}
.step {font-size:.8rem; font-weight:700; letter-spacing:.06em; color:#13806F; text-transform:uppercase;}
.wo {border-left:4px solid #D9822B; background:#FDF3E7; padding:8px 12px; border-radius:6px; margin-bottom:8px;}
.wo b {color:#7A3B00;}
.chip {display:inline-block; padding:2px 10px; border-radius:999px; background:#F6EDC4; color:#5C4A00;
       font-size:.85rem; margin:0 4px 4px 0;}
.lock {color:#B3261E; font-weight:700; font-size:.9rem;}
.big {font-size:3.2rem; font-weight:700; line-height:1.1; color:#0F1E2A;}
.cipher {font-family:monospace; font-size:.8rem; color:#5A6B78; word-break:break-all; line-height:1.5;}
</style>""", unsafe_allow_html=True)

MODEL = json.loads((pl.DATA / "model.json").read_text())
FEATS = [f"f{i}" for i in range(1, 11)]
NAMES = MODEL.get("feature_names") or ["motor current RMS", "motor temp slope", "bearing vibration RMS",
                                       "vibration kurtosis", "battery max temp", "battery temp slope", "voltage sag",
                                       "IMU drift rate", "LIDAR dropout rate", "torque ripple"]
GROUPS = {"f1": "Motor", "f2": "Thermal", "f3": "Bearing", "f4": "Bearing", "f5": "Thermal", "f6": "Thermal",
          "f7": "Battery", "f8": "Sensor", "f9": "Sensor", "f10": "Drivetrain"}
STATUS = {"high": "🔴 Work order", "gray": "🟡 Review", "healthy": "🟢 Healthy"}
W, S = np.array(MODEL["weights"]), np.array(MODEL["square_weights"])


def drivers(z):
    return W * z + S * z * z


# ================================================================== header + guided controls
h1, h2 = st.columns([3, 2], vertical_alignment="bottom")
h1.markdown("## 🤖 FleetGuard")
h1.caption("Predict robot failures on **encrypted** telemetry. The operator keeps the key; the vendor and insurer never see the data.")
view = h2.segmented_control("👁️ View as", ["Glass box", "Operator", "Fog vendor", "Insurer"], default="Glass box",
                            help="Switch party to see exactly what each one can see.") or "Glass box"

with st.container(border=True):
    s1, s2, s3, s4 = st.columns([1.1, 1.2, 1.5, 1], vertical_alignment="bottom")
    s1.markdown('<span class="step">① Fleet</span>', unsafe_allow_html=True)
    n = s1.segmented_control("Robots in the batch", rn.SIZES, default=200, format_func=lambda x: f"{x}",
                             label_visibility="collapsed") or 200
    s2.markdown('<span class="step">② Event</span>', unsafe_allow_html=True)
    spike = s2.toggle("🔥 Thermal spike on robot R042", key="spike")
    s3.markdown('<span class="step">③ Run</span>', unsafe_allow_html=True)
    mode = s3.segmented_control("Source", ["Saved Fog™", "Live Fog™", "Plaintext twin"], default="Saved Fog™",
                                label_visibility="collapsed",
                                help="Saved: a real Fog run recorded earlier. Live: dispatch now (10–60 s). "
                                     "Twin: same model, no encryption.") or "Saved Fog™"
    dispatch = s4.button("🚀 Dispatch to Fog™", type="primary", width="stretch", disabled=mode != "Live Fog™")

if dispatch:
    with st.status(f"Encrypting {n} robots and dispatching to the Niobium Fog™…", expanded=True) as status:
        st.write("🔐 Operator encrypts telemetry: one robot per slot")
        st.write("☁️ Fog™ runs the vendor model on ciphertext")
        st.write("🔓 Operator decrypts and checks against the plaintext twin")
        ok, log = rn.dispatch("fog", n, spike)
        status.update(label="Encrypted run complete ✅" if ok else "Fog™ run failed: showing the saved run",
                      state="complete" if ok else "error", expanded=not ok)
        if not ok:
            st.code(log[-1200:], language=None)
    if ok:
        st.toast("Fresh Fog™ result decrypted", icon="✅")

# ================================================================== data for this configuration
saved = rn.saved(n, spike)
if mode == "Plaintext twin" or saved is None:
    batch = rn.build_batch(n, spike)
    scores = batch[["robot_id", "window_id"]].copy()
    scores["logit"] = rn.twin_logits(batch, MODEL)
    ref, run, source = scores.copy(), {}, "twin"
else:
    batch, scores, ref, run, source = saved["batch"], saved["scores"], saved["reference"], saved["run"], "fog"

decided = pl.decide(scores, pl.HIGH, pl.GRAY)
wo, esc, insurer = pl.act(decided)
if spike:
    wo = sorted(wo, key=lambda o: o["robot_id"] != rn.SPIKE_ROBOT)
both = scores.merge(ref, on=["robot_id", "window_id"], suffixes=("_fog", "_twin"))
drift = float((both.logit_fog - both.logit_twin).abs().max()) if source == "fog" else None
agree = int((decided.set_index("robot_id").tier == pl.decide(ref).set_index("robot_id").tier).sum())
n1 = rn.saved(1, False)
wall = run.get("wall_time_s")

src = (f"Real Fog™ run · job `{run.get('fog_job_id', '')[:8]}`" if source == "fog"
       else "Plaintext twin · nothing encrypted")
if saved is None and mode != "Plaintext twin":
    src = "No Fog™ run saved for this setting yet: showing the plaintext twin. Choose Live Fog™ and dispatch."
st.caption(f"Showing: {src} · {n} robots · {'🔥 spike on R042' if spike else 'normal fleet'}")

# ================================================================== KPI strip
def kpi(col, label, value, sub, help=None):
    with col:
        st.metric(label, value, help=help)
        st.caption(sub)


k = st.columns(4) if view in ("Glass box", "Operator") else None
if k:
  kpi(k[0], "Robots in one batch", f"{n}", "packed into the same ciphertexts",
      "One robot per CKKS slot; 10 feature ciphertexts in, 1 out.")
  kpi(k[1], "Fog™ wall time", f"{wall:.1f} s" if wall else "—",
    f"{1000 * wall / n:,.0f} ms per robot" if wall else "no encryption in twin mode",
    "End to end: upload, encrypted compute, result back."
    + (f" A single robot takes {n1['run']['wall_time_s']:.1f} s." if n1 else ""))
  kpi(k[2], "Matches plaintext model", f"{agree}/{n} ✓" if drift is not None else "—",
    f"max drift {drift:.0e}" if drift is not None else "twin compared with itself",
    "Encrypted scores vs the same model in plaintext.")
  kpi(k[3], "Insurer risk index", f"{insurer['fleet_risk_index']:g}/100",
    f"Tier {insurer['tier']} · {insurer['premium_discount_pct']}% discount")


# ================================================================== building blocks
def operator_panel(height=360):
    st.markdown("#### 🔑 Fleet operator")
    tbl = decided.sort_values("p_fail", ascending=False)
    if spike:
        tbl = pd.concat([tbl[tbl.robot_id == rn.SPIKE_ROBOT], tbl[tbl.robot_id != rn.SPIKE_ROBOT]])
    tbl = tbl.reset_index(drop=True)
    only = st.pills("Filter", ["🔴 Work order", "🟡 Review", "🟢 Healthy"], selection_mode="multi",
                    label_visibility="collapsed", key=f"flt_{view}")
    shown = tbl[tbl.tier.map(STATUS).isin(only)] if only else tbl
    view_df = pd.DataFrame({"Robot": shown.robot_id, "Status": shown.tier.map(STATUS), "Risk": shown.p_fail})
    ev = st.dataframe(view_df, hide_index=True, height=height, width="stretch", on_select="rerun",
                      selection_mode="single-row", key=f"tbl_{view}",
                      column_config={"Risk": st.column_config.ProgressColumn("Failure risk", min_value=0.0,
                                                                             max_value=1.0, format="%.2f")})
    rows = ev.selection.rows if ev and ev.selection else []
    rid = view_df.Robot.iloc[rows[0]] if rows else (rn.SPIKE_ROBOT if spike else view_df.Robot.iloc[0])
    st.caption("👆 Click a robot to see why")
    return rid


def robot_detail(rid):
    z = batch.set_index("robot_id").loc[rid, FEATS].to_numpy(dtype=float)
    p = float(decided.set_index("robot_id").p_fail[rid])
    tier = decided.set_index("robot_id").tier[rid]
    with st.container(border=True):
        a, b = st.columns([1, 1.4])
        a.markdown(f"**{rid}** &nbsp; {STATUS[tier]}")
        a.markdown(f'<div class="big">{p:.0%}</div>', unsafe_allow_html=True)
        a.caption("failure risk")
        d = pd.DataFrame({"Driver": NAMES, "Contribution": drivers(z)}).nlargest(4, "Contribution")
        b.caption("Top risk drivers")
        b.bar_chart(d.set_index("Driver"), horizontal=True, height=150, x_label="", y_label="", sort="-Contribution")


def fog_panel(full=False):
    st.markdown("#### ☁️ Niobium Fog™ (vendor)")
    st.markdown("".join(f'<span class="pill">{t}</span>' for t in
                        ["CKKS", "Degree-2 poly", "Depth 2", "SIMD packed", "Ring 65,536"]), unsafe_allow_html=True)
    if source == "fog" and run.get("ciphertext_in"):
        cin, cout = run["ciphertext_in"], run["ciphertext_out"]
        st.caption(f"⬆️ Received · {cin['bytes'] / 1e6:.1f} MB × 10 feature ciphertexts")
        st.markdown(f'<div class="cipher">{cin["hex"][: 240 if full else 120]}…</div>', unsafe_allow_html=True)
        st.caption(f"⬇️ Returned · {cout['bytes'] / 1e6:.1f} MB, all {n} scores encrypted")
        st.markdown(f'<div class="cipher">{cout["hex"][: 240 if full else 120]}…</div>', unsafe_allow_html=True)
    else:
        st.info("Plaintext twin: nothing is encrypted or sent.")
    st.markdown("<span class='lock'>🔒 No sensor values · no robot IDs · no scores</span>", unsafe_allow_html=True)
    with st.popover("🔬 Parity check: encrypted vs plaintext", width="stretch"):
        top = both.merge(decided[["robot_id", "p_fail"]], on="robot_id").nlargest(5, "p_fail")
        st.dataframe(pd.DataFrame({"Robot": top.robot_id, "Fog™ logit": top.logit_fog.round(6),
                                   "Twin logit": top.logit_twin.round(6),
                                   "|Δ|": (top.logit_fog - top.logit_twin).abs().map("{:.1e}".format)}),
                     hide_index=True)
        st.caption(f"All {n} robots: max |Δ| {drift:.1e}, decisions agree {agree}/{n}." if drift is not None
                   else "Twin mode: nothing to compare.")


def actions_panel():
    st.markdown("#### 🛠️ Actions")
    if wo:
        for i, o in enumerate(wo[:3]):
            z = batch.set_index("robot_id").loc[o["robot_id"], FEATS].to_numpy(dtype=float)
            kind = " & ".join(dict.fromkeys(GROUPS[FEATS[j]] for j in np.argsort(-drivers(z))[:2]))
            st.markdown(f'<div class="wo"><b>WO-{904 + i} · {o["robot_id"]}</b> — {kind} inspection'
                        f'<br><small>risk {o["p_fail"]:.0%} · sent to maintenance system ✓</small></div>',
                        unsafe_allow_html=True)
        if len(wo) > 3:
            with st.popover(f"+ {len(wo) - 3} more work orders"):
                st.dataframe(pd.DataFrame(wo)[["ticket", "robot_id", "p_fail"]], hide_index=True)
    else:
        st.caption("No work orders this cycle.")
    st.markdown(f"**🟡 {len(esc)} for human review**")
    if esc:
        st.markdown("".join(f'<span class="chip">{e["robot_id"]}</span>' for e in esc[:10]), unsafe_allow_html=True)


def insurer_card(big=False):
    with st.container(border=True):
        st.markdown("#### 🏦 Insurer portal")
        st.markdown(f'<div class="big" style="font-size:{4.5 if big else 2.6}rem">'
                    f'{insurer["fleet_risk_index"]:g}<span style="font-size:.45em;color:#5A6B78"> / 100</span></div>',
                    unsafe_allow_html=True)
        st.markdown(f"**Tier {insurer['tier']}** · {insurer['premium_discount_pct']}% premium discount")
        st.markdown("<span class='lock'>🔒 Per-robot telemetry & IDs stripped</span>", unsafe_allow_html=True)


# ================================================================== main view
if view == "Glass box":
    c1, c2, c3 = st.columns([1.2, 1, 1.1], gap="medium")
    with c1:
        rid = operator_panel()
        robot_detail(rid)
    with c2:
        fog_panel()
    with c3:
        actions_panel()
        insurer_card()

elif view == "Operator":
    st.success("🔑 The operator holds the secret key: it sees raw telemetry, every score and every work order.")
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        rid = operator_panel(height=420)
    with c2:
        robot_detail(rid)
        z = batch.set_index("robot_id").loc[rid, FEATS].to_numpy(dtype=float)
        mu, sd = np.array(MODEL.get("scaler_mean", [0] * 10)), np.array(MODEL.get("scaler_std", [1] * 10))
        with st.expander(f"Raw sensor readings for {rid}"):
            st.dataframe(pd.DataFrame({"Sensor": NAMES, "Unit": MODEL.get("feature_units", [""] * 10),
                                       "Value": (z * sd + mu).round(3)}), hide_index=True)
        actions_panel()

elif view == "Fog vendor":
    st.warning("☁️ The vendor runs the model, but everything it touches is encrypted. This is its entire view.")
    c1, c2 = st.columns([1, 1.2], gap="large")
    with c1:
        fog_panel(full=True)
    with c2:
        st.markdown("#### What the vendor tries to read")
        slots = pd.DataFrame({"Slot": range(min(n, 8)), "Robot": ["🔒 ?"] * min(n, 8),
                              "Telemetry": ["🔒 encrypted"] * min(n, 8), "Score": ["🔒 encrypted"] * min(n, 8)})
        st.dataframe(slots, hide_index=True, width="stretch")
        st.caption(f"{n} robots share each ciphertext. Without the operator's key the vendor can't tell which "
                   "slot is which robot, what any value is, or which robots are failing.")

else:  # Insurer
    st.info("🏦 The insurer holds no keys. It receives one number per cycle, nothing per robot.")
    c1, c2 = st.columns([1, 1.2], gap="large")
    with c1:
        insurer_card(big=True)
    with c2:
        st.markdown("#### Not available to the insurer")
        st.dataframe(pd.DataFrame({"Data": ["Robot IDs", "Telemetry", "Per-robot risk", "Work orders",
                                            "Fleet size & utilization"], "Access": ["🔒 stripped"] * 5}),
                     hide_index=True, width="stretch")
        st.caption("Stated openly: the insurer trusts the operator's reported index; production would add "
                   "attestation or verifiable decryption.")

# ================================================================== benchmark & threat model
with st.expander("📊 Benchmark & threat model"):
    b1, b2 = st.columns([1.2, 1], gap="large")
    with b1:
        rows = [(m, rn.saved(m, False)) for m in rn.SIZES]
        bench = pd.DataFrame([{"Batch": f"{m} robot{'s' if m > 1 else ''}",
                               "ms per robot": 1000 * r["run"]["wall_time_s"] / m} for m, r in rows if r])
        if len(bench):
            st.markdown("**Per-robot cost on the Fog™** (real runs)")
            st.bar_chart(bench.set_index("Batch"), height=240, y_label="ms per robot", x_label="")
            big = pl.DATA / "bench.json"
            if big.exists():
                last = json.loads(big.read_text())[-1]
                st.caption(f"Same ciphertexts, more robots: at {last['n_robots']:,} robots it's "
                           f"**{1000 * last['wall_time_s'] / last['n_robots']:.3f} ms per robot**.")
    with b2:
        st.markdown("**Threat model**")
        st.dataframe(pd.DataFrame([
            ["🔑 Fleet operator", "Secret key", "Raw telemetry, scores, work orders"],
            ["☁️ Vendor (Fog™)", "Eval keys + model", "Encrypted noise only"],
            ["🏦 Insurer", "No keys", "One fleet score only"],
        ], columns=["Party", "Holds", "Sees"]), hide_index=True, width="stretch")
        st.caption("Limits: simulated telemetry · degree-2 model · vendor weights visible to the hardware operator.")
