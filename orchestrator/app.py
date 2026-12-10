"""FleetGuard Glass-Box orchestrator: interactive demo with a guided tour.  Run:  .venv/bin/streamlit run orchestrator/app.py"""
import json, pathlib, sys
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pipeline as pl
import runs as rn

st.set_page_config(page_title="FleetGuard", page_icon="🤖", layout="wide")
st.markdown("""<style>
.block-container {padding-top:2.2rem; padding-bottom:2rem; max-width:1440px;}
h4 {font-size:1.1rem !important; margin:0 0 .4rem 0 !important;}
.hero {background:linear-gradient(120deg,#0B3D3A 0%,#0E6E63 55%,#13A08B 100%); color:#fff; border-radius:16px;
       padding:22px 28px; margin-bottom:14px; box-shadow:0 6px 24px rgba(14,110,99,.18);}
.hero h1 {color:#fff; font-size:2.1rem; margin:0; padding:0; font-weight:800; letter-spacing:-.01em;}
.hero p {color:#D6F2EC; margin:4px 0 10px 0; font-size:1.02rem;}
.hero .tag {display:inline-block; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25);
            color:#fff; padding:3px 11px; border-radius:999px; font-size:.78rem; margin-right:6px; font-weight:600;}
.tour {background:#fff; border:2px solid #0E8C7A; border-radius:14px; padding:16px 22px 6px 22px;
       box-shadow:0 4px 18px rgba(14,140,122,.12);}
.tour .k {font-size:.75rem; font-weight:800; letter-spacing:.08em; color:#0E8C7A; text-transform:uppercase;}
.tour .t {font-size:1.5rem; font-weight:800; color:#0F1E2A; margin:2px 0 6px 0;}
.tour .say {font-size:1.08rem; line-height:1.55; color:#26343F;}
.dots span {display:inline-block; width:28px; height:6px; border-radius:3px; background:#D5E4E1; margin-right:5px;}
.dots span.on {background:#0E8C7A;}
.pill {display:inline-block; padding:3px 10px; border-radius:999px; background:#E3F4F1; color:#0E5C52;
       font-weight:600; font-size:.8rem; margin:0 4px 4px 0;}
.step {font-size:.78rem; font-weight:800; letter-spacing:.07em; color:#0E8C7A; text-transform:uppercase;}
.wo {border-left:4px solid #D9822B; background:#FDF3E7; padding:8px 12px; border-radius:8px; margin-bottom:8px;}
.wo b {color:#7A3B00;}
.chip {display:inline-block; padding:2px 10px; border-radius:999px; background:#F6EDC4; color:#5C4A00;
       font-size:.85rem; margin:0 4px 4px 0;}
.lock {color:#B3261E; font-weight:700; font-size:.9rem;}
.big {font-size:3.2rem; font-weight:800; line-height:1.1; color:#0F1E2A;}
.cipher {font-family:ui-monospace,monospace; font-size:.78rem; color:#7FE0C9; background:#0F1E2A; padding:10px 12px;
         border-radius:8px; word-break:break-all; line-height:1.5; margin-bottom:6px;}
.priv {background:#fff; border:1px solid #DCE3E8; border-left:4px solid #0E8C7A; border-radius:10px;
        padding:10px 14px; font-size:.92rem; color:#26343F; height:100%;}
.priv .ph {font-weight:800; color:#0E6E63; margin-bottom:3px;}
div[data-testid="stMetric"] {background:#fff; border:1px solid #DCE3E8; border-radius:12px; padding:12px 16px 4px 16px;}
div[data-testid="stMetricValue"] {font-weight:800; color:#0E6E63;}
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


# ================================================================== demo tour
TOUR = [
    dict(title="Meet FleetGuard", view="Glass box", spike=False,
         say="A warehouse runs <b>200 robots</b>. Its maintenance vendor owns a failure-prediction model, but the "
             "operator won't hand over raw telemetry. FleetGuard scores every robot <b>while the data stays "
             "encrypted</b>. The three cards below are the privacy model: who is protected, what is hidden "
             "from whom, and why it matters."),
    dict(title="The operator holds the key", view="Operator", spike=False,
         say="Only the operator can decrypt. It sees every robot's failure risk. <b>Click any row</b> to see what "
             "is driving that robot's risk."),
    dict(title="Something goes wrong", view="Operator", spike=True,
         say="Robot <b>R042</b> starts overheating. Scored again on the Fog™, it jumps from <b>5% to 92%</b> "
             "failure risk, and a work order is filed automatically."),
    dict(title="What the vendor sees", view="Fog vendor", spike=True,
         say="The Fog™ ran the vendor's model on these bytes, and this is all it gets: <b>no sensor values, no "
             "robot IDs, no scores</b>. All 200 robots share the same ciphertexts."),
    dict(title="What the insurer sees", view="Insurer", spike=True,
         say="The insurer holds no keys. It receives <b>one number per cycle</b>, the fleet risk index and "
             "its tier, and nothing about any single robot."),
    dict(title="Correct, and it scales", view="Glass box", spike=True, bench=True,
         say="Encrypted scores match the plaintext model on <b>all 200 robots</b> (drift ~1e-7). And the same "
             "ciphertexts hold up to <b>32,768 robots in about 3 s</b> on the Fog™: wall time stays flat "
             "while the fleet grows, so each robot costs about <b>0.1 ms</b>."),
]
ss = st.session_state
for key, val in dict(view="Glass box", n=200, spike=False, mode="Saved Fog™", tour=None).items():
    ss.setdefault(key, val)


def go(i):
    ss.tour = i
    if i is not None:
        t = TOUR[i]
        ss.view, ss.spike, ss.n, ss.mode = t["view"], t["spike"], 200, "Saved Fog™"
        for k in [k for k in ss if str(k).startswith("tbl_")]:
            del ss[k]


# ================================================================== header + guided controls
st.markdown("""<div class="hero"><h1>🤖 FleetGuard</h1>
<p>Predict robot failures on <b>encrypted</b> telemetry. The operator keeps the key; the vendor and insurer never
see the data.</p><span class="tag">🔐 CKKS · OpenFHE</span><span class="tag">☁️ Niobium Fog™ FPGA</span>
<span class="tag">🤖 200 robots per batch</span></div>""", unsafe_allow_html=True)
h1, h2 = st.columns([3, 1], vertical_alignment="bottom")
h1.segmented_control("👁️ View as", ["Glass box", "Operator", "Fog vendor", "Insurer"], key="view",
                     help="Switch party to see exactly what each one can see.")
with h2:
    if ss.tour is None:
        st.button("🎬 Start demo tour", type="primary", width="stretch", on_click=go, args=(0,),
                  help="Walks through the story step by step and sets up each screen for you.")
    else:
        st.button("✖ Exit tour", width="stretch", on_click=go, args=(None,))

if ss.tour is not None:
    i, t = ss.tour, TOUR[ss.tour]
    st.markdown(f"""<div class="tour"><div class="dots">{''.join(f'<span class="{"on" if j <= i else ""}"></span>'
                for j in range(len(TOUR)))}</div>
<div class="k">Step {i + 1} of {len(TOUR)}</div><div class="t">{t['title']}</div>
<div class="say">{t['say']}</div></div>""", unsafe_allow_html=True)
    b1, b2, _ = st.columns([1, 1, 5])
    b1.button("← Back", width="stretch", disabled=i == 0, on_click=go, args=(i - 1,))
    if i < len(TOUR) - 1:
        b2.button("Next →", type="primary", width="stretch", on_click=go, args=(i + 1,))
    else:
        b2.button("✔ Finish", type="primary", width="stretch", on_click=go, args=(None,))
    st.write("")

view = ss.view or "Glass box"
with st.container(border=True) if ss.tour is None else st.expander("⚙️ Controls (set by the tour)"):
    s1, s2, s3, s4 = st.columns([1.1, 1.2, 1.5, 1], vertical_alignment="bottom")
    s1.markdown('<span class="step">① Fleet</span>', unsafe_allow_html=True)
    s1.segmented_control("Robots in the batch", rn.SIZES, key="n", label_visibility="collapsed")
    s2.markdown('<span class="step">② Event</span>', unsafe_allow_html=True)
    spike = s2.toggle("🔥 Thermal spike on robot R042", key="spike")
    s3.markdown('<span class="step">③ Run</span>', unsafe_allow_html=True)
    s3.segmented_control("Source", ["Saved Fog™", "Live Fog™", "Plaintext twin"], key="mode",
                         label_visibility="collapsed",
                         help="Saved: a real Fog run recorded earlier. Live: dispatch now (10–60 s). "
                              "Twin: same model, no encryption.")
    n, mode = ss.n or 200, ss.mode or "Saved Fog™"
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
_bj = pl.DATA / "bench.json"
BIG = json.loads(_bj.read_text())[-1] if _bj.exists() else None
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
  kpi(k[0], "Robots in one batch", f"{n}",
      f"same ciphertexts hold {BIG['n_robots']:,} robots ({BIG['wall_time_s']:.1f} s)" if BIG
      else "packed into the same ciphertexts",
      "One robot per CKKS slot; 10 feature ciphertexts in, 1 out. Time barely changes with batch size.")
  srv = run.get("server_seconds")
  kpi(k[1], "Fog™ wall time", f"{wall:.1f} s" if wall else "—",
      (f"{srv:.1f} s encrypted job · {wall - srv:.1f} s submit · {1000 * wall / n:,.0f} ms/robot"
       if wall and srv else "no encryption in twin mode"),
      "Measured around `fog submit`: ciphertext upload, encrypted compute on the FPGA, result download. "
      "'Encrypted job' is timed inside the server program (transfer + FPGA compute); 'submit' is job "
      "start-up and key loading. Operator-side encryption and decryption are not included.")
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
        b.bar_chart(d.set_index("Driver"), horizontal=True, height=150, color="#0E8C7A", x_label="", y_label="", sort="-Contribution")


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


def benchmark():
    b1, b2 = st.columns([1.2, 1], gap="large")
    with b1:
        pts = [(m, r["run"]["wall_time_s"], r["run"]["server_seconds"]) for m in rn.SIZES
               if (r := rn.saved(m, False))]
        if BIG:
            bj = json.loads(_bj.read_text())
            pts += [(x["n_robots"], x["wall_time_s"], x["server_seconds"]) for x in bj if x["n_robots"] > 200]
        if pts:
            st.markdown("**Fog™ wall time vs fleet size** (real runs, seconds)")
            bench = pd.DataFrame([{"Robots": f"{m:,}", "Encrypted job": srv, "Submit & start-up": w - srv}
                                  for m, w, srv in pts]).set_index("Robots")
            st.bar_chart(bench, height=260, stack=True, color=["#0E8C7A", "#9FD8CC"], y_label="seconds",
                         x_label="", sort=False)
            st.caption(f"Time stays a few seconds from 1 to {pts[-1][0]:,} robots: at {pts[-1][0]:,} that's "
                       f"**{1000 * pts[-1][1] / pts[-1][0]:.3f} ms per robot**. Fog™ timings vary run to run "
                       "with queue and network.")
    with b2:
        st.markdown("**Threat model**")
        st.dataframe(pd.DataFrame([
            ["🔑 Fleet operator", "Secret key", "Raw telemetry, scores, work orders"],
            ["☁️ Vendor (Fog™)", "Eval keys + model", "Encrypted noise only"],
            ["🏦 Insurer", "No keys", "One fleet score only"],
        ], columns=["Party", "Holds", "Sees"]), hide_index=True, width="stretch")
        st.caption("Limits: simulated telemetry · degree-2 model · vendor weights visible to the hardware operator.")



def privacy_card():
    a, b, c = st.columns(3, gap="small")
    for col, head, body in [
        (a, "🛡️ Who is protected", "The <b>fleet operator</b>: its robots, its sites and the data they produce."),
        (b, "🔒 What, from whom", "Raw telemetry, robot IDs and per-robot risk are hidden from the "
                                  "<b>AI vendor</b> running the model and from the <b>insurer</b>."),
        (c, "💡 Why it matters", "Telemetry reveals throughput, utilization and failure rates: competitive "
                                 "intelligence, and grounds for an insurer to reprice coverage. Without "
                                 "encryption the operator won't share it, so it gets no predictive maintenance."),
    ]:
        col.markdown(f'<div class="priv"><div class="ph">{head}</div>{body}</div>', unsafe_allow_html=True)
    st.write("")


# ================================================================== main view
BENCH_STEP = ss.tour is not None and TOUR[ss.tour].get("bench")
if BENCH_STEP:
    with st.container(border=True):
        benchmark()
if view == "Glass box":
    privacy_card()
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

# ================================================================== benchmark & threat model
if not BENCH_STEP:
    with st.expander("📊 Benchmark & threat model"):
        benchmark()
