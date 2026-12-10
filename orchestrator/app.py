"""FleetGuard Trust-Boundary Demo.  Run:  .venv/bin/streamlit run orchestrator/app.py"""
import json, pathlib, sys
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pipeline as pl
import runs as rn

st.set_page_config(page_title="FleetGuard", page_icon="🤖", layout="wide")

st.markdown("""<style>
#MainMenu {visibility: hidden;}
header {visibility: hidden;}
.block-container {padding-top: 1.2rem; padding-bottom: 1.5rem; max-width: 1380px;}
.fg-title {font-size: 2.1rem; font-weight: 800; color: #0F172A; margin: 0; line-height: 1.15;}
.fg-sub {font-size: 1.02rem; color: #475569; margin: 0.25rem 0 1rem 0;}

/* Trust-boundary banners */
.banner-op {
    background: linear-gradient(90deg, #ECFDF5 0%, #EFF6FF 100%);
    border-left: 5px solid #059669; border-radius: 10px;
    padding: 14px 18px; margin: 0.6rem 0 1.1rem 0;
}
.banner-op .tag {display:inline-block; background:#059669; color:#fff; font-size:.75rem;
                 font-weight:700; padding:2px 10px; border-radius:999px; letter-spacing:.04em; text-transform:uppercase;}
.banner-op h3 {margin:6px 0 0 0; font-size:1.2rem; color:#064E3B; font-weight:700;}

.banner-fog {
    background: linear-gradient(90deg, #0F172A 0%, #1E293B 100%);
    border-left: 5px solid #F59E0B; border-radius: 10px;
    padding: 14px 18px; margin: 0.6rem 0 1.1rem 0;
}
.banner-fog .tag {display:inline-block; background:#DC2626; color:#fff; font-size:.75rem;
                  font-weight:700; padding:2px 10px; border-radius:999px; letter-spacing:.04em; text-transform:uppercase;}
.banner-fog h3 {margin:6px 0 0 0; font-size:1.2rem; color:#F8FAFC; font-weight:700;}

.banner-ins {
    background: linear-gradient(90deg, #F0FDFA 0%, #F1F5F9 100%);
    border-left: 5px solid #0F766E; border-radius: 10px;
    padding: 14px 18px; margin: 0.6rem 0 1.1rem 0;
}
.banner-ins .tag {display:inline-block; background:#0F766E; color:#fff; font-size:.75rem;
                  font-weight:700; padding:2px 10px; border-radius:999px; letter-spacing:.04em; text-transform:uppercase;}
.banner-ins h3 {margin:6px 0 0 0; font-size:1.2rem; color:#134E4A; font-weight:700;}

.banner-proof {
    background: linear-gradient(90deg, #EEF2FF 0%, #F8FAFC 100%);
    border-left: 5px solid #4F46E5; border-radius: 10px;
    padding: 14px 18px; margin: 0.6rem 0 1.1rem 0;
}
.banner-proof .tag {display:inline-block; background:#4F46E5; color:#fff; font-size:.75rem;
                    font-weight:700; padding:2px 10px; border-radius:999px; letter-spacing:.04em; text-transform:uppercase;}
.banner-proof h3 {margin:6px 0 0 0; font-size:1.2rem; color:#1E1B4B; font-weight:700;}

/* KPI cards */
.kpi-card {
    background: #FFFFFF; border: 1px solid #CBD5E1; border-top: 4px solid #0EA5E9;
    border-radius: 10px; padding: 16px 18px; height: 100%;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}
.kpi-card.green {border-top-color: #059669;}
.kpi-card.amber {border-top-color: #D97706;}
.kpi-card.indigo {border-top-color: #4F46E5;}
.kpi-label {font-size: .82rem; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; color: #475569;}
.kpi-val {font-size: 1.85rem; font-weight: 800; color: #0F172A; margin: 6px 0 4px 0; line-height: 1.15;}
.kpi-sub {font-size: .86rem; color: #475569; line-height: 1.35;}

/* Operator fleet table */
.fleet-tbl {width: 100%; border-collapse: separate; border-spacing: 0 8px; margin-top: 4px;}
.fleet-tbl th {text-align: left; font-size: .78rem; text-transform: uppercase; letter-spacing: .05em;
               color: #475569; padding: 6px 12px;}
.fleet-tbl td {background: #FFFFFF; padding: 12px 14px; border-top: 1px solid #E2E8F0; border-bottom: 1px solid #E2E8F0;
               font-size: .94rem; color: #0F172A; vertical-align: middle;}
.fleet-tbl td:first-child {border-left: 1px solid #E2E8F0; border-radius: 8px 0 0 8px; font-weight: 700;}
.fleet-tbl td:last-child {border-right: 1px solid #E2E8F0; border-radius: 0 8px 8px 0;}
.fleet-tbl tr.spike-row td {background: #FFFBEB; border-color: #F59E0B;}
.pill-crit {display:inline-block; padding:3px 10px; border-radius:999px; background:#FEE2E2; color:#991B1B; font-weight:700; font-size:.82rem;}
.pill-spike {display:inline-block; padding:3px 10px; border-radius:999px; background:#FEF3C7; color:#92400E; font-weight:700; font-size:.82rem; border:1px solid #F59E0B;}
.pill-watch {display:inline-block; padding:3px 10px; border-radius:999px; background:#FEF9C3; color:#854D0E; font-weight:700; font-size:.82rem;}
.pill-ok {display:inline-block; padding:3px 10px; border-radius:999px; background:#DCFCE7; color:#166534; font-weight:700; font-size:.82rem;}
.act-badge {display:inline-block; padding:4px 10px; border-radius:6px; background:#EFF6FF; color:#1E40AF; font-weight:600; font-size:.84rem;}
.act-badge.spike {background:#FEF3C7; color:#92400E;}
.act-badge.watch {background:#F1F5F9; color:#334155;}

/* Dark Fog Black-Box cards */
.fog-card {
    background: #0F172A; border: 1px solid #334155; border-top: 4px solid #F59E0B;
    border-radius: 12px; padding: 18px 20px; color: #F8FAFC; min-height: 235px;
}
.fog-card .step-num {font-size: .75rem; font-weight: 700; letter-spacing: .06em; color: #FBBF24; text-transform: uppercase;}
.fog-card h4 {color: #F8FAFC !important; margin: 6px 0 8px 0 !important; font-size: 1.15rem !important;}
.fog-card .big-stat {font-size: 1.35rem; font-weight: 800; color: #FDE68A; margin: 6px 0 10px 0;}
.fog-card .desc {font-size: .9rem; color: #CBD5E1; line-height: 1.45;}
.fog-hex {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .8rem;
    background: #020617; color: #94A3B8; border: 1px solid #1E293B; border-radius: 8px;
    padding: 8px 10px; margin: 10px 0; line-height: 1.5; word-break: break-all;
}
.locked-badge {
    display: inline-block; background: #7F1D1D; color: #FECACA; border: 1px solid #EF4444;
    font-weight: 700; font-size: .78rem; padding: 4px 10px; border-radius: 6px; margin-top: 4px;
}
.fog-callout {
    background: #1E293B; border-left: 5px solid #F59E0B; color: #F8FAFC;
    border-radius: 10px; padding: 16px 20px; margin-top: 1.1rem; font-size: .98rem;
}

/* Insurer cards */
.ins-score-card {
    background: linear-gradient(180deg, #FFFFFF 0%, #F0FDFA 100%);
    border: 2px solid #0F766E; border-radius: 14px; padding: 28px 24px;
    text-align: center; box-shadow: 0 4px 14px rgba(15, 118, 110, 0.08);
}
.ins-score-card .eyebrow {font-size: .82rem; font-weight: 700; letter-spacing: .06em; color: #0F766E; text-transform: uppercase;}
.ins-score-card .score {font-size: 3.6rem; font-weight: 800; color: #0F172A; line-height: 1.1; margin: 10px 0;}
.ins-score-card .score span {font-size: 1.5rem; color: #64748B; font-weight: 600;}
.ins-score-card .tier-pill {
    display: inline-block; background: #0F766E; color: #FFFFFF; font-weight: 700;
    padding: 5px 14px; border-radius: 999px; font-size: .95rem; margin-bottom: 14px;
}
.ins-score-card .decision {font-size: 1.05rem; font-weight: 700; color: #134E4A; margin-top: 6px;}
.redacted-box {
    background: #F8FAFC; border: 1px solid #CBD5E1; border-left: 5px solid #64748B;
    border-radius: 12px; padding: 20px 22px; height: 100%;
}
.redacted-box h4 {margin: 0 0 12px 0 !important; color: #334155 !important; font-size: 1.05rem !important;}
.redacted-item {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px;
    padding: 11px 14px; margin-bottom: 10px; font-size: .95rem; color: #334155; font-weight: 600;
}
.ins-hook {
    background: #F0FDFA; border-left: 5px solid #0F766E; border-radius: 10px;
    padding: 14px 18px; margin-top: 1.1rem; color: #134E4A; font-size: .98rem; font-weight: 600;
}
</style>""", unsafe_allow_html=True)

MODEL = json.loads((pl.DATA / "model.json").read_text())
FEATS = [f"f{i}" for i in range(1, 11)]
W, S = np.array(MODEL["weights"]), np.array(MODEL["square_weights"])

FAULT_PHRASE = {
    "f1": "elevated motor current",
    "f2": "overheating motor",
    "f3": "high bearing vibration",
    "f4": "bearing impact spikes",
    "f5": "high battery temperature",
    "f6": "rapid battery thermal rise",
    "f7": "battery voltage sag",
    "f8": "IMU sensor drift",
    "f9": "LIDAR dropout",
    "f10": "drivetrain torque ripple",
}
TIER_DESC = {"A": "Low Risk", "B": "Moderate Risk", "C": "Elevated Risk"}
TIER_SAVINGS = {"A": "$18,400/yr", "B": "$9,200/yr", "C": "$0/yr"}


def drivers(z):
    return W * z + S * z * z


def plain_fault(rid, z, tier, spike_on):
    if spike_on and rid == rn.SPIKE_ROBOT:
        return "Sudden battery & motor temp surge"
    if tier == "healthy":
        return "All sensors nominal"
    top2 = [FAULT_PHRASE[FEATS[j]] for j in np.argsort(-drivers(z))[:2]]
    if tier == "gray":
        return f"Early {top2[0]} drift"
    return f"{top2[0].capitalize()} & {top2[1]}"


# ================================================================== Title & Subtitle
st.markdown('<div class="fg-title">🤖 FleetGuard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="fg-sub">AI predictive maintenance &amp; usage-based insurance for warehouse robots'
    '—without ever exposing your fleet telemetry.</div>',
    unsafe_allow_html=True,
)

# ================================================================== Prominent View Selector
VIEWS = [
    "🏭 Warehouse Operator",
    "☁️ AI Vendor (Niobium Fog)",
    "🛡️ Robotics Insurer",
    "🔬 Judge Proof: Parity & Speed",
]
view = st.segmented_control(
    "Trust-Boundary View",
    VIEWS,
    default=VIEWS[0],
    label_visibility="collapsed",
    width="stretch",
) or VIEWS[0]

# Persistent demo state (shared across all 4 tabs)
if "n_robots" not in st.session_state:
    st.session_state.n_robots = 200
if "spike" not in st.session_state:
    st.session_state.spike = False
if "source_mode" not in st.session_state:
    st.session_state.source_mode = "Saved Fog™"
if "custom_run" not in st.session_state:
    st.session_state.custom_run = None

n = st.session_state.n_robots
spike = st.session_state.spike
source_mode = st.session_state.source_mode
custom_run = st.session_state.custom_run


def run_live_fog(batch_n, spike_on):
    with st.status(f"Encrypting {batch_n} robots and running Fleet Health Check on Niobium Fog™…", expanded=True) as status:
        st.write("🔐 Operator encrypts fleet telemetry locally (1 robot per CKKS slot)")
        st.write("☁️ Niobium Fog™ evaluates the vendor AI model on ciphertext")
        st.write("🔓 Operator decrypts results locally and verifies plaintext twin parity")
        ok, log = rn.dispatch("fog", batch_n, spike_on)
        status.update(
            label="Encrypted Fog™ Health Check complete ✅" if ok else "Fog™ run failed — showing saved Fog™ run",
            state="complete" if ok else "error",
            expanded=not ok,
        )
        if not ok:
            st.code(log[-1200:], language=None)
    if ok:
        st.toast("Fresh Fog™ result decrypted locally", icon="✅")


# ================================================================== Load active data
if custom_run is not None:
    batch, scores, ref, run, source = (
        custom_run["batch"], custom_run["scores"], custom_run["reference"], custom_run["run"], "fog"
    )
    n = len(batch)
else:
    saved = rn.saved(n, spike)
    if source_mode == "Plaintext twin" or saved is None:
        batch = rn.build_batch(n, spike)
        scores = batch[["robot_id", "window_id"]].copy()
        scores["logit"] = rn.twin_logits(batch, MODEL)
        ref, run, source = scores.copy(), {}, "twin"
    else:
        batch, scores, ref, run, source = saved["batch"], saved["scores"], saved["reference"], saved["run"], "fog"

decided = pl.decide(scores, pl.HIGH, pl.GRAY)
wo, esc, insurer = pl.act(decided)
both = scores.merge(ref, on=["robot_id", "window_id"], suffixes=("_fog", "_twin"))
drift = float((both.logit_fog - both.logit_twin).abs().max()) if source == "fog" else None
agree = int((decided.set_index("robot_id").tier == pl.decide(ref).set_index("robot_id").tier).sum())
n1 = rn.saved(1, False)
wall = run.get("wall_time_s")
n1_wall = n1["run"]["wall_time_s"] if n1 else None


# ================================================================== TAB 1: Warehouse Operator
if view == VIEWS[0]:
    st.markdown(
        '<div class="banner-op">'
        '<span class="tag">🔑 Full Visibility — Holds Secret Key</span>'
        '<h3>Your Fleet Health &amp; Automated Actions — Decrypted Locally with Your Private Key</h3>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Action bar: 1-click Fog run + Thermal Spike simulation + compact batch/mode controls
    a1, a2, a3 = st.columns([1.45, 1.45, 1.1], vertical_alignment="center")
    with a1:
        run_clicked = st.button(
            "🚀 Encrypt & Run Fleet Health Check on Fog™",
            type="primary",
            width="stretch",
        )
    with a2:
        spike_label = (
            "🔥 Thermal Spike Active on Robot #42 (Click to Reset)"
            if spike
            else "🔥 Simulate Thermal Spike on Robot #42"
        )
        if st.button(spike_label, type="secondary", width="stretch"):
            st.session_state.spike = not st.session_state.spike
            st.rerun()
    with a3:
        picked_n = st.segmented_control(
            "Fleet size",
            rn.SIZES,
            default=n,
            format_func=lambda x: f"N={x}",
            label_visibility="collapsed",
            width="stretch",
        )
        if picked_n and picked_n != n:
            st.session_state.n_robots = picked_n
            st.rerun()

    if run_clicked:
        st.session_state.custom_run = None
        run_live_fog(n, spike)
        st.rerun()

    if custom_run is not None:
        c_banner, c_reset = st.columns([4, 1], vertical_alignment="center")
        with c_banner:
            st.success(
                f"Live Custom Fog™ Run active for **{run.get('custom_robot')}** "
                f"(Job `{run.get('fog_job_id', '')[:8]}…` · {run.get('wall_time_s', 0):.2f} s)"
            )
        with c_reset:
            if st.button("Reset to Saved", width="stretch"):
                st.session_state.custom_run = None
                st.rerun()

    with st.expander("🧪 Live Judge Test — Inject Custom Fault on Any Robot & Run on Fog™", expanded=False):
        st.caption("Ask a judge to pick any robot ID and set custom sensor values, then encrypt and score it live on Niobium Fog™.")
        j1, j2, j3, j4 = st.columns([1.0, 1.2, 1.2, 1.2])
        robot_choices = sorted(batch["robot_id"].tolist())
        with j1:
            target_robot = st.selectbox("Robot ID", robot_choices, index=min(42, len(robot_choices) - 1))
        with j2:
            m_temp = st.slider("Motor Temp Slope (°C/min)", 0.0, 5.0, 2.8, 0.1, help="Normal ≤ 1.39 °C/min")
        with j3:
            b_temp = st.slider("Battery Max Temp (°C)", 30.0, 65.0, 52.0, 0.5, help="Normal ≤ 42.3 °C")
        with j4:
            v_sag = st.slider("Voltage Sag (V)", 0.1, 1.5, 0.85, 0.05, help="Normal ≤ 0.54 V")
        if st.button("🚀 Encrypt & Run Custom Fault on Fog™", type="primary"):
            c_batch = rn.build_batch(st.session_state.n_robots, False)
            if target_robot not in c_batch["robot_id"].values:
                c_batch = batch.copy()
            c_batch.loc[c_batch.robot_id == target_robot, "f2"] = (m_temp - MODEL["scaler_mean"][1]) / MODEL["scaler_std"][1]
            c_batch.loc[c_batch.robot_id == target_robot, "f5"] = (b_temp - MODEL["scaler_mean"][4]) / MODEL["scaler_std"][4]
            c_batch.loc[c_batch.robot_id == target_robot, "f7"] = (v_sag - MODEL["scaler_mean"][6]) / MODEL["scaler_std"][6]
            with st.status(f"Encrypting custom fault on {target_robot} and dispatching to Niobium Fog™…", expanded=True) as status:
                st.write(f"🧪 Injected custom telemetry on {target_robot}: Motor={m_temp:.1f}°C/min, Battery={b_temp:.1f}°C, Sag={v_sag:.2f}V")
                st.write("🔐 Encrypting batch locally into 10 CKKS ciphertexts (32,768 slots)")
                st.write("☁️ Scoring encrypted batch on Niobium Fog™ FPGA")
                ok, log, res = rn.dispatch_custom(c_batch, target_robot)
                status.update(
                    label=f"Live Fog™ run complete for {target_robot} ✅" if ok else "Live Fog™ run failed",
                    state="complete" if ok else "error",
                    expanded=not ok,
                )
                if ok and res is not None:
                    st.session_state.custom_run = res
                else:
                    st.code(log[-1200:], language=None)
            if ok:
                st.rerun()

    # 3 Simple KPI Cards (Human language, no logits)
    savings_str = TIER_SAVINGS.get(insurer["tier"], "$0/yr")
    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Active Fleet</div>'
            f'<div class="kpi-val">{n} Robots</div>'
            f'<div class="kpi-sub">Monitored via encrypted telemetry · decrypted locally</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k2:
        stoppage_note = "Prevents ~$260k/hr line stoppage" if len(wo) > 0 else "No critical faults detected"
        st.markdown(
            f'<div class="kpi-card amber">'
            f'<div class="kpi-label">Critical Maintenance Dispatched</div>'
            f'<div class="kpi-val">{len(wo)} Robot{"s" if len(wo) != 1 else ""}</div>'
            f'<div class="kpi-sub">{stoppage_note}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card green">'
            f'<div class="kpi-label">Estimated Insurance Savings</div>'
            f'<div class="kpi-val">{insurer["premium_discount_pct"]}% Premium Discount</div>'
            f'<div class="kpi-sub">{savings_str} · Tier {insurer["tier"]} verified fleet safety</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.markdown("#### Actionable Fleet Table — Top 5 At-Risk Robots")

    # Build Top 5 At-Risk table (pin custom robot or R042 first when active)
    ranked = decided.sort_values("p_fail", ascending=False)
    pinned_robot = run.get("custom_robot") if custom_run is not None else (rn.SPIKE_ROBOT if spike else None)
    if pinned_robot and (ranked.robot_id == pinned_robot).any():
        top5 = pd.concat([
            ranked[ranked.robot_id == pinned_robot],
            ranked[ranked.robot_id != pinned_robot],
        ]).head(5)
    else:
        top5 = ranked.head(5)

    batch_idx = batch.set_index("robot_id")
    rows_html = []
    wo_num = 904
    for r in top5.itertuples():
        z = batch_idx.loc[r.robot_id, FEATS].to_numpy(dtype=float)
        fault = plain_fault(r.robot_id, z, r.tier, spike)
        pct = f"{r.p_fail:.0%}"
        if spike and r.robot_id == rn.SPIKE_ROBOT:
            pill = f'<span class="pill-spike">🔥 Thermal Spike Alert ({pct})</span>'
            action = '<span class="act-badge spike">Work Order #WO-909 Dispatched</span>'
            row_cls = ' class="spike-row"'
        elif r.tier == "high":
            pill = f'<span class="pill-crit">🔴 Critical Risk ({pct})</span>'
            action = f'<span class="act-badge">Work Order #WO-{wo_num} Dispatched</span>'
            wo_num += 1
            row_cls = ""
        elif r.tier == "gray":
            pill = f'<span class="pill-watch">🟡 Watchlist ({pct})</span>'
            action = '<span class="act-badge watch">Queued for Supervisor Check</span>'
            row_cls = ""
        else:
            pill = f'<span class="pill-ok">🟢 Healthy ({pct})</span>'
            action = '<span class="act-badge watch">No action needed</span>'
            row_cls = ""
        rows_html.append(
            f"<tr{row_cls}><td>{r.robot_id}</td><td>{pill}</td><td>{fault}</td><td>{action}</td></tr>"
        )

    st.markdown(
        '<table class="fleet-tbl">'
        '<thead><tr><th>Robot</th><th>Risk Status</th><th>Plain-English Diagnosis</th><th>Automated Action</th></tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table>',
        unsafe_allow_html=True,
    )

    hidden = max(0, n - len(top5))
    if hidden:
        st.caption(
            f"Showing top {len(top5)} at-risk robots · {hidden} other robots hidden "
            f"({len(wo)} total critical work orders, {len(esc)} on supervisor watchlist, "
            f"{n - len(wo) - len(esc)} healthy)."
        )

    mu = np.array(MODEL.get("scaler_mean", [0.0] * 10), dtype=float)
    sd = np.array(MODEL.get("scaler_std", [1.0] * 10), dtype=float)
    raw_cols = [
        (1, "Motor Temp Slope", "°C/min", 2),
        (2, "Bearing Vibration", "mm/s", 2),
        (4, "Battery Max Temp", "°C", 1),
        (5, "Battery Temp Slope", "°C/min", 2),
        (6, "Battery Voltage Sag", "V", 2),
        (7, "IMU Drift", "°/hr", 3),
    ]
    with st.expander("📡 Raw Sensor Telemetry Sample (Local Client Only — Never Leaves Warehouse)", expanded=True):
        th_cells = ["<th>Robot ID</th>"] + [
            f"<th>{label}<br><span style='font-weight:500;color:#64748B;text-transform:none;'>"
            f"normal ≤ {mu[idx] + 1.5 * sd[idx]:.{dec}f} {unit}</span></th>"
            for idx, label, unit, dec in raw_cols
        ]
        tr_rows = []
        for r in top5.itertuples():
            z = batch_idx.loc[r.robot_id, FEATS].to_numpy(dtype=float)
            phys = z * sd + mu
            tds = [f"<td>{r.robot_id}</td>"]
            for idx, _, unit, dec in raw_cols:
                val = f"{phys[idx]:.{dec}f} {unit}"
                if z[idx] >= 2.0:
                    tds.append(
                        f"<td style='background:#FEE2E2;color:#991B1B;font-weight:700;'>▲ {val}</td>"
                    )
                elif z[idx] >= 1.2:
                    tds.append(
                        f"<td style='background:#FEF3C7;color:#92400E;font-weight:600;'>△ {val}</td>"
                    )
                else:
                    tds.append(f"<td style='color:#475569;'>{val}</td>")
            tr_rows.append(f"<tr>{''.join(tds)}</tr>")
        st.markdown(
            f"<table class='fleet-tbl'><thead><tr>{''.join(th_cells)}</tr></thead>"
            f"<tbody>{''.join(tr_rows)}</tbody></table>",
            unsafe_allow_html=True,
        )
        st.caption(
            "▲ Red = critically out of range · △ Amber = elevated above normal · "
            "Proprietary operational IP reconstructed locally from your warehouse sensors — encrypted before leaving this machine."
        )


# ================================================================== TAB 2: AI Vendor (Niobium Fog)
elif view == VIEWS[1]:
    st.markdown(
        '<div class="banner-fog">'
        '<span class="tag">🔒 Zero-Knowledge Server — No Decryption Key</span>'
        '<h3>What the AI Vendor &amp; Cloud Server See: Zero Robot IDs, Zero Telemetry, Zero Failure Alerts</h3>'
        '</div>',
        unsafe_allow_html=True,
    )

    cin = run.get("ciphertext_in") or {}
    cout = run.get("ciphertext_out") or {}
    total_in_mb = run.get("ciphertext_bytes", 10 * 3146719) / 1e6   # 10 feature ciphertexts
    in_mb = cin.get("bytes", 3146719) / 1e6
    out_mb = cout.get("bytes", 1049683) / 1e6
    in_hex = cin.get("hex", "abd0010abf01c5bd74837be3be01e0e94980a837aa014ff99c99728405016032")
    out_hex = cout.get("hex", "12dd68945000f74a73bf6d039600a021176db673160090cc70b1a4adcd00ddf8")
    wall_str = f"{wall:.2f}s" if wall else "—"

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            f'<div class="fog-card">'
            f'<div class="step-num">Step 1 · Encrypted Batch In</div>'
            f'<h4>10 Encrypted Feature Ciphertexts ({total_in_mb:.1f} MB)</h4>'
            f'<div class="fog-hex">0x{in_hex[:34]}…<br>0x{in_hex[34:68]}…<br>'
            f'<span style="color:#64748B">+ 9 more ciphertexts, {in_mb:.1f} MB each</span></div>'
            f'<span class="locked-badge">🔒 LOCKED — No Decryption Key</span>'
            f'<div class="desc" style="margin-top:8px">Plus an ~11 MB evaluation key, uploaded with each job.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="fog-card">'
            f'<div class="step-num">Step 2 · Blind Computation</div>'
            f'<h4>Evaluated Risk Model across {n} Robot{"s" if n != 1 else ""}</h4>'
            f'<div class="big-stat">⏱️ {wall_str} on Niobium Fog™</div>'
            f'<div class="desc">Vendor AI scores every robot mathematically without ever unlocking the data.'
            f'<br><small>Wall time = upload + Fog compute + result download. The first run of a session also '
            f'includes Fog provisioning.</small></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="fog-card">'
            f'<div class="step-num">Step 3 · Encrypted Result Out</div>'
            f'<h4>1 Encrypted Score Vector ({out_mb:.1f} MB)</h4>'
            f'<div class="fog-hex">0x{out_hex[:34]}…<br>0x{out_hex[34:68]}…</div>'
            f'<div class="desc">Returned solely to the Operator. Unreadable without the Operator\'s private key.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="fog-callout">'
        '<strong>Why This Matters:</strong> No sensor values, robot IDs, per-robot scores, or failure alerts reach '
        'the Vendor. Batch size may be visible; see the limits on the Judge Proof tab.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.markdown("#### 🔍 Incoming Server Payload Inspection")
    mu = np.array(MODEL.get("scaler_mean", [0.0] * 10), dtype=float)
    sd = np.array(MODEL.get("scaler_std", [1.0] * 10), dtype=float)
    sample_ids = decided.sort_values("p_fail", ascending=False).head(5).robot_id.tolist()
    if spike and rn.SPIKE_ROBOT in batch.robot_id.values and rn.SPIKE_ROBOT not in sample_ids:
        sample_ids = [rn.SPIKE_ROBOT] + sample_ids[:4]
    batch_idx = batch.set_index("robot_id")
    plain_rows = []
    for rid in sample_ids:
        phys = batch_idx.loc[rid, FEATS].to_numpy(dtype=float) * sd + mu
        plain_rows.append({
            "Robot ID": rid,
            "Motor Temp Slope": f"{phys[1]:.2f} °C/min",
            "Bearing Vibration": f"{phys[2]:.2f} mm/s",
            "Voltage Sag": f"{phys[6]:.2f} V",
        })
    recv_rows = [
        {
            "Slot": f"Slot #{i}",
            "Robot ID": "[REDACTED / ENCRYPTED CIPHERTEXT]",
            "Telemetry (ct_f0.bin)": f"0x{in_hex[i*16:(i+1)*16]}…",
            "Score (ct_result.bin)": "[REDACTED / ENCRYPTED CIPHERTEXT]",
        }
        for i in range(len(sample_ids))
    ]
    col_l, col_r = st.columns(2, gap="medium")
    with col_l:
        st.caption("🏭 What the Operator Held Locally (Plaintext — Never Sent)")
        st.dataframe(pd.DataFrame(plain_rows), hide_index=True, width="stretch")
    with col_r:
        st.caption("☁️ What Your Server Received (`ct_f0.bin` — Encrypted Only)")
        st.dataframe(pd.DataFrame(recv_rows), hide_index=True, width="stretch")


# ================================================================== TAB 3: Robotics Insurer
elif view == VIEWS[2]:
    st.markdown(
        '<div class="banner-ins">'
        '<span class="tag">🛡️ Aggregate Underwriting Portal — No Keys Held</span>'
        '<h3>What Your Insurer Sees: Verified Fleet Risk Score Only</h3>'
        '</div>',
        unsafe_allow_html=True,
    )

    tier_label = TIER_DESC.get(insurer["tier"], "Standard")
    disc = insurer["premium_discount_pct"]
    decision_text = (
        f"Approved for {disc}% Usage-Based Policy Discount"
        if disc > 0
        else "Standard Underwriting Rate (No Discount)"
    )

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown(
            f'<div class="ins-score-card">'
            f'<div class="eyebrow">Verified Aggregate Fleet Score</div>'
            f'<div class="score">{insurer["fleet_risk_index"]:g} <span>/ 100</span></div>'
            f'<div class="tier-pill">Tier {insurer["tier"]} ({tier_label})</div>'
            f'<div class="decision">Underwriting Decision: {decision_text}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="redacted-box">'
            '<h4>🔒 Redacted Access — Blocked from Insurer</h4>'
            '<div class="redacted-item">❌ Individual Robot Health Scores: Hidden</div>'
            '<div class="redacted-item">❌ Shift Duty Cycles &amp; Utilization Rates: Hidden</div>'
            '<div class="redacted-item">❌ Maintenance Logs &amp; Breakdown History: Hidden</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="ins-hook">'
        'Operators prove fleet safety to unlock lower premiums without handing insurers data '
        'they can use to hike rates or deny claims.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    req_col, resp_col = st.columns(2, gap="medium")
    with req_col:
        st.markdown("#### 📨 Inbound Request from Operator")
        inbound_payload = {
            "fleet_id": "SEA-WH-04",
            "fleet_risk_index": float(insurer["fleet_risk_index"]),
        }
        st.code(json.dumps(inbound_payload, indent=2), language="json")
        st.caption("What the operator sends: literally one aggregate number. Zero robot IDs, scores, or sensor logs.")
    with resp_col:
        st.markdown("#### 📤 Underwriting Quote Returned by Insurer")
        quote_response = {
            "fleet_id": "SEA-WH-04",
            "tier": insurer["tier"],
            "premium_discount_pct": int(insurer["premium_discount_pct"]),
            "underwriting_decision": decision_text,
        }
        st.code(json.dumps(quote_response, indent=2), language="json")
        st.caption("What the insurer computes and returns back to the operator using its own tiering rules.")


# ================================================================== TAB 4: Judge Proof
else:
    st.markdown(
        '<div class="banner-proof">'
        '<span class="tag">🔬 Cryptographic Verification — Real Niobium Fog™ Runs</span>'
        '<h3>Judge Proof: Plaintext Twin Parity &amp; SIMD Batch Scaling</h3>'
        '</div>',
        unsafe_allow_html=True,
    )

    ms_per_robot = (1000.0 * wall / n) if wall else None

    p1, p2, p3 = st.columns(3, gap="medium")
    with p1:
        speed_val = f"{ms_per_robot:.1f} ms / robot" if ms_per_robot is not None else "—"
        speed_sub = (
            f"{wall:.2f}s end to end for {n} robots (one run; a few seconds of queue and provisioning variance)"
            if wall else "Run on Fog™ to measure"
        )
        st.markdown(
            f'<div class="kpi-card indigo">'
            f'<div class="kpi-label">Per-Robot Cost, End to End</div>'
            f'<div class="kpi-val">{speed_val}</div>'
            f'<div class="kpi-sub">{speed_sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with p2:
        drift_str = f"{drift:.1e}" if drift is not None else "—"
        st.markdown(
            f'<div class="kpi-card green">'
            f'<div class="kpi-label">Accuracy Match</div>'
            f'<div class="kpi-val">{agree} / {n} Identical</div>'
            f'<div class="kpi-sub">Max Logit Drift: <strong>{drift_str}</strong> (tolerance 1e-3)</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Lattice Security Parameters</div>'
            f'<div class="kpi-val">CKKS · N = 65,536 · depth 2</div>'
            f'<div class="kpi-sub">Ciphertext modulus Q = 57 + 42 + 42 = 141 bits. The HE Standard 128-bit limit '
            f'at this N is log₂QP ≤ 1,747 (the key-switching modulus adds to QP). '
            f'HEStd_NotSet only pins the hardware ring size; it is not a security review.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.caption(
        "**How to read the timings.** Wall time = upload of 10 encrypted feature ciphertexts (31 MB) and the "
        "evaluation key (about 11 MB), Fog compute, then the 1.1 MB result back. The first run of a session includes "
        "Fog provisioning. Each size was measured once, so differences of a few seconds between N = 1, 50 and 200 are "
        "queue and network variance, not batch size. The SIMD benchmark (bench.sh, N = 1 to 32,768, same ciphertext "
        "size) is the clean scaling measurement."
    )
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        st.markdown("#### Side-by-Side Parity Table (Top 5 At-Risk Robots)")
        merged = both.merge(decided[["robot_id", "p_fail", "tier"]], on="robot_id")
        twin_tiers = pl.decide(ref).set_index("robot_id")["tier"]
        if spike and (merged.robot_id == rn.SPIKE_ROBOT).any():
            top5_p = pd.concat([
                merged[merged.robot_id == rn.SPIKE_ROBOT],
                merged[merged.robot_id != rn.SPIKE_ROBOT].sort_values("p_fail", ascending=False),
            ]).head(5)
        else:
            top5_p = merged.sort_values("p_fail", ascending=False).head(5)

        parity_df = pd.DataFrame({
            "Robot": top5_p.robot_id,
            "Fog™ Encrypted Logit": top5_p.logit_fog.map("{:.6f}".format),
            "Plaintext Twin Logit": top5_p.logit_twin.map("{:.6f}".format),
            "|Δ Logit|": (top5_p.logit_fog - top5_p.logit_twin).abs().map("{:.1e}".format),
            "Match": [
                "✅ Identical" if r.tier == twin_tiers.loc[r.robot_id] else "⚠️ Differs"
                for r in top5_p.itertuples()
            ],
        })
        st.dataframe(parity_df, hide_index=True, width="stretch")

    with right:
        st.markdown("#### Batch Scaling on Niobium Fog™ (N=1 vs N=50 vs N=200)")
        bench_rows = []
        for m in rn.SIZES:
            s_run = rn.saved(m, False)
            if s_run:
                w_s = s_run["run"]["wall_time_s"]
                bench_rows.append({
                    "Batch": f"N={m}",
                    "ms per robot": round(1000.0 * w_s / m, 1),
                    "Wall time (s)": round(w_s, 2),
                })
        if bench_rows:
            bdf = pd.DataFrame(bench_rows)
            order = [f"N={m}" for m in rn.SIZES]
            chart = (
                alt.Chart(bdf)
                .mark_bar(color="#4F46E5", cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("Batch:O", sort=order, title="", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("ms per robot:Q", title="ms per robot"),
                    tooltip=["Batch", "ms per robot", "Wall time (s)"],
                )
                .properties(height=220)
            )
            st.altair_chart(chart, width="stretch")
            st.caption(
                " · ".join(f"**{r['Batch']}**: {r['Wall time (s)']}s ({r['ms per robot']} ms/robot)" for r in bench_rows)
            )
            big = pl.DATA / "bench.json"
            if big.exists():
                last = json.loads(big.read_text())[-1]
                per_robot_ms = 1000 * last["wall_time_s"] / last["n_robots"]
                st.markdown(
                    '<div class="kpi-card indigo" style="margin-top:0.6rem;">'
                    '<div class="kpi-label">SIMD Capacity Ceiling · Fog™ batch benchmark</div>'
                    f'<div class="kpi-val">{last["n_robots"]:,} robots · {per_robot_ms:.3f} ms / robot</div>'
                    f'<div class="kpi-sub">{last["n_robots"]:,} robots scored in one encrypted pass '
                    f'({last["wall_time_s"]:.2f}s total on Niobium Fog™), using the same 10 ciphertexts '
                    'as a single robot.</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.markdown("#### Privacy Model — Who is protected, what from whom, and why")
    st.markdown(
        "| Party | Holds | Can see | Never sees |\n"
        "|---|---|---|---|\n"
        "| 🏭 **Warehouse operator** (protected party) | Secret key, raw telemetry | Every robot's risk, work orders, sensor readings | — |\n"
        "| ☁️ **AI vendor / Niobium Fog™** | Model weights, evaluation keys | Ciphertext only (encrypted noise) | Sensor values, robot IDs, scores, which robots fail |\n"
        "| 🛡️ **Robotics insurer** | No keys | One Fleet Risk Index and a discount tier | Per-robot scores, telemetry, duty cycles, breakdown logs |\n"
    )
    st.markdown(
        "**Why it matters:** factory throughput, layout bottlenecks and failure rates are trade secrets. "
        "Vendors or insurers who see them can use them against the operator: cherry-picking exclusions or raising rates."
    )
    st.caption(
        "Honest limits: the client pads every batch to 32,768 slots, which is checked locally but not yet on the Fog; "
        "the saved Fog runs were encrypted before padding, so the batch size may still be visible to the vendor · telemetry is simulated · "
        "degree-2 model · vendor weights are visible to the hardware operator · insurer trusts the operator's reported index "
        "(production would attach a signed or verifiable attestation of the Fog result)."
    )
