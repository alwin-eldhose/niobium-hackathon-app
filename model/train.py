"""FleetGuard Role B: telemetry simulator + degree-2 logistic model (no cross terms).

Simulates robot-window health features, labels each window with whether the robot fails within
the next maintenance horizon, fits  logit = b + Σ wᵢ·zᵢ + sᵢ·zᵢ²  on z-scored features, and writes
the contract files to data/:
  batch_standardized.csv  robot_id, window_id, f1..f10   (operator-side z-scored, what gets encrypted)
  model.json              weights, square_weights, bias, scaler_mean, scaler_std (+ feature metadata)
  reference_scores.csv    robot_id, window_id, logit, prob, label   (plaintext twin)
Run: .venv/bin/python model/train.py
"""
import json, pathlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FEATURES = [  # (name, unit, healthy mean, healthy std, drift per unit of degradation)
    ("motor current RMS",     "A",      12.0,  1.2,  2.2),
    ("motor temp slope",      "°C/h",    0.4,  0.3,  1.1),
    ("bearing vibration RMS", "g",       0.35, 0.06, 0.22),
    ("vibration kurtosis",    "",        3.0,  0.4,  1.6),
    ("battery max temp",      "°C",     36.0,  2.5,  6.5),
    ("battery temp slope",    "°C/h",    0.2,  0.25, 0.9),
    ("voltage sag",           "V",       0.30, 0.08, 0.25),
    ("IMU drift rate",        "deg/h",   0.05, 0.02, 0.03),
    ("LIDAR dropout rate",    "%",       0.4,  0.2,  0.5),
    ("torque ripple",         "%",       4.0,  0.8,  2.4),
]
MEAN = np.array([f[2] for f in FEATURES]); STD = np.array([f[3] for f in FEATURES]); DRIFT = np.array([f[4] for f in FEATURES])

def simulate(n, rng, degradation=None):
    """Each robot has a latent degradation level d ≥ 0 that shifts its features and drives failure."""
    d = rng.gamma(0.6, 0.6, n) if degradation is None else degradation
    # failure modes: mechanical (motor/bearing) or electrical (battery); each robot leans to one
    mech = rng.random(n) < 0.6
    w = np.where(mech[:, None], [1, .9, 1, 1, .3, .3, .5, .4, .2, 1], [.4, .3, .3, .3, 1, 1, 1, .2, .2, .4])
    x = MEAN + rng.normal(0, 1, (n, 10)) * STD + (d[:, None] * w) * DRIFT
    # failure risk rises sharply (non-linearly) with degradation: what the squared terms capture
    p_true = 1 / (1 + np.exp(-(2.2 * d ** 2 + 0.8 * d - 4.0)))
    y = (rng.random(n) < p_true).astype(int)
    return x, y

def main(seed=2026):
    rng = np.random.default_rng(seed)
    X, y = simulate(20000, rng)                         # training history: 20k robot-windows
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    clf = LogisticRegression(max_iter=2000).fit(np.hstack([Z, Z ** 2]), y)
    w, s, b = clf.coef_[0, :10], clf.coef_[0, 10:], clf.intercept_[0]

    Xt, yt = simulate(5000, np.random.default_rng(seed + 1))
    Zt = (Xt - mu) / sd
    auc = roc_auc_score(yt, Zt @ w + (Zt ** 2) @ s + b)

    # The demo fleet: 200 robots, 170 healthy, 20 drifting (gray zone), 10 near failure.
    frng = np.random.default_rng(seed + 2)
    d = np.r_[frng.uniform(0, 0.5, 170), frng.uniform(0.9, 1.3, 20), frng.uniform(1.5, 2.2, 10)]
    order = frng.permutation(200); d = d[order]
    Xf, yf = simulate(200, frng, degradation=d)
    Zf = (Xf - mu) / sd
    logit = Zf @ w + (Zf ** 2) @ s + b
    prob = 1 / (1 + np.exp(-logit))
    ids = [f"R{i:03d}" for i in range(200)]

    DATA.mkdir(exist_ok=True)
    fcols = [f"f{i}" for i in range(1, 11)]
    (DATA / "batch_standardized.csv").write_text("robot_id,window_id," + ",".join(fcols) + "\n" + "".join(
        f"{r},W001," + ",".join(f"{v:.8f}" for v in z) + "\n" for r, z in zip(ids, Zf)))
    (DATA / "model.json").write_text(json.dumps({
        "weights": w.tolist(), "square_weights": s.tolist(), "bias": float(b),
        "scaler_mean": mu.tolist(), "scaler_std": sd.tolist(),
        "feature_columns": fcols, "feature_names": [f[0] for f in FEATURES], "feature_units": [f[1] for f in FEATURES],
        "form": "logit = bias + sum(weights*z + square_weights*z^2), z = (x - scaler_mean)/scaler_std",
        "train_rows": len(y), "holdout_auc": round(float(auc), 4)}, indent=2))
    (DATA / "reference_scores.csv").write_text("robot_id,window_id,logit,prob,label\n" + "".join(
        f"{r},W001,{l:.10f},{p:.6f},{t}\n" for r, l, p, t in zip(ids, logit, prob, yf)))
    (DATA / "fleet_raw.csv").write_text("robot_id,window_id," + ",".join(f[0] for f in FEATURES) + "\n" + "".join(
        f"{r},W001," + ",".join(f"{v:.4f}" for v in x) + "\n" for r, x in zip(ids, Xf)))
    print(f"train rows {len(y)} (failure rate {y.mean():.1%}), holdout AUC {auc:.3f}")
    print(f"fleet: {int((prob>=.75).sum())} high, {int(((prob>=.4)&(prob<.75)).sum())} gray, "
          f"{int((prob<.4).sum())} healthy; fleet risk index {100*(prob>.5).mean():.0f}/100")

if __name__ == "__main__":
    main()
