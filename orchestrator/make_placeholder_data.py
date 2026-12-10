"""Placeholder fleet data + model so the orchestrator/UI can be built before Role B delivers.
Overwritten by Hari's real files. 200 robots: 170 healthy, 20 gray, 10 critical."""
import json, pathlib
import numpy as np

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
FEATURES = ["motor_current_rms", "motor_temp_c", "bearing_vibration_rms", "battery_temp_c",
            "battery_soc_drop_rate", "torque_ripple", "imu_drift", "lidar_dropout_rate",
            "duty_cycle", "wheel_slip"]

def main(seed=7):
    rng = np.random.default_rng(seed)
    mean = np.array([12.0, 55.0, 0.8, 32.0, 1.5, 0.05, 0.02, 0.01, 0.6, 0.03])
    std = np.array([2.0, 6.0, 0.2, 4.0, 0.4, 0.015, 0.008, 0.006, 0.15, 0.01])
    shift = np.r_[np.zeros(170), np.full(20, 1.6), np.full(10, 3.2)]
    z = rng.normal(0, 1, (200, 10))
    z[:, [1, 2, 3, 5]] += shift[:, None] * rng.uniform(0.7, 1.0, (200, 4))
    model = {"feature_names": FEATURES,
             "weights": [0.25, 0.55, 0.65, 0.45, 0.2, 0.5, 0.15, 0.1, 0.1, 0.1],
             "square_weights": [0.02, 0.06, 0.08, 0.05, 0.02, 0.05, 0.01, 0.01, 0.01, 0.01],
             "bias": -3.2, "scaler_mean": mean.tolist(), "scaler_std": std.tolist(),
             "_placeholder": True}
    DATA.mkdir(exist_ok=True)
    ids = [f"R{i:03d}" for i in range(200)]
    hdr = "robot_id," + ",".join(FEATURES)
    rows = [f"{r}," + ",".join(f"{v:.6f}" for v in z[i]) for i, r in enumerate(ids)]
    (DATA / "batch_standardized.csv").write_text(hdr + "\n" + "\n".join(rows) + "\n")
    (DATA / "model.json").write_text(json.dumps(model, indent=2))
    w, s = np.array(model["weights"]), np.array(model["square_weights"])
    logit = model["bias"] + z @ w + (z ** 2) @ s
    (DATA / "reference_scores.csv").write_text(
        "robot_id,logit\n" + "\n".join(f"{r},{l:.8f}" for r, l in zip(ids, logit)) + "\n")
    print(f"wrote placeholder data to {DATA}")

if __name__ == "__main__":
    main()
