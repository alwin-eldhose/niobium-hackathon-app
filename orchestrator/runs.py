"""Batch building and encrypted dispatch for the demo, with one saved Fog artifact per configuration.

A configuration is (batch size N, thermal spike on R042 or not). Each successful encrypted run is saved
under data/runs/<config>/ (scores, run record, ciphertext snippets) so the demo can fall back to a saved
Fog execution when the queue is slow.  CLI: python orchestrator/runs.py fog 200 1   (mode, N, spike)
"""
import json, pathlib, shutil, subprocess, sys
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = DATA / "runs"
FEATS = [f"f{i}" for i in range(1, 11)]
SPIKE_ROBOT, SPIKE_FEATS, SPIKE_SIGMA = "R042", ["f2", "f5", "f6"], 4.0   # motor temp slope, battery max temp, battery temp slope
SIZES = [1, 50, 200]


def config_name(n, spike):
    return f"N{n}_{'spike' if spike else 'base'}"


def build_batch(n, spike):
    base = pd.read_csv(DATA / "batch_standardized.csv")
    first = base[base.robot_id == SPIKE_ROBOT]
    rest = base[base.robot_id != SPIKE_ROBOT]
    batch = pd.concat([first, rest]).head(n).copy()            # R042 is always in the batch
    if spike:
        for f in SPIKE_FEATS:
            batch.loc[batch.robot_id == SPIKE_ROBOT, f] += SPIKE_SIGMA
    return batch.sort_values("robot_id").reset_index(drop=True)


def twin_logits(batch, model):
    z = batch[FEATS].to_numpy()
    return model["bias"] + z @ np.array(model["weights"]) + (z ** 2) @ np.array(model["square_weights"])


def dispatch(mode, n, spike, timeout=900):
    """Run the encrypted pipeline on the VM for this configuration. Returns (ok, log)."""
    model = json.loads((DATA / "model.json").read_text())
    batch = build_batch(n, spike)
    batch.to_csv(DATA / "whatif_batch.csv", index=False)
    ref = batch[["robot_id", "window_id"]].copy()
    ref["logit"] = twin_logits(batch, model)
    ref.to_csv(DATA / "whatif_reference.csv", index=False, float_format="%.10f")
    cmd = f"BATCH=data/whatif_batch.csv REF=data/whatif_reference.csv ./run.sh {mode}"
    try:
        p = subprocess.run(["./vm.sh", cmd], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        ok, log = p.returncode == 0, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return False, "timed out"
    if not ok:
        return False, log
    snippets = {}
    for name, remote in (("in", "run/keys/ct_f0.bin"), ("out", "run/keys/ct_result.bin")):
        subprocess.run(["./vm.sh", "--pull", remote], cwd=ROOT, capture_output=True, timeout=120)
        f = ROOT / remote
        if f.exists():
            raw = f.read_bytes()
            snippets[name] = {"bytes": len(raw), "hex": raw[4096:4096 + 160].hex()}
    out = RUNS / config_name(n, spike)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(DATA / "scores.csv", out / "scores.csv")
    shutil.copy(DATA / "whatif_reference.csv", out / "reference.csv")
    shutil.copy(DATA / "whatif_batch.csv", out / "batch.csv")
    run = json.loads((DATA / "fog_run.json").read_text())
    run.update({"n": n, "spike": spike, "ciphertext_in": snippets.get("in"), "ciphertext_out": snippets.get("out")})
    (out / "run.json").write_text(json.dumps(run, indent=2))
    # keep the committed baseline files untouched: the demo reads data/runs/
    subprocess.run(["git", "checkout", "-q", "data/scores.csv", "data/fog_run.json"], cwd=ROOT)
    return True, log


def saved(n, spike):
    d = RUNS / config_name(n, spike)
    if not (d / "run.json").exists():
        return None
    return {"run": json.loads((d / "run.json").read_text()), "scores": pd.read_csv(d / "scores.csv"),
            "reference": pd.read_csv(d / "reference.csv"), "batch": pd.read_csv(d / "batch.csv")}


def dispatch_custom(batch, robot_id, timeout=900):
    """Run a live Fog job for an arbitrary custom batch without overwriting saved data/runs/."""
    model = json.loads((DATA / "model.json").read_text())
    batch.to_csv(DATA / "whatif_batch.csv", index=False)
    ref = batch[["robot_id", "window_id"]].copy()
    ref["logit"] = twin_logits(batch, model)
    ref.to_csv(DATA / "whatif_reference.csv", index=False, float_format="%.10f")
    cmd = "BATCH=data/whatif_batch.csv REF=data/whatif_reference.csv ./run.sh fog"
    try:
        p = subprocess.run(["./vm.sh", cmd], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        ok, log = p.returncode == 0, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return False, "timed out", None
    if not ok:
        return False, log, None
    snippets = {}
    for name, remote in (("in", "run/keys/ct_f0.bin"), ("out", "run/keys/ct_result.bin")):
        subprocess.run(["./vm.sh", "--pull", remote], cwd=ROOT, capture_output=True, timeout=120)
        f = ROOT / remote
        if f.exists():
            raw = f.read_bytes()
            snippets[name] = {"bytes": len(raw), "hex": raw[4096:4096 + 160].hex()}
    scores = pd.read_csv(DATA / "scores.csv")
    run = json.loads((DATA / "fog_run.json").read_text())
    run.update({
        "n": len(batch),
        "spike": False,
        "custom_robot": robot_id,
        "ciphertext_in": snippets.get("in"),
        "ciphertext_out": snippets.get("out"),
    })
    subprocess.run(["git", "checkout", "-q", "data/scores.csv", "data/fog_run.json"], cwd=ROOT)
    return True, log, {"run": run, "scores": scores, "reference": ref, "batch": batch.copy()}


if __name__ == "__main__":
    mode, n, spike = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
    ok, log = dispatch(mode, n, spike)
    print("OK" if ok else "FAILED", config_name(n, spike))
    if not ok:
        print(log[-2000:])
