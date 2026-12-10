"""FleetGuard orchestrator: ingest -> batch -> dispatch -> decide -> act.
Dispatch reads Role A's decrypted Fog output (data/scores.csv) when present,
otherwise falls back to the plaintext stand-in scorer and says so."""
import json, math, pathlib
import pandas as pd

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
HIGH, GRAY = 0.75, 0.45
INSURER_CUTOFF = 0.5
ID_COLS = ("robot_id", "window_id")

def ingest(data=DATA):
    batch = pd.read_csv(data / "batch_standardized.csv")
    model = json.loads((data / "model.json").read_text())
    feats = [f"f{i}" for i in range(1, 11)]
    if not all(f in batch.columns for f in feats):
        feats = [c for c in batch.columns if c not in ID_COLS][:10]
    model["feature_names"] = feats
    return batch, model

def plaintext_score(batch, model):
    """Stand-in scorer and plaintext twin: same circuit as the encrypted one."""
    out = []
    for _, row in batch.iterrows():
        l = model["bias"]
        for f, w, s in zip(model["feature_names"], model["weights"], model["square_weights"]):
            x = row[f]
            l += w * x + s * x * x
        out.append(l)
    df = batch[[c for c in ID_COLS if c in batch.columns]].copy()
    df["logit"] = out
    return df

def dispatch(batch, model, data=DATA):
    fog = data / "scores.csv"
    if fog.exists():
        scores = pd.read_csv(fog)
        run = json.loads((data / "fog_run.json").read_text()) if (data / "fog_run.json").exists() else {}
        return scores, {**run, "source": run.get("mode", "fog")}
    return plaintext_score(batch, model), {"source": "stand-in (plaintext)"}

def decide(scores, high=HIGH, gray=GRAY):
    df = scores.copy()
    df["p_fail"] = df["logit"].map(lambda l: 1 / (1 + math.exp(-l)))
    df["tier"] = df["p_fail"].map(lambda p: "high" if p >= high else "gray" if p >= gray else "healthy")
    return df

def act(decided, cutoff=INSURER_CUTOFF):
    high = decided[decided.tier == "high"].sort_values("p_fail", ascending=False)
    gray = decided[decided.tier == "gray"].sort_values("p_fail", ascending=False)
    work_orders = [{"ticket": f"WO-{i+1:03d}", "robot_id": r.robot_id, "p_fail": round(r.p_fail, 3),
                    "action": "Schedule maintenance within 24h"} for i, r in enumerate(high.itertuples())]
    escalations = [{"ticket": f"ESC-{i+1:03d}", "robot_id": r.robot_id, "p_fail": round(r.p_fail, 3),
                    "action": "Technician review"} for i, r in enumerate(gray.itertuples())]
    index = 100 * (decided.p_fail > cutoff).mean()   # team plan: share with prob > 0.5
    pct_high = 100 * (decided.tier == "high").mean()
    tier, discount = ("A", 12) if index < 15 else ("B", 6) if index < 25 else ("C", 0)
    insurer = {"fleet_risk_index": round(index, 1), "pct_high_risk": round(pct_high, 1),
               "n_robots": len(decided), "premium_discount_pct": discount, "tier": tier}
    return work_orders, escalations, insurer

def parity(scores, data=DATA, ref=None):
    ref = data.parent / ref if ref else data / "reference_scores.csv"
    if not ref.exists():
        return None
    refdf = pd.read_csv(ref)
    on = [c for c in ID_COLS if c in scores.columns and c in refdf.columns]
    m = scores.merge(refdf[on + ["logit"]], on=on, suffixes=("", "_ref"))
    return float((m.logit - m.logit_ref).abs().max()) if len(m) else None

def run(data=DATA):
    batch, model = ingest(data)
    scores, meta = dispatch(batch, model, data)
    if meta.get("batch") and (data.parent / meta["batch"]).exists():   # a scenario run
        batch = pd.read_csv(data.parent / meta["batch"])
    decided = decide(scores)
    wo, esc, ins = act(decided)
    return {"batch": batch, "model": model, "meta": meta, "decided": decided,
            "work_orders": wo, "escalations": esc, "insurer": ins, "max_drift": parity(scores, data, meta.get("reference"))}

if __name__ == "__main__":
    r = run()
    print("source:", r["meta"]["source"], "| max |logit drift|:", r["max_drift"])
    print("work orders:", len(r["work_orders"]), "| escalations:", len(r["escalations"]))
    print("insurer:", r["insurer"])
