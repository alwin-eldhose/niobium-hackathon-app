"""FleetGuard orchestrator: ingest -> batch -> dispatch -> decide -> act.
Dispatch reads Role A's decrypted Fog output (data/scores.csv) when present,
otherwise falls back to the plaintext stand-in scorer and says so."""
import json, math, pathlib
import pandas as pd

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
HIGH, GRAY = 0.75, 0.40

def ingest(data=DATA):
    batch = pd.read_csv(data / "batch_standardized.csv")
    model = json.loads((data / "model.json").read_text())
    missing = [f for f in model["feature_names"] if f not in batch.columns]
    if missing:
        raise ValueError(f"batch_standardized.csv lacks model features: {missing}")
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
    return pd.DataFrame({"robot_id": batch["robot_id"], "logit": out})

def dispatch(batch, model, data=DATA):
    fog = data / "scores.csv"
    if fog.exists():
        scores = pd.read_csv(fog)
        run = json.loads((data / "fog_run.json").read_text()) if (data / "fog_run.json").exists() else {}
        return scores, {**run, "source": run.get("mode", "fog")}
    return plaintext_score(batch, model), {"source": "stand-in (plaintext)"}

def decide(scores):
    df = scores.copy()
    df["p_fail"] = df["logit"].map(lambda l: 1 / (1 + math.exp(-l)))
    df["tier"] = df["p_fail"].map(lambda p: "high" if p >= HIGH else "gray" if p >= GRAY else "healthy")
    return df

def act(decided):
    high = decided[decided.tier == "high"].sort_values("p_fail", ascending=False)
    gray = decided[decided.tier == "gray"].sort_values("p_fail", ascending=False)
    work_orders = [{"ticket": f"WO-{i+1:03d}", "robot_id": r.robot_id, "p_fail": round(r.p_fail, 3),
                    "action": "Schedule maintenance within 24h"} for i, r in enumerate(high.itertuples())]
    escalations = [{"ticket": f"ESC-{i+1:03d}", "robot_id": r.robot_id, "p_fail": round(r.p_fail, 3),
                    "action": "Technician review"} for i, r in enumerate(gray.itertuples())]
    index = 100 * decided.p_fail.mean()
    pct_high = 100 * (decided.tier == "high").mean()
    discount = 15 if index < 10 else 12 if index < 15 else 8 if index < 20 else 0
    insurer = {"fleet_risk_index": round(index, 1), "pct_high_risk": round(pct_high, 1),
               "n_robots": len(decided), "premium_discount_pct": discount}
    return work_orders, escalations, insurer

def parity(scores, data=DATA):
    ref = data / "reference_scores.csv"
    if not ref.exists():
        return None
    m = scores.merge(pd.read_csv(ref), on="robot_id", suffixes=("", "_ref"))
    return float((m.logit - m.logit_ref).abs().max()) if len(m) else None

def run(data=DATA):
    batch, model = ingest(data)
    scores, meta = dispatch(batch, model, data)
    decided = decide(scores)
    wo, esc, ins = act(decided)
    return {"batch": batch, "model": model, "meta": meta, "decided": decided,
            "work_orders": wo, "escalations": esc, "insurer": ins, "max_drift": parity(scores, data)}

if __name__ == "__main__":
    r = run()
    print("source:", r["meta"]["source"], "| max |logit drift|:", r["max_drift"])
    print("work orders:", len(r["work_orders"]), "| escalations:", len(r["escalations"]))
    print("insurer:", r["insurer"])
