"""Twin parity + run record: compares data/scores.csv to data/reference_scores.csv, writes data/fog_run.json."""
import csv, json, os, sys
mode, wall, keys, job = sys.argv[1], float(sys.argv[2]), sys.argv[3], (sys.argv[4] if len(sys.argv) > 4 else "")
IDS = [c for c in ("robot_id", "window_id")]
load = lambda p: {tuple(r[c] for c in IDS if c in r): float(r["logit"]) for r in csv.DictReader(open(p))}
REF = os.environ.get("REF", "data/reference_scores.csv")
enc, ref = load("data/scores.csv"), load(REF)
drift = max(abs(enc[k] - ref[k]) for k in ref)
ct_bytes = sum(os.path.getsize(os.path.join(keys, f)) for f in os.listdir(keys) if f.startswith("ct_f"))
compute = float(open(os.path.join(keys, "server_seconds.txt")).read())
run = {"mode": mode, "n_robots": len(enc), "wall_time_s": round(wall, 3), "server_seconds": round(compute, 3),
       "ciphertext_bytes": ct_bytes, "max_logit_drift": drift, "fog_job_id": job or None,
       "batch": os.environ.get("BATCH", "data/batch_standardized.csv"), "reference": REF}
json.dump(run, open("data/fog_run.json", "w"), indent=2)
print(json.dumps(run, indent=2))
ok = drift < 1e-3
print("TWIN PARITY:", "PASS" if ok else "FAIL", f"(max |logit drift| = {drift:.2e}, tolerance 1e-3)")
sys.exit(0 if ok else 1)
