"""model.json -> model.txt (bias, then 'w s' per feature) for fleet_server. Stdlib only."""
import json, sys
m = json.load(open(sys.argv[1]))
assert len(m["weights"]) == len(m["square_weights"]) == 10, "need 10 weights and 10 square_weights"
with open(sys.argv[2], "w") as o:
    o.write(f"{m['bias']!r}\n")
    for w, s in zip(m["weights"], m["square_weights"]):
        o.write(f"{w!r} {s!r}\n")
