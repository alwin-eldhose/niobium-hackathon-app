#!/usr/bin/env bash
# Batch-scaling benchmark on the Fog: same circuit, N robots packed into the same ciphertexts.
# ./vm.sh "./bench.sh"  -> data/bench.json
set -euo pipefail
cmake -S fhe -B fhe/build -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build fhe/build -j >/dev/null
mkdir -p run/bench && python3 fhe/prepare.py data/model.json run/model.txt
echo "[" > run/bench/out.json; first=1
for N in ${BENCH_NS:-1 200 4096 32768}; do
  python3 - "$N" <<'PY'
import sys, itertools
n = int(sys.argv[1]); rows = open("data/batch_standardized.csv").read().splitlines()
hdr, body = rows[0], [r for r in rows[1:] if r]
out = [hdr] + [f"B{i:05d}," + r.split(",", 1)[1] for i, r in zip(range(n), itertools.cycle(body))]  # robot_id replaced, rest kept
open("run/bench/batch.csv", "w").write("\n".join(out) + "\n")
PY
  rm -rf run/bench/keys && ./fhe/build/fleet_client run/bench/batch.csv run/bench/keys >/dev/null
  T0=$(date +%s.%N)
  (cd run/bench && fog submit ../../fhe/build/fleet_server keys ../model.txt --hollow --target=FOG >/dev/null 2>&1)
  T1=$(date +%s.%N)
  ./fhe/build/fleet_decrypt run/bench/keys run/bench/scores.csv >/dev/null
  W=$(python3 -c "print(round($T1-$T0,3))"); S=$(cat run/bench/keys/server_seconds.txt)
  echo "N=$N wall=${W}s per_robot=$(python3 -c "print(round(1000*$W/$N,3))")ms"
  [ $first = 1 ] || echo "," >> run/bench/out.json; first=0
  echo "{\"n_robots\": $N, \"wall_time_s\": $W, \"server_seconds\": $S}" >> run/bench/out.json
done
echo "]" >> run/bench/out.json && python3 -c "import json;json.dump(json.load(open('run/bench/out.json')),open('data/bench.json','w'),indent=2)"
cat data/bench.json
