#!/usr/bin/env bash
# FleetGuard end-to-end run.  ./run.sh cpu | sim | fog   (run on the VM: ./vm.sh "./run.sh sim")
set -euo pipefail
MODE="${1:-sim}"
KEYS=run/keys
BATCH="${BATCH:-data/batch_standardized.csv}"   # scenario runs pass their own batch
export REF="${REF:-data/reference_scores.csv}"
mkdir -p run
cmake -S fhe -B fhe/build -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build fhe/build -j >/dev/null
python3 fhe/prepare.py data/model.json run/model.txt
rm -rf "$KEYS" && ./fhe/build/fleet_client "$BATCH" "$KEYS"
JOB=""
T0=$(date +%s.%N)
case "$MODE" in
  cpu) ./fhe/build/fleet_server "$KEYS" run/model.txt --cpu ;;
  sim) (cd run && ../fhe/build/fleet_server keys model.txt --hollow) ;;
  fog) (cd run && fog submit ../fhe/build/fleet_server keys model.txt --hollow --target=FOG)
       JOB=$(fog list | awk 'NR==2{print $1}') ;;
  *) echo "mode must be cpu, sim or fog" >&2; exit 2 ;;
esac
T1=$(date +%s.%N)
./fhe/build/fleet_decrypt "$KEYS" data/scores.csv
BATCH="$BATCH" python3 fhe/compare.py "$MODE" "$(python3 -c "print($T1 - $T0)")" "$KEYS" "$JOB"
