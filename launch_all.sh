#!/usr/bin/env bash
# Runs every training job behind the revised manuscript on both GPUs.
#   GPU 1: centralised runs one at a time (so NVML energy belongs to one job),
#          then half of the federated runs, four at a time.
#   GPU 0: the other half of the federated runs, four at a time.
# Run from the code folder inside tmux; completed jobs are skipped on a rerun (SKIP_PREFLIGHT=1 omits the smoke test).
set -uo pipefail

ROOT=${FMCL_ROOT:?set FMCL_ROOT to the working folder that holds code/, data/ and receives results}
CODE=${CODE:-$ROOT/code}
OUT=$ROOT/results
LOGS=$ROOT/logs
mkdir -p "$OUT" "$LOGS"
cd "$CODE"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1

MITBIH=${MITBIH:-$ROOT/data/mitbih/mit-bih-arrhythmia-database-1.0.0}
ICENTIA=${ICENTIA:-$ROOT/data/icentia11k/icentia11k_subset}
FEMNIST=${FEMNIST:-$ROOT/data/femnist}
PTBXL=${PTBXL:-$ROOT/data/ptbxl}
for d in "$MITBIH" "$ICENTIA" "$FEMNIST" "$PTBXL"; do
  [ -d "$d" ] || { echo "missing data folder: $d"; exit 1; }
done
[ -f "$PTBXL/scp_statements.csv" ] || { echo "PTB-XL folder lacks scp_statements.csv: $PTBXL"; exit 1; }

dir_of() {
  case "$1" in
    ptbxl) echo "$PTBXL" ;; mitbih) echo "$MITBIH" ;;
    icentia11k) echo "$ICENTIA" ;; femnist) echo "$FEMNIST" ;;
  esac
}
PAIRS="ptbxl:resnet mitbih:tiny mitbih:resnet icentia11k:tiny icentia11k:resnet femnist:compact femnist:resnet"

# ---- 1. pre-flight: every configuration, both modes, two rounds -------------
echo "== pre-flight $(date +%T)"
for pr in $([ -z "${SKIP_PREFLIGHT:-}" ] && echo $PAIRS); do
  dm=${pr%%:*}; md=${pr##*:}
  for mode in fl central; do
    CUDA_VISIBLE_DEVICES=0 python run_study.py --domain "$dm" --model "$md" \
      --mode "$mode" --seed 0 --data_dir "$(dir_of "$dm")" --out_dir "$ROOT/smoke" \
      --smoke > "$LOGS/smoke_${dm}_${md}_${mode}.log" 2>&1 \
      || { echo "pre-flight FAILED: $dm $md $mode (see $LOGS/smoke_${dm}_${md}_${mode}.log)"; exit 1; }
  done
  echo "   ok $dm $md"
done
rm -rf "$ROOT/smoke"

# ---- 2. job lists ------------------------------------------------------------
: > "$LOGS/fl_gpu0.txt"; : > "$LOGS/fl_gpu1.txt"; : > "$LOGS/central.txt"
for pr in $PAIRS; do
  dm=${pr%%:*}; md=${pr##*:}
  for s in 0 1 2 3 4 5 6 7 8 9; do
    line="$dm $md fl $s $(dir_of "$dm")"
    if [ $((s % 2)) -eq 0 ]; then echo "$line" >> "$LOGS/fl_gpu0.txt"; else echo "$line" >> "$LOGS/fl_gpu1.txt"; fi
  done
  for s in 0 1 2 3 4; do echo "$dm $md central $s $(dir_of "$dm")" >> "$LOGS/central.txt"; done
done

run_one() {  # gpu domain model mode seed data_dir
  CUDA_VISIBLE_DEVICES=$1 python run_study.py --domain "$2" --model "$3" --mode "$4" \
    --seed "$5" --data_dir "$6" --out_dir "$OUT" > "$LOGS/${2}_${3}_${4}_s$5.log" 2>&1 \
    && echo "$(date +%T) done $2 $3 $4 s$5" || echo "$(date +%T) FAILED $2 $3 $4 s$5"
}
export -f run_one
export OUT LOGS

# ---- 3. launch ---------------------------------------------------------------
echo "== launch $(date +%T)"
( xargs -P 4 -L 1 bash -c 'run_one 0 "$@"' _ < "$LOGS/fl_gpu0.txt" ) > "$LOGS/progress_gpu0.txt" 2>&1 &
P0=$!
( while read -r dm md mode s dd; do run_one 1 "$dm" "$md" "$mode" "$s" "$dd"; done < "$LOGS/central.txt"
  xargs -P 4 -L 1 bash -c 'run_one 1 "$@"' _ < "$LOGS/fl_gpu1.txt" ) > "$LOGS/progress_gpu1.txt" 2>&1 &
P1=$!
wait $P0 $P1
echo "== finished $(date +%T)"
n_json=$(find "$OUT" -name 'seed*.json' | wc -l)
echo "result files: $n_json of 105"
grep -h FAILED "$LOGS"/progress_gpu*.txt || echo "no failures"
