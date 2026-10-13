#!/bin/zsh
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CODE=$ROOT/rerun_2026_09/code
RES=$ROOT/rerun_2026_09/results
LOG=$ROOT/rerun_2026_09/logs
mkdir -p "$RES" "$LOG"
cd "$ROOT"
WORKERS=${WORKERS:-6}
WHAT=${1:-all}

OLD=(GPT-4o Gemini Grok Llama)
NEW=(GPT-5.4 Gemini-3.5)
ALL=($OLD $NEW)

main_one() {
  local m=$1
  python3 $CODE/run_main_table.py --model $m --workers $WORKERS --resume \
      --output $RES/main_${m}.json > $LOG/main_${m}.log 2>&1
}

batches_one() {
  local m=$1
  python3 $CODE/batches/run_coverage_disclosure_ablation.py --models $m --workers $WORKERS --resume \
      --output $RES/cda_${m}.json          > $LOG/cda_${m}.log 2>&1
  python3 $CODE/batches/run_threearm_ablation.py --models $m --workers $WORKERS --resume \
      --output $RES/threearm_${m}.json     > $LOG/threearm_${m}.log 2>&1
  python3 $CODE/batches/run_ddi_specific_baselines.py --models $m --workers $WORKERS --resume \
      --output $RES/ddispec_${m}.json      > $LOG/ddispec_${m}.log 2>&1
  python3 $CODE/batches/run_prompt_sensitivity.py --models $m --workers $WORKERS --resume \
      --output $RES/promptsens_${m}.json   > $LOG/promptsens_${m}.log 2>&1
  python3 $CODE/batches/run_prompt_sensitivity.py --models $m --workers $WORKERS --resume --conditions V0-Original \
      --output $RES/replication_${m}.json  > $LOG/replication_${m}.log 2>&1
  python3 $CODE/batches/run_druglevel_evidence_ablation.py --models $m --workers $WORKERS --resume \
      --output $RES/dlevidence_${m}.json   > $LOG/dlevidence_${m}.log 2>&1
  python3 $CODE/batches/run_c1_c4_experiment.py --cases ext --models $m --workers $WORKERS --resume \
      --output $RES/ext_${m}.json          > $LOG/ext_${m}.log 2>&1
}

july_one() {
  local m=$1
  python3 $CODE/batches/run_druglevel_prompt_ablation.py --models $m --workers $WORKERS --resume \
      --output $RES/dlprompt_${m}.json     > $LOG/dlprompt_${m}.log 2>&1
}

pipeline() {
  local m=$1
  if [[ $WHAT == all || $WHAT == main ]]; then main_one $m; fi
  if [[ $WHAT == all || $WHAT == batches ]]; then
    july_one $m
    if [[ " ${NEW[@]} " == *" $m "* ]]; then batches_one $m; fi
  fi
  echo "[$(date -u +%FT%TZ)] $m pipeline finished" >> $LOG/run_all.log
}

echo "[$(date -u +%FT%TZ)] start WHAT=$WHAT WORKERS=$WORKERS" >> $LOG/run_all.log
python3 $CODE/probe_models.py > $LOG/probe_start.log 2>&1
for m in $ALL; do pipeline $m & done
wait
python3 $CODE/probe_models.py > $LOG/probe_end.log 2>&1
echo "[$(date -u +%FT%TZ)] all pipelines finished" >> $LOG/run_all.log
