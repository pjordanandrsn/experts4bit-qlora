#!/bin/bash
# RSM, BOX side (RSM-PREREG.md): install, fetch, twelve training processes, the distances, the verdict. It is bench/tc1/tc1_drive.sh's
# TC1_RUNNER, with rsm_box.py and rsm_reduce.py staged beside it, and keeps that driver's contract (the nonce handshake, summary.txt,
# TC1_EXIT_CODE.<nonce>, TC1_SUCCESS.<nonce>, TP_DONE.<nonce>).
# Exit codes, all ones that driver passes on: 0 a verdict other than VOID; 9 a foreign setting, git, the install or a pin; 12 the card;
# 13 disk; 15 the fetch; 18 CUDA; 29 VOID, or a process that did not end as registered; 130 interrupted.
set -uo pipefail
ROOT=${RSM_ROOT:-/root}; W=$ROOT/tc1; cd "$W" || exit 9               # RSM_ROOT is for tests/test_rsm_smoke.py
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
WORK=$ROOT/rsm-work                                                   # outside $W: the driver copies $W back
finish(){ local rc=$1; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs events "$WORK/runs"
log(){ echo "[$(date -u +%T)] $*" | tee -a summary.txt; }
stop(){ local rc=$1; shift; log "REFUSED: $*"; finish "$rc"; }
: "${E4B_SHA:?}" "${GNF4_SHA:?}" "${TC1_DEADLINE_EPOCH:?}"
left(){ echo $((TC1_DEADLINE_EPOCH - $(date +%s))); }
# Every setting of the trainer comes from rsm_box.py; one that is already here would be another run.
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_|TRAIN_|OFFLOAD_|TR1_)|^(MODEL|SEQ|STEPS|GRAD_ACCUM|TOKEN_BUDGET|LR|R|ALPHA|N_TRAIN|EVAL_EVERY|DO_GEN|SEED|OUT|SAVE_EVERY|RESUME_FROM|QUANT_TYPE|FAST_TRAIN|LAYER_MAJOR|CUBLAS_WORKSPACE_CONFIG|PYTORCH_CUDA_ALLOC_CONF)$' | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || stop 9 "settings already in the environment: $BAD"
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
[ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -ge 40 ] || stop 13 "less than 40 GB free"
command -v git > /dev/null || stop 9 "no git: not the registered image"
box(){ local secs=$1; shift; timeout "$secs" python rsm_box.py "$@" --out "$W" --work "$WORK"; }

echo "torch==2.8.0" > constraints.txt
timeout 1200 python -m pip install -q --no-input --prefer-binary -c constraints.txt \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" "datasets==5.2.0" accelerate safetensors sentencepiece "huggingface_hub>=0.23,<2" numpy \
  > logs/pip.log 2>&1 || { tail -5 logs/pip.log; stop 9 "the install failed"; }
box 300 pins > logs/pins.log 2>&1; rc=$?
[ "$rc" = 0 ] || { tail -3 logs/pins.log | cut -c1-900; case $rc in 9|12|18) ;; *) rc=9;; esac; stop "$rc" "the pins, the card or CUDA (logs/pins.log)"; }
log "fetch"
box 1500 fetch > logs/fetch.log 2>&1 || { tail -3 logs/fetch.log | cut -c1-300; stop 15 "the fetch failed, or gave another file"; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# proc NAME WANTED-CODE [VAR=VALUE]: one training process; its exit code is evidence. It may not use the last 7 minutes: they are for the
# distances and the verdict, so that a slow later process cannot cost the reading of those before it.
proc(){ local name=$1 want=$2 t0 rc most; shift 2; t0=$(date +%s); most=$(($(left) - 420)); [ "$most" -le 600 ] || most=600
  [ "$most" -ge 30 ] || { log "$name not started: $(left)s left"; return 1; }
  timeout "$most" env "$@" python rsm_box.py arm "$name" --out "$W" --work "$WORK" > "logs/$name.log" 2>&1; rc=$?
  printf '{"name": "%s", "rc": %d, "seconds": %d}\n' "$name" "$rc" $(($(date +%s) - t0)) >> processes.jsonl
  log "$name rc=$rc in $(($(date +%s) - t0))s, $(left)s left"
  [ "$rc" = "$want" ] || { tail -4 "logs/$name.log" | cut -c1-400; return 1; }; }
stock(){ proc W1 0 && proc W2 0 && proc A1 137 && proc REFUSE 1 && box 120 keep > logs/keep.log 2>&1 && proc A2 0 && proc X 0 && proc B1 137 && proc B2 0; }
det(){ local c=CUBLAS_WORKSPACE_CONFIG=:4096:8; proc D1 0 $c && proc D2 0 $c && proc E1 137 $c && proc E2 0 $c; }
if stock; then
  if [ "$(left)" -ge 900 ]; then det || log "the deterministic runs did not finish"; else log "too little time left for the deterministic runs"; fi
  box 300 measure > logs/measure.log 2>&1 || log "the distances were not measured"
else
  log "a run did not end as registered"
fi
timeout 120 python rsm_reduce.py "$W" > verdict.json 2> logs/reduce.log || stop 29 "the reducer failed"
verdict=$(python -c "import json; d = json.load(open('verdict.json')); print(d['verdict'], d.get('stock', {}).get('read'), d.get('det', {}).get('read'))")
log "VERDICT $verdict"
case "$verdict" in ""|VOID*) finish 29;; *) finish 0;; esac
