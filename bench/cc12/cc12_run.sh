#!/bin/bash
# CC12, BOX side (CC12-PREREG.md): install, pins, rows, the micro-batch table, the checkpoint, up to four training processes, the verdict.
# It is bench/tc1/tc1_drive.sh's TC1_RUNNER, after bench/rsm/rsm_run.sh, and keeps that driver's contract (the nonce handshake,
# summary.txt, TC1_EXIT_CODE.<nonce>, TC1_SUCCESS.<nonce>, TP_DONE.<nonce>).
# Exit codes, all ones that driver passes on: 0 the required arms were read, an out-of-memory being a reading; 9 a foreign setting, git, the
# install or a pin; 12 another card; 13 disk; 15 the fetch; 18 the host: its memory, CUDA, its link, or a card already in use; 19 the rows
# or their micro-batches; 29 a required arm was not read (the others stay in verdict.json); 130 interrupted.
set -uo pipefail
ROOT=${CC12_ROOT:-/root}; W=$ROOT/tc1; cd "$W" || exit 9              # CC12_ROOT is for tests/test_cc12_box.py
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
WORK=$ROOT/cc12-work                                                  # outside $W: the driver copies $W back
finish(){ local rc=$1; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs events "$WORK/runs"
log(){ echo "[$(date -u +%T)] $*" | tee -a summary.txt; }
stop(){ local rc=$1; shift; log "REFUSED: $*"; finish "$rc"; }
: "${E4B_SHA:?}" "${GNF4_SHA:?}" "${TC1_DEADLINE_EPOCH:?}" "${TC1_RUN_ID:?}"
left(){ echo $((TC1_DEADLINE_EPOCH - $(date +%s))); }
RESERVE=${CC12_RESERVE_S:-420}                                        # kept for the verdict and the copy back
# Every setting of the trainer comes from cc12_recipes.py; one that is already here would be another run.
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_|TRAIN_|OFFLOAD_|TR1_)|^(MODEL|SEQ|STEPS|GRAD_ACCUM|TOKEN_BUDGET|SORT_ROWS|LR|R|ALPHA|N_TRAIN|EVAL_EVERY|EVAL_TOKENS|DO_GEN|SEED|OUT|SAVE_EVERY|RESUME_FROM|QUANT_TYPE|FAST_TRAIN|LAYER_MAJOR|TRITON_INTERPRET|CUBLAS_WORKSPACE_CONFIG|PYTORCH_CUDA_ALLOC_CONF|PYTORCH_ALLOC_CONF|PYTORCH_NO_CUDA_MEMORY_CACHING|CUDA_LAUNCH_BLOCKING)$' | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || stop 9 "settings already in the environment: $BAD"
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
floor(){ python -c "import cc12_recipes as R; print(R.$1)"; }
[ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -ge "$(floor MIN_DISK_GB)" ] || stop 13 "less than $(floor MIN_DISK_GB) GB free"
ram_gib(){ # the smaller of MemTotal and the cgroup's limit (v2, else v1), GiB
  local kb lim cg=${CC12_CGROUP:-/sys/fs/cgroup}; kb=$(awk '/^MemTotal:/{print $2}' "${CC12_MEMINFO:-/proc/meminfo}" 2>/dev/null)
  lim=$(cat "$cg/memory.max" 2>/dev/null || cat "$cg/memory/memory.limit_in_bytes" 2>/dev/null || echo max)
  case "$lim" in ''|max|*[!0-9]*) ;; *) [ $((lim / 1024)) -lt "${kb:-0}" ] && kb=$((lim / 1024));; esac; echo $((${kb:-0} / 1048576)); }
[ "$(ram_gib)" -ge "$(floor MIN_RAM_GIB)" ] || stop 18 "$(ram_gib) GiB of host memory, under $(floor MIN_RAM_GIB)"
command -v git > /dev/null || stop 9 "no git: not the registered image"
[[ $TC1_RUN_ID != cc12-5070[ucm]-* && $TC1_RUN_ID != cc12-3060[cm]-* || -s cc12_steps_update.json ]] || stop 9 "cc12_steps_update.json was not staged"
box(){ local secs=$1; shift; timeout "$secs" python cc12_box.py "$@" --out "$W" --work "$WORK"; }

echo "torch==2.8.0" > constraints.txt
log "install"
timeout 1500 python -m pip install -q --no-input --prefer-binary -c constraints.txt \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" "datasets==5.2.0" accelerate safetensors sentencepiece "huggingface_hub>=0.23,<2" numpy \
  > logs/pip.log 2>&1 || { tail -5 logs/pip.log; stop 9 "the install failed"; }
box 300 pins > logs/pins.log 2>&1; rc=$?
[ "$rc" = 0 ] || { tail -3 logs/pins.log | cut -c1-900; case $rc in 9|12|18) ;; *) rc=9;; esac; stop "$rc" "the pins, the card or the host (logs/pins.log)"; }
box 900 rows > logs/rows.log 2>&1 || { tail -3 logs/rows.log | cut -c1-300; stop 15 "the rows or the tokenizer could not be fetched, or are other files"; }
box 600 plan > logs/plan.log 2>&1 || { tail -3 logs/plan.log | cut -c1-300; stop 19 "the micro-batches are not the registered ones"; }
log "fetch"
box 3600 fetch > logs/fetch.log 2>&1 || { tail -3 logs/fetch.log | cut -c1-300; stop 15 "the checkpoint could not be fetched"; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# An arm that runs out of memory is a reading: the next one runs all the same. Each may use the time that is left, less the reserve.
arm(){ local name=$1 least=$2 most; most=$(($(left) - RESERVE))
  [ "$most" -ge "$least" ] || { log "$name not started: $(left)s left"; return; }
  python cc12_box.py run "$name" --out "$W" --work "$WORK" --seconds "$most" > "logs/run_$name.log" 2>&1
  log "$name $(tail -1 "logs/run_$name.log" | cut -c1-120), $(left)s left"; }
if [[ $TC1_RUN_ID == cc12-5070u-* ]]; then                            # CC12-PREREG-AMENDMENT-1.md: this arm alone, on the newer package
arm long_auto "${CC12_LEAST_S:-600}"
elif [[ $TC1_RUN_ID == cc12-5070[cm]-* || $TC1_RUN_ID == cc12-3060[cm]-* ]]; then      # CC12-PREREG-AMENDMENT-2.md to -4.md: the same steps with E4B_CHUNKED_LM_LOSS=1
arm long_set "${CC12_LEAST_S:-600}"
else
arm default "${CC12_LEAST_S:-600}"; arm long "${CC12_LEAST_S:-600}"; arm long_auto "${CC12_LEAST_S:-600}"
arm stock "${CC12_LEAST_S:-1500}"                                     # the slowest arm, and only for a ratio: last, and only with time
fi
timeout 120 python cc12_reduce.py "$W" > verdict.json 2> logs/reduce.log || stop 29 "the reducer failed"
verdict=$(python -c "import json; d = json.load(open('verdict.json')); print(d['verdict'], *(n + '=' + a['verdict'] for n, a in d['arms'].items()))")
log "VERDICT $verdict"
case "$verdict" in READ*) finish 0;; *) finish 29;; esac
