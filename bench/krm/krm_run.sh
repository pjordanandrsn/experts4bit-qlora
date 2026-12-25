#!/bin/bash
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# Lane KRM, box side (KRM-PREREG.md): lane KBR's script, whose draws have a folder for each setting here. bench/tc1/tc1_drive.sh starts it as its TC1_RUNNER, with
# `krm_box.py stage` as TC1_EXTRA_STAGE, and
# waits for TC1_EXIT_CODE.<nonce> and TP_DONE.<nonce>, which every exit writes.
#   0  the draws are done, or the plan ended them early (a gradient check that does not pass, a draw that is lost)
#   12 the deadline cut the draws; what ran is scored
#   78 not the pinned kit   13 disk   18 card, driver, memory, CPU or clock   9 install   15 the model   29 the rows   32 the scoring
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export KML_WORK=/root/kml-work HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false      # outside $W, which goes home at every new summary line
DRAW_S=900 NEED_S=480 END_S=120                                                      # a draw's alarm, what must be left to start one, and to end the run
finish(){ [ -n "${LOGGER:-}" ] && kill "$LOGGER" 2>/dev/null; rm -rf "$KML_WORK"; printf '%s\n' "$1" > "TC1_EXIT_CODE.$NONCE"
  [ "$1" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$1"; }
trap 'finish 130' INT TERM
note(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a summary.txt; }
left(){ echo $(( ${TC1_DEADLINE_EPOCH:-0} - $(date +%s) )); }
limit(){ local s=$1; shift; perl -e 'alarm shift; exec @ARGV' "$s" "$@"; }
# step NAME SECONDS CODE command...: the last line it wrote goes to the summary; a failure ends the run, with its own code when CODE is 0
step(){ local name=$1 s=$2 code=$3 rc; shift 3; limit "$s" "$@" > "logs/$name.log" 2>&1; rc=$?
  note "$name rc=$rc $(tail -1 "logs/$name.log" | cut -c1-600)"
  [ "$rc" = 0 ] && return; [ "$code" = 0 ] || rc=$code; finish "$rc"; }
clock_log(){ while :; do      # the line of tc1_run.sh, which card_clock_timed.py reads
  echo "$(date -u +%s) $(nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,clocks_event_reasons.active --format=csv,noheader,nounits 2>&1 | head -1) | $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null) | $(head -1 /proc/stat 2>/dev/null)"
  sleep 1; done > "$1" 2>/dev/null; }
: > summary.txt; mkdir -p logs draws data "$KML_WORK"
[[ "${TC1_DEADLINE_EPOCH:-}" =~ ^[0-9]+$ ]] || { note "no deadline"; finish 78; }

# -- the kit and the box, before anything is installed or fetched --------------------------------------------------------------------------------
step check 60 0 python3 krm_box.py check
step door 120 0 python3 krm_box.py door
step burn 120 18 python3 card_clock_timed.py burn --floor 2700 --stock-watts 520 --seconds 20 --out draws/burn.json

# -- the install, the model and the rows ---------------------------------------------------------------------------------------------------------
command -v git > /dev/null || step git 600 9 sh -c 'apt-get update -qq && apt-get install -y -qq git'
python3 krm_box.py pip > requirements.txt || { note "no requirements"; finish 9; }
step venv 300 9 sh -c "python3 -m venv $KML_WORK/venv && $KML_WORK/venv/bin/python -m pip install -q --no-input -U pip"
PY=$KML_WORK/venv/bin/python
step install 1800 9 "$PY" -m pip install -q --no-input --no-cache-dir --prefer-binary --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements.txt
# torch asks for Triton 3.8, under which neither package binds its own launches yet; nothing here compiles through torch, so 3.7 goes over it
step triton 300 9 "$PY" -m pip install -q --no-input --no-cache-dir --no-deps "triton==$("$PY" -c 'import krm_reduce; print(krm_reduce.kbr.TRITON)')"
step tripwire 300 9 "$PY" krm_box.py tripwire
step card-tests 600 9 "$PY" krm_box.py card-tests
"$PY" -m pip freeze > versions.txt 2>/dev/null
step model 2520 15 "$PY" krm_box.py fetch 2400
step rows 900 29 "$PY" krm_box.py tokens
rm -f data/alpaca_data_cleaned.json

# -- the gradient checks, then the draws: krm_reduce.py names each one, knowing which clocks failed and never a time ---------------------------------
CUT=0
while :; do
  [ "$(left)" -gt "$NEED_S" ] || { CUT=1; note "CUT: $(left) s left, a draw needs $NEED_S"; break; }
  tag=$("$PY" krm_reduce.py next draws) || { note "no next draw: $tag"; finish 32; }
  case "$tag" in DONE|STOP) note "draws: $tag"; break;; esac
  set=${tag%/*} name=${tag#*/}                            # the setting is the folder, and lane KBR's name the file
  clock_log "draws/$set/gpuclk-$name.txt" & LOGGER=$!
  s=$(( $(left) - END_S )); [ "$s" -lt "$DRAW_S" ] || s=$DRAW_S
  limit "$s" "$PY" krm_box.py arm "$tag" > "draws/$set/$name.log" 2>&1; rc=$?
  kill "$LOGGER"; wait "$LOGGER" 2>/dev/null; LOGGER=
  note "$("$PY" krm_box.py after "$tag" 2>&1 | tail -1) (rc=$rc)"
done
step score 120 32 "$PY" krm_reduce.py score draws
[ "$CUT" = 0 ] && finish 0 || finish 12
