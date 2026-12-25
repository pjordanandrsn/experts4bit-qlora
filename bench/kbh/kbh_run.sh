#!/bin/bash
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# Kit KBH, box side (KBH-LOOK.md): lane KBL's box script with this kit's names. bench/tc1/tc1_drive.sh starts it as its TC1_RUNNER, with
# `kbh_box.py stage` as TC1_EXTRA_STAGE, and
# waits for TC1_EXIT_CODE.<nonce> and TP_DONE.<nonce>, which every exit writes.
#   0  the draws are done, or the plan ended them early (a clock that fails twice at the start, a first draw that is no reading)
#   12 the deadline cut the draws; what ran is scored
#   78 not the pinned kit   13 disk   18 card, driver, memory, CPU or clock   9 install   15 the model   29 the rows   32 the scoring
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export KML_WORK=/root/kml-work HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false      # outside $W, which goes home at every new summary line
DRAW_S=700 NEED_S=480 END_S=100 GUEST_S=370                                          # a draw's alarm, what must be left to start one, to end the run, and for the guest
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
step check 60 0 python3 kbh_box.py check
step door 120 0 python3 kbh_box.py door
step burn 120 18 python3 card_clock_timed.py burn --floor 2700 --stock-watts 575 --seconds 20 --out draws/burn.json

# -- the install, the model and the rows ---------------------------------------------------------------------------------------------------------
command -v git > /dev/null || step git 600 9 sh -c 'apt-get update -qq && apt-get install -y -qq git'
python3 kbh_box.py pip > requirements.txt || { note "no requirements"; finish 9; }
step venv 300 9 sh -c "python3 -m venv $KML_WORK/venv && $KML_WORK/venv/bin/python -m pip install -q --no-input -U pip"
PY=$KML_WORK/venv/bin/python
step install 1800 9 "$PY" -m pip install -q --no-input --no-cache-dir --prefer-binary --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements.txt
# torch asks for Triton 3.8, under which neither package binds its own launches yet; nothing here compiles through torch, so 3.7 goes over it
step triton 300 9 "$PY" -m pip install -q --no-input --no-cache-dir --no-deps "triton==$("$PY" -c 'import kbh_reduce; print(kbh_reduce.TRITON)')"
step tripwire 300 9 "$PY" kbh_box.py tripwire
step card-tests 600 9 "$PY" kbh_box.py card-tests
"$PY" -m pip freeze > versions.txt 2>/dev/null
step model 2520 15 "$PY" kbh_box.py fetch 2400
step rows 900 29 "$PY" kbh_box.py tokens
rm -f data/alpaca_data_cleaned.json

# -- the gradient checks, then the draws: kbh_reduce.py names each one, and by a rule of its plan what arm A is made of ------------------------------
CUT=0
while :; do
  [ "$(left)" -gt "$NEED_S" ] || { CUT=1; note "CUT: $(left) s left, a draw needs $NEED_S"; break; }
  tag=$("$PY" kbh_reduce.py next draws --left $(( $(left) - END_S ))) || { note "no next draw: $tag"; finish 32; }
  case "$tag" in DONE|STOP) note "draws: $tag"; break;; esac
  clock_log "draws/gpuclk-$tag.txt" & LOGGER=$!
  s=$(( $(left) - END_S )); [ "$s" -lt "$DRAW_S" ] || s=$DRAW_S
  limit "$s" "$PY" kbh_box.py arm "$tag" > "draws/$tag.log" 2>&1; rc=$?
  kill "$LOGGER"; wait "$LOGGER" 2>/dev/null; LOGGER=
  note "$("$PY" kbh_box.py after "$tag" 2>&1 | tail -1) (rc=$rc)"
done
step score 120 32 "$PY" kbh_reduce.py score draws
note "the look is written: $("$PY" kbh_box.py sha draws/kbh_look.json)"

# -- a guest: the kernels' own untimed checks of two later changes. The look is finished, and nothing of the guest reaches it or this run's code -------------
if [ "$(left)" -gt $((GUEST_S + 30)) ]; then
  G=$KML_WORK/guest; mkdir -p "$G/triton" "$G/tmp"
  TRITON_CACHE_DIR="$G/triton" TMPDIR="$G/tmp" PY="$PY" limit "$GUEST_S" bash gnf4_card_check_two.sh draws "$G" > logs/guest.log 2>&1      # it ends by itself after 355 s
  said=$(grep -a '^VERDICT' draws/gnf4-card-checks.txt 2>/dev/null | cut -c1-200 | tr '\n' ';'); note "guest: ${said:-NOT PASSED, no answer}"
else note "guest dropped: $(left) s left"; fi
[ "$CUT" = 0 ] && finish 0 || finish 12
