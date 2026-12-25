#!/bin/bash
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# Look FIT24, box side, the second one (FIT24-LOOK-2.md): lane KBR's box script for an RTX 4090. bench/tc1/tc1_drive.sh starts it as its TC1_RUNNER, with `fit24_box.py stage` as
# TC1_EXTRA_STAGE, and waits for TC1_EXIT_CODE.<nonce> and TP_DONE.<nonce>, which every exit writes.
#   0  every check and draw ran to its own end; running out of memory is such an end
#   12 the deadline cut the draws; what ran is read
#   78 not the pinned kit   13 disk   18 card, driver, memory, CPU or clock   9 install   15 the model   29 the rows   (13 and 18 only before the install)
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export KML_WORK=/root/kml-work HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false TZ=UTC      # the work lies outside $W, which goes home at every new summary line
DRAW_S=900 NEED_GATE_S=300 NEED_DRAW_S=600 END_S=150                                         # one process's alarm, what must be left to start one, and to end the run
finish(){ kill $LOGGERS 2>/dev/null; rm -rf "$KML_WORK"; printf '%s\n' "$1" > "TC1_EXIT_CODE.$NONCE"
  [ "$1" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$1"; }
LOGGERS=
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
step check 60 0 python3 fit24_box.py check
step door 120 0 python3 fit24_box.py door
step burn 120 18 python3 card_clock_timed.py burn --floor 2400 --stock-watts 450 --seconds 20 --out draws/burn.json

# -- the install, the model and the rows ---------------------------------------------------------------------------------------------------------
command -v git > /dev/null || step git 600 9 sh -c 'apt-get update -qq && apt-get install -y -qq git'
python3 fit24_box.py pip > requirements.txt || { note "no requirements"; finish 9; }
step venv 300 9 sh -c "python3 -m venv $KML_WORK/venv && $KML_WORK/venv/bin/python -m pip install -q --no-input -U pip"
PY=$KML_WORK/venv/bin/python
step install 1200 9 "$PY" -m pip install -q --no-input --no-cache-dir --prefer-binary --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements.txt
# torch asks for Triton 3.8; lane KBR read under 3.7.1, and the card is to be the difference here, not the compiler
step triton 300 9 "$PY" -m pip install -q --no-input --no-cache-dir --no-deps "triton==$("$PY" -c 'import fit24_look; print(fit24_look.TRITON)')"
step tripwire 300 9 "$PY" fit24_box.py tripwire
"$PY" -m pip freeze > versions.txt 2>/dev/null
step model 1500 15 "$PY" fit24_box.py fetch 1380
step rows 600 29 "$PY" fit24_box.py tokens
rm -f data/alpaca_data_cleaned.json

# -- the gradient checks, then the draws, in the order of fit24_look.py. A setting that runs out of memory does not end the run -------------------------
CUT=0
for tag in $("$PY" fit24_look.py order); do
  case "$tag" in gate-*) need=$NEED_GATE_S;; *) need=$NEED_DRAW_S;; esac
  [ "$(left)" -gt "$need" ] || { CUT=1; note "CUT before $tag: $(left) s left, it needs $need"; break; }
  clock_log "draws/gpuclk-$tag.txt" & a=$!
  # the card's used memory five times a second, from outside the process; a line at a time, so that the end of the draw is not lost in a buffer
  stdbuf -oL nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 200 > "draws/used-$tag.txt" 2>/dev/null & LOGGERS="$a $!"
  s=$(( $(left) - END_S )); [ "$s" -lt "$DRAW_S" ] || s=$DRAW_S
  limit "$s" "$PY" fit24_box.py arm "$tag" > "draws/$tag.log" 2>&1; rc=$?
  kill $LOGGERS; wait $LOGGERS 2>/dev/null; LOGGERS=
  note "$("$PY" fit24_box.py after "$tag" 2>&1 | tail -1) (rc=$rc)"
done
"$PY" fit24_look.py read draws > draws/fit24_read.txt 2>&1; note "read rc=$? $(tail -1 draws/fit24_read.txt | cut -c1-400)"
[ "$CUT" = 0 ] && finish 0 || finish 12
