#!/bin/bash
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# Lane VSQ, box side (VSQ-PREREG.md). bench/tc1/tc1_drive.sh starts it as its TC1_RUNNER, with `vsq_box.py stage` as TC1_EXTRA_STAGE and the part of the
# plan in TC1_FAMILIES, and waits for TC1_EXIT_CODE.<nonce> and TP_DONE.<nonce>, which every exit writes.
#   0  the part is done (for the pilot: whether or not the task serves)
#   12 the deadline came first; what is there is scored
#   21 the pilot ended early: this machine is too slow for the price   22 the pilot ended early: the untrained model leaves no room
#   23 a training was not what the plan says   1 a process broke twice
#   78 not the pinned kit   13 disk   18 card, driver, memory or CPU   9 install   15 the model   29 the items   32 the scoring
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export KML_WORK=/root/vsq-work HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false      # outside $W, which goes home at every new summary line
finish(){ rm -rf "$KML_WORK"; printf '%s\n' "$1" > "TC1_EXIT_CODE.$NONCE"
  [ "$1" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$1"; }
trap 'finish 130' INT TERM
note(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a summary.txt; }
limit(){ local s=$1; shift; perl -e 'alarm shift; exec @ARGV' "$s" "$@"; }
# step NAME SECONDS CODE command...: the last line it wrote goes to the summary; a failure ends the run, with its own code when CODE is 0
step(){ local name=$1 s=$2 code=$3 rc; shift 3; limit "$s" "$@" > "logs/$name.log" 2>&1; rc=$?
  note "$name rc=$rc $(tail -1 "logs/$name.log" | cut -c1-600)"
  [ "$rc" = 0 ] && return; [ "$code" = 0 ] || rc=$code; finish "$rc"; }
: > summary.txt; mkdir -p logs draws run "$KML_WORK"
[[ "${TC1_DEADLINE_EPOCH:-}" =~ ^[0-9]+$ ]] || { note "no deadline"; finish 78; }

# -- the kit and the box, before anything is installed or fetched --------------------------------------------------------------------------------
step check 60 0 python3 vsq_box.py check
step door 120 0 python3 vsq_box.py door

# -- the install, the items (a few MB, so a wrong one ends the run before the model comes), the model ---------------------------------------------
command -v git > /dev/null || step git 600 9 sh -c 'apt-get update -qq && apt-get install -y -qq git'
python3 vsq_box.py pip > requirements.txt || { note "no requirements"; finish 9; }
step venv 300 9 sh -c "python3 -m venv $KML_WORK/venv && $KML_WORK/venv/bin/python -m pip install -q --no-input -U pip"
PY=$KML_WORK/venv/bin/python
step install 1800 9 "$PY" -m pip install -q --no-input --no-cache-dir --prefer-binary --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements.txt
# torch asks for Triton 3.8, under which neither package binds its own launches yet; nothing here compiles through torch, so 3.7 goes over it
step triton 300 9 "$PY" -m pip install -q --no-input --no-cache-dir --no-deps "triton==$("$PY" -c 'import vsq_reduce; print(vsq_reduce.TRITON)')"
step tripwire 300 9 "$PY" vsq_box.py tripwire
"$PY" -m pip freeze > versions.txt 2>/dev/null
step items 300 29 "$PY" vsq_box.py items "$KML_WORK/items"
step model 2520 15 "$PY" vsq_box.py fetch 2400

# -- the measurement: vsq_run.py keeps to the deadline, and says each process's last line -----------------------------------------------------------
"$PY" vsq_box.py argv "$KML_WORK" > argv.txt || { note "no command: $(cat argv.txt)"; finish 78; }
mapfile -t ARGV < argv.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PY" -u "${ARGV[@]}" 2>&1 | while IFS= read -r line; do note "$line"; done
rc=${PIPESTATUS[0]}
if [ "${TC1_FAMILIES%%:*}" = pairs ]; then
  "$PY" vsq_reduce.py "$KML_WORK/items/items.json" run > run/vsq_verdict.json 2> logs/score.log || { note "score: $(tail -1 logs/score.log)"; [ "$rc" = 0 ] && rc=32; }
  note "$("$PY" -c 'import json; d = json.load(open("run/vsq_verdict.json")); print("VSQ", d["verdict"], d["done"], "pairs.", d["sentence"])' 2>&1 | tail -1)"
fi
finish "$rc"
