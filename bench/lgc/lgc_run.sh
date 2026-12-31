#!/bin/bash
# LGC, BOX side (LGC-PREREG.md): the reader's install, pins, rows, the checkpoint, the screen of hand-set ways, the automatic run and the finalist
# in full, the adapter's scores, the verdict, with two short runs before it that have to start over; or, on the extra box, its three runs. It is bench/tc1/tc1_drive.sh's TC1_RUNNER and keeps that driver's contract (the nonce handshake,
# summary.txt, TC1_EXIT_CODE.<nonce>, TC1_SUCCESS.<nonce>, TP_DONE.<nonce>).
# Exit codes, all ones that driver passes on: 0 every bar has an answer, a failed one included; 9 a foreign setting, a staged file or the install;
# 12 another card; 13 disk; 15 the fetch, the rows or their tokens; 18 the host: its memory, its link, no count of the processes it ended, or a card already in use; 29 a bar without an answer
# (the others stay in verdict.json); 130 interrupted.
set -uo pipefail
ROOT=${LGC_ROOT:-/root}; W=$ROOT/tc1; cd "$W" || exit 9               # LGC_ROOT and the other LGC_ settings are for tests/test_lgc_box.py
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
WORK=$ROOT/lgc-work                                                   # outside $W: the driver copies $W back
finish(){ local rc=$1; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs wheels "$WORK/adapters"
log(){ echo "[$(date -u +%T)] $*" | tee -a summary.txt; }
stop(){ local rc=$1; shift; log "REFUSED: $*"; finish "$rc"; }
: "${TC1_DEADLINE_EPOCH:?}" "${TC1_RUN_ID:?}"
left(){ echo $((TC1_DEADLINE_EPOCH - $(date +%s))); }
RESERVE=${LGC_RESERVE_S:-420}                                         # kept for the verdict and the copy back
# The runs are a reader's: no setting of the three packages may come from outside.
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_|TRAIN_|OFFLOAD_|LOGGETTA_|PIP_|PYTORCH_|CUDA_|BNB_|CC$)' | grep -vE '^(E4B_SHA|GNF4_SHA|CUDA_VERSION|PYTORCH_VERSION|PIP_ROOT_USER_ACTION)$' | tr '\n' ' ')
[ -z "$BAD" ] || stop 9 "settings already in the environment: $BAD"
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
floor(){ python3 -c "import lgc_plan as P; print(P.$1)"; }
[ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -ge "$(floor MIN_DISK_GB)" ] || stop 13 "less than $(floor MIN_DISK_GB) GB free"
HOST=$(floor "box('$TC1_RUN_ID')[1]") && GROUPS_OF_CARD=$(floor "box('$TC1_RUN_ID')[0][3]" | tr -dc 'a-z ') && OVER=$(floor "start_over('$TC1_RUN_ID')") || stop 9 "$TC1_RUN_ID is not one of this lane's run ids"
# Every step with a limit is held to it by lgc_within.py: its code is then 124, and one that no kill ends is left behind and named.
within(){ python3 lgc_within.py "$@"; }
# A step that could not be ended may still hold the card: what it left is evidence, and nothing more is started on it. Before the first download the box ends.
stuck(){ [ -n "$(find runs -name stuck.json 2>/dev/null)" ] || return 1; log "$1 not started: a step before it could not be ended"; }
held(){ stuck "the rest" && stop 18 "the card may still be held"; }
within 30 driver nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0 > driver.txt 2>/dev/null; held
WHY=$(python3 -c "import sys, lgc_plan as P; print(P.driver_refused(sys.argv[1]))" "$(cat driver.txt)") || WHY="no driver check"
[ -z "$WHY" ] || stop 18 "$WHY"
WHY=$(python3 -c "import lgc_box as B; print('' if B.system_kills() is not None else 'this host shows no count of the processes that the system ended for want of memory')") || WHY="no look at the system's count"
[ -z "$WHY" ] || stop 18 "$WHY"                                        # the memory bar would have no answer
WHY=$(within 60 shown python3 -c "import lgc_box as B; print(B.unseen())" 2>/dev/null) || WHY="no look at what the driver shows of a process"; held
[ -z "$WHY" ] || stop 18 "$WHY"                                        # every run would train and end unchecked
mv ./*.whl wheels/ 2>/dev/null; [ "$(ls wheels | wc -l)" -eq 3 ] || stop 9 "not the three candidate wheels"

# A reader's first run on this machine: a new environment, the driver's torch, the package, ten steps of a small model.
SPEC=loggetta==$(floor "CANDIDATES['loggetta']['version']")
python3 -c "import lgc_plan as P; print(*(f'{n}=={v}' for n, v in P.PACKAGES.items()), sep='\n')" > constraints.txt || stop 9 "no versions to hold the tokenizer at"
first(){ PIP_FIND_LINKS="$W/wheels" PIP_CONSTRAINT="$W/constraints.txt" PACKAGE_SPEC=$SPEC PYTHON=python3 within 2700 "$1" bash first_run.sh "$WORK/$1" > "logs/$1.log" 2>&1; local rc=$?
  mkdir -p "$1"; cp "$WORK/$1"/{first_run.json,plan.json,plan.txt,inspect.txt,execute.txt} "$1/" 2>/dev/null; log "$1: code $rc, $(left)s left"; return $rc; }
if [ "$HOST" = 2 ]; then                                              # this host's image has no C compiler: refused by name, before any fetch
  first first-refused; held
  rm -rf "$WORK/first-refused"
  within 600 compiler bash -c 'apt-get update -q && apt-get install -yq gcc libc6-dev' > logs/compiler.log 2>&1 || stop 9 "no compiler could be installed"
fi
first first; rc=$?; held
[ "$rc" = 0 ] || stop 9 "the reader's install or its first run failed (first/first_run.json)"
PY=$WORK/first/venv/bin/python
box(){ local secs=$1; shift; within "$secs" "$1${2:+-$2}" "$PY" lgc_box.py "$@" --out "$W" --work "$WORK"; }
box 300 pins > logs/pins.log 2>&1; rc=$?; held
[ "$rc" = 0 ] || { tail -3 logs/pins.log | cut -c1-900; case $rc in 9|12|18) ;; *) rc=9;; esac; stop "$rc" "the install, the card or the host (logs/pins.log)"; }
box 900 optimizer > logs/optimizer.log 2>&1; log "the optimizer's own test: code $?"; held     # reported, whatever it says
box 900 rows > logs/rows.log 2>&1 || { tail -3 logs/rows.log | cut -c1-300; stop 15 "the rows could not be fetched, or are other rows or tokens than the frozen ones"; }
log "fetch"
box 5400 fetch > logs/fetch.log 2>&1 || { tail -3 logs/fetch.log | cut -c1-300; stop 15 "the checkpoint could not be fetched, or has moved on"; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# From here on a failure is a reading: the next step runs all the same, with the time that is left less the reserve.
spare(){ echo $(($(left) - RESERVE)); }
LEAST=${LGC_LEAST_S:-900}
screen(){ stuck "screen $1" && return
  [ "$(spare)" -ge "$LEAST" ] || { log "screen $1 not started: $(left)s left"; return; }
  box "$(spare)" screen "$1" > "logs/screen-$1.log" 2>&1; log "screen $1: code $?, $(left)s left"; }
# A full run starts only when the time left holds it by the screen's own times, beside what is kept for the steps after it, and it cannot use up that part.
SCORE=${LGC_SCORE_S:-600}; NEEDS=$LEAST; ENDING=120                    # ENDING: a run that is stopped ends a little late, and is written down
full(){ stuck "$1" && return
  local kept=$2 most; most=$(($(spare) - kept))
  [ "$1" = automatic ] || [ -s finalist.json ] || { log "no finalist"; return; }
  [ "$most" -ge "$NEEDS" ] || { log "$1 not started: $(left)s left, $NEEDS needed, $kept kept for what follows"; return; }
  "$PY" lgc_box.py timed "$1" --seconds "$most" --out "$W" --work "$WORK" > "logs/$1.log" 2>&1; log "$1: $(tail -1 "logs/$1.log" | cut -c1-200), $(left)s left"; }
score(){ stuck "the adapter's score" && return
  [ "$(spare)" -ge "${LGC_LEAST_SCORE_S:-300}" ] || { log "the adapter not scored: $(left)s left"; return; }
  box "$(spare)" score "$1" > logs/score.log 2>&1; log "score $1: code $?, $(left)s left"; }
calls(){ stuck "the tool calls" && return
  local most; most=$(spare); [ "$most" -ge "$LEAST" ] || { log "no tool calls: $(left)s left"; return; }
  [ "$most" -le "${LGC_CALLS_S:-3600}" ] || most=${LGC_CALLS_S:-3600}
  box "$most" calls automatic --seconds "$((most * 9 / 10))" > logs/calls.log 2>&1; log "tool calls: code $?, $(left)s left"; }
extra(){ stuck "$1" && return                                          # its second argument: seconds it may take at most
  local most; most=$(spare); [ "$most" -ge "$LEAST" ] || { log "$1 not started: $(left)s left"; return; }
  [ "$most" -le "${2:-$most}" ] || most=$2
  "$PY" lgc_extra.py "$1" --run-id "$TC1_RUN_ID" --seconds "$most" --out "$W" --work "$WORK" > "logs/$1.log" 2>&1; log "$1: $(tail -1 "logs/$1.log" | cut -c1-200), $(left)s left"; }
if [ "$HOST" = x ]; then extra killed; score killed; extra cut; extra tight
else
  for g in $GROUPS_OF_CARD; do [ "$g" = attention ] || screen "$g"; done
  box 900 finalist > logs/finalist.log 2>&1; log "finalist: $(tail -1 logs/finalist.log | cut -c1-200)"
  n=$(box 60 needs); [ "${n:-0}" -gt 0 ] || log "no time for a full run from the screen: one starts when $NEEDS s are left for it"
  [ "${n:-0}" -le "$NEEDS" ] || NEEDS=$n
  if [ "$HOST" = 1 ]; then full automatic "$SCORE"; score automatic; full finalist 0; else full finalist $((NEEDS + SCORE + ENDING)); full automatic "$SCORE"; score automatic; fi
  for x in $OVER; do extra "$x" 1800; done
  calls                                                               # read by no bar: last, and only with time
  case " $GROUPS_OF_CARD " in *" attention "*) screen attention;; esac
fi
python3 lgc_reduce.py "$W" > verdict.json 2> logs/reduce.log || stop 29 "the reducer failed"
verdict=$(python3 -c "import json; d = json.load(open('verdict.json')); print(d['verdict'], d.get('why', ''), *(n + '=' + b['verdict'] for n, b in d.get('bars', {}).items()), *(f'looks_wrong={len(d[k])}' for k in ('looks_wrong',) if k in d))")
log "VERDICT $verdict"
case "$verdict" in READ*) finish 0;; *) finish 29;; esac
