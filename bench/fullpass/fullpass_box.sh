# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# The full pass on the box (FULLPASS-PREREG.md, "Order on the box"). bench/tc1/tc1_run.sh sources this file under TC1_POS85_BODY and calls:
#   body_floor   after amendment 85's card checks and before any install
#   body_run     after both installs are proven, in the place of amendment 85's arms
#   body_read    in the place of its reducer
# Pins, card checks, installs and proofs are amendment 85's own code. From tc1_run.sh: say, finish, fetch, left, vram_start, vram_stop, W, PHYS, PY_UNS.

FP_MODEL=Qwen/Qwen3-30B-A3B; FP_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
FP_DATA=Team-ACE/ToolACE; FP_DATA_REV=6bda777c88d21e5a204703c1ee45597a8fa4f734
FP=$W/fullpass; FP_KIT=$W/fullpass-kit; FP_DATA_DIR=${FP_DATA_DIR:-/root/fullpass-data}            # the data file and the rows made from it stay on the box
FP_HOME=${FP_HOME:-/root}; FP_TMP=${TMPDIR:-/tmp}
FP_SNAP=$FP_HOME/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B/snapshots/$FP_REV
# Seconds. FP_TRAIN_S is what a training is counted with before it runs; it is stopped only when going on would cost the passes after it. Amendment 85's
# steps took 2.0 s (Unsloth) and 2.5 s (e4b) on rows half as long. At 4 s for each of the 375, 600 s are left for loading, saving and our checks.
FP_FETCH_S=5400; FP_FIRST_S=1500; FP_TRAIN_S=${FP_TRAIN_S:-2100}; FP_LOADER_S=${FP_LOADER_S:-600}; FP_IDLE_S=${FP_IDLE_S:-180}; FP_CHECK_S=120; FP_COMPILE_S=${FP_COMPILE_S:-600}; FP_GRAD_S=900; FP_LOAD_S=300; FP_AFTER_S=900
FP_ONE_S=$(( FP_IDLE_S + FP_CHECK_S + FP_TRAIN_S )); FP_LATER_S=$(( 2 * FP_LOADER_S + FP_LOAD_S ))      # one training with its idle and checks; what follows both but for the passes

fp_stop(){ say "the full pass stops: $*"; echo "FULLPASS_STOPPED $*" >> summary.txt; return 1; }
# fp NAME SECONDS PROGRAM [ARG ...]: one process in the arms' own environment, under an alarm. FP_CWD is its folder: Unsloth writes one there
fp(){ local name=$1 cap=$2 prog=$3 rc; shift 3
  ( cd "${FP_CWD:-$FP}" && env OMP_NUM_THREADS=$PHYS HF_HUB_OFFLINE=1 UNSLOTH_ENABLE_LOGGING=1 PYTHONPATH=$FP_KIT ${FP_ENV:-} \
      perl -e 'alarm shift @ARGV; exec @ARGV' "$cap" $PY_UNS -u $FP_KIT/bench/fullpass/$prog "$@" ) > logs/fullpass_$name.log 2>&1; rc=$?
  echo "FULLPASS $name rc=$rc $(tail -1 logs/fullpass_$name.log | cut -c1-300)" | tee -a summary.txt; return $rc; }
fp_clock(){ python3 -c "import sys, time; print(time.monotonic() + float(sys.argv[1]))" "${1:-0}"; }
fp_left(){ echo $(( $(left) - FP_AFTER_S )); }                       # the last pass ends before the receipts have to leave
fp_passes(){ python3 -c 'import json, math, sys; print(math.ceil(json.load(open(sys.argv[1]))["need_s"]["passes"]))' $FP/first.json; }      # all passes at the speed of the first batch

body_floor(){
  mkdir -p $FP $FP_KIT "$FP_DATA_DIR" && tar xzf $W/fullpass_kit.tgz -C $FP_KIT || { say "BOX REFUSED: the kit does not unpack"; finish 78; }
  python3 $FP_KIT/bench/fullpass/fullpass_files.py memory > $FP/memory.json 2> logs/fullpass_memory.log \
    || { say "BOX REFUSED: too little memory: $(cat $FP/memory.json) (host floor)"; echo "BOX_REFUSED memory $(cat $FP/memory.json)" >> summary.txt; finish 18; }
  echo "FULLPASS memory $(cat $FP/memory.json)" | tee -a summary.txt; }

fp_data(){
  perl -e 'alarm 900; exec @ARGV' $PY_UNS - $FP_DATA $FP_DATA_REV "$FP_DATA_DIR" > logs/fullpass_data.log 2>&1 <<'PY' || return 1
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], "data.json", repo_type="dataset", revision=sys.argv[2], local_dir=sys.argv[3]))
PY
  fp rows 900 fullpass_set.py build "$FP_DATA_DIR" $FP_SNAP --out "$FP_DATA_DIR/made.json" || return 1
  $PY_UNS -c 'import json, sys; json.dump(json.load(open(sys.argv[1]))["train"], open(sys.argv[2], "w"))' "$FP_DATA_DIR/made.json" "$FP_DATA_DIR/rows.json"; }

# Every Python file of the shared libraries is compiled before either clock. e4b has loaded and answered once before its training and Unsloth has not,
# so without this only Unsloth's clock would hold the compiling. Files that no Python 3 reads are left out, and that ends nothing. Running out of time does.
fp_compile(){ local where rc
  where=$($PY_UNS -c 'import sysconfig; p = sysconfig.get_paths(); print(p["purelib"], p["stdlib"])') || return 1
  perl -e 'alarm shift @ARGV; exec @ARGV' $FP_COMPILE_S $PY_UNS -m compileall -q -j $PHYS $where $FP_KIT > logs/fullpass_compile.log 2>&1; rc=$?
  [ $rc = 0 ] || [ $rc = 1 ] || { echo "FULLPASS compileall rc=$rc" | tee -a summary.txt; return 1; }                  # 1: at least one file was not compiled
  $PY_UNS $FP_KIT/bench/fullpass/fullpass_files.py compiled $where $FP_KIT > $FP/compiled.json 2>> logs/fullpass_compile.log; rc=$?
  echo "FULLPASS compiled $(cat $FP/compiled.json)" | tee -a summary.txt; return $rc; }

fp_empty_caches(){ rm -rf "$FP_HOME/.triton" "$FP_HOME/.nv" "$FP_HOME/.cache/unsloth" "$FP_HOME/.cache/gnf4-native" "$FP_TMP"/torchinductor_*; }     # each library's own default places

# fp_train SIDE LATER (the seconds that everything after it needs): import once, idle while the files are read, empty the kernel caches, check that the files are there, then start the clock
fp_train(){ local side=$1 later=$2 sampler rc began packages room
  room=$(( $(fp_left) - later - FP_IDLE_S - FP_CHECK_S )); echo "FULLPASS room for $side: $room s, counted with $FP_TRAIN_S s" | tee -a summary.txt
  [ $room -ge $FP_TRAIN_S ] || { say "no room to train $side"; return 1; }
  FP_CWD=$FP fp import-$side 600 fullpass_train.py $side --import-only || return 1
  packages=$($PY_UNS -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') || return 1
  packages="$packages ${PYTHONPYCACHEPREFIX:-}"; began=$(date +%s)
  python3 $FP_KIT/bench/fullpass/fullpass_files.py warm $FP_SNAP $packages > $FP/warm-$side.json 2>> logs/fullpass_files.log
  while [ $(( $(date +%s) - began )) -le $FP_IDLE_S ]; do sleep 1; done             # date counts whole seconds, so one more makes them full
  fp_empty_caches; mkdir -p $FP/cwd-$side
  python3 $FP_KIT/bench/fullpass/fullpass_files.py check $FP_SNAP $packages > $FP/files-$side.json 2>> logs/fullpass_files.log; rc=$?
  echo "FULLPASS files-$side $(cat $FP/files-$side.json) | card $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader 2>/dev/null)" | tee -a summary.txt
  [ $rc = 0 ] || return 1
  sampler=$(vram_start train-$side)
  FP_CWD=$FP/cwd-$side FP_ENV="FULLPASS_STARTED=$(fp_clock)" fp train-$side $room fullpass_train.py $side --rows "$FP_DATA_DIR/rows.json" --out $FP; rc=$?
  vram_stop $sampler; return $rc; }

fp_answer(){ local name=$1 cap=$2; shift 2
  fp $name $cap fullpass_answer.py "$@" --made "$FP_DATA_DIR/made.json" --tokenizer $FP_SNAP --adapters $FP/adapters --out $FP --deadline "$(fp_clock $(fp_left))"; }

fp_stage(){
  fetch fullpass $FP_MODEL $FP_REV $FP_FETCH_S || { FETCH_FAILED_N=$((FETCH_FAILED_N + 1)); fp_stop "the model was not staged: ${FETCH_REASON:-}"; return 1; }
  FETCH_OK_N=$((FETCH_OK_N + 1))
  fp_data || { fp_stop "the rows were not made as frozen"; return 1; }; }

# fp_look NAME SIDE SECONDS PROGRAM [ARG ...]: a look at a side's first gradients, in a folder of its own. The box that reads the bars runs it too (fullpass_bar_box.sh)
fp_look(){ local name=$1 side=$2 cap=$3; shift 3
  mkdir -p $FP/cwd-$name
  FP_CWD=$FP/cwd-$name FP_ENV=$([ $side = e4b ] && echo CUBLAS_WORKSPACE_CONFIG=:4096:8) fp $name $cap "$@" --rows "$FP_DATA_DIR/rows.json"; }

body_run(){ local side rc passes
  fp_stage || return 1
  fp_compile || { fp_stop "the packages were not compiled, or not within $FP_COMPILE_S s"; return 1; }
  for side in e4b unsloth; do                                       # before anything is timed, and before anything is paid for that a wrong gradient would waste
    fp_look gradients-$side $side $FP_GRAD_S fullpass_train.py $side --gradients --out $FP || { fp_stop "the first gradients of $side do not hold"; return 1; }
  done
  fp_answer first $FP_FIRST_S first --rest $(( 2 * FP_ONE_S + FP_LATER_S )); rc=$?
  [ $rc = 0 ] || { [ $rc = 3 ] && fp_stop "the rest does not fit the time left" || fp_stop "the first batch gave no speed"; return 1; }
  passes=$(fp_passes) || { fp_stop "the first batch gave no speed"; return 1; }
  fp_train e4b $(( FP_ONE_S + FP_LATER_S + passes )) || { fp_stop "e4b did not train to the end"; return 1; }
  fp_train unsloth $(( FP_LATER_S + passes )) || { fp_stop "Unsloth did not train to the end"; return 1; }
  for side in e4b unsloth; do
    fp_answer own-$side $FP_LOADER_S own $side; rc=$?
    [ -s $FP/own-$side.json ] || printf '{"library": "%s", "pass": null, "loss": null, "loaded": null, "error": "%s", "seconds": %s}\n' $side "$([ $rc = 142 ] && echo "it did not finish in 10 minutes" || echo "its process ended with $rc and left nothing")" $FP_LOADER_S > $FP/own-$side.json
  done
  fp_answer all $(( $(fp_left) + 60 )) all || { fp_stop "not all passes ran"; return 1; }
  return 0; }

body_read(){ PYTHONPATH=$FP_KIT $PY_UNS $FP_KIT/bench/fullpass/fullpass_read.py $W --made "$FP_DATA_DIR/made.json" --out $FP > RESULTS.txt 2>&1; grep "^FULLPASS_READING " RESULTS.txt | tee -a summary.txt; }
