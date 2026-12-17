#!/bin/bash
# bench/shared-basis/sb_run.sh -- lane SB, BOX side (bench/shared-basis/SHARED-BASIS-PREREG.md, Amendment 2). Started by
# bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file, sb_train.py and sb_analyze.py; the driver
# always stages tp4_alpaca.py), so it speaks tc1_drive's contract: the nonce handshake (TC1_RUN_NONCE within 30 s),
# summary.txt one line per finished process, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end -- a
# refusal writes them too. One model (Qwen3-30B-A3B, bf16 compute), one arena baked here, then Amendment 2's order: train
# Q1 (snapshots after steps 0, 100, 300, 1000); read Q1's three snapshots in the background while Q2 trains (steps 0 and
# 1000); read Q2's; merge each reading's fragments; reduce. Large files stay outside $W. Nothing here creates, destroys or
# approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
say(){ echo "[$(date -u +%FT%TZ)] sb: $*"; }
# The arena and the adapter snapshots live OUTSIDE $W: tc1_drive copies $W to the controller each time the summary
# changes (SV1's only box ended HARNESS_ERROR copying a 16 GB arena). finish removes them on every exit.
BIG=/root/sb-big; ARENA=$BIG/qwen3.nf4; SNAPDIR=$BIG/snap
finish(){ local rc=$1; rm -rf "$BIG"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
: > summary.txt; mkdir -p logs receipts frag reading data
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
# Amendment 2's pins. tc1_drive.sh fills an unset GNF4_SHA with its own default, so the box refuses any other commit itself.
GNF4_PIN=30adb1bfa76f95f9ce4a4c29734b8f36de907eca
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39     # SV1's and HTG's pin
DS_ALPACA_SHA=5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb   # tp4_alpaca.py's output, as tc1_run.sh registers it
SB_ANALYZE_SHA256=63d4904706d69a56d08ed40625aff9b4253120652130d6360e6b80c08c2033e6
SB_TRAIN_SHA256=cb017f7be97e0957fe44629e4a810311a4c242e943226b63a7d1d7a73398f315
STEPS=1000; SNAPS_Q1="0 100 300 1000"; SNAPS_Q2="0 1000"; EARLY=100; MID=300
PAIRS="0,3 6,9 12,15 18,21 24,27 30,33 36,39 42,45"; QUADS="0,3,6,9 12,15,18,21 24,27,30,33 36,39,42,45"
THREADS=$(nproc); [ "$THREADS" -gt 16 ] && THREADS=16
# budget <s>: an alarm of at most <s> seconds that still leaves 15 minutes before the launcher's deadline for the merge,
# the reducer and finish (no deadline from the driver: <s>)
budget(){ local d=${TC1_DEADLINE_EPOCH:-0} left; [ "$d" -gt 0 ] 2>/dev/null || { echo "$1"; return; }; left=$(( d - $(date +%s) - 900 )); [ "$left" -lt 60 ] && left=60; [ "$left" -lt "$1" ] && echo "$left" || echo "$1"; }
# The free-disk floor: the model (57 GB), the arena (16.3 GB), six snapshots (7.6 GB), the install and headroom. A box
# under it is refused before anything is installed (13, the launcher's host code for a disk fault).
MIN_DISK_GB=130
free_gb=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge "$MIN_DISK_GB" ] || { echo "BOX REFUSED: ${free_gb:-?} GB free on /root < $MIN_DISK_GB GB" | tee -a summary.txt; finish 13; }
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not Amendment 2's $GNF4_PIN" | tee -a summary.txt; finish 9; }
# The CPU floor: the read is about 160 single-core minutes in 24 processes, beside Q2's training and after it. A box with
# fewer usable CPUs (nproc, or a cgroup quota below it) would run into the deadline; it is refused before anything is
# installed (18, the launcher's host-floor code).
MIN_CPUS=12
cpus=$(nproc); quota=""
if [ -r /sys/fs/cgroup/cpu.max ]; then read -r q per < /sys/fs/cgroup/cpu.max; [ "$q" != max ] && [ "${per:-0}" -gt 0 ] && quota=$(( q / per )); fi
[ -n "$quota" ] && [ "$quota" -lt "$cpus" ] && cpus=$quota
[ "$cpus" -ge "$MIN_CPUS" ] || { echo "BOX REFUSED: $cpus usable CPUs < $MIN_CPUS" | tee -a summary.txt; finish 18; }
for f in sb_train.py sb_analyze.py tp4_alpaca.py; do [ -s "$f" ] || { echo "STAGE MISSING: $f" | tee -a summary.txt; finish 9; }; done
mkdir -p "$SNAPDIR"

command -v git >/dev/null 2>&1 || perl -e 'alarm 600; exec @ARGV' sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || { tail -3 logs/apt_git.log; echo "GIT INSTALL FAIL" | tee -a summary.txt; finish 9; }
say "install: gnf4 @$GNF4_SHA + e4b @$E4B_SHA, transformers 5.18.0"
perl -e 'alarm 2400; exec @ARGV' python -m pip install -q --no-input --prefer-binary \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" \
  "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors "huggingface_hub>=0.23" sentencepiece > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; echo "PIP FAIL" | tee -a summary.txt; finish 9; }
SB_ANALYZE_SHA256=$SB_ANALYZE_SHA256 SB_TRAIN_SHA256=$SB_TRAIN_SHA256 python - <<'PYT' > logs/tripwire.log 2>&1 || { cat logs/tripwire.log; echo "TRIPWIRE FAIL" | tee -a summary.txt; finish 9; }
import hashlib, importlib.metadata as md, json, os, torch
from experts4bit_qlora.engines import hybrid_train as ht
from experts4bit_qlora.engines.hot_residency import target_modules  # noqa: F401
from experts4bit_qlora.lora import ExpertsLoRA  # noqa: F401
from experts4bit_qlora.train import placement_manifest
from nvme_bake_nf4 import bake_nf4  # noqa: F401
from safetensors.torch import save_file  # noqa: F401
for name in ("enable_hybrid_train", "hybrid_train_stats", "_gather_mode"):
    assert hasattr(ht, name), f"hybrid_train has no {name}"
assert ht._gather_mode() == "rows", "Amendment 2 trains on the default gather (rows)"
for dist, want in (("experts4bit-qlora", os.environ["E4B_SHA"]), ("grouped-nf4-gemm", os.environ["GNF4_SHA"])):
    got = json.loads(md.distribution(dist).read_text("direct_url.json")).get("vcs_info", {}).get("commit_id")
    assert got == want, f"{dist}: installed {got} != pinned {want}"
for f, env in (("sb_analyze.py", "SB_ANALYZE_SHA256"), ("sb_train.py", "SB_TRAIN_SHA256")):
    got = hashlib.sha256(open(f, "rb").read()).hexdigest()
    assert got == os.environ[env], f"{f} is {got}, not Amendment 2's {os.environ[env]}"
assert torch.cuda.is_available()
assert torch.__version__ == "2.8.0+cu128", f"torch {torch.__version__} is not the image's 2.8.0+cu128"
m = placement_manifest(48, 128, 1.0)
assert len(m["tiers"]["vram"]) == 48 * 128 and not m["tiers"]["dram"] and not m["tiers"]["nvme"]
print("sb tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      md.version("transformers"), torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PYT
cat logs/tripwire.log | tee -a summary.txt
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep "Model name" | tee -a forensics.txt; echo "nproc $(nproc) usable $cpus" | tee -a forensics.txt
grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
pip freeze > versions.txt 2>/dev/null

say "dataset: tp4_alpaca.py (unsloth/alpaca-cleaned at its pinned revision and sha256)"
(cd data && perl -e 'alarm 900; exec @ARGV' python ../tp4_alpaca.py --out ds_alpaca.json) > logs/dataset.log 2>&1
ds=$(python tp4_alpaca.py --check data/ds_alpaca.json 2>/dev/null | tail -1)
if [ "$ds" != "$DS_ALPACA_SHA" ] || [ ! -s data/alpaca_data_cleaned.json ]; then
  tail -3 logs/dataset.log; echo "DATASET FAIL: ds_alpaca.json is '${ds:-missing}', not $DS_ALPACA_SHA" | tee -a summary.txt; finish 33
fi
echo "dataset OK $ds" | tee -a summary.txt

say "fetch $QWEN @$QWEN_REV"
snap=$(perl -e 'alarm 3600; exec @ARGV' python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','*.jinja']))" 2> logs/fetch_qwen3.log | tail -1)
[ -d "$snap" ] || { tail -5 logs/fetch_qwen3.log; echo "qwen3: FETCH FAILED" | tee -a summary.txt; finish 10; }
echo "qwen3: fetched $(du -shL "$snap" | cut -f1)" | tee -a summary.txt
say "bake -> $ARENA"
perl -e 'alarm 3600; exec @ARGV' python -c "from nvme_bake_nf4 import bake_nf4; bake_nf4('$snap', '$ARENA')" > logs/bake.log 2>&1
rc=$?; echo "bake rc=$rc $(du -sh "$BIG" 2>/dev/null | cut -f1) $(tail -1 logs/bake.log | cut -c1-160)" | tee -a summary.txt
[ "$rc" = 0 ] || { tail -5 logs/bake.log; finish 31; }   # 31: not a host code (13 would name a disk fault)

# train <run> <snapshot steps>: one process, one receipt, one summary line
train(){ local run=$1 at=$2
  say "train $run ($STEPS steps; snapshots after $at)"
  perl -e "alarm $(budget 3600); exec @ARGV" python sb_train.py --run "$run" --steps "$STEPS" --snap-at "$at" --snap "$snap" \
      --arena "$ARENA" --data data/alpaca_data_cleaned.json --snapdir "$SNAPDIR" --threads "$THREADS" \
      --out "receipts/train_$run.json" > "logs/train_$run.log" 2>&1
  local rc=$?; echo "train_$run rc=$rc $(tail -1 "logs/train_$run.log" | cut -c1-240)" | tee -a summary.txt; return $rc; }
# snap_of <run> <step>: the "path sha256" the run's receipt recorded for that snapshot
snap_of(){ awk -F'\t' -v s="$2" '$1 == s { print $2, $3 }' "receipts/train_$1.snaps.tsv" 2>/dev/null; }
# analyze <reading> <run> <step> <layers> <tag>: one background process reads some layers of one snapshot, single-threaded
analyze(){ local name=$1 run=$2 step=$3 layers=$4 tag=$5
  set -- $(snap_of "$run" "$step") $(snap_of "$run" 0)
  [ $# = 4 ] || { echo "an_$tag rc=97 no snapshot $run@$step in the run's receipt" | tee -a summary.txt; return 97; }
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 perl -e "alarm $(budget 10800); exec @ARGV" python sb_analyze.py run --lane qwen \
      --fixture "$name=$1" --expect "$name=$2" --init-from "$name=$3" --expect-init "$name=$4" --step "$name=$step" \
      --layers "$layers" --out "frag/$tag" > "logs/an_$tag.log" 2>&1
  local rc=$?; echo "an_$tag rc=$rc $(tail -1 "logs/an_$tag.log" | cut -c1-200)" | tee -a summary.txt; return $rc; }

train Q1 "$SNAPS_Q1" || { tail -20 logs/train_Q1.log; echo "TRAIN Q1 FAILED: nothing to read" | tee -a summary.txt; finish 34; }
for L in $PAIRS; do analyze Q1 Q1 "$STEPS" "$L" "Q1_${L//,/_}" & done
for L in $QUADS; do analyze Q1_early Q1 "$EARLY" "$L" "Q1_early_${L//,/_}" & analyze Q1_mid Q1 "$MID" "$L" "Q1_mid_${L//,/_}" & done
if train Q2 "$SNAPS_Q2"; then
  for L in $PAIRS; do analyze Q2 Q2 "$STEPS" "$L" "Q2_${L//,/_}" & done
else
  tail -20 logs/train_Q2.log; echo "TRAIN Q2 FAILED: Q1 is still read" | tee -a summary.txt
fi
wait

for name in Q1_early Q1_mid Q1 Q2; do
  frags=$(ls frag/"${name}"_[0-9]*/"$name".json 2>/dev/null)
  [ -n "$frags" ] || { echo "merge_$name rc=1 no fragments" | tee -a summary.txt; continue; }
  python sb_analyze.py merge --out reading $frags > "logs/merge_$name.log" 2>&1
  echo "merge_$name rc=$? $(tail -1 "logs/merge_$name.log" | cut -c1-200)" | tee -a summary.txt
done
python sb_analyze.py reduce --lane qwen --out reading > logs/reduce.log 2>&1; rc=$?
echo "reduce rc=$rc $(tail -1 logs/reduce.log | cut -c1-400)" | tee -a summary.txt
n=$(ls reading/Q1_early.json reading/Q1_mid.json reading/Q1.json reading/Q2.json 2>/dev/null | wc -l | tr -d ' ')
bad=$(grep -E -c '^(train_|an_|merge_)[^ ]* rc=[1-9]' summary.txt)
echo "SB done: $n of 4 readings, $bad failed processes" | tee -a summary.txt
[ "$rc" = 0 ] && [ -s reading/verdicts.json ] || finish 35
[ "$n" = 4 ] && [ "$bad" = 0 ] && finish 0 || finish 11
