#!/bin/bash
# bench/tpeak/tpeak_run.sh -- lane TPEAK, BOX side (bench/tpeak/TPEAK-PREREG.md; #2213). Started by bench/tc1/tc1_drive.sh as its
# TC1_RUNNER (TC1_EXTRA_STAGE carries this file, tpeak_census.py and tpeak_reduce.py; tc1_drive.sh always stages tc1_arm.py, whose
# allocator recorder and static census the census reuses, and bench/tp4/tp4_alpaca.py, which builds the pinned Alpaca text), so it
# speaks tc1_drive's contract: the nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt one line per finished process,
# TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end -- a refusal writes them too. One model (Qwen3-30B-A3B),
# two grouped-nf4-gemm builds side by side (the pin in the system site-packages, f0f78573 in a --target directory put first on
# PYTHONPATH for the two pre-#594 arms only), the packed rows, then the registration's nine arms in its order, one process each;
# then the reducer. Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
unset PYTORCH_CUDA_ALLOC_CONF      # the allocator's default, the library's (TPEAK-PREREG.md "The harness"); each receipt records it
say(){ echo "[$(date -u +%FT%TZ)] tpeak: $*"; }
# Everything large lives OUTSIDE $W: tc1_drive copies $W to the controller each time the summary changes. The second
# grouped-nf4-gemm install and each arm's adapters (train.py's OUT) go under /root/tpeak-work, which finish removes on every exit.
WORK=/root/tpeak-work
PRE=$WORK/gnf4-pre
finish(){ local rc=$1; rm -rf "$WORK"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
: > summary.txt; mkdir -p logs receipts data "$WORK"
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
# grouped-nf4-gemm: the registered pin (#594's merge) and the commit just before it. tc1_drive.sh fills an unset GNF4_SHA with its
# own default, so a launch that drops the variable would measure another build: refused before anything is installed (9).
GNF4_PIN=b4c44dbf2a4847ab64850830263bc6c26242347c
GNF4_PRE=f0f78573e8a8fee5ee3dcced55f00af9b65c24ac
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39     # SV1's and HTG's pin
DS_ALPACA_SHA=5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb   # tp4_alpaca.py's output, as tc1_run.sh registers it
# The free-disk floor: the model (57 GB), the installs, the adapters of one arm at a time and headroom. A box under it is refused
# before anything is installed (13, the launcher's host code for a disk fault).
MIN_DISK_GB=100
free_gb=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge "$MIN_DISK_GB" ] || { echo "BOX REFUSED: ${free_gb:-?} GB free on /root < $MIN_DISK_GB GB" | tee -a summary.txt; finish 13; }

command -v git >/dev/null 2>&1 || perl -e 'alarm 600; exec @ARGV' sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || { tail -3 logs/apt_git.log; echo "GIT INSTALL FAIL" | tee -a summary.txt; finish 9; }
say "install: gnf4 @$GNF4_SHA + e4b @$E4B_SHA, transformers 5.18.0; gnf4 @$GNF4_PRE beside it"
perl -e 'alarm 2400; exec @ARGV' python -m pip install -q --no-input --prefer-binary \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" \
  "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors "huggingface_hub>=0.23" sentencepiece > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; echo "PIP FAIL" | tee -a summary.txt; finish 9; }
perl -e 'alarm 1200; exec @ARGV' python -m pip install -q --no-input --no-deps --target "$PRE" \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_PRE" > logs/pip_pre.log 2>&1 \
  || { tail -5 logs/pip_pre.log; echo "PIP FAIL (pre-#594 build)" | tee -a summary.txt; finish 9; }
# The tripwire, once per build: the commits pip recorded, the nf4_qlora.py each interpreter imports (its git blob), and the kit.
tripwire(){ local side=$1 pp=${2:-}; PYTHONPATH=$pp python - "$side" <<'PYT'
import importlib.metadata as md, json, os, sys
import torch
import tc1_arm  # noqa: F401  (staged by tc1_drive.sh: the recorder and the static census the census reuses)
import tpeak_census as tc
side = sys.argv[1]
commit, blob = tc.GNF4[side]
got = json.loads(md.distribution("grouped-nf4-gemm").read_text("direct_url.json")).get("vcs_info", {}).get("commit_id")
assert got == commit, f"grouped-nf4-gemm ({side}): installed {got} != {commit}"
ident = tc.code_identity()
assert ident["nf4_qlora"]["git_blob"] == blob, f"nf4_qlora.py ({side}) is blob {ident['nf4_qlora']['git_blob']}, not {blob}"
e = json.loads(md.distribution("experts4bit-qlora").read_text("direct_url.json")).get("vcs_info", {}).get("commit_id")
assert e == os.environ["E4B_SHA"], f"experts4bit-qlora: installed {e} != {os.environ['E4B_SHA']}"
import experts4bit_qlora.census as cm
assert hasattr(cm, "PhaseClock"), "this e4b has no census.PhaseClock: train.py's bracket hook is missing"
assert torch.cuda.is_available()
print(f"tpeak tripwire OK ({side})", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), ident["nf4_qlora"]["path"],
      torch.__version__, md.version("transformers"), torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PYT
}
tripwire post "" > logs/tripwire_post.log 2>&1 || { cat logs/tripwire_post.log; echo "TRIPWIRE FAIL (post)" | tee -a summary.txt; finish 9; }
tripwire pre "$PRE" > logs/tripwire_pre.log 2>&1 || { cat logs/tripwire_pre.log; echo "TRIPWIRE FAIL (pre)" | tee -a summary.txt; finish 9; }
cat logs/tripwire_post.log logs/tripwire_pre.log | tee -a summary.txt
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep "Model name" | tee -a forensics.txt; grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
pip freeze > versions.txt 2>/dev/null

say "dataset alpaca (tp4_alpaca.py: unsloth/alpaca-cleaned @ pinned revision)"
(cd "$W/data" && perl -e 'alarm 900; exec @ARGV' python "$W/tp4_alpaca.py" --out "$W/data/ds_alpaca.json") > logs/dataset_alpaca.log 2>&1 \
  || { tail -3 logs/dataset_alpaca.log; echo "DATASET FAIL" | tee -a summary.txt; finish 30; }   # 30: not a host code, not TC1's 29
rm -f "$W/data/alpaca_data_cleaned.json"
GOT=$(sha256sum "$W/data/ds_alpaca.json" | cut -d' ' -f1)
[ "$GOT" = "$DS_ALPACA_SHA" ] || { echo "DATASET MISMATCH: $GOT != $DS_ALPACA_SHA" | tee -a summary.txt; finish 30; }
echo "dataset alpaca sha256=$GOT" | tee -a summary.txt

say "fetch $QWEN @$QWEN_REV"
snap=$(perl -e 'alarm 3600; exec @ARGV' python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','*.jinja']))" 2> logs/fetch_qwen3.log | tail -1)
[ -d "$snap" ] || { tail -5 logs/fetch_qwen3.log; echo "qwen3: FETCH FAILED" | tee -a summary.txt; finish 10; }
echo "qwen3: fetched $(du -shL "$snap" | cut -f1)" | tee -a summary.txt

perl -e 'alarm 900; exec @ARGV' python tpeak_census.py prepare --ds data/ds_alpaca.json --snap "$snap" --out tokens.json > logs/prepare.log 2>&1
rc=$?; echo "prepare rc=$rc $(tail -1 logs/prepare.log | cut -c1-240)" | tee -a summary.txt
[ "$rc" = 0 ] || { tail -20 logs/prepare.log; finish 31; }

# arm <name> <side>: one process, its own environment (tpeak_census.py arm_env), one summary line; the pre-#594 arms see the second
# build first on PYTHONPATH. The arm's adapters (train.py's OUT) are removed as soon as it ends.
arm(){ local name=$1 side=$2 pp=""
  [ "$side" = pre ] && pp=$PRE
  say "arm $name (grouped-nf4-gemm $side)"
  PYTHONPATH=$pp perl -e 'alarm 2400; exec @ARGV' python tpeak_census.py arm --arm "$name" --snap "$snap" --tokens tokens.json \
      --work "$WORK/out/$name" --out "receipts/$name.json" > "logs/$name.log" 2>&1
  local rc=$?; rm -rf "$WORK/out/$name"
  echo "$name rc=$rc $(grep '^TPEAK_RECEIPT' "logs/$name.log" | tail -1 | cut -c1-240)" | tee -a summary.txt; return $rc; }

arm fd8 post || { [ -s receipts/fd8.json ] || { tail -20 logs/fd8.log; echo "FIRST ARM LEFT NO RECEIPT: stopping" | tee -a summary.txt; finish 32; }; }
arm pre8 pre; arm fd32 post; arm pre32 pre; arm cd8 post; arm cl8 post; arm f32a8 post; arm keep8 post; arm ref8 post

python tpeak_reduce.py . > logs/reduce.log 2>&1; rc=$?
echo "reduce rc=$rc $(tail -1 logs/reduce.log | cut -c1-400)" | tee -a summary.txt
n=$(ls receipts/*.json 2>/dev/null | wc -l | tr -d ' ')
echo "TPEAK done: $n of 9 arm receipts" | tee -a summary.txt
[ "$n" = 9 ] && [ -s tpeak_verdict.json ] && finish 0 || finish 11
