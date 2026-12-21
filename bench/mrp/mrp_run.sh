#!/bin/bash
# bench/mrp/mrp_run.sh -- lane MRP, BOX side (bench/mrp/MRP-PREREG.md; #2314). Started by bench/tc1/tc1_drive.sh as its
# TC1_RUNNER (TC1_EXTRA_STAGE carries this file, mrp_box.py, mrp_reduce.py, bench/common/host_facts.py and
# bench/common/phases.sh), so it speaks tc1_drive's contract: the nonce handshake (TC1_RUN_NONCE within 30 s),
# summary.txt one line per finished phase, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end --
# a refusal writes them too.
# In order: the launcher's two pins and the lever variables; the registered environment; the host's refusals in the
# registration's order (the card, the driver and CUDA, the host RAM, the disk, the guard fit), all before anything is
# installed; torch against its pin; the install (grouped-nf4-gemm 5216f9fb, the launch commit's e4b, transformers 5.18.0,
# bitsandbytes 0.50.2, huggingface_hub >=0.23,<2, fastapi >=0.110, pytest, accelerate, safetensors, sentencepiece; torch
# held at the image's) and the tripwire (the pins, hybrid_available(), the change's API, the environment); the reducer's
# self-test; the premise (tests/test_dram_staging.py, tests/test_dispatch_diet.py and tests/test_serve_hybrid_compose.py
# at the launch commit, run from its checkout outside $W: 58 passed, none skipped); the checkpoint's fetch; the arena's
# bake; one mrp_box.py process (the load, the placement, the validation, the timed rounds, the profiled pass, the host's
# record); the reducer.
# Every large file lives OUTSIDE $W, whose contents tc1_drive's final rsync copies back whole: the checkpoint in the
# default HF cache (/root/.cache), the arena under /root/mrp-arena, the premise's checkout under /root/mrp-e4bsrc; the
# profiled pass's traces are parsed and deleted inside the box process.
# Exit codes (MRP-PREREG.md; the floors in the registration's order):
#   15  the card: not exactly one visible RTX 5090 at compute capability 12.0;
#   18  the NVIDIA driver under 570, or CUDA cannot initialise (a launcher host code);
#   16  host RAM under 48 GiB of the smaller of MemTotal and this box's cgroup limit;
#   13  under 120 GB free disk under /root (a launcher host code);
#   41  the guard fit: the time left before the deadline under FIT_NEED (FIT 3,600 s x 150 %);
#   28  torch is not 2.8.0+cu128 (before the install, and again after it), or it does not import;
#    9  GNF4_SHA not the registered pin or E4B_SHA not a commit, a lever variable set (E4B_*, GNF4_*, NF4_QLORA_* or
#       TRITON_INTERPRET, but the launcher's E4B_SHA and GNF4_SHA), a staged file missing, the install, the tripwire,
#       the premise's checkout;
#   22  the reducer: its self-test before the fetch, or its run on the box's records;
#   25  the premise: not 58 passed with none skipped;
#   10  the checkpoint's fetch;
#   12  the arena's bake;
#  130  interrupted.
# A box script that fails does not stop the box: the reducer reads what it wrote (VOID or REFUSED_MEMORY), and the box
# finishes 0 with that verdict. tc1_drive.sh hands 9, 12, 15, 13 and 18 to the launcher as they are and every other
# non-zero as 26, which bench/mrp/mrp_drive.sh reads again under these codes.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
say(){ echo "[$(date -u +%FT%TZ)] mrp: $*"; }
SRC=/root/mrp-e4bsrc                   # the premise's test tree: outside $W, so tc1_drive's rsync never copies it back
ARENAS=/root/mrp-arena                 # the arena: outside $W
finish(){ local rc=$1; rm -rf "$SRC" "$ARENAS"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
DEADLINE=${TC1_DEADLINE_EPOCH:?}
# ---- the registered pins (MRP-PREREG.md, "Runs, cost and the guards", 1)
GNF4_PIN=5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d; GNF4_VERSION=0.52.0     # grouped-nf4-gemm 0.52.0
TORCH_WANT=2.8.0+cu128
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
PREMISE_PASSED=58                                                         # the premise's three files at the change's head
PREMISE_TESTS="tests/test_dram_staging.py tests/test_dispatch_diet.py tests/test_serve_hybrid_compose.py"
CARD="RTX 5090"; CARD_CC=12.0; MIN_DRIVER=570
MIN_RAM_GB=48; MIN_DISK_GB=120                                            # GiB of min(MemTotal, the cgroup limit); GB free under /root
E4B_REPO=https://github.com/pjordanandrsn/experts4bit-qlora.git
GNF4_REPO=https://github.com/pjordanandrsn/grouped-nf4-gemm.git
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
case "$E4B_SHA" in *[!0-9a-f]*|"") echo "PIN REFUSED: E4B_SHA=$E4B_SHA is not a commit" | tee -a summary.txt; finish 9;; esac
[ ${#E4B_SHA} -eq 40 ] || { echo "PIN REFUSED: E4B_SHA=$E4B_SHA is not a 40-hex commit" | tee -a summary.txt; finish 9; }
# ---- every lever at its default: no e4b / grouped-nf4-gemm / trainer variable but the launcher's two pins
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^TRITON_INTERPRET$' | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || { echo "ENV REFUSED: lever variable(s) set: $BAD" | tee -a summary.txt; finish 9; }
# ---- the registered environment, in the box process's starting environment (MRP-PREREG.md, "The host")
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF OMP_NUM_THREADS MKL_NUM_THREADS
for f in mrp_box.py mrp_reduce.py host_facts.py phases.sh; do [ -s "$W/$f" ] || { echo "STAGE MISSING: $f" | tee -a summary.txt; finish 9; }; done
echo "KNOBS e4b=$E4B_SHA gnf4=$GNF4_SHA model=$QWEN@$QWEN_REV min_ram_gib=$MIN_RAM_GB min_disk_gb=$MIN_DISK_GB cublas=$CUBLAS_WORKSPACE_CONFIG" | tee -a summary.txt
# ---- rc 15: the card, from nvidia-smi: exactly one visible card, an RTX 5090, compute capability 12.0
SMI=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null); SMI_RC=$?
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
N_GPU=$(printf '%s\n' "$SMI" | grep -c .)
GPU_NAME=$(printf '%s\n' "$SMI" | head -1 | cut -d, -f1 | sed 's/^ *//; s/ *$//')
DRV=$(printf '%s\n' "$SMI" | head -1 | cut -d, -f2 | tr -d ' ')
echo "CARD visible=$N_GPU name=${GPU_NAME:-none} cc=${CC:-none} driver=${DRV:-none}" | tee -a summary.txt
case "$SMI_RC:$N_GPU:$GPU_NAME:$CC" in
  "0:1:"*"$CARD:$CARD_CC") ;;                # the name ENDS in "RTX 5090": an "RTX 5090 D" is another card
  *) echo "refused: card (visible $N_GPU, '${GPU_NAME:-none}', cc ${CC:-none}), the lane registers one $CARD at $CARD_CC" | tee -a summary.txt > REFUSAL; finish 15;;
esac
# ---- rc 18: the driver, then CUDA's initialisation
case "${DRV%%.*}" in ''|*[!0-9]*) echo "refused: driver unreadable (${DRV:-empty})" | tee -a summary.txt > REFUSAL; echo "BOX_REFUSED driver=unreadable" | tee -a summary.txt; finish 18;; esac
[ "${DRV%%.*}" -ge "$MIN_DRIVER" ] || { echo "refused: driver $DRV < $MIN_DRIVER" | tee -a summary.txt > REFUSAL; echo "BOX_REFUSED driver=$DRV" | tee -a summary.txt; finish 18; }
CUDA_PROBE=$(python - <<'PYC' 2>/dev/null | tail -1
# mrp: cuda probe
import sys
try:
    import torch
except Exception as e:
    print(f"no-torch {type(e).__name__}"); sys.exit(0)
try:
    ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
    if ok:
        torch.zeros(1, device="cuda").add_(1)
        torch.cuda.synchronize()
except Exception as e:
    print(f"no-cuda torch={torch.__version__} {type(e).__name__}"); sys.exit(0)
if not ok:
    print(f"no-cuda torch={torch.__version__}"); sys.exit(0)
cc = torch.cuda.get_device_capability(0)
print(f"ok torch={torch.__version__} count={torch.cuda.device_count()} cc={cc[0]}.{cc[1]} "
      f"name={torch.cuda.get_device_name(0).replace(' ', '_')}")
PYC
)
echo "CUDA_PROBE ${CUDA_PROBE:-none}" | tee -a summary.txt
case "$CUDA_PROBE" in
  ok*) ;;
  no-cuda*) echo "refused: cuda cannot initialise (${CUDA_PROBE})" > REFUSAL; echo "BOX_REFUSED cuda=unusable" | tee -a summary.txt; finish 18;;
  *) echo "refused: torch does not import (${CUDA_PROBE:-no probe output})" | tee -a summary.txt > REFUSAL; finish 28;;
esac
case "$CUDA_PROBE" in *" count=1 cc=$CARD_CC name="*"${CARD// /_}") ;; *) echo "refused: card as CUDA sees it ($CUDA_PROBE)" | tee -a summary.txt > REFUSAL; finish 15;; esac
# ---- rc 16: host RAM, the smaller of MemTotal and this box's own memory limit (cgroup v2, else v1), in GiB
host_ram_gib(){ # meminfo, cgroup v2 memory.max, cgroup v1 memory.limit_in_bytes
  local kb lim
  kb=$(awk '/^MemTotal:/{print $2}' "$1" 2>/dev/null); [ -n "$kb" ] || { echo 0; return; }
  lim=$(cat "$2" 2>/dev/null || cat "$3" 2>/dev/null || echo max)
  case "$lim" in ''|max|*[!0-9]*) ;; *) [ $((lim / 1024)) -lt "$kb" ] && kb=$((lim / 1024));; esac
  echo $((kb / 1048576))
}
ram_gb=$(host_ram_gib /proc/meminfo /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes)
[ "${ram_gb:-0}" -ge "$MIN_RAM_GB" ] || { echo "BOX REFUSED: ${ram_gb:-?} GiB host RAM < $MIN_RAM_GB GiB" | tee -a summary.txt > REFUSAL; finish 16; }
# ---- rc 13: the disk
free_b=$(df -B1 --output=avail /root | tail -1 | tr -dc 0-9); free_gb=$(( ${free_b:-0} / 1000000000 ))   # GB, as registered
[ "${free_b:-0}" -ge $(( MIN_DISK_GB * 1000000000 )) ] || { echo "BOX REFUSED: ${free_gb:-?} GB free on /root < $MIN_DISK_GB GB" | tee -a summary.txt > REFUSAL; finish 13; }
echo "HOST ram_gib=$ram_gb free_gb=$free_gb" | tee -a summary.txt
# ---- rc 41: the guard fit (bench/common/README.md, "Guard fit"; MRP-PREREG.md, "The host"), before the first install.
# FIT is the registration's 3,600 s: the install, the premise, the 61.1 GB fetch and the bake (INSTALL_TO_GATE_S), the
# box process (NEED_BOX: the load, 30 validations, 360 timed requests, the profiled pass) and the reserve; the guard
# keeps 50 % headroom over it, so FIT_NEED is 5,400 s, and the 2 h guard leaves 1,800 s for the boot.
INSTALL_TO_GATE_S=1800
NEED_BOX=1200
RESERVE=600
FIT_HEADROOM_PCT=150   # the registration's 150 % (the cross-lane rule asks at least 125 %)
FIT=$((INSTALL_TO_GATE_S + NEED_BOX + RESERVE)); FIT_NEED=$((FIT * FIT_HEADROOM_PCT / 100)); LEFT=$((DEADLINE - $(date +%s)))
# rc 41: a refusal before the install, not a strike; two consecutive headroom refusals count as one strike
[ "$LEFT" -ge "$FIT_NEED" ] || { echo "REFUSED: needs ${FIT_NEED}s (fit ${FIT}s x ${FIT_HEADROOM_PCT}%), ${LEFT}s left" | tee -a summary.txt; echo "refused: fit ${FIT_NEED}s, ${LEFT}s left" > REFUSAL; finish 41; }
echo "GUARD_FIT fit=${FIT}s need=${FIT_NEED}s left=${LEFT}s" | tee -a summary.txt
# ---- rc 28: torch, the image's, against its pin (before the install; the tripwire's torch check runs after it too)
case "$CUDA_PROBE" in *" torch=$TORCH_WANT "*) ;; *) echo "refused: torch ($CUDA_PROBE), registered $TORCH_WANT" | tee -a summary.txt > REFUSAL; finish 28;; esac
. ./phases.sh
step_alarm(){ local cap=$1 left=$(( DEADLINE - $(date +%s) - 300 )); [ "$left" -gt "$cap" ] && left=$cap; [ "$left" -lt 600 ] && left=600; echo "$left"; }
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep -E "Model name|^CPU\(s\)" | tee -a forensics.txt; grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
python host_facts.py host_facts.json > logs/host_facts.log 2>&1
# ---- the install: grouped-nf4-gemm at its pin, the launch commit's e4b, the registered versions; torch held at the image's
phase_start install setup
command -v git >/dev/null 2>&1 || perl -e 'alarm 600; exec @ARGV' sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || { tail -3 logs/apt_git.log; echo "GIT INSTALL FAIL" | tee -a summary.txt; finish 9; }
echo "torch==${TORCH_WANT%%+*}" > constraints.txt
say "install: gnf4 @$GNF4_SHA + e4b @$E4B_SHA, transformers 5.18.0, bitsandbytes 0.50.2, huggingface_hub >=0.23,<2, fastapi >=0.110"
perl -e 'alarm 2400; exec @ARGV' python -m pip install -q --no-input --prefer-binary -c constraints.txt \
  "git+$GNF4_REPO@$GNF4_SHA" "git+$E4B_REPO@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" "huggingface_hub>=0.23,<2" "fastapi>=0.110" pytest accelerate safetensors sentencepiece > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; echo "PIP FAIL" | tee -a summary.txt; finish 9; }
phase_end install
python - <<'PYT' > logs/torch.log 2>&1 || { cat logs/torch.log; echo "TORCH PIN FAIL after the install" | tee -a summary.txt; finish 28; }
# mrp: torch pin
import torch
assert torch.__version__ == "2.8.0+cu128", torch.__version__
print("torch pin OK", torch.__version__, torch.version.cuda)
PYT
GNF4_VERSION=$GNF4_VERSION python - <<'PYT' > logs/tripwire.log 2>&1 || { cat logs/tripwire.log; echo "TRIPWIRE FAIL" | tee -a summary.txt; finish 9; }
# mrp: tripwire
import importlib.metadata as md
import inspect
import json
import os

import torch
import transformers

for dist, want in (("experts4bit-qlora", os.environ["E4B_SHA"]), ("grouped-nf4-gemm", os.environ["GNF4_SHA"])):
    got = json.loads(md.distribution(dist).read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
    assert got == want, f"{dist}: installed {got} != pinned {want}"
assert md.version("grouped-nf4-gemm") == os.environ["GNF4_VERSION"], md.version("grouped-nf4-gemm")
assert transformers.__version__ == "5.18.0", transformers.__version__
assert md.version("bitsandbytes") == "0.50.2", md.version("bitsandbytes")
hub = tuple(int(x) for x in md.version("huggingface_hub").split(".")[:2])
assert (0, 23) <= hub and hub[0] < 2, md.version("huggingface_hub")
fa = tuple(int(x) for x in md.version("fastapi").split(".")[:2])
assert fa >= (0, 110), md.version("fastapi")
import fastapi  # noqa: F401  (the premise's tests/test_serve_hybrid_compose.py needs it)
import pytest  # noqa: F401
assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0), torch.cuda.get_device_capability()
# the native CPU kernels built: the hybrid tier can engage (MRP-PREREG.md, "What is measured", 1)
from experts4bit_qlora.engines import hybrid
assert hybrid.hybrid_available(), "hybrid_available() is False: the native CPU kernels did not build"
# the change under test, at the lines the registration reads (engines/dram_staging.py, hybrid.py, hot_residency.py)
from experts4bit_qlora.engines import dram_staging as ds
from experts4bit_qlora.engines import hot_residency as hr
assert ds.MODES == ("serial", "early"), ds.MODES
assert "allocate" in inspect.signature(ds.enable_dram_staging).parameters, "enable_dram_staging takes no allocate="
assert {"stages", "allocated", "gathered", "staged", "early", "copies", "bytes", "experts", "skipped"} <= set(
    ds.dram_staging_stats(torch.nn.Module()))
assert callable(ds.disable_dram_staging) and hasattr(ds.DramStage, "gather") and hasattr(ds.DramStage, "issue_early")
assert hasattr(hybrid._HybridTier, "_stage_cold_early") and hasattr(hybrid._HybridTier, "_dram_on_gpu")
assert hasattr(hybrid._HybridTier, "prefill_gpu_only") and hr._HotResidency._cold_early is None
assert "key = (int(T), int(k), str(dev))" in inspect.getsource(hr._HotResidency._row_index)
sig = inspect.signature(hybrid.enable_hybrid_tier).parameters
assert sig["dispatch_diet"].default is False and sig["collapse_resident"].default is True and sig["device"].default == "cuda"
# the environment (MRP-PREREG.md, "The host")
assert os.environ.get("HF_HUB_DISABLE_XET") == "1" and os.environ.get("TOKENIZERS_PARALLELISM") == "false"
assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
assert not any(k in os.environ for k in ("PYTORCH_CUDA_ALLOC_CONF", "OMP_NUM_THREADS", "MKL_NUM_THREADS"))
from nvme_bake_nf4 import bake_nf4  # noqa: F401
print("mrp tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      transformers.__version__, md.version("bitsandbytes"), md.version("huggingface_hub"), md.version("fastapi"),
      torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PYT
cat logs/tripwire.log | tee -a summary.txt
python mrp_reduce.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { echo "REDUCER SELF-TEST FAILED" | tee -a summary.txt; finish 22; }
# ---- the premise, on THIS card, before anything is fetched: the change's tests and its neighbours'; exact count, no skip
phase_start premise setup
perl -e 'alarm 600; exec @ARGV' git clone -q "$E4B_REPO" "$SRC" > logs/clone.log 2>&1 \
  && git -C "$SRC" checkout -q "$E4B_SHA" >> logs/clone.log 2>&1 || { tail -3 logs/clone.log; echo "CLONE FAIL (the premise's tests)" | tee -a summary.txt; finish 9; }
(cd "$SRC" && perl -e 'alarm 1800; exec @ARGV' python -m pytest $PREMISE_TESTS -q -rs -p no:cacheprovider) > logs/premise.log 2>&1
rc=$?; { echo -n "premise rc=$rc: "; tail -1 logs/premise.log; } | tee -a summary.txt
grep -a "^SKIPPED" logs/premise.log | tee -a summary.txt
if [ "$rc" = 0 ] && tail -1 logs/premise.log | grep -Eq "^=* ?$PREMISE_PASSED passed(, [0-9]+ warnings?)? in "; then
  echo "premise ok ($PREMISE_PASSED passed, none skipped)" | tee -a summary.txt
  printf '{"passed": %s, "skipped": 0, "rc": %s, "required": %s, "tests": "%s"}\n' "$PREMISE_PASSED" "$rc" "$PREMISE_PASSED" "$PREMISE_TESTS" > premise.json
else
  echo "premise failed rc=$rc" | tee -a summary.txt > REFUSAL; finish 25
fi
phase_end premise
rm -rf "$SRC"
# ---- the checkpoint
phase_start fetch setup
say "fetch $QWEN @$QWEN_REV"
snap=$(perl -e 'alarm 3600; exec @ARGV' python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','merges.txt','vocab.json'], max_workers=8))" 2> logs/fetch.log | tail -1)
[ -d "$snap" ] || { tail -5 logs/fetch.log; echo "FETCH FAILED" | tee -a summary.txt; finish 10; }
[ "$(basename "$snap")" = "$QWEN_REV" ] || { echo "FETCH FAILED: the snapshot $snap is not revision $QWEN_REV" | tee -a summary.txt; finish 10; }
echo "FETCH $QWEN@$QWEN_REV $(du -shL "$snap" | cut -f1)" | tee -a summary.txt
phase_end fetch
# ---- the arena, baked here with grouped-nf4-gemm's bake
phase_start bake setup
say "bake $QWEN"
mkdir -p "$ARENAS"
perl -e 'alarm 3600; exec @ARGV' python -c "from nvme_bake_nf4 import bake_nf4; bake_nf4('$snap', '$ARENAS/qwen3.nf4')" > logs/bake.log 2>&1
rc=$?; echo "bake rc=$rc $(du -sh "$ARENAS/qwen3.nf4" 2>/dev/null | cut -f1) $(tail -1 logs/bake.log | cut -c1-160)" | tee -a summary.txt
[ "$rc" = 0 ] && [ -s "$ARENAS/qwen3.nf4" ] || { tail -5 logs/bake.log; echo "BAKE FAIL" | tee -a summary.txt; finish 12; }
phase_end bake
# ---- one process: the load, the placement, the validation, the timed rounds, the profiled pass, the host's record
phase_start box measure
say "the box: load, placement, 30 validations, 360 timed requests, the profiled pass"
perl -e "alarm $(step_alarm 3600); exec @ARGV" python mrp_box.py --model "$snap" --arena "$ARENAS/qwen3.nf4" --revision "$QWEN_REV" --outdir "$W" > logs/box.log 2>&1
rc=$?
phase_end box
{ echo "box rc=$rc"; grep -a "^MRP_LOAD\|^MRP_PLACEMENT" logs/box.log | tail -2 | cut -c1-400; } | tee -a summary.txt
grep -a "^MRP_STOP\|^MRP_PROFILE\|^MRP_DONE" logs/box.log | cut -c1-400 | tee -a summary.txt
grep -a "^MRP_ROUND" logs/box.log | tail -3 | cut -c1-400 | tee -a summary.txt
[ "$rc" = 0 ] || { tail -8 logs/box.log | cut -c1-300 | tee -a summary.txt; echo "THE BOX SCRIPT FAILED (rc=$rc): the reducer reads what exists" | tee -a summary.txt; }
# ---- the host's records after the run
python host_facts.py host_facts_end.json > logs/host_facts_end.log 2>&1
pip freeze 2>/dev/null | grep -i -E "^(torch|triton|transformers|bitsandbytes|huggingface.hub|fastapi|accelerate|safetensors|numpy|grouped-nf4-gemm|experts4bit-qlora)[= @]" > versions.txt
phase_start reduce reduce
python mrp_reduce.py --dir "$W" --out "$W/verdict.json" 2>&1 | tee -a summary.txt
[ "${PIPESTATUS[0]}" = 0 ] && [ -s verdict.json ] || { echo "REDUCER FAILED" | tee -a summary.txt; finish 22; }
phase_end reduce
finish 0
