#!/bin/bash
# bench/escale/escale_run.sh -- lane ESCALE, BOX side (bench/escale/ESCALE-PREREG.md; experts4bit-qlora#2226). Started by
# bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file, escale_measure.py and escale_reduce.py), so it
# speaks tc1_drive's contract: the nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt one line per finished process,
# TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end -- a refusal writes them too. No model and no
# dataset: grouped-nf4-gemm at the registered pin, e4b at the launch commit (for its served K25 plans and the tripwire's
# reading of its served call), bitsandbytes for e4b's import; the image's torch and triton held by a constraint. Then the
# registration's processes in its order (escale_reduce.PROC_ORDER): builder sweeps per (routing, E) and the K25 arm per
# family, then the reducer.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
say(){ echo "[$(date -u +%FT%TZ)] escale: $*"; }
# Everything that grows lives OUTSIDE $W: tc1_drive copies $W to the controller each time the summary changes. Triton's
# compile cache and pip's constraint file go under /root/escale-work, which finish removes on every exit.
WORK=/root/escale-work
finish(){ local rc=$1; rm -rf "$WORK"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
: > summary.txt; mkdir -p logs receipts "$WORK"
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
export TRITON_CACHE_DIR=$WORK/triton-cache PYTHONDONTWRITEBYTECODE=1
# grouped-nf4-gemm: the registered pin. tc1_drive.sh fills an unset GNF4_SHA with its own default, so a launch that drops the
# variable would measure another build: refused before anything is installed (9).
GNF4_PIN=b4c44dbf2a4847ab64850830263bc6c26242347c
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
# The free-disk floor: the installs, Triton's cache and headroom (no model). A box under it is refused before anything is
# installed (13, the launcher's host code for a disk fault). The manifest's lane_record.min_disk_gb is the same number.
MIN_DISK_GB=20
free_gb=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge "$MIN_DISK_GB" ] || { echo "BOX REFUSED: ${free_gb:-?} GB free on /root < $MIN_DISK_GB GB" | tee -a summary.txt; finish 13; }

command -v git >/dev/null 2>&1 || perl -e 'alarm 600; exec @ARGV' sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || { tail -3 logs/apt_git.log; echo "GIT INSTALL FAIL" | tee -a summary.txt; finish 9; }
# The image's torch and triton, held: pip may not move them (grouped-nf4-gemm floors torch and triton, e4b floors torch).
python -c "import torch, triton; print(f'torch=={torch.__version__}'); print(f'triton=={triton.__version__}')" > "$WORK/constraints.txt" 2> logs/constraints.log \
  || { cat logs/constraints.log; echo "IMAGE FAIL: torch or triton missing" | tee -a summary.txt; finish 9; }
say "install: gnf4 @$GNF4_SHA + e4b @$E4B_SHA + bitsandbytes 0.50.2, held to $(tr '\n' ' ' < "$WORK/constraints.txt")"
perl -e 'alarm 1800; exec @ARGV' python -m pip install -q --no-input --prefer-binary -c "$WORK/constraints.txt" \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" \
  "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "bitsandbytes==0.50.2" > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; echo "PIP FAIL" | tee -a summary.txt; finish 9; }
# The tripwire: the commits pip recorded, the kernel files the interpreter imports (git blob ids at the pin), the image's
# torch and triton, the card, and e4b's served call as the registration reads it.
python - <<'PYT' > logs/tripwire.log 2>&1 || { cat logs/tripwire.log; echo "TRIPWIRE FAIL" | tee -a summary.txt; finish 9; }
import hashlib, importlib, importlib.metadata as md, inspect, json, os
import torch, triton
import escale_reduce as R
BLOBS = {"int4_b32": "b8a25f882d30c3dfe7b7af9a22d67591bd3268e4", "nf4_grouped": "02882ff170c75cf8544fd4300a9ed53c36934d46",
         "nf4_smallm": "c63a0c12c8e837295a3d2d0657d03933cadf53b8"}
for dist, want in (("grouped-nf4-gemm", os.environ["GNF4_SHA"]), ("experts4bit-qlora", os.environ["E4B_SHA"])):
    got = json.loads(md.distribution(dist).read_text("direct_url.json")).get("vcs_info", {}).get("commit_id")
    assert got == want, f"{dist}: installed {got} != pinned {want}"
for mod, want in BLOBS.items():
    path = importlib.import_module(mod).__file__
    data = open(path, "rb").read()
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert blob == want, f"{mod} at {path} is blob {blob}, not {want}"
assert torch.__version__ == R.TORCH_PIN and triton.__version__ == R.TRITON_PIN, (torch.__version__, triton.__version__)
assert torch.cuda.is_available() and tuple(torch.cuda.get_device_capability()) == R.CC, "not an sm_120 card"
from experts4bit_qlora.engines import hot_residency as hr
src = inspect.getsource(hr._fused_over_stack)
assert "local_ids, _n_exp, 16, lean=True, sorted_ids=True)" in src, "e4b's served lean tile call is not T1's"
assert hr._TILE_PROGRAMS_AUTO == R.PROGRAMS, f"e4b's tile programs default {hr._TILE_PROGRAMS_AUTO} != {R.PROGRAMS}"
print("escale tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      triton.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PYT
cat logs/tripwire.log | tee -a summary.txt
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm --format=csv,noheader | tee forensics.txt
lscpu | grep "Model name" | tee -a forensics.txt; grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
pip freeze > versions.txt 2>/dev/null

# proc <tag> <alarm s> <escale_measure.py arguments...>: one process, one summary line
proc(){ local tag=$1 alarm=$2; shift 2
  say "process $tag"
  perl -e "alarm $alarm; exec @ARGV" python escale_measure.py "$@" > "logs/$tag.log" 2>&1
  local rc=$?; echo "$tag rc=$rc $(grep -E '^ESCALE_(RECEIPT|POISONED)' "logs/$tag.log" | tail -1 | cut -c1-200)" | tee -a summary.txt; return $rc; }
# complete <receipt...>: how many name a top-level "status" of "ok" (a guarded compile's own status is nested)
complete(){ python -c 'import json, sys; print(sum(json.load(open(p)).get("status") == "ok" for p in sys.argv[1:]))' "$@" 2>/dev/null || echo 0; }
tables(){ local K=$1 E=$2 A=900; [ "$E" -ge 512 ] && A=2400
  proc "tables_${K}_$E" "$A" tables --kind "$K" --experts "$E" --out "receipts/tables_${K}_$E.json"; }

# The registration's order (escale_reduce.PROC_ORDER): what the predictions and rules read first, the slow compiles last.
tables fixed 128
# The first process is the first compile and the first graph on the card: without its receipt nothing after it reads.
[ "$(complete receipts/tables_fixed_128.json)" = 1 ] || { tail -20 logs/tables_fixed_128.log; echo "FIRST PROCESS LEFT NO RECEIPT: stopping" | tee -a summary.txt; finish 32; }
tables fixed 256; tables fixed 512
for FAM in qwen36 qwen3; do proc "gemm_$FAM" 1500 gemm --family "$FAM" --out "receipts/gemm_$FAM.json"; done
tables fixed 4096; tables fixed 16384
for E in 128 256 512 4096 16384; do tables uniform "$E"; done

python escale_reduce.py . > logs/reduce.log 2>&1; rc=$?
echo "reduce rc=$rc $(tail -1 logs/reduce.log | cut -c1-400)" | tee -a summary.txt
n=$(complete receipts/*.json)
echo "ESCALE done: $n of 12 receipts complete" | tee -a summary.txt
[ "$n" = 12 ] && [ -s escale_verdict.json ] && finish 0 || finish 11
