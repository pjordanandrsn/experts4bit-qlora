#!/bin/bash
# bench/htg/htg_run.sh -- lane HTG, BOX side (bench/htg/HTG-PREREG.md and its Amendments 1, 2, 5 and 7; #2191).
# Started by bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file, htg_measure.py,
# htg_reduce.py, htg_family.py, placement_b.json and the staged env files below), so it speaks tc1_drive's contract:
# the nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt one line per finished process, TC1_EXIT_CODE.<nonce> /
# TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end -- a refusal writes them too. One model (Qwen3-30B-A3B, or the
# family Amendment 7's staged file names; bf16 compute), one arena baked here, then the registration's processes in its
# order: per placement capture -> arm R standalone -> arm T standalone; then M4 on placement A as R T R T; then the
# reducer.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
say(){ echo "[$(date -u +%FT%TZ)] htg: $*"; }
# The arena lives OUTSIDE $W: tc1_drive copies $W to the controller each time the summary changes, and SV1's only box ended
# HARNESS_ERROR copying a 16 GB arena (bench/sv1/RESULTS-sv1.md). finish removes its directory, so every exit does.
ARENA=/root/htg-arena/qwen3.nf4
finish(){ local rc=$1; rm -rf /root/htg-arena; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
: > summary.txt; mkdir -p logs receipts captures /root/htg-arena
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
# Amendment 2: grouped-nf4-gemm is Amendment 1's commit. The tripwire below only compares what pip installed with GNF4_SHA,
# and tc1_drive.sh fills an unset GNF4_SHA with its own default, so a launch that drops the variable would measure another
# kernel build and say nothing. Refused before anything is installed (9, as the tripwire's pin refusals).
GNF4_PIN=30adb1bfa76f95f9ce4a4c29734b8f36de907eca
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39     # SV1's pin
THREADS=$(nproc); [ "$THREADS" -gt 16 ] && THREADS=16
# The free-disk floor: the model (57 GB), the arena (16 GB), the install and headroom. A box under it is refused before
# anything is installed (13, the launcher's host code for a disk fault).
MIN_DISK_GB=120
# The fixture (Amendment 5): a staged htg_fixture.env may hold exactly one line, HTG_BATCH=8 or HTG_BATCH=32. Without
# the file the registration's fixture runs (batch 8). Anything else is refused before the install.
HTG_BATCH=8
if [ -f htg_fixture.env ]; then
  line=$(grep -E -v '^[[:space:]]*(#.*)?$' htg_fixture.env)
  case "$line" in HTG_BATCH=8|HTG_BATCH=32) HTG_BATCH=${line#HTG_BATCH=} ;;
    *) echo "FIXTURE REFUSED: htg_fixture.env holds '$line', not HTG_BATCH=8 or HTG_BATCH=32" | tee -a summary.txt; finish 9 ;; esac
fi
export HTG_BATCH
echo "fixture: batch $HTG_BATCH x 128" | tee -a summary.txt
# The family (Amendment 7): a staged htg_family.env names one row of htg_family.py's table, which then replaces
# Qwen3-30B-A3B's model, revision, arena, bake arguments and disk floor here, and the counts and placement-B hash the
# tripwire checks. The reader is the parser htg_measure.py and htg_reduce.py use; a file it refuses stops the box before
# the install. Without the file none of this runs and the registration's model is measured as before.
TAG=qwen3; BAKE_KW=; HTG_LAYERS=48; HTG_EXPERTS=128; PLB_SHA=c2209d1377ac4b9054910e8e7377bd93c2a7eeb5e087a636eb288487f2fcdc9c
if [ -f htg_family.env ]; then
  python htg_family.py htg_family.env > family.vars 2> logs/family.log \
    || { echo "FAMILY REFUSED: $(tail -1 logs/family.log)" | tee -a summary.txt; finish 9; }
  { IFS= read -r HTG_FAMILY; IFS= read -r QWEN; IFS= read -r QWEN_REV; IFS= read -r TAG; IFS= read -r MIN_DISK_GB
    IFS= read -r BAKE_KW; IFS= read -r HTG_LAYERS; IFS= read -r HTG_EXPERTS; IFS= read -r PLB_SHA; } < family.vars
  ARENA=/root/htg-arena/$TAG.nf4
  echo "family: $HTG_FAMILY ($QWEN @$QWEN_REV, $HTG_LAYERS x $HTG_EXPERTS experts), disk floor $MIN_DISK_GB GB" | tee -a summary.txt
fi
free_gb=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge "$MIN_DISK_GB" ] || { echo "BOX REFUSED: ${free_gb:-?} GB free on /root < $MIN_DISK_GB GB" | tee -a summary.txt; finish 13; }

command -v git >/dev/null 2>&1 || perl -e 'alarm 600; exec @ARGV' sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || { tail -3 logs/apt_git.log; echo "GIT INSTALL FAIL" | tee -a summary.txt; finish 9; }
say "install: gnf4 @$GNF4_SHA + e4b @$E4B_SHA, transformers 5.18.0"
perl -e 'alarm 2400; exec @ARGV' python -m pip install -q --no-input --prefer-binary \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" \
  "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors "huggingface_hub>=0.23" sentencepiece > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; echo "PIP FAIL" | tee -a summary.txt; finish 9; }
HTG_LAYERS=$HTG_LAYERS HTG_EXPERTS=$HTG_EXPERTS PLB_SHA=$PLB_SHA python - <<'PYT' > logs/tripwire.log 2>&1 \
  || { cat logs/tripwire.log; echo "TRIPWIRE FAIL" | tee -a summary.txt; finish 9; }
import hashlib, importlib.metadata as md, json, os, torch
from experts4bit_qlora.engines import hybrid as hy, hybrid_train as ht
from experts4bit_qlora.engines.batched import _GatherTokenRows  # noqa: F401
from experts4bit_qlora.train import placement_manifest
from nvme_bake_nf4 import bake_nf4  # noqa: F401
for name in ("_gather_mode", "_token_index", "_fold_rows", "_HybridProjTokFn", "hybrid_train_stats"):   # arm T is in this build
    assert hasattr(ht, name), f"hybrid_train has no {name}: this e4b predates the lane's change"
for dist, want in (("experts4bit-qlora", os.environ["E4B_SHA"]), ("grouped-nf4-gemm", os.environ["GNF4_SHA"])):
    got = json.loads(md.distribution(dist).read_text("direct_url.json")).get("vcs_info", {}).get("commit_id")
    assert got == want, f"{dist}: installed {got} != pinned {want}"
assert torch.cuda.is_available()
assert hy.hybrid_available(), "the native CPU kernels are missing: placement B's DRAM bus cannot run"
L, E = int(os.environ["HTG_LAYERS"]), int(os.environ["HTG_EXPERTS"])          # 48, 128 unless a family is staged
m = placement_manifest(L, E, 1.0)
assert len(m["tiers"]["vram"]) == L * E and not m["tiers"]["dram"] and not m["tiers"]["nvme"]
b = hashlib.sha256(open("placement_b.json", "rb").read()).hexdigest()
assert b == os.environ["PLB_SHA"], f"placement_b.json is {b}, not {os.environ['PLB_SHA']}"
pairs = sorted(tuple(p) for t in json.load(open("placement_b.json"))["tiers"].values() for p in t)
assert pairs == [(la, e) for la in range(L) for e in range(E)], f"placement_b.json does not place {L} x {E} experts"
print("htg tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      md.version("transformers"), torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PYT
cat logs/tripwire.log | tee -a summary.txt
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep "Model name" | tee -a forensics.txt; grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
# ---- the model download (Amendment 13, #2191): the only lines Amendment 13 changes, up to the end marker ----
# huggingface_hub 2.x downloads through httpx2, which offers `Accept-Encoding: br` whenever a brotli module imports and
# decodes br with Decompressor.process(data, output_buffer_limit=...) (httpx2 2.18.1, _decoders.py:192). Only brotli
# 1.2.0 and later take that argument (httpx2's own brotli extra asks for >=1.2.0). The image's conda Brotli is older and
# the CDN sends some of a repository's JSON files br-encoded, so two Mixtral boxes died with "process() takes no keyword
# arguments". brotli>=1.2.0 goes in here, and a br body is decoded through httpx2 before the fetch; the line that check
# prints (the versions) goes to summary.txt. brotli only decodes HTTP responses: the bake and the processes read disk.
perl -e 'alarm 600; exec @ARGV' python -m pip install -q --no-input --prefer-binary "brotli>=1.2.0" > logs/fetch_deps.log 2>&1 \
  && python -c "
import importlib.metadata as md, brotli, httpx2
body = bytes(range(256)) * 8192
got = httpx2.Response(200, headers={'Content-Encoding': 'br'}, content=brotli.compress(body)).read()
assert got == body, 'httpx2 decoded a br body to other bytes'
print('fetch decoder OK: brotli', md.version('brotli'), 'httpx2', md.version('httpx2'), 'huggingface_hub', md.version('huggingface_hub'))" >> logs/fetch_deps.log 2>&1 \
  || { tail -5 logs/fetch_deps.log; echo "$TAG: FETCH DEPS FAILED" | tee -a summary.txt; finish 10; }
grep '^fetch decoder OK: ' logs/fetch_deps.log | tee -a summary.txt
pip freeze > versions.txt 2>/dev/null

say "fetch $QWEN @$QWEN_REV"
# Up to 3 attempts in one process under the one 3,600 s alarm, 30 s apart; an attempt does not fetch again the files an
# earlier one finished. Each failed attempt is a line in the fetch log, and the summary says which attempt fetched.
snap=$(perl -e 'alarm 3600; exec @ARGV' python -c "
import sys, time
from huggingface_hub import snapshot_download
for attempt in (1, 2, 3):
    try:
        print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','*.jinja']))
        break
    except Exception as exc:
        print(f'htg fetch: attempt {attempt} of 3 failed: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        if attempt == 3:
            raise
        time.sleep(30)" 2> "logs/fetch_$TAG.log" | tail -1)
[ -d "$snap" ] || { tail -5 "logs/fetch_$TAG.log"; echo "$TAG: FETCH FAILED" | tee -a summary.txt; finish 10; }
tries=$(grep -c '^htg fetch: attempt ' "logs/fetch_$TAG.log")
echo "$TAG: fetched $(du -shL "$snap" | cut -f1) on attempt $((tries + 1)) of 3" | tee -a summary.txt
# ---- end of the model download ----
say "bake -> $ARENA"
perl -e 'alarm 3600; exec @ARGV' python -c "from nvme_bake_nf4 import bake_nf4; bake_nf4('$snap', '$ARENA'$BAKE_KW)" > logs/bake.log 2>&1
rc=$?; echo "bake rc=$rc $(du -sh /root/htg-arena 2>/dev/null | cut -f1) $(tail -1 logs/bake.log | cut -c1-160)" | tee -a summary.txt
[ "$rc" = 0 ] || { tail -5 logs/bake.log; finish 31; }   # 31: not a host code (13 would name a disk fault)

# proc <tag> <arm R|T> <out json> <htg_measure.py arguments...>: one process, its own flag, one summary line
proc(){ local tag=$1 arm=$2 out=$3; shift 3
  local flag=rows; [ "$arm" = T ] && flag=tokens
  say "process $tag (arm $arm, E4B_HYBRID_TRAIN_GATHER=$flag)"
  E4B_HYBRID_TRAIN_GATHER=$flag perl -e 'alarm 2400; exec @ARGV' python htg_measure.py "$@" --arm "$arm" \
      --snap "$snap" --arena "$ARENA" --captures captures --threads "$THREADS" --out "$out" > "logs/$tag.log" 2>&1
  local rc=$?; echo "$tag rc=$rc $(tail -1 "logs/$tag.log" | cut -c1-240)" | tee -a summary.txt; return $rc; }

for PL in A B; do
  if proc "capture_$PL" R "captures/capture_$PL.json" capture --placement "$PL"; then
    cp "captures/capture_$PL.json" "receipts/capture_$PL.json"
    proc "standalone_${PL}_R" R "receipts/standalone_${PL}_R.json" standalone --placement "$PL" \
      && proc "standalone_${PL}_T" T "receipts/standalone_${PL}_T.json" standalone --placement "$PL"
  else
    tail -20 "logs/capture_$PL.log"
    # The first process is the first real load of the model and the tier: if it fails, nothing after it can run.
    [ "$PL" = A ] && { echo "CAPTURE A FAILED: stopping" | tee -a summary.txt; finish 32; }
  fi
done
for DRAW in 1 2; do
  proc "step_R_$DRAW" R "receipts/step_R_$DRAW.json" step --placement A --draw "$DRAW"
  proc "step_T_$DRAW" T "receipts/step_T_$DRAW.json" step --placement A --draw "$DRAW"
done

python htg_reduce.py . > logs/reduce.log 2>&1; rc=$?
echo "reduce rc=$rc $(tail -1 logs/reduce.log | cut -c1-400)" | tee -a summary.txt
# tc1_drive's final rsync copies $W back whole: the captured tensors stay on the box (their hashes are in the receipts).
rm -rf captures/*.pt
n=$(ls receipts/standalone_*.json receipts/step_*.json 2>/dev/null | wc -l | tr -d ' ')
echo "HTG done: $n of 8 measurement receipts" | tee -a summary.txt
[ "$n" = 8 ] && [ -s htg_verdict.json ] && finish 0 || finish 11
