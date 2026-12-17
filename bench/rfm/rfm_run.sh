#!/bin/bash
# bench/rfm/rfm_run.sh -- lane RFM, BOX side (bench/rfm/RFM-PREREG.md and its Amendments 1 and 4; #2199). Started by
# bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file, rfm_measure.py and rfm_reduce.py, and for
# Amendment 4's families rfm_family.py and the family's rfm_family.env; the driver's own stage list carries
# bench/tp4/tp4_alpaca.py), so it speaks tc1_drive's contract: the nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt one
# line per finished process, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end -- a refusal writes them
# too. One model (Qwen3-30B-A3B, or the family Amendment 4's staged file names; resident NF4, bf16 elsewhere), the fixture's
# text, then the registration's processes in its order: R1 C1 R2 C2; then the reducer. Nothing here creates, destroys or
# approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
# The registration's fixed environment, in every process: no single-row expert takes the GEMV kernel, the shipped expert order.
export E4B_INFER_GEMV=0
unset E4B_REFERENCE_EXPERT_ORDER
say(){ echo "[$(date -u +%FT%TZ)] rfm: $*"; }
# R1's inputs and logits (about 430 MB) live OUTSIDE $W: tc1_drive copies $W to the controller each time the summary changes
# (SV1's only box ended HARNESS_ERROR copying a 16 GB arena, bench/sv1/RESULTS-sv1.md). finish removes them, so every exit does.
WORK=/root/rfm-work
finish(){ local rc=$1; rm -rf "$WORK"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
: > summary.txt; mkdir -p logs receipts data "$WORK"
export E4B_SHA=${E4B_SHA:?}
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39     # SV1's and HTG's pin
DS_ALPACA_SHA=5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb   # tp4_alpaca.py's output, as tc1_run.sh registers it
# The free-disk floor: the model (57 GB), R1's files, the install and headroom. A box under it is refused before anything is
# installed (13, the launcher's host code for a disk fault).
MIN_DISK_GB=100
# The family (Amendment 4): a staged rfm_family.env names one row of rfm_family.py's table, which then replaces
# Qwen3-30B-A3B's model, revision, log tag and disk floor here, and the router the tripwire reads. The reader is the parser
# rfm_measure.py and rfm_reduce.py use; a file it refuses stops the box before the install. Without the file none of this
# runs and the registration's model is measured as before.
TAG=qwen3
if [ -f rfm_family.env ]; then
  python rfm_family.py rfm_family.env > family.vars 2> logs/family.log \
    || { echo "FAMILY REFUSED: $(tail -1 logs/family.log)" | tee -a summary.txt; finish 9; }
  { IFS= read -r RFM_FAMILY; IFS= read -r QWEN; IFS= read -r QWEN_REV; IFS= read -r TAG; IFS= read -r MIN_DISK_GB
    IFS= read -r RFM_LAYERS; } < family.vars
  echo "family: $RFM_FAMILY ($QWEN @$QWEN_REV, $RFM_LAYERS layers), disk floor $MIN_DISK_GB GB" | tee -a summary.txt
fi
# The fixture (Amendment 5): a staged rfm_fixture.env holding exactly RFM_BATCH=16 makes every process read the first 4,096
# ids (16 x 256); rfm_measure.py reads it and rfm_reduce.py binds to it. Anything else in it stops the box before the install.
# Without the file none of this runs and the fixture is the registration's 2,048 ids.
if [ -f rfm_fixture.env ]; then
  [ "$(tr -d '\r' < rfm_fixture.env)" = "RFM_BATCH=16" ] \
    || { echo "FIXTURE REFUSED: rfm_fixture.env is not RFM_BATCH=16" | tee -a summary.txt; finish 9; }
  echo "fixture: 16 x 256 (Amendment 5)" | tee -a summary.txt
fi
free_gb=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge "$MIN_DISK_GB" ] || { echo "BOX REFUSED: ${free_gb:-?} GB free on /root < $MIN_DISK_GB GB" | tee -a summary.txt; finish 13; }

command -v git >/dev/null 2>&1 || perl -e 'alarm 600; exec @ARGV' sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || { tail -3 logs/apt_git.log; echo "GIT INSTALL FAIL" | tee -a summary.txt; finish 9; }
say "install: e4b @$E4B_SHA, transformers 5.18.0, bitsandbytes 0.50.2 (no grouped-nf4-gemm: nothing measured uses it)"
perl -e 'alarm 2400; exec @ARGV' python -m pip install -q --no-input --prefer-binary \
  "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors "huggingface_hub>=0.23" sentencepiece > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; echo "PIP FAIL" | tee -a summary.txt; finish 9; }
python - <<'PYT' > logs/tripwire.log 2>&1 || { cat logs/tripwire.log; echo "TRIPWIRE FAIL" | tee -a summary.txt; finish 9; }
import importlib.metadata as md, inspect, json, os, torch
from experts4bit_qlora import Experts4bit, load_moe_4bit_streaming  # noqa: F401
from experts4bit_qlora._vendor import experts as vendored
from experts4bit_qlora.lora import ExpertsLoRA, _infer_gemv_enabled, reference_order_stats
from transformers.models.qwen3_moe import modeling_qwen3_moe as q
got = json.loads(md.distribution("experts4bit-qlora").read_text("direct_url.json")).get("vcs_info", {}).get("commit_id")
assert got == os.environ["E4B_SHA"], f"experts4bit-qlora: installed {got} != pinned {os.environ['E4B_SHA']}"
assert md.version("transformers") == "5.18.0" and md.version("bitsandbytes") == "0.50.2", (md.version("transformers"), md.version("bitsandbytes"))
assert Experts4bit is vendored.Experts4bit, "Experts4bit resolves to an upstream class: the registration cites the vendored one"
assert "compute_dtype = base.compute_dtype if base.compute_dtype is not None" in inspect.getsource(ExpertsLoRA.forward)
assert not _infer_gemv_enabled() and reference_order_stats()["calls"] == 0 and not os.environ.get("E4B_REFERENCE_EXPERT_ORDER")
router = q.Qwen3MoeTopKRouter
lines = ("router_logits = F.linear(hidden_states, self.weight)",
         "router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)",
         "router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)")
if os.path.isfile("rfm_family.env"):           # Amendment 4: the staged family's router, as the table cites it
    import importlib, importlib.util
    spec = importlib.util.spec_from_file_location("rfm_family", "rfm_family.py")
    fam = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fam)
    row = fam.FAMILIES[fam.staged(".")]
    mod, cls = row["router"].split(":")
    router, lines = getattr(importlib.import_module(mod), cls), row["router_lines"]
    fsrc = inspect.getsource(router.forward)
    assert "bias" not in fsrc and "correction" not in fsrc, f"{row['router']}: a bias or a score correction in the choice"
src = inspect.getsource(router.forward)
for line in lines:
    assert line in src, f"the router is not the registration's: {line!r} is missing"
assert torch.cuda.is_available()
print("rfm tripwire OK", md.version("experts4bit-qlora"), torch.__version__, md.version("transformers"),
      md.version("bitsandbytes"), torch.cuda.get_device_name(), torch.cuda.get_device_capability())
if os.path.isfile("rfm_family.env"):           # description: which optional kernel packages a family's layers could reach
    print("rfm family", fam.staged("."), row["router"], "importable:",
          {p: importlib.util.find_spec(p) is not None for p in ("kernels", "fla", "causal_conv1d")})
PYT
cat logs/tripwire.log | tee -a summary.txt
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep "Model name" | tee -a forensics.txt; grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
# ---- a family box's model download (Amendment 4), up to the end marker; without a family file the fetch below the
# `else` is the registration's, line for line ----
# huggingface_hub 2.x downloads through httpx2, which offers `Accept-Encoding: br` whenever a brotli module imports and
# decodes br with Decompressor.process(data, output_buffer_limit=...) (httpx2 2.18.1, _decoders.py:192). Only brotli 1.2.0
# and later take that argument; the image's conda Brotli is older, and two Mixtral downloads on HTG's boxes died at the
# same file with "process() takes no keyword arguments". A family box installs brotli>=1.2.0, decodes a br body through
# httpx2 before the fetch (its versions go to summary.txt), and fetches in up to 3 attempts, 30 s apart, in one process
# under the one 3,600 s alarm; an attempt does not fetch again the files an earlier one finished. brotli only decodes
# HTTP responses: the processes read the snapshot from disk. HTG Amendment 13's block (bench/htg/htg_run.sh), ported.
if [ -f rfm_family.env ]; then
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
  snap=$(perl -e 'alarm 3600; exec @ARGV' python -c "
import sys, time
from huggingface_hub import snapshot_download
for attempt in (1, 2, 3):
    try:
        print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','*.jinja']))
        break
    except Exception as exc:
        print(f'rfm fetch: attempt {attempt} of 3 failed: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        if attempt == 3:
            raise
        time.sleep(30)" 2> "logs/fetch_$TAG.log" | tail -1)
  [ -d "$snap" ] || { tail -5 "logs/fetch_$TAG.log"; echo "$TAG: FETCH FAILED" | tee -a summary.txt; finish 10; }
  tries=$(grep -c 'rfm fetch: attempt ' "logs/fetch_$TAG.log")   # not anchored: a progress bar's \r can precede it
  echo "$TAG: fetched $(du -shL "$snap" | cut -f1) on attempt $((tries + 1)) of 3" | tee -a summary.txt
else
pip freeze > versions.txt 2>/dev/null

say "fetch $QWEN @$QWEN_REV"
snap=$(perl -e 'alarm 3600; exec @ARGV' python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','*.jinja']))" 2> logs/fetch_qwen3.log | tail -1)
[ -d "$snap" ] || { tail -5 logs/fetch_qwen3.log; echo "qwen3: FETCH FAILED" | tee -a summary.txt; finish 10; }
echo "qwen3: fetched $(du -shL "$snap" | cut -f1)" | tee -a summary.txt
fi
# ---- end of the model download ----

say "dataset alpaca (tp4_alpaca.py: unsloth/alpaca-cleaned @ pinned revision)"
(cd "$W/data" && perl -e 'alarm 900; exec @ARGV' python "$W/tp4_alpaca.py" --out "$W/data/ds_alpaca.json") > logs/dataset_alpaca.log 2>&1 \
  || { tail -3 logs/dataset_alpaca.log; echo "DATASET FAIL" | tee -a summary.txt; finish 30; }   # 30: not a host code, not TC1's 29
GOT=$(sha256sum "$W/data/ds_alpaca.json" | cut -d' ' -f1)
[ "$GOT" = "$DS_ALPACA_SHA" ] || { echo "DATASET MISMATCH: $GOT != $DS_ALPACA_SHA" | tee -a summary.txt; finish 30; }
echo "dataset alpaca sha256=$GOT" | tee -a summary.txt

# proc <arm R|C> <draw>: one process, one receipt, one summary line
proc(){ local arm=$1 draw=$2 tag="route_$1_$2"
  say "process $tag"
  perl -e 'alarm 2400; exec @ARGV' python rfm_measure.py route --arm "$arm" --draw "$draw" --snap "$snap" \
      --ds data/ds_alpaca.json --work "$WORK" --r1 receipts/route_R_1.json --out "receipts/$tag.json" > "logs/$tag.log" 2>&1
  local rc=$?; echo "$tag rc=$rc $(tail -1 "logs/$tag.log" | cut -c1-240)" | tee -a summary.txt; return $rc; }

# R1 writes the files every later process reads: if it fails, nothing after it can run.
proc R 1 || { tail -20 logs/route_R_1.log; echo "R1 FAILED: stopping" | tee -a summary.txt; finish 32; }
proc C 1; proc R 2; proc C 2

python rfm_reduce.py . > logs/reduce.log 2>&1; rc=$?
echo "reduce rc=$rc $(tail -1 logs/reduce.log | cut -c1-400)" | tee -a summary.txt
n=$(ls receipts/route_*.json 2>/dev/null | wc -l | tr -d ' ')
echo "RFM done: $n of 4 receipts" | tee -a summary.txt
[ "$n" = 4 ] && [ -s rfm_verdict.json ] && finish 0 || finish 11
