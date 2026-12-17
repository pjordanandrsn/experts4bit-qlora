#!/bin/bash
# bench/mnull/mnull_run_steps.sh -- lane MNULL, BOX side (bench/mnull/MNULL-PREREG.md). FRL part (b)'s box script
# (bench/frl/frl_run_steps.sh) with only these changes: the names and tags, the arms and their order, arm N's check in the
# tripwire, and the reducer. Started by bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file,
# mnull_measure_steps.py, mnull_null.py, mnull_reduce.py, and FRL's frl_router.py, frl_reduce.py, the copied htg_measure.py
# and htg_family.py, and Mixtral's htg_family.env), so it speaks tc1_drive's contract: the nonce handshake (TC1_RUN_NONCE
# within 30 s), summary.txt one line per finished process, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce>
# at the end -- a refusal writes them too. One model (Mixtral-8x7B; bf16 compute), one arena baked here as HTG bakes it,
# all experts in VRAM (HTG's placement A), then the registration's twelve step processes in its order: for each seed in
# 1689, 2711 and 3733, arms A B N; then seed 1689's three again; then the reducer. A and N run
# E4B_HYBRID_TRAIN_GATHER=rows, B tokens; every arm the stock router (FRL_ROUTER=bf16). The environment is HTG's: no
# deterministic mode. Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
unset FRL_ROUTER E4B_HYBRID_TRAIN_GATHER MNULL_ARM
say(){ echo "[$(date -u +%FT%TZ)] mnull: $*"; }
# The arena lives OUTSIDE $W: tc1_drive copies $W to the controller each time the summary changes, and SV1's only box ended
# HARNESS_ERROR copying a 16 GB arena (bench/sv1/RESULTS-sv1.md). finish removes its directory, so every exit does.
ARENA=/root/mnull-arena/qwen3.nf4
finish(){ local rc=$1; rm -rf /root/mnull-arena; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
: > summary.txt; mkdir -p logs receipts captures /root/mnull-arena
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
# grouped-nf4-gemm is the registration's pin, the commit e4b's CI installs. tc1_drive.sh fills an unset GNF4_SHA with its
# own default, so a launch that drops the variable would measure another kernel build and say nothing: refused before
# anything is installed (9, as the tripwire's pin refusals).
GNF4_PIN=30adb1bfa76f95f9ce4a4c29734b8f36de907eca
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39     # replaced by the staged family below
THREADS=$(nproc); [ "$THREADS" -gt 16 ] && THREADS=16
# The free-disk floor, the copied kit's own: the model, the arena, the install and headroom; the family's row replaces it
# below. A box under it is refused before anything is installed (13, the launcher's host code for a disk fault).
MIN_DISK_GB=120
# The fixture: the registration's 1,024 random token ids (8 x 128). No fixture file is read.
export HTG_BATCH=8
echo "fixture: batch $HTG_BATCH x 128" | tee -a summary.txt
# The family: the staged htg_family.env must name mixtral, a row of the copied htg_family.py, which then gives the model,
# revision, arena, bake arguments, disk floor and counts. Any other file, or none, stops the box before the install.
[ -f htg_family.env ] || { echo "FAMILY REFUSED: MNULL's step stage reads Mixtral-8x7B and no htg_family.env is staged" | tee -a summary.txt; finish 9; }
python htg_family.py htg_family.env > family.vars 2> logs/family.log \
  || { echo "FAMILY REFUSED: $(tail -1 logs/family.log)" | tee -a summary.txt; finish 9; }
{ IFS= read -r HTG_FAMILY; IFS= read -r QWEN; IFS= read -r QWEN_REV; IFS= read -r TAG; IFS= read -r MIN_DISK_GB
  IFS= read -r BAKE_KW; IFS= read -r HTG_LAYERS; IFS= read -r HTG_EXPERTS; IFS= read -r _PLB_SHA; } < family.vars
[ "$HTG_FAMILY" = mixtral ] || { echo "FAMILY REFUSED: MNULL's step stage reads Mixtral-8x7B, not $HTG_FAMILY" | tee -a summary.txt; finish 9; }
ARENA=/root/mnull-arena/$TAG.nf4
echo "family: $HTG_FAMILY ($QWEN @$QWEN_REV, $HTG_LAYERS x $HTG_EXPERTS experts), disk floor $MIN_DISK_GB GB" | tee -a summary.txt
free_gb=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge "$MIN_DISK_GB" ] || { echo "BOX REFUSED: ${free_gb:-?} GB free on /root < $MIN_DISK_GB GB" | tee -a summary.txt; finish 13; }

command -v git >/dev/null 2>&1 || perl -e 'alarm 600; exec @ARGV' sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || { tail -3 logs/apt_git.log; echo "GIT INSTALL FAIL" | tee -a summary.txt; finish 9; }
say "install: gnf4 @$GNF4_SHA + e4b @$E4B_SHA, transformers 5.18.0, bitsandbytes 0.50.2"
perl -e 'alarm 2400; exec @ARGV' python -m pip install -q --no-input --prefer-binary \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" \
  "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors "huggingface_hub>=0.23" sentencepiece > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; echo "PIP FAIL" | tee -a summary.txt; finish 9; }
HTG_LAYERS=$HTG_LAYERS HTG_EXPERTS=$HTG_EXPERTS python - <<'PYT' > logs/tripwire.log 2>&1 \
  || { cat logs/tripwire.log; echo "TRIPWIRE FAIL" | tee -a summary.txt; finish 9; }
import importlib.metadata as md, inspect, json, os, torch
from experts4bit_qlora.engines import hybrid as hy, hybrid_train as ht
from experts4bit_qlora.engines.batched import _GatherTokenRows  # noqa: F401
from experts4bit_qlora.train import placement_manifest
from nvme_bake_nf4 import bake_nf4  # noqa: F401
from transformers.models.mixtral import modeling_mixtral as mx
import frl_router  # noqa: F401  the switch, staged beside this script
import mnull_null  # arm N, staged beside this script
import torch.optim.optimizer as opt_mod
from pathlib import Path
for name in ("_gather_mode", "_token_index", "_fold_rows", "_HybridProjTokFn", "hybrid_train_stats"):   # arm T is in this build
    assert hasattr(ht, name), f"hybrid_train has no {name}: this e4b predates HTG's change"
for dist, want in (("experts4bit-qlora", os.environ["E4B_SHA"]), ("grouped-nf4-gemm", os.environ["GNF4_SHA"])):
    got = json.loads(md.distribution(dist).read_text("direct_url.json")).get("vcs_info", {}).get("commit_id")
    assert got == want, f"{dist}: installed {got} != pinned {want}"
assert md.version("transformers") == "5.18.0" and md.version("bitsandbytes") == "0.50.2", (md.version("transformers"), md.version("bitsandbytes"))
assert torch.cuda.is_available()
assert hy.hybrid_available(), "the native CPU kernels are missing"
try:
    import kernels  # noqa: F401
except ImportError:
    pass
else:
    raise AssertionError("the kernels package imports: it could replace a router's forward, so the kit refuses")
src = inspect.getsource(mx.MixtralTopKRouter.forward)
for line in ("router_logits = F.linear(hidden_states, self.weight)",
             "router_probs = torch.nn.functional.softmax(router_logits.float(), dim=-1)",
             "router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)"):
    assert line in src, f"the router is not the registration's: {line!r} is missing"
assert "bias" not in src and "correction" not in src, "a bias or a score correction in the choice"
assert src.rstrip().endswith("return router_logits, router_scores, router_indices"), "the switch returns what the router returns"
assert "_, top_k_weights, top_k_index = self.gate(hidden_states)" in inspect.getsource(mx.MixtralSparseMoeBlock.forward)
# MNULL: the gather code of all three arms is the registration's bytes, and arm N's two lines are in it, once each
import hashlib
for f, want in (("hybrid_train.py", "bbef01deda4821b9e9b471c25980e6cb1e8999596d1d9ff53d21ae7c07df9496"),
                ("batched.py", "72923a1a2804f6f18c9004ad16bd63fbfb21dee337d7271e30c654f589c2721a")):
    got = hashlib.sha256((Path(ht.__file__).parent / f).read_bytes()).hexdigest()
    assert got == want, f"engines/{f} is not the registration's bytes: {got}"
mnull_null.patched_source(inspect.getsource(ht._train_forward))     # raises unless the source and both lines are registered
assert callable(getattr(opt_mod, "register_optimizer_step_post_hook", None)), "no optimizer step post-hook API"
L, E = int(os.environ["HTG_LAYERS"]), int(os.environ["HTG_EXPERTS"])          # 32, 8
m = placement_manifest(L, E, 1.0)
assert len(m["tiers"]["vram"]) == L * E and not m["tiers"]["dram"] and not m["tiers"]["nvme"], "placement A: all in VRAM"
print("mnull tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      md.version("transformers"), md.version("bitsandbytes"), torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PYT
cat logs/tripwire.log | tee -a summary.txt
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep "Model name" | tee -a forensics.txt; grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
# ---- the model download: RLG Amendment 1's block (bench/rlg/rlg_run.sh, #2211) with FRL's names, up to the end marker ----
# huggingface_hub 2.x downloads through httpx2, which offers `Accept-Encoding: br` whenever a brotli module imports and
# decodes br with Decompressor.process(data, output_buffer_limit=...) (httpx2 2.18.1, _decoders.py:192). Only brotli 1.2.0
# and later take that argument; the image's conda Brotli is older and the CDN sends some of a repository's JSON files
# br-encoded. brotli>=1.2.0 goes in here, before pip freeze, and a br body is decoded through httpx2 before the fetch; the
# line that check prints (the versions) goes to summary.txt. A failed install or check ends the box with 10, the fetch's
# code. The fetch makes up to 3 attempts in one process under the one 3,600 s alarm, 30 s apart; an attempt does not fetch
# again the files an earlier one finished, each failed attempt is a line in the fetch log, and the summary says which
# attempt fetched. brotli only decodes HTTP responses: the bake and the processes read disk.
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
        print(f'mnull fetch: attempt {attempt} of 3 failed: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        if attempt == 3:
            raise
        time.sleep(30)" 2> "logs/fetch_$TAG.log" | tail -1)
[ -d "$snap" ] || { tail -5 "logs/fetch_$TAG.log"; echo "$TAG: FETCH FAILED" | tee -a summary.txt; finish 10; }
tries=$(grep -c '^mnull fetch: attempt ' "logs/fetch_$TAG.log")
echo "$TAG: fetched $(du -shL "$snap" | cut -f1) on attempt $((tries + 1)) of 3" | tee -a summary.txt
# ---- end of the model download ----
say "bake -> $ARENA"
perl -e 'alarm 3600; exec @ARGV' python -c "from nvme_bake_nf4 import bake_nf4; bake_nf4('$snap', '$ARENA'$BAKE_KW)" > logs/bake.log 2>&1
rc=$?; echo "bake rc=$rc $(du -sh /root/mnull-arena 2>/dev/null | cut -f1) $(tail -1 logs/bake.log | cut -c1-160)" | tee -a summary.txt
[ "$rc" = 0 ] || { tail -5 logs/bake.log; finish 31; }   # 31: not a host code (13 would name a disk fault)

# proc <arm A|B|N> <seed> <draw>: one step process, its arm's gather, the stock router, one summary line
proc(){ local arm=$1 seed=$2 draw=$3 tag="step_$1_$2_$3" flag=rows htg=R
  [ "$arm" = B ] && flag=tokens && htg=T
  say "process $tag (MNULL_ARM=$arm, E4B_HYBRID_TRAIN_GATHER=$flag, FRL_ROUTER=bf16)"
  MNULL_ARM=$arm E4B_HYBRID_TRAIN_GATHER=$flag FRL_ROUTER=bf16 perl -e 'alarm 2400; exec @ARGV' python mnull_measure_steps.py step \
      --placement A --arm "$htg" --draw "$draw" --seed "$seed" --snap "$snap" --arena "$ARENA" --captures captures \
      --threads "$THREADS" --out "receipts/$tag.json" > "logs/$tag.log" 2>&1
  local rc=$?; echo "$tag rc=$rc $(tail -1 "logs/$tag.log" | cut -c1-240)" | tee -a summary.txt; return $rc; }

# The first process is the first real load of the model and the tier: if it fails, nothing after it can run.
proc A 1689 1 || { tail -20 logs/step_A_1689_1.log; echo "FIRST STEP FAILED: stopping" | tee -a summary.txt; finish 32; }
proc B 1689 1; proc N 1689 1
for SEED in 2711 3733; do
  proc A "$SEED" 1; proc B "$SEED" 1; proc N "$SEED" 1
done
proc A 1689 2; proc B 1689 2; proc N 1689 2

python mnull_reduce.py . > logs/reduce.log 2>&1; rc=$?
echo "reduce rc=$rc $(tail -1 logs/reduce.log | cut -c1-400)" | tee -a summary.txt
n=$(ls receipts/step_[ABN]_*_[12].json 2>/dev/null | wc -l | tr -d ' ')
echo "MNULL steps done: $n of 12 receipts" | tee -a summary.txt
[ "$n" = 12 ] && [ -s mnull_verdict.json ] && finish 0 || finish 11
