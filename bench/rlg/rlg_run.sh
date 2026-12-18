#!/bin/bash
# bench/rlg/rlg_run.sh -- lane RLG, BOX side (bench/rlg/RLG-PREREG.md; #2211). Started by bench/tc1/tc1_drive.sh as its
# TC1_RUNNER (TC1_EXTRA_STAGE carries this file, rlg_measure.py and rlg_reduce.py; the driver's own stage list carries
# bench/tp4/tp4_alpaca.py), so it speaks tc1_drive's contract: the nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt one
# line per finished process, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end -- a refusal writes them
# too. One model (Qwen3-30B-A3B, resident NF4, bf16 elsewhere), the fixture's text, then the registration's processes in its
# order: R0 (the lock); R1 C1 F1 R2 C2 F2 under Variant A; RB CB FB under Variant B; FS; then the reducer decides whether the
# swaps run (only after a gate FAIL) and whether the knob toggles run (only when FS is beyond the envelope); then the reducer.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
# The registration's fixed environment, in every process: the deterministic mode (cuBLAS's workspace is read when its handle is
# made, so it is set before any process starts), the fp32 expert absmax in every arm, every other e4b knob at its default.
export E4B_TRAIN_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 E4B_ABSMAX_DQ=0
unset E4B_REFERENCE_EXPERT_ORDER E4B_TRAIN_DET_GATHER E4B_CKPT_OFFLOAD E4B_MOE_KEEP_LAYERS E4B_GROUPING E4B_COMBINE_CHUNK \
      E4B_FUSED_ROPE E4B_FUSED_RMSNORM E4B_TRAIN_FUSE_QKV E4B_CHUNKED_LM_LOSS
say(){ echo "[$(date -u +%FT%TZ)] rlg: $*"; }
# The lock and the saved steps (about 5 GB) live OUTSIDE $W: tc1_drive copies $W to the controller each time the summary changes
# (SV1's only box ended HARNESS_ERROR copying a 16 GB arena, bench/sv1/RESULTS-sv1.md). finish removes them, so every exit does.
WORK=/root/rlg-work
finish(){ local rc=$1; rm -rf "$WORK"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
: > summary.txt; mkdir -p logs receipts data "$WORK"
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
# grouped-nf4-gemm is HTG's Amendment 2 pin, the commit e4b's CI installs. tc1_drive.sh fills an unset GNF4_SHA with its own
# default, so a launch that drops the variable would measure another kernel build and say nothing: refused before anything is
# installed (9, as the tripwire's pin refusals).
GNF4_PIN=30adb1bfa76f95f9ce4a4c29734b8f36de907eca
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39     # SV1's, HTG's and RFM's pin
DS_ALPACA_SHA=5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb   # tp4_alpaca.py's output, as tc1_run.sh registers it
# The free-disk floor: the model (57 GB), the work files, the install and headroom. A box under it is refused before anything
# is installed (13, the launcher's host code for a disk fault).
MIN_DISK_GB=100
# ---- the family (RLG Amendment 4, #2211), up to the end marker; without a staged rlg_family.env only the two defaults run ----
# A staged rlg_family.env (TC1_EXTRA_STAGE carries it and rlg_family.py) names one row of rlg_family.py's table, which then
# replaces Qwen3-30B-A3B's model, revision, log tag, disk floor and per-process bound here, and the router and MoE block the
# tripwire reads. The reader is the parser rlg_measure.py and rlg_reduce.py use; a file it refuses stops the box before
# anything is installed (9). Without the file the tag stays qwen3 and the bound the registration's 2,400 s.
TAG=qwen3; PROC_ALARM_S=2400
if [ -f rlg_family.env ]; then
  python rlg_family.py rlg_family.env > family.vars 2> logs/family.log \
    || { echo "FAMILY REFUSED: $(tail -1 logs/family.log)" | tee -a summary.txt; finish 9; }
  { IFS= read -r RLG_FAMILY; IFS= read -r QWEN; IFS= read -r QWEN_REV; IFS= read -r TAG; IFS= read -r MIN_DISK_GB
    IFS= read -r RLG_LAYERS; IFS= read -r PROC_ALARM_S; } < family.vars
  echo "family: $RLG_FAMILY ($QWEN @$QWEN_REV, $RLG_LAYERS layers), disk floor $MIN_DISK_GB GB, process bound $PROC_ALARM_S s" \
    | tee -a summary.txt
fi
# ---- end of the family ----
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
python - <<'PYT' > logs/tripwire.log 2>&1 || { cat logs/tripwire.log; echo "TRIPWIRE FAIL" | tee -a summary.txt; finish 9; }
import importlib.metadata as md, inspect, json, os, torch
import nf4_qlora
from experts4bit_qlora import Experts4bit, enable_fast_train, load_moe_4bit_streaming  # noqa: F401
from experts4bit_qlora._vendor import experts as vendored
from experts4bit_qlora.engines import fast
from experts4bit_qlora.engines.train_determinism import deterministic_backward, enable_training_determinism  # noqa: F401
from experts4bit_qlora.lora import ExpertsLoRA, reference_order_stats
from transformers.models.qwen3_moe import modeling_qwen3_moe as q
for dist, want in (("experts4bit-qlora", os.environ["E4B_SHA"]), ("grouped-nf4-gemm", os.environ["GNF4_SHA"])):
    got = json.loads(md.distribution(dist).read_text("direct_url.json")).get("vcs_info", {}).get("commit_id")
    assert got == want, f"{dist}: installed {got} != pinned {want}"
assert md.version("transformers") == "5.18.0" and md.version("bitsandbytes") == "0.50.2", (md.version("transformers"), md.version("bitsandbytes"))
assert Experts4bit is vendored.Experts4bit, "Experts4bit resolves to an upstream class: the registration cites the vendored one"
assert "compute_dtype = base.compute_dtype if base.compute_dtype is not None" in inspect.getsource(ExpertsLoRA.forward)
src = inspect.getsource(fast.fused_experts_train_forward)
for line in ("order = torch.argsort(flat, stable=True)", "sizes, expert_ids = _group_by_expert(flat, E)",
             "from nf4_qlora import fused_grouped_lora", "w = _PermGather.apply(top_k_weights, order).to(torch.float32)"):
    assert line in src, f"the fused forward is not the registration's: {line!r} is missing"
assert "lambda self, hs, tki, tkw: fused_experts_train_forward(self, hs, tki, tkw)" in inspect.getsource(fast.enable_fast_train)
assert callable(nf4_qlora.fused_grouped_lora)
src = inspect.getsource(q.Qwen3MoeTopKRouter.forward)
for line in ("router_logits = F.linear(hidden_states, self.weight)",
             "router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)",
             "router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)",
             "router_top_value /= router_top_value.sum(dim=-1, keepdim=True)",
             "router_top_value = router_top_value.to(router_logits.dtype)"):
    assert line in src, f"the router is not the registration's: {line!r} is missing"
src = inspect.getsource(q.Qwen3MoeSparseMoeBlock.forward)
for line in ("self.gate(hidden_states_reshaped)", "self.experts(hidden_states_reshaped, selected_experts, routing_weights)"):
    assert line in src, f"the MoE block is not the registration's: {line!r} is missing"
assert reference_order_stats()["calls"] == 0 and os.environ.get("E4B_TRAIN_DETERMINISTIC") == "1"
assert torch.cuda.is_available()
print("rlg tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      md.version("transformers"), md.version("bitsandbytes"), torch.cuda.get_device_name(), torch.cuda.get_device_capability())
# ---- the family (RLG Amendment 4): the staged family's router and MoE block hold the lines rlg_family.py cites ----
if os.path.isfile("rlg_family.env"):
    import importlib
    import importlib.util
    spec = importlib.util.spec_from_file_location("rlg_family", "rlg_family.py")
    fam = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fam)
    row = fam.FAMILIES[fam.staged(".")]
    for key, want in (("router", row["router_lines"]), ("block", row["block_lines"])):
        mod, cls = row[key].split(":")
        fsrc = inspect.getsource(getattr(importlib.import_module(mod), cls).forward)
        for line in want:
            assert line in fsrc, f"{row[key]} is not the family's: {line!r} is missing"
    print("rlg family", fam.staged("."), row["router"], "importable:",
          {p: importlib.util.find_spec(p) is not None for p in ("kernels", "fla", "causal_conv1d")})
# ---- end of the family ----
PYT
cat logs/tripwire.log | tee -a summary.txt
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep "Model name" | tee -a forensics.txt; grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
# ---- the model download (RLG Amendment 1, #2211): the only lines of this script Amendment 1 changes, up to the end marker ----
# HTG Amendment 13's download (#2191), with RLG's names. huggingface_hub 2.x downloads through httpx2, which offers
# `Accept-Encoding: br` whenever a brotli module imports and decodes br with Decompressor.process(data, output_buffer_limit=...)
# (httpx2 2.18.1, _decoders.py:192). Only brotli 1.2.0 and later take that argument (httpx2's own brotli extra asks for
# >=1.2.0). The image's conda Brotli is older and the CDN sends some of a repository's JSON files br-encoded, so two of HTG's
# boxes died in the same fetch code with "process() takes no keyword arguments". brotli>=1.2.0 goes in here, before pip freeze, and
# a br body is decoded through httpx2 before the fetch; the line that check prints (the versions) goes to summary.txt. A failed
# install or check ends the box with 10, the fetch's code. brotli only decodes HTTP responses: the processes read disk.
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
# Up to 3 attempts in one process under the one 3,600 s alarm, 30 s apart; an attempt does not fetch again the files an earlier
# one finished. Each failed attempt is a line in the fetch log, and the summary says which attempt fetched.
snap=$(perl -e 'alarm 3600; exec @ARGV' python -c "
import sys, time
from huggingface_hub import snapshot_download
for attempt in (1, 2, 3):
    try:
        print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','*.jinja']))
        break
    except Exception as exc:
        print(f'rlg fetch: attempt {attempt} of 3 failed: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        if attempt == 3:
            raise
        time.sleep(30)" 2> "logs/fetch_$TAG.log" | tail -1)
[ -d "$snap" ] || { tail -5 "logs/fetch_$TAG.log"; echo "$TAG: FETCH FAILED" | tee -a summary.txt; finish 10; }
tries=$(grep -c '^rlg fetch: attempt ' "logs/fetch_$TAG.log")
echo "$TAG: fetched $(du -shL "$snap" | cut -f1) on attempt $((tries + 1)) of 3" | tee -a summary.txt
# ---- end of the model download ----

say "dataset alpaca (tp4_alpaca.py: unsloth/alpaca-cleaned @ pinned revision)"
(cd "$W/data" && perl -e 'alarm 900; exec @ARGV' python "$W/tp4_alpaca.py" --out "$W/data/ds_alpaca.json") > logs/dataset_alpaca.log 2>&1 \
  || { tail -3 logs/dataset_alpaca.log; echo "DATASET FAIL" | tee -a summary.txt; finish 30; }   # 30: not a host code, not TC1's 29
GOT=$(sha256sum "$W/data/ds_alpaca.json" | cut -d' ' -f1)
[ "$GOT" = "$DS_ALPACA_SHA" ] || { echo "DATASET MISMATCH: $GOT != $DS_ALPACA_SHA" | tee -a summary.txt; finish 30; }
echo "dataset alpaca sha256=$GOT" | tee -a summary.txt

# proc <tag> <rlg_measure.py arguments...>: one process, one receipt, one summary line. Arm F (and the F swaps) run with the four
# non-MoE fusions off, the registration's gate configuration; arm FS with the shipped defaults, or one of them off (--knob-off).
proc(){ local tag=$1; shift
  local knobs=()
  case " $* " in *" --arm F "*) knobs=(E4B_FUSED_ROPE=0 E4B_FUSED_RMSNORM=0 E4B_TRAIN_FUSE_QKV=0 E4B_CHUNKED_LM_LOSS=0);; esac
  case " $* " in
    *" --knob-off ROPE "*) knobs=(E4B_FUSED_ROPE=0);; *" --knob-off RMSNORM "*) knobs=(E4B_FUSED_RMSNORM=0);;
    *" --knob-off QKV "*) knobs=(E4B_TRAIN_FUSE_QKV=0);; *" --knob-off CHUNKED "*) knobs=(E4B_CHUNKED_LM_LOSS=0);;
  esac
  say "process $tag ${knobs[*]+${knobs[*]}}"
  env ${knobs[@]+"${knobs[@]}"} perl -e 'alarm shift; exec @ARGV' "$PROC_ALARM_S" python rlg_measure.py "$@" --snap "$snap" \
      --ds data/ds_alpaca.json --work "$WORK" --r0 receipts/capture_R0.json --out "receipts/$tag.json" > "logs/$tag.log" 2>&1
  local rc=$?; echo "$tag rc=$rc $(tail -1 "logs/$tag.log" | cut -c1-240)" | tee -a summary.txt; return $rc; }

# R0 writes the lock and R1 the reference every later process reads: if either fails, nothing after it can run.
proc capture_R0 capture || { tail -20 logs/capture_R0.log; echo "R0 FAILED: stopping" | tee -a summary.txt; finish 32; }
proc step_R_A_1 step --arm R --variant A --draw 1 || { tail -20 logs/step_R_A_1.log; echo "R1 FAILED: stopping" | tee -a summary.txt; finish 32; }
proc step_C_A_1 step --arm C --variant A --draw 1; proc step_F_A_1 step --arm F --variant A --draw 1
proc step_R_A_2 step --arm R --variant A --draw 2; proc step_C_A_2 step --arm C --variant A --draw 2
proc step_F_A_2 step --arm F --variant A --draw 2
proc step_R_B_1 step --arm R --variant B --draw 1; proc step_C_B_1 step --arm C --variant B --draw 1
proc step_F_B_1 step --arm F --variant B --draw 1
proc step_FS_A_1 step --arm FS --variant A --draw 1

NEXT=$(python rlg_reduce.py . --next 2> logs/reduce_next.log | tail -1)
echo "next: ${NEXT:-none}" | tee -a summary.txt
case "$NEXT" in *"swaps=1"*) proc swaps_C swaps --arm C; proc swaps_F swaps --arm F;; esac
case "$NEXT" in *"knobs=1"*) for K in ROPE RMSNORM QKV CHUNKED; do proc "step_FS_A_1_off$K" step --arm FS --variant A --draw 1 --knob-off "$K"; done;; esac

python rlg_reduce.py . > logs/reduce.log 2>&1; rc=$?
echo "reduce rc=$rc $(tail -1 logs/reduce.log | cut -c1-400)" | tee -a summary.txt
n=$(ls receipts/capture_R0.json receipts/step_*_[AB]_[12].json 2>/dev/null | wc -l | tr -d ' ')
echo "RLG done: $n of 11 receipts" | tee -a summary.txt
[ "$n" = 11 ] && [ -s rlg_verdict.json ] && finish 0 || finish 11
