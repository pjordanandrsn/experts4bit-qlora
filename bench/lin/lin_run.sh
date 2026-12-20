#!/bin/bash
# bench/lin/lin_run.sh -- lane LIN, BOX side (bench/lin/LIN-PREREG.md, Amendments 1 to 3; #2242). Started by
# bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file, lin_measure.py and lin_reduce.py, and on
# the pre-flight lin_plan.py), so it speaks tc1_drive's contract: the nonce handshake (TC1_RUN_NONCE within 30 s),
# summary.txt one line per finished phase, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end -- a
# refusal writes them too. The run id says what the box runs (tc1_drive forwards TC1_RUN_ID; no LIN_* variable reaches a
# rented box), by the box plan (Amendment 2, section 2; lin_plan.py):
#   lin-s<seed>-<card>-<n>        seed 0, 1 or 2, ranks 2, 4, 8 and 16 (the three-box plan);
#   lin-s<seed>-r24-<card>-<n>    that seed's ranks 2 and 4, and lin-s<seed>-r816-<card>-<n> its 8 and 16 (six boxes);
#   lin-s<seed>-r2-<card>-<n>     that seed's rank 2 only, and -r4-, -r8-, -r16- likewise (twelve boxes); in every plan
#                                 all three draws of a rank are on one box;
#   lin-pre-<n>                   the pre-flight: one process, r = 16, normal, SEED 0, STEPS 20, EVAL_EVERY 10, then
#                                 lin_plan.py's plan from its receipt; read for no prediction.
# In order: the pins and the refusals that cost nothing; the guard fit; the install (the lane head's
# e4b, grouped-nf4-gemm at e4b CI's pin, transformers 5.18.0, bitsandbytes 0.50.2, datasets; torch held at the image's);
# the lane head's checkout, outside $W (its package tree id, and whether it holds current main: a lane head that does not
# is refused here, since every run it made would be VOID); the tripwire (the installed package is the lane head's, byte
# for byte; the draws are experts4bit_qlora.lora.LORA_INITS; the trainer's lines the registration cites) and launch.json;
# the model fetch (MNULL's hardened block, bench/mnull/mnull_run_steps.sh) and the check that the snapshot is the pinned
# revision's (its config.json's sha256); Alpaca, fetched once, then everything offline; the box's processes, each a
# lin_measure.py process (the package trainer, unchanged, with lin_measure's recorders), its ranks ascending and within
# each rank the draws rotated by the seed (seed 0: normal, fanin_uniform, fanin_normal; seed 1: fanin_uniform,
# fanin_normal, normal; seed 2: fanin_normal, normal, fanin_uniform); the reducer over this box (or, on the pre-flight,
# lin_plan.py). LIN_BOX_STARTED (this script's start) lets each receipt record the box's time before its process.
# The training path, the same in every process: the fused expert path (Amendment 3: FAST_TRAIN=1, set below after the
# lever check and nowhere else, which runs enable_fast_train(dgrad=True) with the defaults that ride on it) over the
# trainer's defaults for this model -- resident experts (OFFLOAD_EXPERTS unset), the plain loop over micro-batches
# (LAYER_MAJOR unset, so 0.60.0's backward prefetch and backward index cache stay off: Amendment 3, section 5), the
# expert absmax double-quantized (the resident default), attention adapters on the full-attention layers (TRAIN_ATTENTION's
# default), TOKEN_BUDGET 2048,
# DO_GEN 1, the chunked LM loss where its default engages, transformers' torch path for the Gated DeltaNet layers (no fla or
# causal_conv1d is installed; the tripwire records what imports); PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; the
# hub and datasets offline after the fetch; each process's adapters (the trainer's OUT) outside $W, removed after it.
# Exit codes: pins, levers, tripwire, checkout, lane head not on current main 9; dud box, model or dataset fetch 10;
# fewer receipts than the box's processes 11; disk 13; card 15; host RAM 16; CUDA unusable 18; reducer self-test 21; reducer 22;
# torch 28; the first process failed 32 (the pre-flight's one process too); the guard fit 41 (before the install); run id 78. tc1_drive hands 9, 13, 15, 18,
# 78 and 130 to the launcher as they are and every other non-zero as 26.
# Rehearsal: LIN_REHEARSAL=1 (only a sandbox sets it) marks the run REHEARSAL, skips the config.json check (a tiny
# model) and passes --rehearsal to the reducer and lin_plan.py; lin_measure.py reads its LIN_REHEARSAL_* knobs. Never a
# reading.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export LIN_BOX_STARTED; LIN_BOX_STARTED=$(date +%s)
say(){ echo "[$(date -u +%FT%TZ)] lin: $*"; }
SRC=/root/lin-e4bsrc                    # the lane head's checkout: outside $W, so tc1_drive's rsync never copies it back
OUTD=/root/lin-adapters                 # the trainer's OUT: outside $W, removed after each process
finish(){ local rc=$1; rm -rf "$SRC" "$OUTD"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs receipts
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
DEADLINE=${TC1_DEADLINE_EPOCH:?}; RUN_ID=${TC1_RUN_ID:?}
REHEARSAL=${LIN_REHEARSAL:-0}
# ---- the registered pins (LIN-PREREG.md, "What exists today" and "The arms and the runs")
GNF4_PIN=30adb1bfa76f95f9ce4a4c29734b8f36de907eca                    # grouped-nf4-gemm 0.51.0, e4b CI's kernel commit
TORCH_WANT=2.8.0+cu128
QWEN=Qwen/Qwen3.6-35B-A3B; QWEN_REV=995ad96eacd98c81ed38be0c5b274b04031597b0; TAG=qwen36
QWEN_CONFIG_SHA=93a4693fa9d8392fbfccd4b3c9873f4bfdcb14fdede978b123d07d19675efe99   # its config.json (topology_controls)
E4B_REPO=https://github.com/pjordanandrsn/experts4bit-qlora.git
MIN_DISK_GB=120; MIN_RAM_GB=64
ROT=(normal fanin_uniform fanin_normal)
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
case "$E4B_SHA" in *[!0-9a-f]*|"") echo "PIN REFUSED: E4B_SHA=$E4B_SHA is not a commit" | tee -a summary.txt; finish 9;; esac
[ ${#E4B_SHA} -eq 40 ] || { echo "PIN REFUSED: E4B_SHA=$E4B_SHA is not a 40-hex commit" | tee -a summary.txt; finish 9; }
PREFLIGHT=0; RANKS="2 4 8 16"
case "$RUN_ID" in
  lin-pre-[0-9]*) PREFLIGHT=1; SEED=0; RANKS=16;;
  lin-s[012]-r24-*) SEED=${RUN_ID#lin-s}; SEED=${SEED%%-*}; RANKS="2 4";;
  lin-s[012]-r816-*) SEED=${RUN_ID#lin-s}; SEED=${SEED%%-*}; RANKS="8 16";;
  lin-s[012]-r2-*|lin-s[012]-r4-*|lin-s[012]-r8-*|lin-s[012]-r16-*)
    SEED=${RUN_ID#lin-s}; SEED=${SEED%%-*}; RANKS=${RUN_ID#lin-s?-r}; RANKS=${RANKS%%-*};;
  lin-s[012]-r[0-9]*) echo "RUN ID REFUSED: $RUN_ID names a rank set other than r24, r816, r2, r4, r8 or r16" | tee -a summary.txt; finish 78;;
  lin-s[012]-*) SEED=${RUN_ID#lin-s}; SEED=${SEED%%-*};;
  *) echo "RUN ID REFUSED: $RUN_ID names no box (lin-s<0|1|2>[-r24|-r816|-r2|-r4|-r8|-r16]-<card>-<n> or lin-pre-<n>)" | tee -a summary.txt; finish 78;;
esac
NPROC=$(( $(echo $RANKS | wc -w) * 3 )); [ "$PREFLIGHT" = 1 ] && NPROC=1
# ---- every lever at its default: no e4b, kernel or trainer variable but the launcher's two pins
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^(MODEL|SEQ|STEPS|GRAD_ACCUM|TOKEN_BUDGET|LR|R|ALPHA|N_TRAIN|EVAL_EVERY|TRAIN_EXPERTS|TRAIN_ATTENTION|TRAIN_ATTN_4BIT|TRAIN_ROUTER|DO_GEN|OFFLOAD_EXPERTS|OFFLOAD_PIN|LAYER_MAJOR|FAST_TRAIN|QUANT_TYPE|OUT|SEED|TRAIN_ARENA|TRAIN_VRAM_FRAC|TR1_PROFILE_OUT|TR1_CENSUS_OUT|TRITON_INTERPRET)$' \
      | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || { echo "ENV REFUSED: lever or trainer variable(s) set: $BAD" | tee -a summary.txt; finish 9; }
# ---- the training path (Amendment 3, sections 2 and 7): the fused expert path in every process. The trainer's own
# variable, set here (the check above refuses it set from outside) and by lin_measure.py's trainer environment (which
# refuses any other value); the tripwire refuses a trainer that would not take the path.
export FAST_TRAIN=1
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
echo "KNOBS run=$RUN_ID seed=$SEED ranks=${RANKS// /,} preflight=$PREFLIGHT processes=$NPROC e4b=$E4B_SHA gnf4=$GNF4_SHA model=$QWEN@$QWEN_REV min_disk_gb=$MIN_DISK_GB min_ram_gb=$MIN_RAM_GB alloc=$PYTORCH_CUDA_ALLOC_CONF fast_train=$FAST_TRAIN" | tee -a summary.txt
[ "$REHEARSAL" = 1 ] && { echo "REHEARSAL -- NOT a reading (LIN_REHEARSAL=1)" | tee -a summary.txt; : > REHEARSAL; }
STAGED="lin_measure.py lin_reduce.py"; [ "$PREFLIGHT" = 1 ] && STAGED="$STAGED lin_plan.py"
for f in $STAGED; do [ -s "$W/$f" ] || { echo "STAGE MISSING: $f" | tee -a summary.txt; finish 9; }; done
# ---- refusals before anything is installed or fetched: CUDA, the torch pin, the card, the disk, the host RAM
CUDA_PROBE=$(python - <<'PYC' 2>/dev/null | tail -1
# lin: cuda probe
import sys
try:
    import torch
except Exception as e:
    print(f"no-torch {type(e).__name__}"); sys.exit(0)
ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
if not ok:
    print(f"no-cuda torch {torch.__version__}"); sys.exit(0)
cc = torch.cuda.get_device_capability(0)
print(f"ok torch={torch.__version__} cc={cc[0]}.{cc[1]} name={torch.cuda.get_device_name(0).replace(' ', '_')}")
PYC
)
echo "CUDA_PROBE ${CUDA_PROBE:-none}" | tee -a summary.txt
case "$CUDA_PROBE" in
  ok*) ;;
  no-cuda*) echo "refused: cuda unusable (${CUDA_PROBE})" > REFUSAL; echo "BOX_REFUSED cuda=unusable" | tee -a summary.txt; finish 18;;
  *) echo "DUD BOX (${CUDA_PROBE:-no probe output})" | tee -a summary.txt; finish 10;;
esac
case "$CUDA_PROBE" in *" torch=$TORCH_WANT "*) ;; *) echo "refused: torch ($CUDA_PROBE)" | tee -a summary.txt > REFUSAL; finish 28;; esac
# the registration's two cards: an RTX 5090 (sm_120) or an H100 NVL (sm_90); its amendment names which one the boxes rent
case "$CUDA_PROBE" in
  *" cc=12.0 name="*5090*|*" cc=9.0 name="*H100_NVL*) ;;
  *) echo "refused: card ($CUDA_PROBE), the registration names an RTX 5090 or an H100 NVL" | tee -a summary.txt > REFUSAL; finish 15;;
esac
free_gb=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge "$MIN_DISK_GB" ] || { echo "BOX REFUSED: ${free_gb:-?} GB free on /root < $MIN_DISK_GB GB" | tee -a summary.txt; finish 13; }
ram_gb=$(awk '/^MemTotal:/{print int($2/1048576)}' /proc/meminfo)
[ "${ram_gb:-0}" -ge "$MIN_RAM_GB" ] || { echo "BOX REFUSED: ${ram_gb:-?} GiB host RAM < $MIN_RAM_GB GiB" | tee -a summary.txt; finish 16; }
# ---- the guard fit (bench/common/README.md, "Guard fit"), before the first install: the install, the checkout, the
# tripwire and both fetches (INSTALL_TO_GATE_S), one process (NEED_PROC: the registration's ~3 h a box over its twelve,
# not yet measured -- the $0 GPU fit check measures it) and the 600 s reserve, with 25 % headroom. Each process is gated
# again on the time left (can_run); one skipped leaves its receipt missing (VOID).
RESERVE=600
INSTALL_TO_GATE_S=3600
NEED_PROC=900
PROC_ALARM_S=3600
FIT_HEADROOM_PCT=125   # the guard keeps 25 % headroom over the fit (cross-lane rule)
FIT=$((INSTALL_TO_GATE_S + NEED_PROC + RESERVE)); FIT_NEED=$((FIT * FIT_HEADROOM_PCT / 100)); LEFT=$((DEADLINE - $(date +%s)))
# rc 41: a refusal before the install, not a strike; two consecutive headroom refusals count as one strike
[ "$LEFT" -ge "$FIT_NEED" ] || { echo "REFUSED: needs ${FIT_NEED}s (fit ${FIT}s x ${FIT_HEADROOM_PCT}%), ${LEFT}s left" | tee -a summary.txt; echo "refused: fit ${FIT_NEED}s, ${LEFT}s left" > REFUSAL; finish 41; }
echo "GUARD_FIT fit=${FIT}s need=${FIT_NEED}s left=${LEFT}s" | tee -a summary.txt
can_run(){ local need=$1 now; now=$(date +%s); [ $((now + need + RESERVE)) -le "$DEADLINE" ] || { say "STOP: $2 needs ${need}s, $((DEADLINE - now))s left -- skipped (host-limited)"; echo "SKIPPED $2 host-limited deadline" | tee -a summary.txt; return 1; }; }
step_alarm(){ local cap=$1 left=$(( DEADLINE - $(date +%s) - 600 )); [ "$left" -gt "$cap" ] && left=$cap; [ "$left" -lt 600 ] && left=600; echo "$left"; }
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep -E "Model name|^CPU\(s\)" | tee -a forensics.txt; grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
# ---- install: the lane head's e4b and the pinned kernel, torch held at the image's
command -v git >/dev/null 2>&1 || perl -e 'alarm 600; exec @ARGV' sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || { tail -3 logs/apt_git.log; echo "GIT INSTALL FAIL" | tee -a summary.txt; finish 9; }
echo "torch==${TORCH_WANT%%+*}" > constraints.txt
say "install: gnf4 @$GNF4_SHA + e4b @$E4B_SHA, transformers 5.18.0, bitsandbytes 0.50.2, datasets"
perl -e 'alarm 2400; exec @ARGV' python -m pip install -q --no-input --prefer-binary -c constraints.txt \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" "git+$E4B_REPO@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors sentencepiece "huggingface_hub>=0.23" datasets > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; echo "PIP FAIL" | tee -a summary.txt; finish 9; }
# ---- the lane head's checkout: its package tree id, and whether it holds current main (AGENTS.md section 10)
perl -e 'alarm 900; exec @ARGV' git clone -q "$E4B_REPO" "$SRC" > logs/clone.log 2>&1 && git -C "$SRC" checkout -q "$E4B_SHA" >> logs/clone.log 2>&1 \
  || { tail -3 logs/clone.log; echo "CLONE FAIL (the lane head's tree)" | tee -a summary.txt; finish 9; }
MAIN=$(perl -e 'alarm 120; exec @ARGV' git -C "$SRC" ls-remote origin refs/heads/main 2>> logs/clone.log | cut -f1)
case "$MAIN" in *[!0-9a-f]*|"") echo "CHECKOUT FAIL: main's head reads '$MAIN'" | tee -a summary.txt; finish 9;; esac
git -C "$SRC" cat-file -e "$MAIN^{commit}" 2>/dev/null || perl -e 'alarm 300; exec @ARGV' git -C "$SRC" fetch -q origin main >> logs/clone.log 2>&1
MERGED=0; git -C "$SRC" merge-base --is-ancestor "$MAIN" "$E4B_SHA" 2>> logs/clone.log && MERGED=1
TREE=$(git -C "$SRC" rev-parse "$E4B_SHA:experts4bit_qlora" 2>> logs/clone.log)
echo "lane head $E4B_SHA: package tree $TREE; main at launch $MAIN; main merged $MERGED" | tee -a summary.txt
LIN_SRC=$SRC LIN_SEED=$SEED LIN_RANK_SET="$RANKS" LIN_PREFLIGHT=$PREFLIGHT LIN_RUN_ID=$RUN_ID LIN_MAIN=$MAIN LIN_MERGED=$MERGED LIN_TREE=$TREE python - <<'PYT' > logs/tripwire.log 2>&1 \
  || { cat logs/tripwire.log; echo "TRIPWIRE FAIL" | tee -a summary.txt; finish 9; }
# lin: tripwire
import importlib.metadata as md
import importlib.util
import inspect
import json
import os
import re
from pathlib import Path

import torch
import transformers

import lin_measure as lm                                 # staged beside this script
for dist, want in (("experts4bit-qlora", os.environ["E4B_SHA"]), ("grouped-nf4-gemm", os.environ["GNF4_SHA"])):
    got = json.loads(md.distribution(dist).read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
    assert got == want, f"{dist}: installed {got} != pinned {want}"
assert transformers.__version__ == "5.18.0", transformers.__version__
assert md.version("bitsandbytes") == "0.50.2", md.version("bitsandbytes")
assert torch.__version__ == "2.8.0+cu128", torch.__version__
assert torch.cuda.is_available()
import experts4bit_qlora
import experts4bit_qlora.lora as lora
import experts4bit_qlora.train as train
# the draws: the arms' E4B_LORA_INIT values are the package's, and normal is the call it always made
assert lora.LORA_INITS == lm.DRAWS == ("normal", "fanin_uniform", "fanin_normal"), lora.LORA_INITS
assert all(lora.lora_init_name(d) == d for d in lm.DRAWS)
assert "return nn.init.normal_(a, std=1.0 / r)" in inspect.getsource(lora.init_lora_A_)
# the trainer, at the lines the registration reads (train.py:375, 414, 510-511, 587-588, 719)
src, mod = inspect.getsource(train.main), inspect.getsource(train)
for line in ('torch.manual_seed(int(os.environ.get("SEED", "0")))',
             'data = encode_alpaca(tok, f"train[:{N_TRAIN}]")',
             'eval_data = encode_alpaca(tok, f"train[{N_TRAIN}:{N_TRAIN + 64}]")',
             'opt = torch.optim.AdamW(groups, lr=LR)',
             'sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(5, STEPS // 10), num_training_steps=STEPS)',
             'torch.nn.utils.clip_grad_norm_(trainable, 1.0)'):
    assert src.count(line) == 1, f"the trainer is not the registration's: {line!r}"
assert 'TRAIN_ATTENTION = os.environ.get("TRAIN_ATTENTION", "1") == "1"' in mod
# Amendment 3 (sections 2, 5 and 7): the trainer takes the fused expert path -- FAST_TRAIN read as on, the experts resident,
# the plain loop over micro-batches -- through the block the amendment cites, the kernel package has the fused LoRA
# entry with its dgrad argument, and neither 0.60.0 default reads as on
assert os.environ.get("FAST_TRAIN") == "1", f"FAST_TRAIN={os.environ.get('FAST_TRAIN')!r}: the box sets 1"
assert (train.FAST_TRAIN, train.LAYER_MAJOR, train.OFFLOAD_EXPERTS) == (True, False, False), \
    f"the trainer would not take the fused expert path: FAST_TRAIN={train.FAST_TRAIN} LAYER_MAJOR={train.LAYER_MAJOR} " \
    f"OFFLOAD_EXPERTS={train.OFFLOAD_EXPERTS}"
assert not os.environ.get("TRAIN_ARENA")
for line in ('n_fast = enable_fast_train(model, dgrad=True, absmax_dq=False)', 'if n_fast <= 0:',
             'for _ in range(0 if LAYER_MAJOR else GRAD_ACCUM):'):
    assert src.count(line) == 1, f"the trainer's fused path is not Amendment 3's: {line!r}"
assert src.index("if FAST_TRAIN:") < src.index("n_fast = enable_fast_train(") < src.index("eval_before = eval_loss(")
import nf4_qlora
import nf4_route
from experts4bit_qlora.engines import fast, index_cache, offload
assert "dgrad_kernel" in inspect.signature(nf4_qlora.fused_grouped_lora).parameters, "no dgrad argument"
assert fast._dgrad_supported(), "enable_fast_train would downgrade dgrad=True"
assert fast.fast_available(), "grouped-nf4-gemm's kernels or CUDA are not usable"
assert offload.backward_prefetch_requested() is False, "E4B_BACKWARD_PREFETCH reads as on"
assert index_cache.mode() == "default" and index_cache.HELD["ng"] is None, "E4B_BACKWARD_INDEX_CACHE is set or held"
try:
    route = nf4_route.train_gemm_route(torch.device("cuda", 0))
except Exception as e:                                   # recorded, not required: the card decides the route
    route = f"unread: {type(e).__name__}: {e}"[:200]
try:
    triton_version = md.version("triton")
except md.PackageNotFoundError:
    triton_version = None
fused_path = {"fast_train_env": os.environ["FAST_TRAIN"], "fast_train": train.FAST_TRAIN, "layer_major": train.LAYER_MAJOR,
              "offload_experts": train.OFFLOAD_EXPERTS, "dgrad_supported": True, "train_gemm_route": route,
              "triton": triton_version,
              "backward_prefetch": {"env": os.environ.get(offload.BPF_ENV), "state": offload.flag_state(offload.BPF_ENV),
                                    "requested": offload.backward_prefetch_requested()},
              "backward_index_cache": {"env": os.environ.get(index_cache.ENV), "state": index_cache.mode(),
                                       "held": index_cache.HELD["ng"] is not None}}
import torch.optim.optimizer as opt_mod
assert callable(opt_mod.register_optimizer_step_pre_hook) and callable(opt_mod.register_optimizer_step_post_hook)
assert callable(getattr(torch.Tensor, "register_post_accumulate_grad_hook", None))
# the package tree: the installed package's Python files are the lane head's, byte for byte
installed, n = lm.files_digest(Path(experts4bit_qlora.__file__).resolve().parent)
head, m = lm.files_digest(Path(os.environ["LIN_SRC"]) / "experts4bit_qlora")
assert (installed, n) == (head, m), f"the installed package ({n} files, {installed}) is not the lane head's ({m}, {head})"
tree = os.environ["LIN_TREE"]
assert re.fullmatch(r"[0-9a-f]{40}", tree), f"no package tree id: {tree!r}"
launch = {"seed": int(os.environ["LIN_SEED"]), "run_id": os.environ["LIN_RUN_ID"], "lane_head": os.environ["E4B_SHA"],
          "ranks": [int(r) for r in os.environ["LIN_RANK_SET"].split()], "preflight": os.environ["LIN_PREFLIGHT"] == "1",
          "package_tree": tree, "package_files_sha256": installed, "package_py_files": n,
          "main_at_launch": os.environ["LIN_MAIN"], "main_merged": os.environ["LIN_MERGED"] == "1",
          "gnf4": os.environ["GNF4_SHA"], "torch": torch.__version__, "transformers": transformers.__version__,
          "bitsandbytes": md.version("bitsandbytes"), "datasets": md.version("datasets"),
          "card": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
          "importable": {p: importlib.util.find_spec(p) is not None for p in ("kernels", "fla", "causal_conv1d")},
          "fused_path": fused_path}
Path("launch.json").write_text(json.dumps(launch, indent=1, sort_keys=True) + "\n")
assert launch["main_merged"], (f"the lane head {launch['lane_head']} does not hold current main {launch['main_at_launch']}: "
                               "every run would be VOID (LIN-PREREG.md, The rule)")
print("lin tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      transformers.__version__, md.version("bitsandbytes"), torch.cuda.get_device_name(), torch.cuda.get_device_capability(),
      "importable", launch["importable"], "fused path: FAST_TRAIN", fused_path["fast_train_env"], "route", route,
      "triton", triton_version)
PYT
cat logs/tripwire.log | tee -a summary.txt
LIN_PACKAGE_FILES_SHA256=$(python -c "import json; print(json.load(open('launch.json'))['package_files_sha256'])")
export LIN_PACKAGE_TREE=$TREE LIN_PACKAGE_FILES_SHA256
pip freeze 2>/dev/null | grep -i -E "^(torch|triton|transformers|bitsandbytes|huggingface.hub|datasets|accelerate|safetensors|numpy|httpx2?|brotli|grouped-nf4-gemm|experts4bit-qlora)[= @]" > versions.txt
python lin_reduce.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { echo "REDUCER SELF-TEST FAILED" | tee -a summary.txt; finish 21; }
# ---- the model download: MNULL's block (bench/mnull/mnull_run_steps.sh, RLG Amendment 1's), with LIN's names ----
# huggingface_hub 2.x downloads through httpx2, which offers `Accept-Encoding: br` whenever a brotli module imports and
# decodes br with Decompressor.process(data, output_buffer_limit=...) (httpx2 2.18.1, _decoders.py:192). Only brotli 1.2.0
# and later take that argument; the image's conda Brotli is older and the CDN sends some of a repository's JSON files
# br-encoded. brotli>=1.2.0 goes in here, and a br body is decoded through httpx2 before the fetch; the line that check
# prints (the versions) goes to summary.txt. A failed install or check ends the box with 10, the fetch's code. The fetch
# makes up to 3 attempts in one process under the one 3,600 s alarm, 30 s apart; an attempt does not fetch again the files
# an earlier one finished, each failed attempt is a line in the fetch log, and the summary says which attempt fetched.
perl -e 'alarm 600; exec @ARGV' python -m pip install -q --no-input --prefer-binary "brotli>=1.2.0" > logs/fetch_deps.log 2>&1 \
  && python -c "
import importlib.metadata as md, brotli, httpx2
body = bytes(range(256)) * 8192
got = httpx2.Response(200, headers={'Content-Encoding': 'br'}, content=brotli.compress(body)).read()
assert got == body, 'httpx2 decoded a br body to other bytes'
print('fetch decoder OK: brotli', md.version('brotli'), 'httpx2', md.version('httpx2'), 'huggingface_hub', md.version('huggingface_hub'))" >> logs/fetch_deps.log 2>&1 \
  || { tail -5 logs/fetch_deps.log; echo "$TAG: FETCH DEPS FAILED" | tee -a summary.txt; finish 10; }
grep '^fetch decoder OK: ' logs/fetch_deps.log | tee -a summary.txt

say "fetch $QWEN @$QWEN_REV"
snap=$(perl -e 'alarm 3600; exec @ARGV' python -c "
import sys, time
from huggingface_hub import snapshot_download
for attempt in (1, 2, 3):
    try:
        print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','*.jinja']))
        break
    except Exception as exc:
        print(f'lin fetch: attempt {attempt} of 3 failed: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        if attempt == 3:
            raise
        time.sleep(30)" 2> "logs/fetch_$TAG.log" | tail -1)
[ -d "$snap" ] || { tail -5 "logs/fetch_$TAG.log"; echo "$TAG: FETCH FAILED" | tee -a summary.txt; finish 10; }
tries=$(grep -c '^lin fetch: attempt ' "logs/fetch_$TAG.log")
echo "$TAG: fetched $(du -shL "$snap" | cut -f1) on attempt $((tries + 1)) of 3" | tee -a summary.txt
# ---- end of the model download ----
# ---- the model check: the snapshot is the pinned revision's (its directory's name) and holds that revision's config.json
[ "$(basename "$snap")" = "$QWEN_REV" ] || { echo "MODEL REFUSED: the snapshot $snap is not revision $QWEN_REV" | tee -a summary.txt; finish 9; }
got=$(sha256sum "$snap/config.json" | cut -d" " -f1)
if [ "$REHEARSAL" = 1 ]; then
  echo "REHEARSAL: config.json $got, not checked (a tiny model)" | tee -a summary.txt
elif [ "$got" != "$QWEN_CONFIG_SHA" ]; then
  echo "MODEL REFUSED: config.json is $got, revision $QWEN_REV's is $QWEN_CONFIG_SHA" | tee -a summary.txt; finish 9
else
  echo "MODEL $QWEN@$QWEN_REV config.json $got (pinned)" | tee -a summary.txt
fi
# ---- the data: tatsu-lab/alpaca, fetched once; then the hub and datasets are offline for every process
say "fetch tatsu-lab/alpaca"
perl -e 'alarm 1200; exec @ARGV' python -c "
from datasets import load_dataset
print('alpaca fetched:', len(load_dataset('tatsu-lab/alpaca', split='train')), 'rows')" > logs/dataset.log 2>&1 \
  || { tail -5 logs/dataset.log; echo "DATASET FETCH FAILED" | tee -a summary.txt; finish 10; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
perl -e 'alarm 600; exec @ARGV' python -c "
from datasets import load_dataset
a, b = load_dataset('tatsu-lab/alpaca', split='train[:2000]'), load_dataset('tatsu-lab/alpaca', split='train[2000:2064]')
print('alpaca offline:', len(a), 'train rows,', len(b), 'held-out rows')" >> logs/dataset.log 2>&1 \
  || { tail -5 logs/dataset.log; echo "DATASET OFFLINE FAILED" | tee -a summary.txt; finish 10; }
grep -a '^alpaca ' logs/dataset.log | tee -a summary.txt

# proc <rank> <draw>: one process, one arm, one summary line (the pre-flight's: lin_measure.py --preflight)
PF=""; PRE=""; [ "$PREFLIGHT" = 1 ] && PF="--preflight" && PRE="pre_"
proc(){ local r=$1 draw=$2 tag="lin_${PRE}s${SEED}_r$1_$2"
  can_run "$NEED_PROC" "$tag" || return 1
  say "process $tag (E4B_LORA_INIT=$draw R=$r ALPHA=$((2 * r)) SEED=$SEED${PF:+ pre-flight})"
  rm -rf "$OUTD"; mkdir -p "$OUTD"
  perl -e "alarm $(step_alarm $PROC_ALARM_S); exec @ARGV" python lin_measure.py $PF --draw "$draw" --rank "$r" --seed "$SEED" \
      --model "$snap" --revision "$QWEN_REV" --adapters "$OUTD" --out "receipts/$tag.json" > "logs/$tag.log" 2>&1
  local rc=$?; rm -rf "$OUTD"
  echo "$tag rc=$rc $(grep -a '^LIN_RECEIPT ' "logs/$tag.log" | tail -1 | cut -c13-260)" | tee -a summary.txt; return $rc; }

FIRST=1
for R in $RANKS; do
  for i in 0 1 2; do
    DRAW=${ROT[$(( (i + SEED) % 3 ))]}
    proc "$R" "$DRAW"; rc=$?
    # The first process is the first real load of the model and the first step: if it fails, nothing after it can run.
    [ "$FIRST" = 1 ] && [ "$rc" != 0 ] && { tail -20 "logs/lin_${PRE}s${SEED}_r${R}_${DRAW}.log"; echo "FIRST PROCESS FAILED: stopping" | tee -a summary.txt; finish 32; }
    FIRST=0
    [ "$PREFLIGHT" = 1 ] && break                  # the pre-flight is one process: r = 16, normal
  done
done

RF=""; [ "$REHEARSAL" = 1 ] && RF="--rehearsal"
if [ "$PREFLIGHT" = 1 ]; then
  # the pre-flight's receipt feeds the box plan (Amendment 1, section 5) and nothing else: no reducer reads it
  python lin_plan.py "receipts/lin_pre_s0_r16_normal.json" --out lin_plan.json $RF > logs/plan.log 2>&1; rc=$?
  echo "plan rc=$rc $(grep -a '^LIN_PLAN {' logs/plan.log | tail -1 | cut -c1-600)" | tee -a summary.txt
  grep -a -E '^LIN_PLAN (TOTAL|RAIL|FIT):' logs/plan.log | tee -a summary.txt
  [ "$rc" = 0 ] && [ -s lin_plan.json ] || { tail -5 logs/plan.log; echo "PLAN FAILED" | tee -a summary.txt; finish 22; }
  echo "LIN pre-flight done: its receipt and lin_plan.json" | tee -a summary.txt
  finish 0
fi
python lin_reduce.py --lane-head "$E4B_SHA" --lane-tree "$TREE" --out lin_verdict.json $RF . > logs/reduce.log 2>&1; rc=$?
echo "reduce rc=$rc $(tail -1 logs/reduce.log | cut -c1-400)" | tee -a summary.txt
[ "$rc" = 0 ] && [ -s lin_verdict.json ] || { tail -5 logs/reduce.log; echo "REDUCER FAILED" | tee -a summary.txt; finish 22; }
n=$(ls receipts/ | grep -c -E "^lin_s${SEED}_r[0-9]+_[a-z_]+\.json$")
echo "LIN seed $SEED done: $n of $NPROC receipts" | tee -a summary.txt
[ "$n" = "$NPROC" ] && finish 0 || finish 11
