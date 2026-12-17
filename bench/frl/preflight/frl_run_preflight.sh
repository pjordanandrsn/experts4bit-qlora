#!/bin/bash
# bench/frl/preflight/frl_run_preflight.sh -- lane FRL's GPU PRE-FLIGHT, BOX side (bench/frl/FRL-PREREG.md, Stage 0;
# #2224): a shake on one rented GPU, never a reading. Started by bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE
# carries this file, build_tiny.py, check_preflight.py, frl_checkpoint_keys.json and the kit's own files, flat:
# frl_measure_routes.py, frl_measure_steps.py, frl_router.py, frl_reduce.py, rfm_measure.py, rfm_family.py, htg_measure.py
# and htg_family.py; the driver's own stage list carries bench/tp4/tp4_alpaca.py), so it speaks tc1_drive's contract: the
# nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> /
# TP_DONE.<nonce> at the end -- a refusal writes them too. With the registration's pins (experts4bit-qlora at the launch
# commit, grouped-nf4-gemm 30adb1bf, transformers 5.18.0, bitsandbytes 0.50.2) on CUDA it:
#   1. builds a tiny stand-in per family (build_tiny.py: the pinned config with small widths, the real checkpoint's tensor
#      names and tokenizer, random weights) for qwen3, olmoe, qwen36 and mixtral;
#   2. runs part (a)'s eight processes per family, R1b C1b R2b C2b with FRL_ROUTER=bf16 then R1f C1f R2f C2f with fp32, as
#      frl_run_routes.sh runs them (Mixtral at its 4,096 tokens), through frl_measure_routes.py with --snap on the stand-in;
#   3. bakes tiny Mixtral's arena as HTG bakes it and runs part (b)'s sixteen step processes as frl_run_steps.sh runs them
#      (Rb Tb Rf Tf for seeds 1689, 2711, 3733, then seed 1689's four again), through frl_measure_steps.py;
#   4. runs each box's reducer (frl_reduce.py), check_preflight.py (the reducer's binding read against the stand-ins'
#      widths) and the lane reducer.
# A process that fails is counted and the rest still run, so one box reports every fault. Exit 0 only if every process
# exited 0 and every receipt bound; P1, P5, P6 and P7 on stand-ins are reported, never required. Nothing here creates,
# destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
# Each process gets its own kit's environment below (part (a): E4B_INFER_GEMV=0; part (b): HTG's), and nothing else.
unset FRL_ROUTER E4B_HYBRID_TRAIN_GATHER E4B_REFERENCE_EXPERT_ORDER E4B_INFER_GEMV E4B_TRAIN_DETERMINISTIC HTG_BATCH
say(){ echo "[$(date -u +%FT%TZ)] frl preflight: $*"; }
# The stand-ins, R1's work files and the arena live OUTSIDE $W (tc1_drive copies $W back); finish removes them.
PF=/root/frl-preflight
SAMPLER=
finish(){ local rc=$1; [ -n "$SAMPLER" ] && kill "$SAMPLER" 2>/dev/null; rm -rf "$PF"
  printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
: > summary.txt; mkdir -p logs data pf "$PF"
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
# grouped-nf4-gemm is the registration's pin. tc1_drive.sh fills an unset GNF4_SHA with its own default, so a launch that
# drops the variable would shake another kernel build: refused before anything is installed (9).
GNF4_PIN=30adb1bfa76f95f9ce4a4c29734b8f36de907eca
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
DS_ALPACA_SHA=5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb   # tp4_alpaca.py's output, as tc1_run.sh registers it
FAMILIES="qwen3 olmoe qwen36 mixtral"
MIXTRAL_REV=eba92302a2861cdc0098cc54bc9f17cb2c47eb61
THREADS=$(nproc); [ "$THREADS" -gt 16 ] && THREADS=16
# The free-disk floor: the install, four tiny stand-ins (about 2.5 GB), the arena and headroom. A box under it is refused
# before anything is installed (13, the launcher's host code for a disk fault).
MIN_DISK_GB=60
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
import importlib, importlib.metadata as md, importlib.util, inspect, json, os, torch
from experts4bit_qlora import Experts4bit, load_moe_4bit_streaming  # noqa: F401
from experts4bit_qlora._vendor import experts as vendored
from experts4bit_qlora.engines import hybrid as hy, hybrid_train as ht
from experts4bit_qlora.lora import ExpertsLoRA, reference_order_stats
from experts4bit_qlora.train import placement_manifest
from nvme_bake_nf4 import bake_nf4  # noqa: F401
from transformers.models.mixtral import modeling_mixtral as mx
from transformers.models.qwen3_moe import modeling_qwen3_moe as q
import frl_router  # noqa: F401  the switch, staged beside this script
for dist, want in (("experts4bit-qlora", os.environ["E4B_SHA"]), ("grouped-nf4-gemm", os.environ["GNF4_SHA"])):
    got = json.loads(md.distribution(dist).read_text("direct_url.json")).get("vcs_info", {}).get("commit_id")
    assert got == want, f"{dist}: installed {got} != pinned {want}"
assert md.version("transformers") == "5.18.0" and md.version("bitsandbytes") == "0.50.2", (md.version("transformers"), md.version("bitsandbytes"))
assert Experts4bit is vendored.Experts4bit, "Experts4bit resolves to an upstream class: the registration cites the vendored one"
assert "compute_dtype = base.compute_dtype if base.compute_dtype is not None" in inspect.getsource(ExpertsLoRA.forward)
assert reference_order_stats()["calls"] == 0 and not os.environ.get("E4B_REFERENCE_EXPERT_ORDER")
for name in ("_gather_mode", "_token_index", "_fold_rows", "_HybridProjTokFn", "hybrid_train_stats"):
    assert hasattr(ht, name), f"hybrid_train has no {name}: this e4b predates HTG's change"
assert hy.hybrid_available(), "the native CPU kernels are missing"
try:
    import kernels  # noqa: F401
except ImportError:
    pass
else:
    raise AssertionError("the kernels package imports: it could replace a router's forward, so the kit refuses")
spec = importlib.util.spec_from_file_location("rfm_family", "rfm_family.py")
fam = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fam)
routers = {"qwen3": (q.Qwen3MoeTopKRouter, ("router_logits = F.linear(hidden_states, self.weight)",
                     "router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)",
                     "router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)"))}
for name, row in fam.FAMILIES.items():
    mod, cls = row["router"].split(":")
    routers[name] = (getattr(importlib.import_module(mod), cls), row["router_lines"])
for name, (router, lines) in routers.items():
    src = inspect.getsource(router.forward)
    for line in lines:
        assert line in src, f"{name}: the router is not the registration's: {line!r} is missing"
    assert "bias" not in src and "correction" not in src, f"{name}: a bias or a score correction in the choice"
    assert src.rstrip().endswith("return router_logits, router_scores, router_indices"), name
assert "_, top_k_weights, top_k_index = self.gate(hidden_states)" in inspect.getsource(mx.MixtralSparseMoeBlock.forward)
m = placement_manifest(32, 8, 1.0)
assert len(m["tiers"]["vram"]) == 32 * 8 and not m["tiers"]["dram"] and not m["tiers"]["nvme"], "placement A: all in VRAM"
assert torch.cuda.is_available()
x = torch.ones(4, device="cuda")
print("frl preflight tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      torch.version.cuda, md.version("transformers"), md.version("bitsandbytes"), torch.cuda.get_device_name(),
      torch.cuda.get_device_capability(), float(x.sum()))
PYT
cat logs/tripwire.log | tee -a summary.txt
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep "Model name" | tee -a forensics.txt; grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
# The stand-ins' small files (config, index, tokenizer) are fetched through huggingface_hub, so RLG Amendment 1's decoder
# install and check go first: brotli>=1.2.0, and a br body decoded through httpx2 (10 if either fails).
perl -e 'alarm 600; exec @ARGV' python -m pip install -q --no-input --prefer-binary "brotli>=1.2.0" > logs/fetch_deps.log 2>&1 \
  && python -c "
import importlib.metadata as md, brotli, httpx2
body = bytes(range(256)) * 8192
got = httpx2.Response(200, headers={'Content-Encoding': 'br'}, content=brotli.compress(body)).read()
assert got == body, 'httpx2 decoded a br body to other bytes'
print('fetch decoder OK: brotli', md.version('brotli'), 'httpx2', md.version('httpx2'), 'huggingface_hub', md.version('huggingface_hub'))" >> logs/fetch_deps.log 2>&1 \
  || { tail -5 logs/fetch_deps.log; echo "preflight: FETCH DEPS FAILED" | tee -a summary.txt; finish 10; }
grep '^fetch decoder OK: ' logs/fetch_deps.log | tee -a summary.txt
pip freeze > versions.txt 2>/dev/null

say "dataset alpaca (tp4_alpaca.py: unsloth/alpaca-cleaned @ pinned revision)"
(cd "$W/data" && perl -e 'alarm 900; exec @ARGV' python "$W/tp4_alpaca.py" --out "$W/data/ds_alpaca.json") > logs/dataset_alpaca.log 2>&1 \
  || { tail -3 logs/dataset_alpaca.log; echo "DATASET FAIL" | tee -a summary.txt; finish 30; }   # 30: not a host code, not TC1's 29
GOT=$(sha256sum "$W/data/ds_alpaca.json" | cut -d' ' -f1)
[ "$GOT" = "$DS_ALPACA_SHA" ] || { echo "DATASET MISMATCH: $GOT != $DS_ALPACA_SHA" | tee -a summary.txt; finish 30; }
echo "dataset alpaca sha256=$GOT" | tee -a summary.txt

# The box's GPU memory, sampled every second for the summary's peak.
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > logs/gpu_memory.log 2>&1 &
SAMPLER=$!
FAILS=0
# run <dir> <tag> <environment and command...>: one step of the shake in <dir>, timed, its rc counted; never stops the box.
run(){ local dir=$1 tag=$2; shift 2
  local t0; t0=$(date +%s)
  (cd "$dir" && env "$@" > "logs/$tag.log" 2>&1)
  local rc=$? t=$(( $(date +%s) - t0 ))
  echo "$tag $rc" >> "$dir/rcs.txt"; echo "$tag $t" >> "$dir/times.txt"
  [ "$rc" = 0 ] || { FAILS=$((FAILS + 1)); { echo "--- $(basename "$dir") $tag rc=$rc"; tail -25 "$dir/logs/$tag.log"; } >> logs/faults.log; }
  echo "$(basename "$dir") $tag rc=$rc ${t}s $(tail -1 "$dir/logs/$tag.log" | cut -c1-160)" | tee -a summary.txt
  return "$rc"; }
# The family files the copied tables name, byte for byte as the kit's own (the reducer binds their sha256).
family_env(){ printf '# RFM Amendment 4: the %s family, a row of rfm_family.py. Staged beside rfm_run.sh by the manifest.\nRFM_FAMILY=%s\n' "$1" "$1"; }
htg_env(){ printf '# HTG Amendment 7: the mixtral family, a row of htg_family.py. Staged beside htg_run.sh by the manifest.\nHTG_FAMILY=mixtral\n'; }

# ---- part (a): each family's eight route processes, in frl_run_routes.sh's order and environment ----
rproc(){ local arm=$1 draw=$2 v=$3 tag="route_$1_$2_$3" router=bf16
  [ "$v" = f ] && router=fp32
  run "$D" "$tag" E4B_INFER_GEMV=0 FRL_ROUTER=$router perl -e 'alarm 2400; exec @ARGV' python "$W/frl_measure_routes.py" route \
      --arm "$arm" --draw "$draw" --snap "$snap" --ds "$W/data/ds_alpaca.json" --work "$WORK" --r1 "receipts/route_R_1_$v.json" \
      --out "receipts/$tag.json"; }
for FAM in $FAMILIES; do
  D=$W/pf/routes-$FAM; WORK=$PF/work-$FAM; snap=
  mkdir -p "$D/receipts" "$D/logs" "$WORK"; : > "$D/rcs.txt"; : > "$D/times.txt"
  [ "$FAM" = qwen3 ] || family_env "$FAM" > "$D/rfm_family.env"
  run "$D" build_tiny perl -e 'alarm 1800; exec @ARGV' python "$W/build_tiny.py" "$FAM" "$PF/snap-$FAM" \
    && snap=$(python -c "import json, sys; print(json.loads([x for x in open(sys.argv[1]) if x.startswith('{')][-1])['snapshot'])" "$D/logs/build_tiny.log")
  [ -n "$snap" ] && echo "$FAM: stand-in $(tail -1 "$D/logs/build_tiny.log" | cut -c1-200)" | tee -a summary.txt
  rproc R 1 b; rproc C 1 b; rproc R 2 b; rproc C 2 b
  rm -f "$WORK/inputs_R1.pt" "$WORK/logits_R1.pt"              # R1b's processes are done: R1f's files replace them
  rproc R 1 f; rproc C 1 f; rproc R 2 f; rproc C 2 f
  rm -rf "$WORK"
done

# ---- part (b): tiny Mixtral's arena, baked as HTG bakes it, and the sixteen step processes, as frl_run_steps.sh runs them ----
D=$W/pf/steps-mixtral
mkdir -p "$D/receipts" "$D/logs" "$D/captures" "$PF/arena"; : > "$D/rcs.txt"; : > "$D/times.txt"
htg_env > "$D/htg_family.env"
snap=$PF/snap-mixtral/$MIXTRAL_REV; ARENA=$PF/arena/mixtral.nf4
BAKE_KW=$(python "$W/htg_family.py" "$D/htg_family.env" | sed -n 6p)
run "$D" bake perl -e 'alarm 3600; exec @ARGV' python -c "from nvme_bake_nf4 import bake_nf4; bake_nf4('$snap', '$ARENA'$BAKE_KW)"
sproc(){ local arm=$1 v=$2 seed=$3 draw=$4 tag="step_$1_$2_$3_$4" flag=rows router=bf16
  [ "$arm" = T ] && flag=tokens
  [ "$v" = f ] && router=fp32
  run "$D" "$tag" HTG_BATCH=8 E4B_HYBRID_TRAIN_GATHER=$flag FRL_ROUTER=$router perl -e 'alarm 2400; exec @ARGV' \
      python "$W/frl_measure_steps.py" step --placement A --arm "$arm" --draw "$draw" --seed "$seed" --snap "$snap" \
      --arena "$ARENA" --captures captures --threads "$THREADS" --out "receipts/$tag.json"; }
for SEED in 1689 2711 3733; do
  sproc R b "$SEED" 1; sproc T b "$SEED" 1; sproc R f "$SEED" 1; sproc T f "$SEED" 1
done
sproc R b 1689 2; sproc T b 1689 2; sproc R f 1689 2; sproc T f 1689 2

# ---- the reducers: each box's own (as its box runs it), the stand-in check, the lane ----
for D in "$W"/pf/routes-* "$W/pf/steps-mixtral"; do
  run "$D" reduce python "$W/frl_reduce.py" .
  echo "$(basename "$D") reducer (the box's own; a family's stand-in records hidden 128, so its family block VOIDs there): $(tail -1 "$D/logs/reduce.log" | cut -c1-300)" | tee -a summary.txt
done
python "$W/check_preflight.py" "$W/pf" > logs/check_preflight.log 2>&1; CHECK=$?
grep -E '^PREFLIGHT ' logs/check_preflight.log | cut -c1-600 | tee -a summary.txt
[ "$CHECK" = 0 ] || tail -20 logs/check_preflight.log >> logs/faults.log

kill "$SAMPLER" 2>/dev/null; SAMPLER=
for D in "$W"/pf/routes-* "$W/pf/steps-mixtral"; do
  n=$(wc -l < "$D/rcs.txt" | tr -d ' '); ok=$(grep -c ' 0$' "$D/rcs.txt"); bad=$(grep -v ' 0$' "$D/rcs.txt" | cut -d' ' -f1 | tr '\n' ' ')
  echo "$(basename "$D"): $ok of $n exited 0${bad:+; not 0: $bad}" | tee -a summary.txt
  echo "$(basename "$D") seconds: $(tr '\n' ' ' < "$D/times.txt")" | tee -a summary.txt
done
echo "box peak GPU memory used: $(sort -n logs/gpu_memory.log 2>/dev/null | tail -1) MiB" | tee -a summary.txt
echo "FRL preflight done: $FAILS step(s) failed; check_preflight rc=$CHECK" | tee -a summary.txt
[ "$FAILS" = 0 ] && [ "$CHECK" = 0 ] && finish 0 || finish 11
