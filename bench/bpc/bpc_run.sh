#!/bin/bash
# bench/bpc/bpc_run.sh -- lane BPC, BOX side (bench/bpc/BPC-PREREG.md; #2298). BPH's runner (bench/bph/bph_run.sh at
# registration/bph 3af3a7df, BPH Amendment 6) by named substitution. Started by bench/tc1/tc1_drive.sh as its TC1_RUNNER
# (TC1_EXTRA_STAGE carries this file, bpc_micro.py, bpc_reduce.py, the vendored bph_box.py and bph_reduce.py,
# bench/p140/p140_box.py, bench/common/host_facts.py and the data slice data.json), so it speaks tc1_drive's contract: the
# nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt one line per finished phase, TC1_EXIT_CODE.<nonce> /
# TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end -- a refusal writes them too.
# Part A: bpc_micro.py (no model). Then the gate (BPC-PREREG-AMENDMENT-1.md, A1.1): Part B runs only if A1 HELD and A3
# HELD, recomputed from micro.json by the registered rule; otherwise the box records why, fetches nothing and finishes
# after Part A (the reducer reads Q1 and P5 as NOT RUN). Part B: BPH's box twice, each process its own load and directory
# -- S with E4B_BACKWARD_PREFETCH_CHUNK_MB unset, C with it at 16 (set here for that process alone, its environment
# dumped) -- each followed by BPH's reducer; then bpc_reduce.py. A failed part is recorded and the reducer reads what
# exists.
# Refusals: env lever set 9, pins/tripwire 9, CUDA unusable 18, torch not the pin 28, card class 15, disk 13, host RAM 16,
# the host's loop under its floor 33, data slice 19, a dud box or the fetch 10, self-tests 21, premise 25, reducer 22.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
say(){ echo "[$(date -u +%FT%TZ)] bpc: $*"; }
SRC=/root/bpc-e4bsrc                   # the premise's test tree: outside $W, so tc1_drive's rsync never copies it back
finish(){ local rc=$1; rm -rf "$SRC"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
# ---- the registered pins (BPF-PREREG.md "The run", kept by BPH-PREREG.md and BPC-PREREG.md)
GNF4_PIN=30adb1bfa76f95f9ce4a4c29734b8f36de907eca                    # grouped-nf4-gemm 0.51.0, e4b CI's kernel commit
TORCH_WANT=2.8.0+cu128
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5    # P140's data slice (P137 Amendment 1)
PREMISE_PASSED=218                                                    # BPH's 181 + bpf_chunked 37 (BPC Amendment 1, A1.6)
MIN_DISK_GB=120; MIN_RAM_GB=56                                       # BPH Amendment 6, A6.2 (BPC-PREREG.md): MemTotal in GiB
MOPS_FLOOR=26.00; MOPS_PYTHON=311                                    # BPH Amendment 6, A6.1 (BPC-PREREG.md): the best of three probe calls
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
# ---- every lever at its default: no e4b / grouped-nf4-gemm / trainer variable but the launcher's two pins
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^(LAYER_MAJOR|OFFLOAD_EXPERTS|OFFLOAD_PIN|TRAIN_ARENA|TRITON_INTERPRET)$' \
      | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || { echo "ENV REFUSED: lever variable(s) set: $BAD" | tee -a summary.txt; finish 9; }
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # RPR's: in the box process's starting environment, for the probe's deterministic mode
echo "KNOBS e4b=$E4B_SHA gnf4=$GNF4_SHA model=$QWEN@$QWEN_REV min_disk_gb=$MIN_DISK_GB min_ram_gb=$MIN_RAM_GB cublas=$CUBLAS_WORKSPACE_CONFIG" | tee -a summary.txt
for f in bpc_micro.py bpc_reduce.py bph_box.py bph_reduce.py p140_box.py host_facts.py data.json; do [ -s "$W/$f" ] || { echo "STAGE MISSING: $f" | tee -a summary.txt; finish 9; }; done
# ---- the host's single-thread loop, before anything else runs on it: the launcher probe's own function, called from e4b's
# byte-identical bench/common/host_facts.py (staged flat into $W), so the loop runs on a function's locals exactly as the
# probe's does (a module-level copy of the loop reads about half as fast). Three calls, the largest kept (Amendment 6,
# A6.1: one call varies by more than a floor's margin). The image's Python (comparable only at the probe's minor). Under
# the floor, or another minor: a host refusal (rc 33).
CPU_PROBE=$(cd "$W" && python - <<'PYC' 2>/dev/null | tail -1
import sys
import host_facts
print(f"{sys.version_info[0]}{sys.version_info[1]} {max(host_facts.cpu_loop_mops() for _ in range(3)):.2f}")
PYC
)
read -r CPU_PY CPU_MOPS <<< "${CPU_PROBE:-none 0}"
echo "CPU_LOOP python=$CPU_PY mops=$CPU_MOPS floor=$MOPS_FLOOR" | tee -a summary.txt
python -c "import sys; sys.exit(0 if '$CPU_PY' == '$MOPS_PYTHON' and float('$CPU_MOPS' or 0) >= $MOPS_FLOOR else 1)" 2>/dev/null \
  || { echo "refused: the host's single-thread loop (python $CPU_PY, $CPU_MOPS Mops/s; floor $MOPS_FLOOR at python $MOPS_PYTHON)" \
         | tee -a summary.txt > REFUSAL; finish 33; }
# ---- refusals before anything is installed or fetched: CUDA, the torch pin, the card, the disk, the host RAM
CUDA_PROBE=$(python - <<'PYC' 2>/dev/null | tail -1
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
case "$CUDA_PROBE" in *"5090"*) ;; *) echo "refused: card class ($CUDA_PROBE), the lane registers the RTX 5090" | tee -a summary.txt > REFUSAL; finish 15;; esac
case "$CUDA_PROBE" in *" cc=12.0 "*) ;; *) echo "refused: compute capability ($CUDA_PROBE), registered 12.0" | tee -a summary.txt > REFUSAL; finish 15;; esac
free_gb=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge "$MIN_DISK_GB" ] || { echo "BOX REFUSED: ${free_gb:-?} GB free on /root < $MIN_DISK_GB GB" | tee -a summary.txt; finish 13; }
ram_gb=$(awk '/^MemTotal:/{print int($2/1048576)}' /proc/meminfo)
[ "${ram_gb:-0}" -ge "$MIN_RAM_GB" ] || { echo "BOX REFUSED: ${ram_gb:-?} GiB host RAM < $MIN_RAM_GB GiB" | tee -a summary.txt; finish 16; }
got=$(sha256sum "$W/data.json" | cut -d" " -f1)
[ "$got" = "$DATA_SHA" ] || { echo "DATA REFUSED: data.json is $got, registered $DATA_SHA" | tee -a summary.txt; finish 19; }
echo "BPC_DATA staged, sha256 $got (registered)" | tee -a summary.txt
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep -E "Model name|^CPU\(s\)" | tee -a forensics.txt; grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
# ---- install: the launch commit's e4b and the pinned kernel, torch held at the image's
command -v git >/dev/null 2>&1 || perl -e 'alarm 600; exec @ARGV' sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || { tail -3 logs/apt_git.log; echo "GIT INSTALL FAIL" | tee -a summary.txt; finish 9; }
echo "torch==${TORCH_WANT%%+*}" > constraints.txt
say "install: gnf4 @$GNF4_SHA + e4b @$E4B_SHA, transformers 5.18.0, bitsandbytes 0.50.2, huggingface_hub < 2"
perl -e 'alarm 2400; exec @ARGV' python -m pip install -q --no-input --prefer-binary -c constraints.txt \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" \
  "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors sentencepiece "huggingface_hub>=0.23,<2" pytest numpy > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; echo "PIP FAIL" | tee -a summary.txt; finish 9; }
python - <<'PYT' > logs/tripwire.log 2>&1 || { cat logs/tripwire.log; echo "TRIPWIRE FAIL" | tee -a summary.txt; finish 9; }
import importlib.metadata as md, inspect, json, os
import torch, transformers
for dist, want in (("experts4bit-qlora", os.environ["E4B_SHA"]), ("grouped-nf4-gemm", os.environ["GNF4_SHA"])):
    got = json.loads(md.distribution(dist).read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
    assert got == want, f"{dist}: installed {got} != pinned {want}"
assert md.version("grouped-nf4-gemm") == "0.51.0", md.version("grouped-nf4-gemm")
assert transformers.__version__ == "5.18.0", transformers.__version__
assert md.version("bitsandbytes") == "0.50.2", md.version("bitsandbytes")
assert int(md.version("huggingface_hub").split(".")[0]) < 2, md.version("huggingface_hub")
assert torch.__version__ == "2.8.0+cu128", torch.__version__
assert torch.cuda.get_device_capability() == (12, 0), torch.cuda.get_device_capability()
from experts4bit_qlora.engines import layer_major as lm
assert "moe_group" in inspect.signature(lm.layer_major_step).parameters, "this e4b predates the lane's change (#2246)"
assert lm.XMB_SUPPORTED == ("Qwen3MoeForCausalLM", "MixtralForCausalLM", "OlmoeForCausalLM"), lm.XMB_SUPPORTED
assert hasattr(lm, "_XMB_VERIFIED") and set(lm.XMB_STATS) == {"guard", "dispatches", "micro_batches"}
from experts4bit_qlora.engines import ckpt_offload, fast, route_plan
assert route_plan.ENV == "E4B_ROUTE_PLAN_REUSE" and hasattr(route_plan, "RoutePlanMismatchError"), "this e4b predates RPR (#2248)"
assert fast.dispatch_plan is route_plan.dispatch_plan and ckpt_offload.CKPT_DEFAULT_MODE == "reentrant"
assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
assert not any(os.environ.get(k) for k in ("E4B_ROUTE_PLAN_REUSE", "E4B_TRAIN_DETERMINISTIC", "E4B_TRAIN_DET_GATHER",
                                           "E4B_BACKWARD_PREFETCH", "E4B_OFFLOAD_STATS"))
from experts4bit_qlora.engines import offload
assert offload.BPF_ENV == "E4B_BACKWARD_PREFETCH", "this e4b predates BPF (#2274)"
assert set(offload.BPF_STATS) == {"linked", "issued", "consumed", "ready", "in_flight", "unused", "backward_sync"}
assert callable(offload.reset_backward_prefetch_stats) and hasattr(offload._ExpertOffload, "_stage_bpf")
assert offload.BPF_CHUNK_ENV == "E4B_BACKWARD_PREFETCH_CHUNK_MB", "this e4b predates BPC's change (#2298)"
assert callable(offload._copy_in_pieces) and set(offload.BPF_CHUNK_STATS) == {"chunked", "pieces"}
assert not os.environ.get("E4B_BACKWARD_PREFETCH_CHUNK_MB")
import nf4_grouped, nf4_qlora, nf4_route  # noqa: F401  (the kernels enable_fast_train routes through, and their counters)
assert hasattr(nf4_qlora, "LORA_PATH_STATS") and hasattr(nf4_grouped, "PREFILL_BM_STATS") and hasattr(nf4_route, "ROUTE_STATS")
print("bpc tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      transformers.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PYT
cat logs/tripwire.log | tee -a summary.txt
pip freeze 2>/dev/null | grep -i -E "^(torch|triton|transformers|bitsandbytes|huggingface.hub|accelerate|safetensors|numpy|httpx2?|grouped-nf4-gemm|experts4bit-qlora)[= @]" > versions.txt
for st in bph_reduce.py bph_box.py bpc_micro.py bpc_reduce.py; do
  python "$st" --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { echo "SELF-TEST FAILED: $st" | tee -a summary.txt; finish 21; }
done
# ---- the premise, on THIS card, before anything is fetched: the change's tests, layer-major's, the hold's; exact count, no skip
perl -e 'alarm 600; exec @ARGV' git clone -q https://github.com/pjordanandrsn/experts4bit-qlora.git "$SRC" > logs/clone.log 2>&1 \
  && git -C "$SRC" checkout -q "$E4B_SHA" || { echo "CLONE FAIL (the premise's tests)" | tee -a summary.txt; finish 9; }
(cd "$SRC" && perl -e 'alarm 1800; exec @ARGV' python -m pytest tests/test_route_plan_reuse.py tests/test_layer_major.py \
  tests/test_offload_hold.py tests/test_offload.py tests/test_layer_major_xmb.py tests/test_backward_prefetch.py tests/test_bpf_chunked.py \
  -q -rs -p no:cacheprovider) > logs/premise.log 2>&1
rc=$?; { echo -n "premise rc=$rc: "; tail -1 logs/premise.log; } | tee -a summary.txt
grep -a "^SKIPPED" logs/premise.log | tee -a summary.txt
if [ "$rc" = 0 ] && tail -1 logs/premise.log | grep -Eq "^=* ?$PREMISE_PASSED passed(, [0-9]+ warnings?)? in "; then
  echo "premise ok ($PREMISE_PASSED passed, none skipped)" | tee -a summary.txt
else
  echo "premise failed rc=$rc" | tee -a summary.txt > REFUSAL; finish 25
fi
# ---- Part A: the mechanism, no model (a failure is recorded: the reducer reads A as UNTESTED)
say "part A: the copy engine's queue (bpc_micro.py)"
perl -e 'alarm 1200; exec @ARGV' python bpc_micro.py --outdir "$W" > logs/micro.log 2>&1
rc=$?; { echo "micro rc=$rc"; grep -a "^BPC_MICRO_VERDICT" logs/micro.log | tail -1; } | tee -a summary.txt
[ "$rc" = 0 ] || { tail -6 logs/micro.log | cut -c1-300 | tee -a summary.txt; echo "PART A FAILED (rc=$rc): A reads UNTESTED" | tee -a summary.txt; }
# ---- the gate (Amendment 1, A1.1): Part B only on A1 HELD and A3 HELD; otherwise no fetch, no Part B, a reading
python bpc_micro.py --gate "$W/micro.json" > logs/gate.log 2>&1
grc=$?; tail -1 logs/gate.log | tee -a summary.txt
if [ "$grc" != 0 ]; then
  echo "PART B NOT RUN (Part A gate): finished after Part A, nothing fetched" | tee -a summary.txt
  python bpc_reduce.py --dir "$W" --out "$W/verdict.json" 2>&1 | tee -a summary.txt
  [ "${PIPESTATUS[0]}" = 0 ] && [ -s verdict.json ] || { echo "REDUCER FAILED" | tee -a summary.txt; finish 22; }
  finish 0
fi
# ---- the checkpoint
say "fetch $QWEN @$QWEN_REV"
snap=$(perl -e 'alarm 3600; exec @ARGV' python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','merges.txt','vocab.json'], max_workers=8))" 2> logs/fetch.log | tail -1)
[ -d "$snap" ] || { tail -5 logs/fetch.log; echo "FETCH FAILED" | tee -a summary.txt; finish 10; }
echo "FETCH $QWEN@$QWEN_REV $(du -shL "$snap" | cut -f1)" | tee -a summary.txt
# ---- Part B: BPH's box twice, one process each (S: the knob unset; C: 16 MiB pieces), each followed by BPH's reducer
run_box(){                                         # $1 = S or C, $2 = the knob's value ("" = unset)
  local p=$1 chunk=$2; mkdir -p "$W/$p"
  say "part B, process $p (E4B_BACKWARD_PREFETCH_CHUNK_MB=${chunk:-unset}): BPH's box"
  if [ -n "$chunk" ]; then
    (export E4B_BACKWARD_PREFETCH_CHUNK_MB="$chunk"; env | grep -E '^E4B_' > "$W/$p/env.txt"
     perl -e 'alarm 4000; exec @ARGV' python bph_box.py --model "$snap" --revision "$QWEN_REV" --data data.json --outdir "$W/$p") > "logs/box_$p.log" 2>&1
  else
    (unset E4B_BACKWARD_PREFETCH_CHUNK_MB; env | grep -E '^E4B_' > "$W/$p/env.txt"
     perl -e 'alarm 4000; exec @ARGV' python bph_box.py --model "$snap" --revision "$QWEN_REV" --data data.json --outdir "$W/$p") > "logs/box_$p.log" 2>&1
  fi
  local rc=$?
  { echo "box $p rc=$rc"; grep -a "^BPH_LOAD" "logs/box_$p.log" | tail -1; } | tee -a summary.txt
  grep -a "^BPH_STOP\|^BPH_BUSY\|^BPH_RSS\|^BPH_PROBE" "logs/box_$p.log" | cut -c1-300 | tee -a summary.txt
  [ "$rc" = 0 ] || { tail -8 "logs/box_$p.log" | cut -c1-300 | tee -a summary.txt; echo "PROCESS $p FAILED (rc=$rc): the reducers read what exists" | tee -a summary.txt; }
  python bph_reduce.py --dir "$W/$p" --out "$W/$p/verdict.json" 2>&1 | sed "s/^/[$p] /" | tee -a summary.txt
}
run_box S ""
run_box C 16
python bpc_reduce.py --dir "$W" --out "$W/verdict.json" 2>&1 | tee -a summary.txt
[ "${PIPESTATUS[0]}" = 0 ] && [ -s verdict.json ] || { echo "REDUCER FAILED" | tee -a summary.txt; finish 22; }
finish 0
