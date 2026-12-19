#!/bin/bash
# bench/bxs/bxs_run.sh -- lane BXS, BOX side (bench/bxs/BXS-PREREG.md; #2307). BIX's runner (bench/bix/bix_run.sh) by
# named substitution: the host's single-thread loop in a band (12.00 to 22.00, rc 33 outside it) in place of BIX's floor,
# host RAM at 60 GiB (rc 16), BXS's names; plus four additions (Amendment 1, A1.6): the staged files checked against
# staged.sha256 (rc 9), the gate's self-test (rc 21) and run after BIX's reducer (rc 22), the memory forensics around the
# box script and the CPU loop after the run (REPORTING). BIX's box script and reducer run unchanged. Started by
# bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file, staged.sha256, bix_box.py, bix_reduce.py,
# bxs_gate.py, bench/p140/p140_box.py, bench/common/host_facts.py and the data slice data.json), so it speaks tc1_drive's contract: the
# nonce handshake
# (TC1_RUN_NONCE within 30 s), summary.txt one line per finished phase, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> /
# TP_DONE.<nonce> at the end -- a refusal writes them too.
# One process (bix_box.py): one load of Qwen3-30B-A3B, the warm-up, the census, the interleaved speed run (arms off, bpf,
# bpfx and idx at moe_group 1 and 4: E4B_BACKWARD_PREFETCH and E4B_BACKWARD_INDEX_CACHE, sixteen presentations a step,
# route-plan reuse on in all), the busy times and the identity probe; then BIX's reducer, then BXS's gate.
# Refusals: env lever set 9, pins/tripwire 9, CUDA unusable 18, torch not the pin 28, card class 15, disk 13, host RAM 16,
# the host's loop outside its band 33, data slice 19, a dud box or the fetch 10, self-tests 21, premise 25, reducer 22.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
say(){ echo "[$(date -u +%FT%TZ)] bxs: $*"; }
SRC=/root/bxs-e4bsrc                   # the premise's test tree: outside $W, so tc1_drive's rsync never copies it back
finish(){ local rc=$1; rm -rf "$SRC"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
# ---- the registered pins (BIX-PREREG.md, "Runs, cost and the guards", kept by BXS-PREREG.md)
GNF4_PIN=30adb1bfa76f95f9ce4a4c29734b8f36de907eca                    # grouped-nf4-gemm 0.51.0, e4b CI's kernel commit
TORCH_WANT=2.8.0+cu128
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5    # P140's data slice (P137 Amendment 1)
PREMISE_PASSED=222                                                    # BPH's 181 (RPX's 136 + backward_prefetch 45) + backward_index_cache 41
MIN_DISK_GB=120; MIN_RAM_GB=60                                       # BXS-PREREG.md, "The host": GiB of min(MemTotal, the cgroup limit)
MOPS_LO=12.00; MOPS_HI=22.00; MOPS_PYTHON=311                        # BXS-PREREG.md, "The host": the best of three probe calls, in the band
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
# ---- every lever at its default: no e4b / grouped-nf4-gemm / trainer variable but the launcher's two pins
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^(LAYER_MAJOR|OFFLOAD_EXPERTS|OFFLOAD_PIN|TRAIN_ARENA|TRITON_INTERPRET)$' \
      | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || { echo "ENV REFUSED: lever variable(s) set: $BAD" | tee -a summary.txt; finish 9; }
# ---- no credentials on the box (BIX Amendment 2, A2.4; BXS-PREREG.md, "The host"): the model is not gated
{ [ -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}${HF_TOKEN_PATH:-}" ] && [ ! -e /root/.cache/huggingface/token ]; } \
  || { echo "CREDENTIAL REFUSED: a Hugging Face token is present (HF_TOKEN, HUGGING_FACE_HUB_TOKEN, HF_TOKEN_PATH or /root/.cache/huggingface/token)" | tee -a summary.txt; finish 9; }
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # RPR's: in the box process's starting environment, for the probe's deterministic mode
echo "KNOBS e4b=$E4B_SHA gnf4=$GNF4_SHA model=$QWEN@$QWEN_REV min_disk_gb=$MIN_DISK_GB min_ram_gb=$MIN_RAM_GB cublas=$CUBLAS_WORKSPACE_CONFIG" | tee -a summary.txt
for f in staged.sha256 bix_box.py bix_reduce.py bxs_gate.py p140_box.py host_facts.py data.json; do [ -s "$W/$f" ] || { echo "STAGE MISSING: $f" | tee -a summary.txt; finish 9; }; done
# ---- the staged code is the registered code (BXS-PREREG.md, "Runs, cost and the guards"): flat names, staged.sha256
(cd "$W" && sha256sum -c --quiet staged.sha256) > logs/staged.log 2>&1 \
  || { cat logs/staged.log | tee -a summary.txt; echo "STAGED REFUSED: a staged file is not the registered bytes" | tee -a summary.txt; finish 9; }
echo "STAGED ok ($(wc -l < "$W/staged.sha256") files)" | tee -a summary.txt
# ---- the host's single-thread loop, before anything else runs on it: the launcher probe's own function, called from e4b's
# byte-identical bench/common/host_facts.py (staged flat into $W), so the loop runs on a function's locals exactly as the
# probe's does (a module-level copy of the loop reads about half as fast). Three calls, the largest kept (BPH Amendment 6,
# A6.1: one call varies by more than a floor's margin). The image's Python (comparable only at the probe's minor). Outside
# the band [MOPS_LO, MOPS_HI], or another minor: a host refusal (rc 33).
CPU_PROBE=$(cd "$W" && python - <<'PYC' 2>/dev/null | tail -1
import sys
import host_facts
print(f"{sys.version_info[0]}{sys.version_info[1]} {max(host_facts.cpu_loop_mops() for _ in range(3)):.2f}")
PYC
)
read -r CPU_PY CPU_MOPS <<< "${CPU_PROBE:-none 0}"
echo "CPU_LOOP python=$CPU_PY mops=$CPU_MOPS band=$MOPS_LO-$MOPS_HI" | tee -a summary.txt
python -c "import sys; sys.exit(0 if '$CPU_PY' == '$MOPS_PYTHON' and $MOPS_LO <= float('$CPU_MOPS' or 0) <= $MOPS_HI else 1)" 2>/dev/null \
  || { echo "refused: the host's single-thread loop (python $CPU_PY, $CPU_MOPS Mops/s; band $MOPS_LO-$MOPS_HI at python $MOPS_PYTHON)" \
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
# host RAM (BXS-PREREG.md, "The host"; BIX Amendment 2, A2.3): the smaller of MemTotal and this box's own memory limit (cgroup v2, else v1), in GiB
host_ram_gib(){ # meminfo, cgroup v2 memory.max, cgroup v1 memory.limit_in_bytes
  local kb lim
  kb=$(awk '/^MemTotal:/{print $2}' "$1" 2>/dev/null); [ -n "$kb" ] || { echo 0; return; }
  lim=$(cat "$2" 2>/dev/null || cat "$3" 2>/dev/null || echo max)
  case "$lim" in ''|max|*[!0-9]*) ;; *) [ $((lim / 1024)) -lt "$kb" ] && kb=$((lim / 1024));; esac
  echo $((kb / 1048576))
}
ram_gb=$(host_ram_gib /proc/meminfo /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes)
[ "${ram_gb:-0}" -ge "$MIN_RAM_GB" ] || { echo "BOX REFUSED: ${ram_gb:-?} GiB host RAM < $MIN_RAM_GB GiB" | tee -a summary.txt; finish 16; }
got=$(sha256sum "$W/data.json" | cut -d" " -f1)
[ "$got" = "$DATA_SHA" ] || { echo "DATA REFUSED: data.json is $got, registered $DATA_SHA" | tee -a summary.txt; finish 19; }
echo "BXS_DATA staged, sha256 $got (registered)" | tee -a summary.txt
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
assert "moe_group" in inspect.signature(lm.layer_major_step).parameters, "this e4b predates XMB's moe_group (#2246)"
assert lm.XMB_SUPPORTED == ("Qwen3MoeForCausalLM", "MixtralForCausalLM", "OlmoeForCausalLM"), lm.XMB_SUPPORTED
assert hasattr(lm, "_XMB_VERIFIED") and set(lm.XMB_STATS) == {"guard", "dispatches", "micro_batches"}
from experts4bit_qlora.engines import ckpt_offload, fast, route_plan
assert route_plan.ENV == "E4B_ROUTE_PLAN_REUSE" and hasattr(route_plan, "RoutePlanMismatchError"), "this e4b predates RPR (#2248)"
assert fast.dispatch_plan is route_plan.dispatch_plan and ckpt_offload.CKPT_DEFAULT_MODE == "reentrant"
assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
assert not any(os.environ.get(k) for k in ("E4B_ROUTE_PLAN_REUSE", "E4B_TRAIN_DETERMINISTIC", "E4B_TRAIN_DET_GATHER",
                                           "E4B_BACKWARD_PREFETCH", "E4B_BACKWARD_INDEX_CACHE", "E4B_OFFLOAD_STATS"))
from experts4bit_qlora.engines import offload
assert offload.BPF_ENV == "E4B_BACKWARD_PREFETCH", "this e4b predates BPF (#2274)"
assert set(offload.BPF_STATS) == {"linked", "issued", "consumed", "ready", "in_flight", "unused", "backward_sync"}
assert callable(offload.reset_backward_prefetch_stats) and hasattr(offload._ExpertOffload, "_stage_bpf")
import nf4_grouped, nf4_qlora, nf4_route  # noqa: F401  (the kernels enable_fast_train routes through, and their counters)
assert hasattr(nf4_qlora, "LORA_PATH_STATS") and hasattr(nf4_grouped, "PREFILL_BM_STATS") and hasattr(nf4_route, "ROUTE_STATS")
from experts4bit_qlora.engines import index_cache, train_determinism
assert index_cache.ENV == "E4B_BACKWARD_INDEX_CACHE", "this e4b predates BIX's change (#2303)"
assert index_cache.capacity(48, 4, 1) == 1920 and index_cache.capacity(48, 4, 4) == 1200 and hasattr(lm, "_step")
assert callable(train_determinism.deterministic_backward)
assert nf4_grouped._UPLOAD_MEMO_SIZE == 8 and isinstance(nf4_grouped._RINGS, dict) and nf4_grouped._host_reuse_enabled()
assert {"upload_hits", "upload_misses"} <= set(nf4_grouped.HOST_REUSE_STATS)
print("bxs tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      transformers.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PYT
cat logs/tripwire.log | tee -a summary.txt
pip freeze 2>/dev/null | grep -i -E "^(torch|triton|transformers|bitsandbytes|huggingface.hub|accelerate|safetensors|numpy|httpx2?|grouped-nf4-gemm|experts4bit-qlora)[= @]" > versions.txt
python bix_reduce.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { echo "REDUCER SELF-TEST FAILED" | tee -a summary.txt; finish 21; }
python bix_box.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { echo "BOX SELF-TEST FAILED" | tee -a summary.txt; finish 21; }
python bxs_gate.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { echo "GATE SELF-TEST FAILED" | tee -a summary.txt; finish 21; }
# ---- the premise, on THIS card, before anything is fetched: the change's tests, layer-major's, the hold's; exact count, no skip
perl -e 'alarm 600; exec @ARGV' git clone -q https://github.com/pjordanandrsn/experts4bit-qlora.git "$SRC" > logs/clone.log 2>&1 \
  && git -C "$SRC" checkout -q "$E4B_SHA" || { echo "CLONE FAIL (the premise's tests)" | tee -a summary.txt; finish 9; }
(cd "$SRC" && perl -e 'alarm 1800; exec @ARGV' python -m pytest tests/test_route_plan_reuse.py tests/test_layer_major.py \
  tests/test_offload_hold.py tests/test_offload.py tests/test_layer_major_xmb.py tests/test_backward_prefetch.py \
  tests/test_backward_index_cache.py \
  -q -rs -p no:cacheprovider) > logs/premise.log 2>&1
rc=$?; { echo -n "premise rc=$rc: "; tail -1 logs/premise.log; } | tee -a summary.txt
grep -a "^SKIPPED" logs/premise.log | tee -a summary.txt
if [ "$rc" = 0 ] && tail -1 logs/premise.log | grep -Eq "^=* ?$PREMISE_PASSED passed(, [0-9]+ warnings?)? in "; then
  echo "premise ok ($PREMISE_PASSED passed, none skipped)" | tee -a summary.txt
else
  echo "premise failed rc=$rc" | tee -a summary.txt > REFUSAL; finish 25
fi
# ---- the checkpoint
say "fetch $QWEN @$QWEN_REV"
snap=$(perl -e 'alarm 3600; exec @ARGV' python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','merges.txt','vocab.json'], max_workers=8))" 2> logs/fetch.log | tail -1)
[ -d "$snap" ] || { tail -5 logs/fetch.log; echo "FETCH FAILED" | tee -a summary.txt; finish 10; }
echo "FETCH $QWEN@$QWEN_REV $(du -shL "$snap" | cut -f1)" | tee -a summary.txt
# ---- one process: the load, the warm-up, the census, the speed run, the probe
say "the warm-up, the census, the speed run, the busy times and the probe, one process"
# ---- memory forensics around the box script (Amendment 1, A1.1; REPORTING, but an oom_kill makes the reading VOID):
# the memory cgroup's events (v2 memory.events, else v1 memory.oom_control) and /proc/vmstat's pgmajfault, before and after
mem_snap(){ python - "$1" <<'PYM' 2>/dev/null
import json, sys
def rd(p):
    try:
        with open(p) as f:
            return f.read()
    except OSError:
        return None
def kv(text):
    out = {}
    for ln in (text or "").splitlines():
        k, _, v = ln.strip().partition(" ")
        if v.strip().lstrip("-").isdigit():
            out[k] = int(v)
    return out
v2, v1 = rd("/sys/fs/cgroup/memory.events"), rd("/sys/fs/cgroup/memory/memory.oom_control")
src = "v2" if v2 is not None else ("v1" if v1 is not None else None)
json.dump({"events_source": src, "events": kv(v2 if v2 is not None else v1),
           "pgmajfault": kv(rd("/proc/vmstat")).get("pgmajfault")}, open(sys.argv[1], "w"))
PYM
}
mem_snap "$W/mem_before.json"
perl -e 'alarm 7200; exec @ARGV' python bix_box.py --model "$snap" --revision "$QWEN_REV" --data data.json --outdir "$W" > logs/box.log 2>&1
rc=$?
mem_snap "$W/mem_after.json"
python - "$W" <<'PYF' 2>/dev/null | tee -a summary.txt
import json, os, sys
W = sys.argv[1]
def ld(n):
    try:
        with open(os.path.join(W, n)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
b, a = ld("mem_before.json"), ld("mem_after.json")
def delta(k, get):
    x, y = (get(b) if b else None), (get(a) if a else None)
    return y - x if isinstance(x, int) and isinstance(y, int) else None
out = {"before": b, "after": a,
       "oom_delta": delta("oom", lambda d: (d.get("events") or {}).get("oom")),
       "oom_kill_delta": delta("oom_kill", lambda d: (d.get("events") or {}).get("oom_kill")),
       "pgmajfault_delta": delta("pgmajfault", lambda d: d.get("pgmajfault"))}
with open(os.path.join(W, "mem_forensics.json"), "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)
print("MEM_FORENSICS " + json.dumps({k: out[k] for k in ("oom_delta", "oom_kill_delta", "pgmajfault_delta")}))
PYF
{ echo "box rc=$rc"; grep -a "^BIX_LOAD" logs/box.log | tail -1; } | tee -a summary.txt
grep -a "^BIX_WARMUP\|^BIX_CENSUS\|^BIX_STOP\|^BIX_BUSY\|^BIX_RSS\|^BIX_PROBE" logs/box.log | cut -c1-400 | tee -a summary.txt
grep -a "^BIX_STEP" logs/box.log | tail -3 | cut -c1-600 | tee -a summary.txt
[ "$rc" = 0 ] || { tail -8 logs/box.log | cut -c1-300 | tee -a summary.txt; echo "THE BOX SCRIPT FAILED (rc=$rc): the reducer reads what exists" | tee -a summary.txt; }
python bix_reduce.py --dir "$W" --out "$W/verdict.json" 2>&1 | tee -a summary.txt
[ "${PIPESTATUS[0]}" = 0 ] && [ -s verdict.json ] || { echo "REDUCER FAILED" | tee -a summary.txt; finish 22; }
python bxs_gate.py --verdict "$W/verdict.json" --forensics "$W/mem_forensics.json" --out "$W/gate.json" 2>&1 | tee -a summary.txt
[ "${PIPESTATUS[0]}" = 0 ] && [ -s gate.json ] || { echo "GATE FAILED" | tee -a summary.txt; finish 22; }
# ---- the CPU loop after the run (Amendment 1, A1.2; REPORTING: a failure here is recorded only)
CPU_POST=$(cd "$W" && python - <<'PYC' 2>/dev/null | tail -1
import sys
import host_facts
print(f"{sys.version_info[0]}{sys.version_info[1]} {max(host_facts.cpu_loop_mops() for _ in range(3)):.2f}")
PYC
)
echo "CPU_LOOP_POST ${CPU_POST:-unread}" | tee -a summary.txt
finish 0
