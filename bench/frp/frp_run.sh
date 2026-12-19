#!/bin/bash
# bench/frp/frp_run.sh -- lane FRP, BOX side (bench/frp/FRP-PREREG.md; #2297). Lane XOF's runner (bench/xof/xof_run.sh,
# registration/xof) by named substitution: the lane and its run ids, the host RAM floor, the staged files, the box script and
# its reducer, the premise (adds tests/test_fp32_router.py), the tripwire (the package option exists), and the two
# processes (the package process: 20 rounds of P1, P4, B1; then the bench-switch process: F1-01 and F4-01).
# Started by bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file, frp_box.py, frp_reduce.py,
# bench/xnf/xnf_box.py, bench/xnf/xnf_reduce.py, bench/xfr/xfr_box.py, bench/frl/frl_router.py, bench/xmb/xmb_box.py,
# bench/p140/p140_box.py and the data slice data.json), so it speaks tc1_drive's contract: the
# nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt one line per
# finished phase, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end -- a refusal writes them too.
# Two processes (frp_box.py): the package process (one load with the package option at the router step, XMB's warm-up,
# 20 rounds of P1, P4, B1, the option set for each arm), then the bench-switch process (one load with FRL's switch, XMB's
# warm-up, F1-01 and F4-01 before its deadline); the reducer.
# Refusals: env lever set 9, pins/tripwire 9, CUDA unusable 18, torch not the pin 28, card class 15, disk 13, host RAM 16,
# data slice 19, a dud box or the fetch 10, self-tests 21, premise 25, reducer 22. Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
say(){ echo "[$(date -u +%FT%TZ)] frp: $*"; }
SRC=/root/frp-e4bsrc                   # the premise's test tree: outside $W, so tc1_drive's rsync never copies it back
finish(){ local rc=$1; rm -rf "$SRC"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs; START=$(date +%s)
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
# ---- the registered pins (FRP-PREREG.md: XOF's, with FRP's floors)
GNF4_PIN=30adb1bfa76f95f9ce4a4c29734b8f36de907eca                    # grouped-nf4-gemm 0.51.0, e4b CI's kernel commit
TORCH_WANT=2.8.0+cu128
# the registered run ids only, and a numeric deadline (XOF's Amendment 1); CUBLAS_WORKSPACE_CONFIG unset (XMB's environment)
RUN_ID=${TC1_RUN_ID:-}; DEADLINE=${TC1_DEADLINE_EPOCH:-}
case "$DEADLINE" in ''|*[!0-9]*) echo "DEADLINE REFUSED: TC1_DEADLINE_EPOCH='$DEADLINE'" | tee -a summary.txt; finish 9;; esac
case "$RUN_ID" in
  frp-olmoe-5090-[1-3]) ;;
  *) echo "RUN ID REFUSED: '$RUN_ID' is not a registered FRP run id" | tee -a summary.txt; finish 9;;
esac
unset CUBLAS_WORKSPACE_CONFIG
MODEL=allenai/OLMoE-1B-7B-0924-Instruct; MODEL_REV=7f1c97f440f06ce36705e4f2b843edb5925f4498
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5    # P140's data slice (P137 Amendment 1)
PREMISE_PASSED=109                                                     # XOF's 82 + tests/test_fp32_router.py's 27
MIN_DISK_GB=60
MIN_RAM_GB=64                                                         # FRP-PREREG.md's floors, RAM as Amendment 1 A1.9 (the disk's alone on its line: the launcher's preflight reads it)
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
# ---- every lever at its default: no e4b / grouped-nf4-gemm / trainer variable but the launcher's two pins
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^(LAYER_MAJOR|OFFLOAD_EXPERTS|OFFLOAD_PIN|TRAIN_ARENA|TRITON_INTERPRET)$' \
      | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || { echo "ENV REFUSED: lever variable(s) set: $BAD" | tee -a summary.txt; finish 9; }
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
echo "KNOBS e4b=$E4B_SHA gnf4=$GNF4_SHA model=$MODEL@$MODEL_REV min_disk_gb=$MIN_DISK_GB min_ram_gb=$MIN_RAM_GB" | tee -a summary.txt
for f in frp_box.py frp_reduce.py xnf_box.py xnf_reduce.py xfr_box.py frl_router.py xmb_box.py p140_box.py data.json; do [ -s "$W/$f" ] || { echo "STAGE MISSING: $f" | tee -a summary.txt; finish 9; }; done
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
echo "FRP_DATA staged, sha256 $got (registered)" | tee -a summary.txt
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
from experts4bit_qlora.engines import fast
assert "det_gather" in fast.FAST_TRAIN_STATS and not fast.det_gather_enabled(), "the gather lever: absent, or not at its default"
import nf4_grouped, nf4_qlora, nf4_route  # noqa: F401  (the kernels enable_fast_train routes through, and their counters)
assert hasattr(nf4_qlora, "LORA_PATH_STATS") and hasattr(nf4_grouped, "PREFILL_BM_STATS") and hasattr(nf4_route, "ROUTE_STATS")
import frl_router as FR  # the staged switch: the kernels package must not import, the registered variants
FR.refuse_kernels()
assert FR.VARIANTS == ("bf16", "fp32"), FR.VARIANTS
from experts4bit_qlora.engines import fp32_router as F  # the package option this lane measures
assert all(callable(getattr(F, n, None)) for n in ("enable_fp32_router", "disable_fp32_router", "fp32_router_calls")), \
    "this e4b predates the package option (#2296)"
print("frp tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      transformers.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PYT
cat logs/tripwire.log | tee -a summary.txt
pip freeze 2>/dev/null | grep -i -E "^(torch|triton|transformers|bitsandbytes|huggingface.hub|accelerate|safetensors|numpy|httpx2?|grouped-nf4-gemm|experts4bit-qlora)[= @]" > versions.txt
python frp_reduce.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { echo "REDUCER SELF-TEST FAILED" | tee -a summary.txt; finish 21; }
python frp_box.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { echo "BOX SELF-TEST FAILED" | tee -a summary.txt; finish 21; }
# ---- the premise, on THIS card, before anything is fetched: the change's tests, layer-major's, the hold's; exact count, no skip
perl -e 'alarm 600; exec @ARGV' git clone -q https://github.com/pjordanandrsn/experts4bit-qlora.git "$SRC" > logs/clone.log 2>&1 \
  && git -C "$SRC" checkout -q "$E4B_SHA" || { echo "CLONE FAIL (the premise's tests)" | tee -a summary.txt; finish 9; }
(cd "$SRC" && perl -e 'alarm 1800; exec @ARGV' python -m pytest tests/test_fp32_router.py tests/test_layer_major_xmb.py tests/test_layer_major.py \
  tests/test_offload_hold.py tests/test_rpf_families.py -q -rs -p no:cacheprovider) > logs/premise.log 2>&1
rc=$?; { echo -n "premise rc=$rc: "; tail -1 logs/premise.log; } | tee -a summary.txt
grep -a "^SKIPPED" logs/premise.log | tee -a summary.txt
if [ "$rc" = 0 ] && tail -1 logs/premise.log | grep -Eq "^=* ?$PREMISE_PASSED passed(, [0-9]+ warnings?)? in "; then
  echo "premise ok ($PREMISE_PASSED passed, none skipped)" | tee -a summary.txt
else
  echo "premise failed rc=$rc" | tee -a summary.txt > REFUSAL; finish 25
fi
# ---- the checkpoint
say "fetch $MODEL @$MODEL_REV"
# the fetch alarm: Amendment 1 (A1.6), XNF's and XMF's 3,600 s
snap=$(perl -e 'alarm 3600; exec @ARGV' python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$MODEL', revision='$MODEL_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','merges.txt','vocab.json'], max_workers=8))" 2> logs/fetch.log | tail -1)
[ -d "$snap" ] || { tail -5 logs/fetch.log; echo "FETCH FAILED" | tee -a summary.txt; finish 10; }
echo "FETCH $MODEL@$MODEL_REV $(du -shL "$snap" | cut -f1)" | tee -a summary.txt
# ---- two processes: the package process's 60 arms, then the bench-switch process's two arms
box(){  # process alarm_s [deadline]: one box process, its lines into summary.txt
  say "the $1 process: the load, the warm-up and its arms"
  perl -e "alarm $2; exec @ARGV" python frp_box.py --process "$1" ${3:+--deadline-epoch "$3"} --model "$snap" --revision "$MODEL_REV" \
    --data data.json --outdir "$W" > "logs/box_$1.log" 2>&1
  rc=$?
  { echo "box $1 rc=$rc"; grep -a "^FRP_LOAD\|^FRP_REFUSED" "logs/box_$1.log" | tail -1; } | tee -a summary.txt
  grep -a "^XMB_WARMUP\|^FRP_STOP\|^FRP_DEADLINE" "logs/box_$1.log" | cut -c1-400 | tee -a summary.txt
  grep -a "^FRP_ARM" "logs/box_$1.log" | cut -c1-400 | tee -a summary.txt
  [ "$rc" = 0 ] || { tail -8 "logs/box_$1.log" | cut -c1-300 | tee -a summary.txt; echo "THE $1 BOX PROCESS FAILED (rc=$rc): the reducer reads what exists" | tee -a summary.txt; }
  return $rc
}
DL=$DEADLINE                                                                       # numeric, refused above otherwise
P_WINDOW=$((DL - 600 - $(date +%s)))                                               # FRP-PREREG.md: the package process's window
[ "$P_WINDOW" -ge 3000 ] || { echo "refused: ${P_WINDOW}s for the package process, registered at least 3000s" | tee -a summary.txt > REFUSAL; finish 40; }
P_ALARM=$P_WINDOW; [ "$P_ALARM" -lt 6000 ] || P_ALARM=6000                          # XMB's 6,000 s, inside the deadline
box pkg "$P_ALARM"
prc=$?
if [ "$prc" = 4 ]; then                                                            # the class refusal
  echo "refused: the checkpoint is not OlmoeForCausalLM" | tee -a summary.txt > REFUSAL; finish 9
fi
F_DEADLINE=$((DL - 900)); F_ALARM=$((DL - 600 - $(date +%s)))                      # FRP-PREREG.md: the bench-switch process
if [ "$prc" = 0 ] && [ "$F_ALARM" -ge 900 ]; then
  box frl "$F_ALARM" "$F_DEADLINE"
else
  echo "FRP_FRL_SKIPPED pkg rc=$prc, ${F_ALARM}s before the bench-switch process's deadline" | tee -a summary.txt
fi
python frp_reduce.py --dir "$W" --out "$W/verdict.json" 2>&1 | tee -a summary.txt
[ "${PIPESTATUS[0]}" = 0 ] && [ -s verdict.json ] || { echo "REDUCER FAILED" | tee -a summary.txt; finish 22; }
finish 0
