#!/bin/bash
# bench/xff/xff_run.sh -- lane XFF, BOX side (bench/xff/XFF-PREREG.md; #2275). Lane XFR's runner (bench/xfr/xfr_run.sh on
# main) by named substitution: XFR -> XFF; the family (xff_family.env, read by xff_family.py before anything is installed:
# the model, its revision, the disk and RAM floors and the fetch and process alarms); the staged files (xff_box.py,
# xff_reduce.py, xff_family.py, xff_family.env, bench/xfr/xfr_box.py, bench/p140/p140_box.py, bench/frl/frl_router.py,
# bench/frl/frl_reduce.py and the data slice data.json); the tripwire's family lines (the class in XMB_SUPPORTED, the
# router's class and its registered source lines); the install alarm (1,200 s); and the box step (two processes,
# --router bf16 then --router fp32, then the reducer with --family). Started by
# bench/tc1/tc1_drive.sh as its TC1_RUNNER, so it speaks tc1_drive's contract: the nonce handshake (TC1_RUN_NONCE within
# 30 s), summary.txt one line per finished phase, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end --
# a refusal writes them too.
# Refusals: an unregistered xff_family.env 9, a gated family without a staged HF token 9 (Amendment 1), env lever set 9,
# pins/tripwire 9, CUDA unusable 18, torch not the pin 28, card class 15, disk 13, host RAM 16,
# data slice 19, a dud box or the fetch 10, self-tests 21, premise 25, reducer 22. Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
say(){ echo "[$(date -u +%FT%TZ)] xff: $*"; }
SRC=/root/xff-e4bsrc                   # the premise's test tree: outside $W, so tc1_drive's rsync never copies it back
finish(){ local rc=$1; rm -rf "$SRC"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
# ---- the registered pins (XFF-PREREG.md "The measurement"; XFR's)
GNF4_PIN=30adb1bfa76f95f9ce4a4c29734b8f36de907eca                    # grouped-nf4-gemm 0.51.0, e4b CI's kernel commit
TORCH_WANT=2.8.0+cu128
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5    # P140's data slice (P137 Amendment 1)
PREMISE_PASSED=72                                                     # test_layer_major_xmb 44 + test_layer_major 15 + test_offload_hold 13
# ---- the family: one row of xff_family.py, named by the staged xff_family.env (refused before anything is installed)
for f in xff_family.py xff_family.env; do [ -s "$W/$f" ] || { echo "STAGE MISSING: $f" | tee -a summary.txt; finish 9; }; done
mapfile -t FAMF < <(python "$W/xff_family.py" "$W/xff_family.env" 2> logs/family.log)
[ "${#FAMF[@]}" = 9 ] || { cat logs/family.log; echo "FAMILY REFUSED: xff_family.env is not one registered family" | tee -a summary.txt; finish 9; }
FAMILY=${FAMF[0]}; MODEL=${FAMF[1]}; MODEL_REV=${FAMF[2]}; MIN_DISK_GB=${FAMF[3]}; MIN_RAM_GB=${FAMF[4]}
N_LAYERS=${FAMF[5]}; FETCH_ALARM=${FAMF[6]}; PROCESS_ALARM=${FAMF[7]}; GATED=${FAMF[8]}
# Amendment 1: a gated repository (Mixtral) needs the token the driver stages; without it the fetch would fail on a paid box
# after the install. The token is never read or printed here, only tested for presence.
if [ "$GATED" = 1 ] && [ ! -s /root/.cache/huggingface/token ]; then
  echo "FAMILY REFUSED: $FAMILY's repository is gated and no Hugging Face token was staged" | tee -a summary.txt; finish 9
fi
[ "$GNF4_SHA" = "$GNF4_PIN" ] || { echo "PIN REFUSED: GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN" | tee -a summary.txt; finish 9; }
# ---- every lever at its default: no e4b / grouped-nf4-gemm / trainer variable but the launcher's two pins
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^(LAYER_MAJOR|OFFLOAD_EXPERTS|OFFLOAD_PIN|TRAIN_ARENA|TRITON_INTERPRET)$' \
      | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || { echo "ENV REFUSED: lever variable(s) set: $BAD" | tee -a summary.txt; finish 9; }
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
echo "KNOBS family=$FAMILY e4b=$E4B_SHA gnf4=$GNF4_SHA model=$MODEL@$MODEL_REV n_layers=$N_LAYERS min_disk_gb=$MIN_DISK_GB min_ram_gb=$MIN_RAM_GB fetch_alarm=$FETCH_ALARM process_alarm=$PROCESS_ALARM" | tee -a summary.txt
for f in xff_box.py xff_reduce.py xff_family.py xff_family.env xfr_box.py p140_box.py frl_router.py frl_reduce.py data.json; do [ -s "$W/$f" ] || { echo "STAGE MISSING: $f" | tee -a summary.txt; finish 9; }; done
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
echo "XFF_DATA staged, sha256 $got (registered)" | tee -a summary.txt
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep -E "Model name|^CPU\(s\)" | tee -a forensics.txt; grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a forensics.txt; df -h /root | tail -1 | tee -a forensics.txt
# ---- install: the launch commit's e4b and the pinned kernel, torch held at the image's
command -v git >/dev/null 2>&1 || perl -e 'alarm 600; exec @ARGV' sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || { tail -3 logs/apt_git.log; echo "GIT INSTALL FAIL" | tee -a summary.txt; finish 9; }
echo "torch==${TORCH_WANT%%+*}" > constraints.txt
say "install: gnf4 @$GNF4_SHA + e4b @$E4B_SHA, transformers 5.18.0, bitsandbytes 0.50.2, huggingface_hub < 2"
perl -e 'alarm 1200; exec @ARGV' python -m pip install -q --no-input --prefer-binary -c constraints.txt \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" \
  "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors sentencepiece "huggingface_hub>=0.23,<2" pytest numpy > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; echo "PIP FAIL" | tee -a summary.txt; finish 9; }
XFF_FAMILY_NAME=$FAMILY python - <<'PYT' > logs/tripwire.log 2>&1 || { cat logs/tripwire.log; echo "TRIPWIRE FAIL" | tee -a summary.txt; finish 9; }
import importlib, importlib.metadata as md, inspect, json, os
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
import nf4_grouped, nf4_qlora, nf4_route  # noqa: F401  (the kernels enable_fast_train routes through, and their counters)
assert hasattr(nf4_qlora, "LORA_PATH_STATS") and hasattr(nf4_grouped, "PREFILL_BM_STATS") and hasattr(nf4_route, "ROUTE_STATS")
import frl_router  # noqa: F401  (FRL's switch, staged beside this script)
assert frl_router.VARIANTS == ("bf16", "fp32") and callable(frl_router.apply) and callable(frl_router.set_tf32_off)
import xff_family, xfr_box  # noqa: E401  (the family table and XFR's box helpers, staged beside this script)
fam = xff_family.FAMILIES[os.environ["XFF_FAMILY_NAME"]]
assert fam["cls"] in lm.XMB_SUPPORTED and fam["cls"] in lm.SUPPORTED, (fam["cls"], lm.XMB_SUPPORTED)
mod, qual = fam["router"].split(":")
src = inspect.getsource(getattr(importlib.import_module(mod), qual).forward)
for line in fam["router_lines"]:
    assert line in src, f"{fam['router']}.forward lacks the registered line {line!r}"
assert callable(xfr_box.load) and callable(xfr_box.warmup) and callable(xfr_box.replay)
try:
    import kernels  # noqa: F401
    raise AssertionError("the kernels package imports: FRL's switch refuses it")
except ImportError:
    pass
print("xff tripwire OK", os.environ["XFF_FAMILY_NAME"], md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__,
      transformers.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PYT
cat logs/tripwire.log | tee -a summary.txt
pip freeze 2>/dev/null | grep -i -E "^(torch|triton|transformers|bitsandbytes|huggingface.hub|accelerate|safetensors|numpy|httpx2?|grouped-nf4-gemm|experts4bit-qlora)[= @]" > versions.txt
python xff_reduce.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { echo "REDUCER SELF-TEST FAILED" | tee -a summary.txt; finish 21; }
python xff_box.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { echo "BOX SELF-TEST FAILED" | tee -a summary.txt; finish 21; }
# ---- the premise, on THIS card, before anything is fetched: the change's tests, layer-major's, the hold's; exact count, no skip
perl -e 'alarm 600; exec @ARGV' git clone -q https://github.com/pjordanandrsn/experts4bit-qlora.git "$SRC" > logs/clone.log 2>&1 \
  && git -C "$SRC" checkout -q "$E4B_SHA" || { echo "CLONE FAIL (the premise's tests)" | tee -a summary.txt; finish 9; }
(cd "$SRC" && perl -e 'alarm 1800; exec @ARGV' python -m pytest tests/test_layer_major_xmb.py tests/test_layer_major.py tests/test_offload_hold.py \
  -q -rs -p no:cacheprovider) > logs/premise.log 2>&1
rc=$?; { echo -n "premise rc=$rc: "; tail -1 logs/premise.log; } | tee -a summary.txt
grep -a "^SKIPPED" logs/premise.log | tee -a summary.txt
if [ "$rc" = 0 ] && tail -1 logs/premise.log | grep -Eq "^=* ?$PREMISE_PASSED passed(, [0-9]+ warnings?)? in "; then
  echo "premise ok ($PREMISE_PASSED passed, none skipped)" | tee -a summary.txt
else
  echo "premise failed rc=$rc" | tee -a summary.txt > REFUSAL; finish 25
fi
# ---- the checkpoint
say "fetch $MODEL @$MODEL_REV"
snap=$(perl -e "alarm $FETCH_ALARM; exec @ARGV" python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$MODEL', revision='$MODEL_REV', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','merges.txt','vocab.json'], max_workers=8))" 2> logs/fetch.log | tail -1)
[ -d "$snap" ] || { tail -5 logs/fetch.log; echo "FETCH FAILED" | tee -a summary.txt; finish 10; }
echo "FETCH $MODEL@$MODEL_REV $(du -shL "$snap" | cut -f1)" | tee -a summary.txt
# ---- two processes, bf16 then fp32: the load, FRL's switch, the warm-up, the recorded passes, the replay
for v in bf16 fp32; do
  say "the $v process"
  perl -e "alarm $PROCESS_ALARM; exec @ARGV" python xff_box.py --family "$FAMILY" --router "$v" --model "$snap" --revision "$MODEL_REV" --data data.json \
    --outdir "$W" > "logs/box_$v.log" 2>&1
  rc=$?
  { echo "box $v rc=$rc"; grep -a "^XFF_LOAD\|^XFF_REFUSED\|^XFR REFUSED\|^SystemExit" "logs/box_$v.log" | tail -1; } | tee -a summary.txt
  grep -a "^XFR_WARMUP\|^XFF_STOP\|^XFF_PASS\|^XFF_ERROR\|^XFF_DONE" "logs/box_$v.log" | cut -c1-400 | tee -a summary.txt
  [ "$rc" = 0 ] || { tail -8 "logs/box_$v.log" | cut -c1-300 | tee -a summary.txt; echo "THE $v PROCESS FAILED (rc=$rc): the reducer reads what exists" | tee -a summary.txt; }
done
python xff_reduce.py --family "$FAMILY" --dir "$W" --out "$W/verdict.json" 2>&1 | tee -a summary.txt
[ "${PIPESTATUS[0]}" = 0 ] && [ -s verdict.json ] || { echo "REDUCER FAILED" | tee -a summary.txt; finish 22; }
finish 0
