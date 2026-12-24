#!/bin/bash
# bench/ofp/ofp_run.sh -- lane OFP, BOX side (bench/ofp/OFP-PREREG.md). Started by bench/tc1/tc1_drive.sh as its TC1_RUNNER, so it
# speaks that driver's contract: the nonce handshake, summary.txt one line a finished phase, and TC1_EXIT_CODE.<nonce> /
# TC1_SUCCESS.<nonce> / TP_DONE.<nonce> at the end, a refusal included. After BIX's runner (bench/bix/bix_run.sh).
# Part P (ofp_peak.py) runs first and is reduced at once; part S (ofp_sustain.py) starts only when P was read whole and is not void.
# Codes: 9 a lever, a pin, a credential, a missing file, the install, the tripwire or another package tree; 10 a dud box or the fetch; 13 disk; 15 card;
# 16 host RAM; 18 CUDA unusable; 19 the data slice; 28 torch; 30 part P failed, void or not whole; 31 the same of part S;
# 32 the reducer; 33 the estimates are not the registered ones; 34 the premise; 130 interrupted. None is a code tc1_drive.sh itself exits with (20 to 26, 78).
# Nothing here creates, destroys or approves compute.
set -uo pipefail
W=/root/tc1; cd "$W" || exit 9
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
SRC=/root/ofp-e4bsrc                    # the premise's test tree, outside $W so the driver never copies it back
say(){ echo "[$(date -u +%FT%TZ)] ofp: $*"; }
finish(){ local rc=$1; rm -rf "$SRC"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
refuse(){ echo "REFUSED rc=$1: $2" | tee -a summary.txt | tee REFUSAL; finish "$1"; }
trap 'finish 130' INT TERM
# Every step that could hang has a limit, and all of them together end within BUDGET_S of the start.
BUDGET_S=6300
lim(){ local n=$1 left=$((BUDGET_S - SECONDS)); shift; [ "$left" -ge "$n" ] || n=$left; [ "$n" -gt 0 ] || return 142
  perl -e 'alarm shift; exec @ARGV or exit 127' "$n" "$@"; }
: > summary.txt; mkdir -p logs
export E4B_SHA=${E4B_SHA:?} GNF4_SHA=${GNF4_SHA:?}
GNF4_PIN=5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d                    # grouped-nf4-gemm 0.52.0, the release pip installs
PKG_TREE=95f35d24363353ac4e74d829f3c0d3f00df58cfd                    # experts4bit_qlora/ at the plan's base: what it calls main
TORCH_WANT=2.8.0+cu128
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5
MIN_DISK_GB=120; MIN_RAM_GB=60
FILES="ofp_common.py ofp_peak.py ofp_sustain.py ofp_reduce.py bix_box.py p140_box.py data.json"
PREMISE="tests/test_offload.py tests/test_offload_hold.py tests/test_layer_major.py tests/test_layer_major_xmb.py tests/test_backward_prefetch.py tests/test_backward_index_cache.py"
# ---- refusals that need nothing installed
[ "$GNF4_SHA" = "$GNF4_PIN" ] || refuse 9 "GNF4_SHA=$GNF4_SHA is not the registered $GNF4_PIN"
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^(LAYER_MAJOR|OFFLOAD_EXPERTS|OFFLOAD_PIN|TRAIN_ARENA|TRITON_INTERPRET)$' \
      | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || refuse 9 "lever variable(s) set: $BAD"
{ [ -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}${HF_TOKEN_PATH:-}" ] && [ ! -e /root/.cache/huggingface/token ]; } \
  || refuse 9 "a Hugging Face token is present; the model is not gated"
for f in $FILES; do [ -s "$W/$f" ] || refuse 9 "stage missing: $f"; done
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "KNOBS e4b=$E4B_SHA gnf4=$GNF4_SHA model=$QWEN@$QWEN_REV alloc=$PYTORCH_CUDA_ALLOC_CONF cublas=$CUBLAS_WORKSPACE_CONFIG" | tee -a summary.txt
CUDA_PROBE=$(lim 120 python - <<'PYC' 2>/dev/null | tail -1
# ofp cuda probe
import sys
try:
    import torch
except Exception as e:
    print(f"no-torch {type(e).__name__}"); sys.exit(0)
if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
    print(f"no-cuda torch {torch.__version__}"); sys.exit(0)
cc = torch.cuda.get_device_capability(0)
print(f"ok torch={torch.__version__} cc={cc[0]}.{cc[1]} name={torch.cuda.get_device_name(0).replace(' ', '_')}")
PYC
)
echo "CUDA_PROBE ${CUDA_PROBE:-none}" | tee -a summary.txt
case "$CUDA_PROBE" in ok*) ;; no-cuda*) refuse 18 "cuda unusable ($CUDA_PROBE)";; *) refuse 10 "dud box (${CUDA_PROBE:-no probe output})";; esac
case "$CUDA_PROBE" in *" torch=$TORCH_WANT "*) ;; *) refuse 28 "torch ($CUDA_PROBE), registered $TORCH_WANT";; esac
case "$CUDA_PROBE" in *" cc=12.0 "*5090*) ;; *) refuse 15 "card ($CUDA_PROBE), registered RTX 5090, compute capability 12.0";; esac
free_gb=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge "$MIN_DISK_GB" ] || refuse 13 "${free_gb:-?} GB free on /root, under $MIN_DISK_GB"
host_ram_gib(){ # the smaller of MemTotal and the cgroup limit (v2, else v1), GiB
  local kb lim
  kb=$(awk '/^MemTotal:/{print $2}' "$1" 2>/dev/null); [ -n "$kb" ] || { echo 0; return; }
  lim=$(cat "$2" 2>/dev/null || cat "$3" 2>/dev/null || echo max)
  case "$lim" in ''|max|*[!0-9]*) ;; *) [ $((lim / 1024)) -lt "$kb" ] && kb=$((lim / 1024));; esac
  echo $((kb / 1048576))
}
ram_gb=$(host_ram_gib /proc/meminfo /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes)
[ "${ram_gb:-0}" -ge "$MIN_RAM_GB" ] || refuse 16 "${ram_gb:-?} GiB host RAM, under $MIN_RAM_GB"
got=$(sha256sum "$W/data.json" | cut -d" " -f1)
[ "$got" = "$DATA_SHA" ] || refuse 19 "data.json is $got, registered $DATA_SHA"
lim 30 nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
{ lscpu | grep -E "Model name|^CPU\(s\)"; grep -E "MemTotal|MemAvailable" /proc/meminfo; echo "ram_gib $ram_gb free_gb $free_gb"; } | tee -a forensics.txt
# ---- install
command -v git >/dev/null 2>&1 || lim 300 sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || refuse 9 "git install failed"
echo "torch==${TORCH_WANT%%+*}" > constraints.txt
say "install"
lim 900 python -m pip install -q --no-input --prefer-binary -c constraints.txt \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" \
  "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors sentencepiece "huggingface_hub>=0.23,<2" pytest numpy > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; refuse 9 "pip install failed"; }
lim 180 python - <<'PYT' > logs/tripwire.log 2>&1 || { cat logs/tripwire.log; refuse 9 "tripwire: $(tail -1 logs/tripwire.log | cut -c1-200)"; }
# ofp tripwire
import importlib.metadata as md, json, os
import torch, transformers
for dist, want in (("experts4bit-qlora", os.environ["E4B_SHA"]), ("grouped-nf4-gemm", os.environ["GNF4_SHA"])):
    got = json.loads(md.distribution(dist).read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
    assert got == want, f"{dist}: installed {got}, pinned {want}"
assert transformers.__version__ == "5.18.0" and md.version("bitsandbytes") == "0.50.2", (transformers.__version__, md.version("bitsandbytes"))
assert torch.__version__ == "2.8.0+cu128", torch.__version__
import experts4bit_qlora
assert "site-packages" in experts4bit_qlora.__file__, f"not the installed package: {experts4bit_qlora.__file__}"
import ofp_common as C
from experts4bit_qlora.engines import index_cache, offload
assert offload.BPF_ENV == "E4B_BACKWARD_PREFETCH" and index_cache.ENV == "E4B_BACKWARD_INDEX_CACHE"
assert not C.refuse_levers(), C.refuse_levers()
print("ofp tripwire OK", md.version("experts4bit-qlora"), md.version("grouped-nf4-gemm"), torch.__version__, transformers.__version__)
PYT
tail -1 logs/tripwire.log | tee -a summary.txt
lim 60 pip freeze 2>/dev/null | grep -i -E "^(torch|triton|transformers|bitsandbytes|huggingface.hub|accelerate|safetensors|numpy|grouped-nf4-gemm|experts4bit-qlora)[= @]" > versions.txt
# ---- the registered estimates, on this card and install, from the model's config alone: another one leaves part P unread
SNAPSHOT="import sys; from huggingface_hub import snapshot_download
print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=sys.argv[1:], max_workers=8))"
cfg=$(lim 120 python -c "$SNAPSHOT" config.json 2> logs/fetch_config.log | tail -1)
[ -s "$cfg/config.json" ] || refuse 10 "fetch failed (config.json)"
lim 300 python -c "import sys, ofp_peak; ofp_peak.check(sys.argv[1])" "$cfg" > logs/estimates.log 2>&1
rc=$?; tail -1 logs/estimates.log | cut -c1-300 | tee -a summary.txt
[ "$rc" = 0 ] || refuse 33 "the estimates are not the registered ones (exit $rc)"
# ---- the premise, on this card, before the checkpoint: the offload, hold, layer-major, prefetch and index-cache tests, none skipped
lim 180 git clone -q https://github.com/pjordanandrsn/experts4bit-qlora.git "$SRC" > logs/clone.log 2>&1 \
  && lim 60 git -C "$SRC" checkout -q "$E4B_SHA" || refuse 9 "clone failed (the premise's tests)"
got=$(lim 60 git -C "$SRC" rev-parse HEAD:experts4bit_qlora 2>> logs/clone.log)      # the installed commit's: the tripwire read that it is E4B_SHA
[ "$got" = "$PKG_TREE" ] || refuse 9 "the package tree is ${got:-unread}, registered $PKG_TREE"
(cd "$SRC" && lim 900 python -m pytest $PREMISE -q -rs -p no:cacheprovider) > logs/premise.log 2>&1
rc=$?; last=$(tail -1 logs/premise.log); echo "premise rc=$rc: $last" | tee -a summary.txt
{ [ "$rc" = 0 ] && echo "$last" | grep -Eq "^=* ?[1-9][0-9]* passed(, [0-9]+ warnings?)? in "; } || refuse 34 "premise: $last"
# ---- the checkpoint
say "fetch $QWEN @$QWEN_REV"
snap=$(lim 2400 python -c "$SNAPSHOT" '*.json' '*.safetensors' 'tokenizer*' '*.txt' 2> logs/fetch.log | tail -1)
[ -d "$snap" ] || refuse 10 "fetch failed"
echo "FETCH $QWEN@$QWEN_REV $(du -shL "$snap" | cut -f1)" | tee -a summary.txt
gate(){ lim 60 python -c "import json,sys; print(json.load(open('verdict.json'))['gate'][sys.argv[1]][:300])" "$1" 2>/dev/null; }
reduce(){ local rc; lim 60 python ofp_reduce.py "$W" 2>&1 | tail -1 | tee -a summary.txt; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] && [ -s verdict.json ] || refuse 32 "the reducer exited $rc"; }
# ---- part P, then part S
say "part P"
lim 1200 python ofp_peak.py --model "$snap" --revision "$QWEN_REV" --data data.json --data-sha "$DATA_SHA" --outdir "$W" > logs/peak.log 2>&1
rc=$?; echo "peak rc=$rc" | tee -a summary.txt; grep -a "^OFP_PEAK" logs/peak.log | cut -c1-300 | tee -a summary.txt
[ "$rc" = 0 ] || { tail -5 logs/peak.log | cut -c1-300 | tee -a summary.txt; refuse 30 "part P exited $rc"; }
reduce; g=$(gate P); [ "$g" = OK ] || refuse 30 "part P is ${g:-unread}; part S is not started"
say "part S"
lim 3600 python ofp_sustain.py --model "$snap" --revision "$QWEN_REV" --data data.json --data-sha "$DATA_SHA" --outdir "$W" > logs/sustain.log 2>&1
rc=$?; echo "sustain rc=$rc steps=$(grep -a -c '^OFP_LONG' logs/sustain.log)" | tee -a summary.txt
[ "$rc" = 0 ] || tail -5 logs/sustain.log | cut -c1-300 | tee -a summary.txt
reduce
[ "$rc" = 0 ] || refuse 31 "part S exited $rc"
g=$(gate S); [ "$g" = OK ] || refuse 31 "part S is ${g:-unread}"
finish 0
