#!/bin/bash
# bench/rpf/rpf_run.sh -- lane RPF, BOX side (bench/rpf/RPF-PREREG.md). Started detached by rpf_drive.sh with the run's nonce;
# RPF_RUN_NONCE first, then RPF_EXIT_CODE.<nonce> + TP_DONE.<nonce> on every exit and RPF_SUCCESS.<nonce> only when the
# reducer ran.
#
# Does reusing the forward's MoE dispatch plan in the checkpoint recompute (E4B_ROUTE_PLAN_REUSE=1,
# engines/route_plan.py) speed up the layer-major step on OLMoE-1B-7B-Instruct and on Mixtral-8x7B-Instruct, one RTX 5090
# each, with every loss and adapter gradient the same bytes? Lane RPR's runner (bench/rpr/rpr_run.sh) by named
# substitutions:
#   family   RPF_FAMILY (olmoe | mixtral), set by the driver from the run id: the model, its revision and the floors come
#            from the table below (rpf_reduce.py's FAMILIES carries the same; tests/test_rpf_kit.py checks they agree);
#   pins     e4b = E4B_SHA, the launch commit (the lane head: the registration and this kit, on main with #2248), derived
#            by the driver from the launch tree; grouped-nf4-gemm 0.51.0 at e4b CI's pin; torch 2.8.0+cu128 (the
#            image's), transformers 5.18.0, bitsandbytes 0.50.2; any other is refused;
#   env      CUBLAS_WORKSPACE_CONFIG=:4096:8 in the box process's starting environment (the identity probe's
#            deterministic mode needs it there); every other lever unset, E4B_ROUTE_PLAN_REUSE included (the box sets it);
#   arms     rpf_box.py: the warm-up, the layer-major census, the four speed arms L_off_a L_on_a L_on_b L_off_b and the
#            identity probe, in ONE process after one load;
#   premise  rc 0 with exactly PREMISE_PASSED passed and no skip: tests/test_route_plan_reuse.py, test_layer_major.py,
#            test_offload_hold.py, test_offload.py (RPR's 92) and test_rpf_families.py, at the launch commit, with -rs;
#   dry      RPF_DRY=1: the USD 0 dry run on the family's fixture (rpf_tiny.py: the real configuration cut to 2 layers)
#            on any CUDA card, on the BOX'S OWN stack (recorded, never installed: the dry box is shared). The staged e4b
#            tree (E4B_SHA's, from the driver) is installed non-editable, --no-deps, into $RPF_HOME/site and imported
#            from there. Never a reading.
# Refusals: CUDA unusable 18 (the host floor; a torch that will not import stays 10), torch not the pin 28, card class 15,
# disk 13, host RAM 16, the guard fit 41 (before the install). Only 13 and 18 name the machine for the launcher's next draw.
# Knobs (recorded; any value off its registered default marks the run a REHEARSAL, NOT a reading):
# RPF_GPU_CLASS RPF_MIN_DISK_GB RPF_MIN_RAM_GB RPF_REHEARSAL.
set -uo pipefail
W=${RPF_HOME:-/root/rpf}; export RPF_HOME=$W; mkdir -p $W/logs; cd $W || exit 78
say(){ echo "[$(date -u +%FT%TZ)] rpf: $*"; }
NONCE=${RPF_RUN_NONCE:?}; printf '%s\n' "$NONCE" > $W/RPF_RUN_NONCE.tmp && mv $W/RPF_RUN_NONCE.tmp $W/RPF_RUN_NONCE
finish(){ local rc=$1; printf '%s\n' "$rc" > RPF_EXIT_CODE.$NONCE; [ "$rc" = 0 ] && : > RPF_SUCCESS.$NONCE; say "TP_DONE rc=$rc"; : > TP_DONE.$NONCE; exit "$rc"; }
trap 'finish 130' INT TERM
for v in RPF_RUN_ID RPF_DEADLINE_EPOCH RPF_INSTANCE_ID RPF_FAMILY E4B_SHA; do [ -n "${!v:-}" ] || { say "refusing: $v unset"; finish 78; }; done
case "$E4B_SHA" in *[!0-9a-f]*) say "refusing: E4B_SHA is not a hex sha ($E4B_SHA)"; finish 78;; esac
[ ${#E4B_SHA} -eq 40 ] || { say "refusing: E4B_SHA is not a 40-char sha ($E4B_SHA)"; finish 78; }
GNF4_SHA=30adb1bfa76f95f9ce4a4c29734b8f36de907eca      # grouped-nf4-gemm 0.51.0, e4b CI's pin; a registered constant
GNF4_VER=0.51.0
TORCH_WANT=2.8.0+cu128
PREMISE_PASSED=102                                      # RPR's 92 + test_rpf_families.py, none skipped
FAMILY=$RPF_FAMILY
# The family table (RPF-PREREG.md, "The pins" and "Runs, cost and the guards"): model, revision, MoE layers, floors.
case "$FAMILY" in
  olmoe)   HF_MODEL=allenai/OLMoE-1B-7B-0924-Instruct; HF_REV=7f1c97f440f06ce36705e4f2b843edb5925f4498; N_LAYERS=16
           NEED_FETCH=900;  NEED_RUN=2400; DISK_REG=60;  RAM_REG=64;  INSTALL_TO_GATE_S=1500;;
  mixtral) HF_MODEL=mistralai/Mixtral-8x7B-Instruct-v0.1; HF_REV=eba92302a2861cdc0098cc54bc9f17cb2c47eb61; N_LAYERS=32
           NEED_FETCH=2700; NEED_RUN=4500; DISK_REG=150; RAM_REG=98;  INSTALL_TO_GATE_S=2700;;
  *) say "refusing: RPF_FAMILY=$FAMILY is not a registered family (olmoe, mixtral)"; finish 78;;
esac
case "$RPF_RUN_ID" in rpf-$FAMILY-*) ;; *) say "refusing: run id $RPF_RUN_ID is not a $FAMILY run"; finish 78;; esac
DRY=${RPF_DRY:-0}
if [ "$DRY" = 1 ]; then
  MODEL=$W/rpf-tiny-$FAMILY; REV=""
  NEED_FETCH=1200; NEED_RUN=3600; DISK_DEF=20; RAM_DEF=12; INSTALL_TO_GATE_S=1800
else
  MODEL=$HF_MODEL; REV=$HF_REV
  DISK_DEF=$DISK_REG; RAM_DEF=$RAM_REG
fi
GPU_CLASS=${RPF_GPU_CLASS:-5090}; MIN_DISK_GB=${RPF_MIN_DISK_GB:-$DISK_DEF}; MIN_RAM_GB=${RPF_MIN_RAM_GB:-$RAM_DEF}
REHEARSAL=${RPF_REHEARSAL:-0}
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false RPF_DRY=$DRY RPF_FAMILY=$FAMILY
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset LAYER_MAJOR E4B_OFFLOAD_STATS E4B_OFFLOAD_ARENA E4B_OFFLOAD_PIN_SLAB E4B_CKPT_OFFLOAD E4B_CHUNKED_LM_LOSS \
      E4B_CHUNKED_EVAL_LOSS E4B_ABSMAX_DQ E4B_MOE_KEEP_LAYERS TRAIN_ARENA OFFLOAD_EXPERTS OFFLOAD_PIN TRITON_INTERPRET \
      E4B_ROUTE_PLAN_REUSE E4B_TRAIN_DETERMINISTIC E4B_TRAIN_DET_GATHER E4B_GROUPING E4B_COMBINE_CHUNK GNF4_PINNED_RING
: > summary.txt; echo "$RPF_INSTANCE_ID" > INSTANCE_ID
echo "KNOBS run=$RPF_RUN_ID family=$FAMILY n_layers=$N_LAYERS e4b=$E4B_SHA gnf4=$GNF4_SHA model=$MODEL@$REV gpu_class=$GPU_CLASS min_disk_gb=$MIN_DISK_GB min_ram_gb=$MIN_RAM_GB dry=$DRY cublas=$CUBLAS_WORKSPACE_CONFIG" | tee -a summary.txt
if [ "$REHEARSAL" != 0 ] || [ "$GPU_CLASS" != 5090 ] || [ "$MIN_DISK_GB" != "$DISK_DEF" ] || [ "$MIN_RAM_GB" != "$RAM_DEF" ]; then
  echo "REHEARSAL -- NOT a reading: a knob is off its registered default (see KNOBS)" | tee -a summary.txt; : > REHEARSAL
fi
[ "$DRY" = 1 ] && { echo "DRY -- the \$0 dry run on the tiny fixture: NEVER a reading" | tee -a summary.txt; : > DRY; }
# ---- staged pieces, byte-for-byte
for f in rpf_box.py rpf_reduce.py rpf_tiny.py staged.sha256; do
  [ -s $W/$f ] || { say "STAGE MISSING: $f"; finish 9; }; done
(cd $W && sha256sum -c staged.sha256 >/dev/null) || { say "STAGED FILES DIFFER FROM bench/rpf/staged.sha256"; finish 9; }
# ---- refusals before anything is installed or fetched: CUDA, the torch pin, the card, the disk, the host RAM
CUDA_PROBE=$(python - <<'PYC' 2>/dev/null | tail -1
import sys
try:
    import torch
except Exception as e:
    print(f"no-torch {type(e).__name__}"); sys.exit(0)
try:
    ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
except Exception:
    ok = False
if not ok:
    print(f"no-cuda torch {torch.__version__}"); sys.exit(0)
cc, p = torch.cuda.get_device_capability(0), torch.cuda.get_device_properties(0)
print(f"ok torch={torch.__version__} cc={cc[0]}.{cc[1]} sms={p.multi_processor_count}")
PYC
)
echo "CUDA_PROBE ${CUDA_PROBE:-none}" | tee -a summary.txt
case "$CUDA_PROBE" in
  ok*) ;;
  no-cuda*) say "REFUSED: torch cannot use the GPU on this host (${CUDA_PROBE}) -- registered host floor"
            echo "refused: cuda unusable (${CUDA_PROBE})" > REFUSAL; echo "BOX_REFUSED cuda=unusable" >> summary.txt; finish 18;;
  *) say "DUD BOX (${CUDA_PROBE:-no probe output})"; finish 10;;
esac
if [ "$DRY" = 1 ]; then
  echo "DRY: the box's own torch ($CUDA_PROBE), recorded, not the pin" | tee -a summary.txt
else
  case "$CUDA_PROBE" in *" torch=$TORCH_WANT "*) ;; *) say "REFUSED: the image's torch is not the registered $TORCH_WANT ($CUDA_PROBE)"; echo "refused: torch ($CUDA_PROBE)" > REFUSAL; finish 28;; esac
fi
nvidia-smi --query-gpu=name,memory.total,driver_version,uuid,compute_cap,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep -E "Model name|^Vendor ID|^CPU\(s\)" | tee -a forensics.txt; free -g | head -2 | tee -a forensics.txt; df -h $W | tail -1 | tee -a forensics.txt
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if [ "$DRY" = 1 ]; then
  echo "DRY: card '$GPU_NAME' ($CUDA_PROBE) -- the class is not checked" | tee -a summary.txt
else
  case "$GPU_NAME" in *"$GPU_CLASS"*) ;; *) say "REFUSED: card is '$GPU_NAME', the lane registers the RTX $GPU_CLASS class"; echo "refused: class $GPU_NAME" > REFUSAL; finish 15;; esac
  case "$CUDA_PROBE" in *" cc=12.0 "*) ;; *) say "REFUSED: $CUDA_PROBE -- the licence covers sm_120 only"; echo "refused: config $CUDA_PROBE" > REFUSAL; finish 15;; esac
fi
FREE_GB=$(df -BG --output=avail $W 2>/dev/null | tail -1 | tr -dc 0-9)
[ "${FREE_GB:-0}" -ge "$MIN_DISK_GB" ] || { say "REFUSED: ${FREE_GB:-?} GB free < ${MIN_DISK_GB} GB (the $FAMILY checkpoint and the install)"; echo "refused: disk ${FREE_GB:-?} GB" > REFUSAL; finish 13; }
RAM_GB=$(awk '/^MemTotal:/{print int($2/1048576)}' /proc/meminfo)
[ "${RAM_GB:-0}" -ge "$MIN_RAM_GB" ] || { say "REFUSED: ${RAM_GB:-?} GiB host RAM < ${MIN_RAM_GB} GiB"; echo "refused: ram ${RAM_GB:-?} GiB" > REFUSAL; finish 16; }
# ---- the guard fit (bench/common/README.md, "Guard fit"), before the first install: the install, the self-tests, the
# premise and the fetch (INSTALL_TO_GATE_S), the run's gate (NEED_RUN) and the 600 s reserve, with 25 % headroom.
RESERVE=600
FIT_HEADROOM_PCT=125   # the guard keeps 25 % headroom over the fit (cross-lane rule)
FIT=$((INSTALL_TO_GATE_S + NEED_RUN + RESERVE)); FIT_NEED=$((FIT * FIT_HEADROOM_PCT / 100)); LEFT=$((RPF_DEADLINE_EPOCH - $(date +%s)))
# rc 41: a refusal before the install, not a strike; two consecutive headroom refusals count as one strike
[ "$LEFT" -ge "$FIT_NEED" ] || { say "REFUSED: needs ${FIT_NEED}s (fit ${FIT}s x ${FIT_HEADROOM_PCT}%), ${LEFT}s left"; echo "refused: fit ${FIT_NEED}s, ${LEFT}s left" > REFUSAL; finish 41; }
echo "GUARD_FIT fit=${FIT}s need=${FIT_NEED}s left=${LEFT}s" | tee -a summary.txt
can_run(){ local need=$1 now; now=$(date +%s); [ $((now + need + RESERVE)) -le "$RPF_DEADLINE_EPOCH" ] || { say "STOP-2: $2 needs ${need}s, only $((RPF_DEADLINE_EPOCH - now))s left -- skipped (host-limited)"; echo "SKIPPED $2 host-limited deadline" >> summary.txt; return 1; }; }
step_alarm(){ local cap=$1 left=$(( RPF_DEADLINE_EPOCH - $(date +%s) - 600 )); [ "$left" -gt "$cap" ] && left=$cap; [ "$left" -lt 600 ] && left=600; echo "$left"; }
export DEBIAN_FRONTEND=noninteractive
if [ "$DRY" = 1 ]; then
  [ -d $W/e4bsrc/experts4bit_qlora ] || { say "DRY: no e4b tree at $W/e4bsrc"; finish 9; }
  # The staged tree (git archive of E4B_SHA) installed non-editable into $W/site, nothing else (--no-deps: the dry box's
  # own stack stays), and imported from there, outside the tree; the box script runs from / so the tree cannot shadow it.
  rm -rf $W/site && python -m pip install -q --no-input --no-deps --no-build-isolation --target $W/site $W/e4bsrc \
    > logs/pip_e4b.log 2>&1 || { tail -4 logs/pip_e4b.log; say "DRY: the staged tree does not install"; finish 9; }
  export PYTHONPATH=$W/site
  (cd / && python -c "import os, experts4bit_qlora as e, experts4bit_qlora.engines.route_plan
assert os.path.abspath(e.__file__).startswith(os.path.abspath('$W/site') + os.sep), e.__file__
print('DRY: e4b imports from', os.path.dirname(e.__file__))") | tee -a summary.txt
  [ "${PIPESTATUS[0]}" = 0 ] || { say "DRY: e4b does not import from the install of the staged tree"; finish 9; }
  E4BSRC=$W/e4bsrc
else
  echo "torch==${TORCH_WANT%%+*}" > $W/constraints.txt
  pipx(){ local log=$1 secs=$2; shift 2
    perl -e "alarm $secs; exec @ARGV" python -m pip install -q --no-input -c $W/constraints.txt "$@" > $log 2>&1 && return 0
    say "pip failed ($(tail -1 $log | cut -c1-120)) -- one retry in 20 s"; sleep 20
    perl -e "alarm $secs; exec @ARGV" python -m pip install -q --no-input -c $W/constraints.txt "$@" >> $log 2>&1; }
  say "install e4b @$E4B_SHA + gnf4 @$GNF4_SHA (image python; transformers 5.18.0; huggingface_hub < 2; bitsandbytes 0.50.2; torch held at $TORCH_WANT)"
  pipx logs/pip_e4b.log 1800 --prefer-binary "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
    "transformers==5.18.0" "bitsandbytes==0.50.2" datasets accelerate sentencepiece safetensors "huggingface_hub>=0.23,<2" pytest numpy || { tail -4 logs/pip_e4b.log; say "PIP FAIL (e4b)"; finish 9; }
  pipx logs/pip_gnf4.log 900 --force-reinstall --no-deps "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" || { tail -3 logs/pip_gnf4.log; say "PIP FAIL (gnf4)"; finish 9; }
  perl -e 'alarm 600; exec @ARGV' git clone -q https://github.com/pjordanandrsn/experts4bit-qlora.git $W/e4bsrc > logs/clone.log 2>&1 && git -C $W/e4bsrc checkout -q $E4B_SHA \
    || { say "CLONE FAIL (e4b, for the premise tests)"; finish 9; }
  E4BSRC=$W/e4bsrc
fi
WANT_E4B=$E4B_SHA WANT_GNF4=$GNF4_SHA WANT_GNF4_VER=$GNF4_VER WANT_TORCH=$TORCH_WANT python - <<'PYT' || { say "TRIPWIRE FAIL"; finish 9; }
import os, json, importlib.metadata as md
dry = os.environ.get("RPF_DRY") == "1"
import torch, transformers
if not dry:
    d = json.loads(md.distribution("experts4bit-qlora").read_text("direct_url.json") or "{}")
    assert d.get("vcs_info", {}).get("commit_id") == os.environ["WANT_E4B"], f"installed e4b is not the launch commit: {d}"
    dg = json.loads(md.distribution("grouped-nf4-gemm").read_text("direct_url.json") or "{}")
    assert dg.get("vcs_info", {}).get("commit_id") == os.environ["WANT_GNF4"], f"installed gnf4 is not the pin: {dg}"
    assert md.version("grouped-nf4-gemm") == os.environ["WANT_GNF4_VER"], md.version("grouped-nf4-gemm")
    assert md.version("bitsandbytes") == "0.50.2", md.version("bitsandbytes")
    assert transformers.__version__ == "5.18.0", transformers.__version__
    hub = md.version("huggingface_hub")
    assert int(hub.split(".")[0]) < 2, f"huggingface_hub {hub}: P137 Amendment 1 pins < 2"
    assert torch.__version__ == os.environ["WANT_TORCH"], torch.__version__
    assert torch.cuda.get_device_capability() == (12, 0), torch.cuda.get_device_capability()
from experts4bit_qlora.engines import ckpt_offload, fast, layer_major as lm, offload as off, route_plan
assert route_plan.ENV == "E4B_ROUTE_PLAN_REUSE" and hasattr(route_plan, "RoutePlanMismatchError"), "the change is not in this build"
assert fast.dispatch_plan is route_plan.dispatch_plan and hasattr(fast, "_dispatch_plan"), "fast.py does not route its plan"
assert ckpt_offload.CKPT_DEFAULT_MODE == "reentrant"
CLS = {"olmoe": "OlmoeForCausalLM", "mixtral": "MixtralForCausalLM"}[os.environ["RPF_FAMILY"]]
assert CLS in lm.SUPPORTED and hasattr(off, "hold_forward_residency"), (CLS, lm.SUPPORTED)
assert not any(os.environ.get(k) for k in ("LAYER_MAJOR", "E4B_OFFLOAD_STATS", "E4B_CKPT_OFFLOAD", "E4B_CHUNKED_LM_LOSS",
                                           "E4B_ROUTE_PLAN_REUSE", "E4B_TRAIN_DETERMINISTIC", "E4B_TRAIN_DET_GATHER"))
assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
import nf4_grouped  # noqa: F401
import nf4_qlora  # noqa: F401
import experts4bit_qlora as e
open(os.path.join(os.environ.get("RPF_HOME", "/root/rpf"), "versions.txt"), "a").write(
    f"e4b {e.__version__} @{os.environ['WANT_E4B']}{' (dry: the staged tree, installed)' if dry else ''}\ngnf4 {md.version('grouped-nf4-gemm')}\n"
    f"torch {torch.__version__}\ntransformers {transformers.__version__}\nbitsandbytes {md.version('bitsandbytes')}\n"
    f"huggingface_hub {md.version('huggingface_hub')}\ncc {torch.cuda.get_device_capability()}\n")
print("tripwire OK:", e.__version__, "torch", torch.__version__, "transformers", transformers.__version__)
PYT
cat versions.txt | tee -a summary.txt
python $W/rpf_reduce.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { say "REDUCER SELF-TEST FAILED"; finish 21; }
python $W/rpf_box.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { say "BOX SELF-TEST FAILED"; finish 21; }
# ---- the premise, on THIS card, before anything is fetched: exact pass count, no skip
(cd $E4BSRC && perl -e 'alarm 1200; exec @ARGV' python -m pytest tests/test_route_plan_reuse.py tests/test_layer_major.py \
   tests/test_offload_hold.py tests/test_offload.py tests/test_rpf_families.py -q -rs -p no:cacheprovider) > logs/premise.log 2>&1
rc=$?; { echo -n "premise rc=$rc: "; tail -1 logs/premise.log; } | tee -a summary.txt
grep -a "^SKIPPED" logs/premise.log | tee -a summary.txt
if [ "$rc" = 0 ] && tail -1 logs/premise.log | grep -Eq "^=* ?$PREMISE_PASSED passed(, [0-9]+ warnings?)? in "; then
  echo "premise ok ($PREMISE_PASSED passed, none skipped)" | tee -a summary.txt
else
  echo "premise failed" | tee -a summary.txt; say "PREMISE FAILED on this card"; echo "premise failed rc=$rc" > REFUSAL; finish 25
fi
# ---- the training rows: P140's slice, staged by the driver from the controller, checked against its registered sha256
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5
[ -s $W/data.json ] || { say "DATA FAIL: data.json was not staged"; finish 19; }
GOT_SHA=$(sha256sum $W/data.json | cut -d" " -f1)
[ "$GOT_SHA" = "$DATA_SHA" ] || { say "DATA FAIL: data.json is $GOT_SHA, registered $DATA_SHA"; finish 19; }
echo "RPF_DATA staged, sha256 $GOT_SHA (registered)" | tee -a summary.txt
# ---- the checkpoint (or the dry fixture)
can_run $NEED_FETCH fetch || finish 40
if [ "$DRY" = 1 ]; then
  say "build the dry fixture ($FAMILY's configuration, 2 layers)"
  SRC=""; [ -d $W/tiny-source-$FAMILY ] && SRC="--source $W/tiny-source-$FAMILY"
  perl -e "alarm $(step_alarm 1200); exec @ARGV" python $W/rpf_tiny.py --family $FAMILY --out "$MODEL" $SRC > logs/fetch.log 2>&1 || { tail -3 logs/fetch.log; say "FIXTURE FAIL"; finish 11; }
  grep -a "^RPF_TINY" logs/fetch.log | tee -a summary.txt; SNAP=$MODEL
else
  say "fetch $MODEL @ $REV"
  perl -e "alarm $(step_alarm 2700); exec @ARGV" python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', revision='$REV', allow_patterns=['*.safetensors','*.json','tokenizer*','*.model','*.txt','merges.txt','vocab.json'], max_workers=8))" > logs/fetch.log 2>&1 || { tail -2 logs/fetch.log; say "DL FAIL"; finish 11; }
  SNAP=$(tail -1 logs/fetch.log); echo "FETCH $MODEL@$REV $SNAP" | tee -a summary.txt
fi
[ -d "$SNAP" ] || { say "DL FAIL: no snapshot dir"; finish 11; }
# ---- one process, one load: the warm-up, the census, the four speed arms, the identity probe
can_run $NEED_RUN "the arms" || finish 40
AL=$(step_alarm 7200); say "the run, one process (alarm=$AL)"
DF=""; [ "$DRY" = 1 ] && DF="--dry"
(cd / && env E4B_SHA=$E4B_SHA perl -e "alarm $AL; exec @ARGV" python $W/rpf_box.py --family $FAMILY --model "$SNAP" --data $W/data.json --outdir $W $DF) \
  > logs/run.log 2>&1
rc=$?
{ echo "run rc=$rc"; grep -a "^RPF_LOAD\|^RPF_WARMUP\|^RPF_CENSUS\|^RPF_MISMATCH\|^RPF_PROBE_ERROR" logs/run.log | cut -c1-600; } | tee -a summary.txt
grep -a "^RPF_ARM " logs/run.log | cut -c1-600 | tee -a summary.txt
[ "$rc" = 0 ] || { tail -6 logs/run.log | cut -c1-300 | tee -a summary.txt; say "THE RUN FAILED (rc=$rc) -- the reducer reads what exists"; }
say "reduce"; python $W/rpf_reduce.py --family $FAMILY --dir $W --out $W/verdict.json --e4b-sha $E4B_SHA $DF 2>&1 | tee -a summary.txt
[ "${PIPESTATUS[0]}" = 0 ] && [ -s $W/verdict.json ] || { say "REDUCER FAILED"; finish 22; }
[ "$DRY" = 1 ] && echo "DRY -- reducer verdict $(python -c "import json; print(json.load(open('$W/verdict.json'))['verdict'])") on the tiny fixture (never a reading)" | tee -a summary.txt
finish 0
