#!/bin/bash
# bench/rlg/preflight/run_box.sh -- lane RLG's GPU pre-flight, BOX side (bench/rlg/RLG-PREREG-AMENDMENT-4.md; #2211). A shake
# on one rented GPU, never a reading. For each family it builds a tiny stand-in on this host (build_tiny.py: the pinned config
# with small widths, the real checkpoint's tensor names and tokenizer, random weights) and runs every rlg_measure.py process
# the family's box runs, in rlg_run.sh's order, environment, per-arm knobs and per-process bound, on CUDA with the box's pins
# (grouped-nf4-gemm 30adb1bf, experts4bit-qlora at the launch commit, transformers 5.18.0, bitsandbytes 0.50.2); then the
# swaps of both arms and one knob toggle unconditionally, so those stages run on CUDA too; then the real reducer with the
# staged rlg_family.env, and check_family.py, whose PREFLIGHT line says what the family's box needs. Differences from
# rlg_run.sh: the model (tiny, built here, no fetch of the weights), the unconditional swaps and toggle, no tc1_drive handshake.
# A process that fails is counted and the rest still run (a family whose R0 or R1 fails stops there), so one box reports
# every fault. The maintainer's Amendment 1 pre-flight (one family, Qwen3-30B-A3B), generalised to the family table.
# usage: bash run_box.sh BOX_DIR      BOX_DIR holds E4B_SHA (the launch commit) and, optionally, FAMILIES (default: all
#                                     three). Writes BOX_DIR/out/box.log, whose last line is BOX-DONE rc=N, and out/<family>/.
set -uo pipefail
BW=${1:?box dir}; cd "$BW" || exit 9
mkdir -p out logs data
say(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a out/box.log; }
fin(){ say "BOX-DONE rc=$1"; exit "$1"; }
E4B_SHA=$(cat E4B_SHA 2>/dev/null); [ ${#E4B_SHA} = 40 ] || { say "no 40-hex E4B_SHA in $BW"; fin 9; }
FAMILIES=$(cat FAMILIES 2>/dev/null || echo "olmoe mixtral qwen36")
GNF4_SHA=30adb1bfa76f95f9ce4a4c29734b8f36de907eca                                  # rlg_run.sh's GNF4_PIN
DS_ALPACA_SHA=5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
say "rlg pre-flight start; e4b $E4B_SHA; gnf4 $GNF4_SHA; families: $FAMILIES"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | tee -a out/box.log
python -c "import torch; assert torch.cuda.is_available(); x = torch.ones(4, device='cuda'); print('cuda probe', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), float(x.sum()))" \
  >> out/box.log 2>&1 || fin 18
command -v git >/dev/null 2>&1 || perl -e 'alarm 600; exec @ARGV' sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt_git.log 2>&1 \
  || fin 9
say "install (rlg_run.sh's line, and Amendment 1's brotli for the small files' fetch)"
perl -e 'alarm 2400; exec @ARGV' python -m pip install -q --no-input --prefer-binary \
  "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" \
  "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors "huggingface_hub>=0.23" sentencepiece "brotli>=1.2.0" \
  > logs/pip.log 2>&1 || { tail -5 logs/pip.log | tee -a out/box.log; fin 9; }
python -c "import importlib.metadata as m, json, torch, transformers, bitsandbytes
e = json.loads(m.distribution('experts4bit-qlora').read_text('direct_url.json'))['vcs_info']['commit_id']
g = json.loads(m.distribution('grouped-nf4-gemm').read_text('direct_url.json'))['vcs_info']['commit_id']
print('versions', torch.__version__, transformers.__version__, bitsandbytes.__version__, 'e4b', e, 'gnf4', g)
assert e == '$E4B_SHA' and g == '$GNF4_SHA' and transformers.__version__ == '5.18.0' and bitsandbytes.__version__ == '0.50.2'" \
  >> out/box.log 2>&1 || fin 9
python -c "
import importlib.metadata as md, brotli, httpx2
body = bytes(range(256)) * 8192
assert httpx2.Response(200, headers={'Content-Encoding': 'br'}, content=brotli.compress(body)).read() == body
print('fetch decoder OK: brotli', md.version('brotli'), 'httpx2', md.version('httpx2'))" >> out/box.log 2>&1 || fin 10
say "kit files from the e4b archive at $E4B_SHA"
curl -sfL -m 300 -o e4b.tar.gz "https://github.com/pjordanandrsn/experts4bit-qlora/archive/$E4B_SHA.tar.gz" || fin 9
tar -xzf e4b.tar.gz --strip-components=1 "experts4bit-qlora-$E4B_SHA/bench/rlg" "experts4bit-qlora-$E4B_SHA/bench/tp4/tp4_alpaca.py" \
  || fin 9
K=$BW/bench/rlg
sha256sum "$K"/rlg_measure.py "$K"/rlg_reduce.py "$K"/rlg_family.py "$K"/preflight/*.py bench/tp4/tp4_alpaca.py | tee -a out/box.log
say "dataset (tp4_alpaca.py)"
(cd data && perl -e 'alarm 900; exec @ARGV' python "$BW/bench/tp4/tp4_alpaca.py" --out "$BW/data/ds_alpaca.json") > logs/dataset_alpaca.log 2>&1 \
  || fin 30
GOT=$(sha256sum data/ds_alpaca.json | cut -d' ' -f1)
[ "$GOT" = "$DS_ALPACA_SHA" ] || { say "DATASET MISMATCH $GOT"; fin 30; }
# rlg_run.sh's fixed environment, verbatim
export E4B_TRAIN_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 E4B_ABSMAX_DQ=0
unset E4B_REFERENCE_EXPERT_ORDER E4B_TRAIN_DET_GATHER E4B_CKPT_OFFLOAD E4B_MOE_KEEP_LAYERS E4B_GROUPING E4B_COMBINE_CHUNK \
      E4B_FUSED_ROPE E4B_FUSED_RMSNORM E4B_TRAIN_FUSE_QKV E4B_CHUNKED_LM_LOSS
export E4B_SHA GNF4_SHA
FAILED=""
# rlg_run.sh's proc, in the family's directory, with the stand-in snapshot and the family's per-process bound
proc(){ local tag=$1; shift
  local knobs=()
  case " $* " in *" --arm F "*) knobs=(E4B_FUSED_ROPE=0 E4B_FUSED_RMSNORM=0 E4B_TRAIN_FUSE_QKV=0 E4B_CHUNKED_LM_LOSS=0);; esac
  case " $* " in
    *" --knob-off ROPE "*) knobs=(E4B_FUSED_ROPE=0);; *" --knob-off RMSNORM "*) knobs=(E4B_FUSED_RMSNORM=0);;
    *" --knob-off QKV "*) knobs=(E4B_TRAIN_FUSE_QKV=0);; *" --knob-off CHUNKED "*) knobs=(E4B_CHUNKED_LM_LOSS=0);;
  esac
  say "$FAM process $tag ${knobs[*]+${knobs[*]}}"
  (cd "$D" && env ${knobs[@]+"${knobs[@]}"} perl -e 'alarm shift; exec @ARGV' "$PROC_ALARM_S" python rlg_measure.py "$@" --snap "$snap" \
      --ds "$BW/data/ds_alpaca.json" --work "$D/work" --r0 receipts/capture_R0.json --out "receipts/$tag.json" > "logs/$tag.log" 2>&1)
  local rc=$?; echo "$tag $rc" >> "$D/rcs.txt"; say "$FAM $tag rc=$rc $(tail -1 "$D/logs/$tag.log" | cut -c1-200)"
  [ $rc = 0 ] || tail -25 "$D/logs/$tag.log" >> out/box.log
  return $rc; }
keep(){ mkdir -p "out/$FAM"; cp -f "$D"/receipts/*.json "$D"/logs/*.log "$D"/rlg_verdict*.json "$D"/rcs.txt "$D"/rlg_family.env \
          "out/$FAM/" 2>/dev/null; rm -rf "$D/work"; }
for FAM in $FAMILIES; do
  D=$BW/fam-$FAM; mkdir -p "$D/receipts" "$D/logs" "$D/work"; : > "$D/rcs.txt"
  cp "$K"/rlg_measure.py "$K"/rlg_reduce.py "$K"/rlg_family.py "$D/"
  cp "$K/family-$FAM/rlg_family.env" "$D/" || { say "$FAM: no staged family file"; FAILED="$FAILED $FAM"; continue; }
  PROC_ALARM_S=$(python "$D/rlg_family.py" "$D/rlg_family.env" | sed -n 7p)
  say "$FAM: tiny snapshot (bound $PROC_ALARM_S s per process)"
  python "$K/preflight/build_tiny.py" "$FAM" "$BW/snap-$FAM" > "$D/logs/build_tiny.log" 2>&1 \
    || { tail -5 "$D/logs/build_tiny.log" | tee -a out/box.log; FAILED="$FAILED $FAM"; keep; continue; }
  tail -1 "$D/logs/build_tiny.log" | cut -c1-300 | tee -a out/box.log
  snap=$(python -c "import json, sys; print(json.loads([x for x in open(sys.argv[1]) if x.startswith('{')][-1])['snapshot'])" "$D/logs/build_tiny.log")
  proc capture_R0 capture || { FAILED="$FAILED $FAM"; keep; continue; }
  proc step_R_A_1 step --arm R --variant A --draw 1 || { FAILED="$FAILED $FAM"; keep; continue; }
  proc step_C_A_1 step --arm C --variant A --draw 1; proc step_F_A_1 step --arm F --variant A --draw 1
  proc step_R_A_2 step --arm R --variant A --draw 2; proc step_C_A_2 step --arm C --variant A --draw 2
  proc step_F_A_2 step --arm F --variant A --draw 2
  proc step_R_B_1 step --arm R --variant B --draw 1; proc step_C_B_1 step --arm C --variant B --draw 1
  proc step_F_B_1 step --arm F --variant B --draw 1
  proc step_FS_A_1 step --arm FS --variant A --draw 1
  (cd "$D" && python rlg_reduce.py . --next > logs/reduce_next.log 2>&1); say "$FAM next (reported only): $(tail -1 "$D/logs/reduce_next.log")"
  proc swaps_C swaps --arm C; proc swaps_F swaps --arm F
  proc step_FS_A_1_offROPE step --arm FS --variant A --draw 1 --knob-off ROPE
  # the box's own reducer reads every receipt VOID on the stand-in's hidden width (its family block records the 128 it loaded),
  # by design; check_family.py reads the same receipts with that one width in place of the table's
  (cd "$D" && python rlg_reduce.py . > logs/reduce.log 2>&1); say "$FAM reduce (the box's own, width VOID by design): $(tail -1 "$D/logs/reduce.log" | cut -c1-300)"
  line=$(python "$K/preflight/check_family.py" "$D" "$FAM" "$snap" 2>&1 | tail -1); echo "$line" | tee -a out/box.log
  case "$line" in "PREFLIGHT $FAM OK "*) ;; *) FAILED="$FAILED $FAM";; esac
  keep
done
say "families that did not pass:${FAILED:- none}"
[ -z "$FAILED" ] && fin 0 || fin 11
