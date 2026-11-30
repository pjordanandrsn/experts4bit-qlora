#!/usr/bin/env bash
# dpp probe box runner (explore, never a reading, never public). dpp_run.sh BW -- the kit is staged in BW (staged.sha256);
# everything the box writes goes under BW/out; the last line of BW/out/box.log is "BOX-DONE rc=N".
# Arms A0..A3 and the GO / NO-GO rule are bench/dpp/prestated.json, copied into BW/out before anything runs.
# Order: kit check, then every refusal (CUDA probe rc 18, card rc 15, host RAM rc 16, disk rc 13, download rc 19), all
# BEFORE any install or fetch; then install, fetch, bake, calibrate, the four arms, the reducer.
# DRY=1 is the $0 dry box on a Linux dev host: the probe, the install, the fetch, the bake and calibrate are stubbed with
# their recorded outputs, and the server is bench/dpp/dry_server.py; every other line runs as on the box. DRY_RAM_GIB,
# DRY_DL_MB_S and DRY_CUDA=fail exercise the refusals.
# Codes: 0 reduced (any verdict); 2 bad work dir; 3 kit differs; 9 pip/tripwire; 11 fetch; 12 bake; 13 disk; 15 card;
# 16 host RAM; 18 CUDA probe; 19 download; 33 calibrate; 40 A0, A1 or A2 did not produce a pass.
set -u
BW=$(cd "${1:?work dir}" && pwd) || exit 2
OUT=$BW/out; mkdir -p "$OUT/logs"; LOG=$OUT/box.log
DRY=${DRY:-0}
E4B_SHA=$(cat "$BW/E4B_SHA" 2>/dev/null)
GNF4_VERSION=0.51.0; GNF4_TAG_SHA=30adb1bfa76f95f9ce4a4c29734b8f36de907eca
BF16=Qwen/Qwen3-30B-A3B; BF16_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
MIN_RAM_GIB=48; MIN_DISK_GB=120; MIN_DL_MB_S=40; TORCH_WANT=2.8.0+cu128
PORT=30111
log(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
finish(){ log "BOX-DONE rc=$1"; exit "$1"; }
cd "$BW" || finish 2
sha256sum -c staged.sha256 > "$OUT/logs/staged_check.log" 2>&1 || finish 3
cp prestated.json "$OUT/prestated.json"
log "dpp box: e4b $E4B_SHA, $BF16 @ $BF16_REV, DRY=$DRY, prestated sha256 $(sha256sum prestated.json | cut -c1-16)"
case "$E4B_SHA" in *[!0-9a-f]*|"") log "E4B_SHA is not hex"; finish 3;; esac

# ---- refusals, before any install or fetch
if [ "$DRY" = 1 ]; then
  PY=${PY:-python3}
  if [ "${DRY_CUDA:-ok}" = fail ]; then CUDA_PROBE=""; else CUDA_PROBE="ok torch=$TORCH_WANT cc=8.9 sms=128 name=NVIDIA GeForce RTX 4090"; fi
else
  PY=$(command -v python) || finish 18
  CUDA_PROBE=$("$PY" -c "import torch; assert torch.cuda.is_available(); torch.ones(1, device='cuda'); p=torch.cuda.get_device_properties(0); \
print(f'ok torch={torch.__version__} cc={p.major}.{p.minor} sms={p.multi_processor_count} name={p.name}')" 2>> "$OUT/logs/cuda_probe.log" | tail -1)
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader >> "$LOG" 2>&1
fi
log "CUDA_PROBE ${CUDA_PROBE:-none}"
case "$CUDA_PROBE" in ok*) ;; *) echo "refused: cuda probe" > "$OUT/REFUSAL"; finish 18;; esac
case "$CUDA_PROBE" in *"RTX 4090"*) ;; *) echo "refused: card" > "$OUT/REFUSAL"; log "not an RTX 4090"; finish 15;; esac
if [ "$DRY" = 1 ]; then RAM_GIB=${DRY_RAM_GIB:-62}; FREE_GB=${DRY_FREE_GB:-200}
else
  RAM_GIB=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
  CG=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
  case "$CG" in max|"") ;; *) CGG=$((CG / 1073741824)); [ "$CGG" -lt "$RAM_GIB" ] && RAM_GIB=$CGG;; esac
  FREE_GB=$(df -BG --output=avail "$BW" | tail -1 | tr -dc 0-9)
fi
log "HOST_RAM_GIB $RAM_GIB FREE_GB $FREE_GB"
[ "${RAM_GIB:-0}" -ge $MIN_RAM_GIB ] || { echo "refused: ram $RAM_GIB GiB" > "$OUT/REFUSAL"; finish 16; }
[ "${FREE_GB:-0}" -ge $MIN_DISK_GB ] || { echo "refused: disk $FREE_GB GB" > "$OUT/REFUSAL"; finish 13; }
if [ "$DRY" = 1 ]; then DL="status=200 bytes=0 seconds=20.0 mb_s=${DRY_DL_MB_S:-80.0}"
else
  DL=$(MIX=$BF16 MIX_REV=$BF16_REV OUT_F=$OUT/download_probe.json timeout 120 "$PY" - <<'PYD' 2>/dev/null | tail -1
import json, os, time, urllib.request
m, rev = os.environ["MIX"], os.environ["MIX_REV"]
rec = {"status": None, "bytes": 0, "seconds": None, "mb_s": None, "error": None}
t0 = None
try:
    meta = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{m}/revision/{rev}", timeout=30))
    shard = sorted(s["rfilename"] for s in meta["siblings"] if s["rfilename"].endswith(".safetensors"))[0]
    t0 = time.time()
    with urllib.request.urlopen(f"https://huggingface.co/{m}/resolve/{rev}/{shard}", timeout=60) as r:
        rec["status"] = r.status
        while True:
            dt = time.time() - t0
            if (rec["bytes"] >= 256 << 20 and dt >= 20) or dt >= 60:
                break
            b = r.read(1 << 20)
            if not b:
                break
            rec["bytes"] += len(b)
except Exception as e:  # noqa: BLE001
    rec["error"] = f"{type(e).__name__}: {str(e)[:120]}"
finally:
    if t0 is not None:
        rec["seconds"] = round(time.time() - t0, 2)
        if rec["seconds"] and rec["error"] is None:
            rec["mb_s"] = round(rec["bytes"] / rec["seconds"] / 1e6, 1)
    json.dump(rec, open(os.environ["OUT_F"], "w"), indent=1)
print(f"status={rec['status']} bytes={rec['bytes']} seconds={rec['seconds']} mb_s={rec['mb_s'] if rec['mb_s'] is not None else 'none'}")
PYD
)
fi
log "DOWNLOAD ${DL:-none}"
DL_MB_S=${DL##*mb_s=}; DL_MB_S=${DL_MB_S%%.*}
case "$DL" in status=2[0-9][0-9]\ *) ;; *) DL_MB_S=0;; esac
[ "${DL_MB_S:-0}" -ge $MIN_DL_MB_S ] 2>/dev/null || { echo "refused: download $DL" > "$OUT/REFUSAL"; finish 19; }
: > "$OUT/STARTED"; log "STARTED"

# ---- install, fetch, bake, calibrate
if [ "$DRY" = 1 ]; then
  log "DRY: install, fetch, bake and calibrate stubbed"
  SNAP=$BW/dry_snap; mkdir -p "$SNAP" "$BW/work"; : > "$BW/work/nf4.arena"; echo '{}' > "$BW/calib.json"
else
  echo "torch==${TORCH_WANT%%+*}" > "$BW/constraints.txt"
  command -v git > /dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq git; } > "$OUT/logs/apt_git.log" 2>&1
  command -v git > /dev/null 2>&1 || finish 9
  log "install e4b @$E4B_SHA + grouped-nf4-gemm==$GNF4_VERSION"
  timeout 1800 "$PY" -m pip install -q --no-input -c "$BW/constraints.txt" --prefer-binary \
    "experts4bit-qlora[serve] @ git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" "grouped-nf4-gemm==$GNF4_VERSION" \
    "transformers==5.17.0" "bitsandbytes==0.50.2" "accelerate==1.15.0" "safetensors==0.8.0" "huggingface_hub==1.33.0" \
    "fastapi==0.141.1" "uvicorn==0.54.0" > "$OUT/logs/pip.log" 2>&1 || { tail -4 "$OUT/logs/pip.log" >> "$LOG"; finish 9; }
  (git init -q "$BW/gnf4-src" && git -C "$BW/gnf4-src" remote add origin https://github.com/pjordanandrsn/grouped-nf4-gemm.git \
    && git -C "$BW/gnf4-src" fetch -q --depth 1 origin $GNF4_TAG_SHA && git -C "$BW/gnf4-src" checkout -q FETCH_HEAD -- bench/calibrate.py bench/hybrid_calib.c) \
    > "$OUT/logs/gnf4_src.log" 2>&1 || finish 9
  PYTHONPATH= "$PY" -c "import torch, transformers, experts4bit_qlora, nvme_arena, grouped_nf4_gemm; \
assert torch.__version__ == '$TORCH_WANT', torch.__version__; print('tripwire', torch.__version__, transformers.__version__, experts4bit_qlora.__file__)" \
    >> "$LOG" 2>&1 || finish 9
  log "fetch $BF16 @ $BF16_REV"
  timeout 3600 "$PY" -c "from huggingface_hub import snapshot_download as s; print(s('$BF16', revision='$BF16_REV', \
allow_patterns=['*.safetensors','*.json','tokenizer*','*.txt','merges.txt','vocab*']))" > "$OUT/logs/fetch.log" 2>&1 || finish 11
  SNAP=$(tail -1 "$OUT/logs/fetch.log"); [ -d "$SNAP" ] || finish 11
  log "bake the NF4 arena"
  K8_MODEL="$SNAP" K8_WORK="$BW/work" PYTHONPATH= timeout 3600 "$PY" "$BW/k8_bake.py" > "$OUT/logs/bake.log" 2>&1 || finish 12
  [ -e "$BW/work/nf4.arena" ] || finish 12
  log "calibrate"
  timeout 1500 "$PY" "$BW/gnf4-src/bench/calibrate.py" --out "$BW/calib.json" --nvme-dir "$BW" --nvme-gib 8 --tag dpp \
    > "$OUT/logs/calibrate.log" 2>&1 || finish 33
  cp "$BW/calib.json" "$OUT/calib.json"
fi
"$PY" -c "import json; d=json.load(open('$BW/prompts_warm_c1.json')); json.dump(d[:2], open('$BW/warm2.json', 'w'))" || finish 9

# ---- the arms: each its own server, a warm pass, then the measured pass P1
wait_ready(){ local pid=$1 t0; t0=$(date +%s)
  while :; do
    st=$(curl -s -m 5 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -a -o -E '"status": ?"[a-z]+"' | head -1 | grep -a -o -E '[a-z]+"$' | tr -d '"')
    case "$st" in ready|busy) return 0;; error) return 45;; esac
    kill -0 "$pid" 2>/dev/null || return 45
    [ $(( $(date +%s) - t0 )) -ge 2400 ] && return 44
    sleep 3
  done; }
stop_srv(){ local pid=$1 i; kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
  for i in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null; sleep 2; }
run_arm(){ local a=$1 place=$2 gib=$3 force=$4 cap=$5 d=$OUT/$1 env pid rc
  mkdir -p "$d"; log "arm $a: placement $place vram_gb $gib force_gpu_decode $force (cap ${cap}s)"
  env=(PYTHONPATH="$BW/hook" DPP_COUNTERS_OUT="$d/counters.jsonl" DPP_FORCE_GPU_DECODE="$force"
       E4B_PAGED_MODEL="$BF16" E4B_PAGED_REVISION="$BF16_REV" E4B_PAGED_ARENA="$BW/work/nf4.arena" E4B_PAGED_CALIB="$BW/calib.json"
       E4B_PAGED_PLACEMENT="$place" E4B_PAGED_STEP_TRACE="$d/step_trace.jsonl" E4B_PAGED_MAX_SEQS=4
       E4B_PAGED_MAX_TOKENS_PER_SEQ=2048 E4B_PAGED_SERVED_NAME=pgx E4B_HOST=127.0.0.1 E4B_PORT=$PORT)
  if [ "$place" = solver ]; then env+=(E4B_PAGED_VRAM_GB="$gib" E4B_PAGED_DRAM_GB=16 E4B_PAGED_PROFILE="$BW/fit_profile.jsonl")
  else env+=(E4B_PAGED_GRAPHS=0); fi
  if [ "$DRY" = 1 ]; then setsid env "${env[@]}" DRY_ARM="$a" "$PY" "$BW/dry_server.py" > "$d/server.log" 2>&1 < /dev/null &
  else setsid env "${env[@]}" "$PY" -m experts4bit_qlora.serve_paged > "$d/server.log" 2>&1 < /dev/null & fi
  pid=$!; wait_ready $pid; rc=$?
  if [ $rc != 0 ]; then log "arm $a: server not ready (rc $rc): $(grep -aiE 'error|refus' "$d/server.log" | tail -1 | cut -c1-200)"; stop_srv $pid; return 1; fi
  timeout 600 "$PY" "$BW/pgx_drive.py" --url "http://127.0.0.1:$PORT" --model pgx --prompts "$BW/warm2.json" --concurrency 1 \
    --max-tokens 32 --pass-id W --out "$d/W.json" > "$d/drive_W.log" 2>&1
  date +%s.%N > "$d/marks.txt"
  timeout "$cap" "$PY" "$BW/pgx_drive.py" --url "http://127.0.0.1:$PORT" --model pgx --prompts "$BW/prompts_warm_c1.json" \
    --concurrency 1 --pass-id P1 --out "$d/P1.json" > "$d/drive_P1.log" 2>&1; rc=$?
  date +%s.%N >> "$d/marks.txt"; sleep 2
  curl -fsS -m 30 "http://127.0.0.1:$PORT/health" -o "$d/health.json" 2>/dev/null
  stop_srv $pid
  log "arm $a: P1 rc=$rc $(tail -1 "$d/drive_P1.log" | cut -c1-160)"
  [ $rc = 0 ]; }
FAILED=""
run_arm A0 all-vram 0 0 900 || FAILED="$FAILED A0"
run_arm A1 solver 7.451 0 1500 || FAILED="$FAILED A1"
run_arm A2 solver 7.451 1 1500 || FAILED="$FAILED A2"
run_arm A3 solver 3.725 1 1800 || FAILED="$FAILED A3"
"$PY" "$BW/dpp_reduce.py" "$OUT" "$BW/prestated.json" --json "$OUT/result.json" >> "$LOG" 2>&1
case " $FAILED " in *" A0 "*|*" A1 "*|*" A2 "*) finish 40;; esac
finish 0
