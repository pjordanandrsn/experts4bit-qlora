#!/bin/bash
# bench/rdf/rdf_run.sh -- lane RDF, BOX side (bench/rdf/RDF-PREREG.md; #2302). Lane RDH's runner (bench/rdh/rdh_run.sh)
# by named substitutions, started detached by rdf_drive.sh with the run's nonce; RDF_RUN_NONCE first, then
# RDF_EXIT_CODE.<nonce> + TP_DONE.<nonce> on every exit and RDF_SUCCESS.<nonce> only when the reducer ran:
#   * the runner's own names are RDF's (RDF_RUN_ID, RDF_RUN_NONCE, RDF_DEADLINE_EPOCH, RDF_INSTANCE_ID, RDF_HOME,
#     /root/rdf); the names RDH's staged pieces read stay RDH's (RDH_NEW_VERSION, RDH_NEW_WHEEL_SHA256,
#     RDH_NEW_TAG_COMMIT, RDH_TORCH_PIN, RDH_TORCH_WANT), and so do their record and log prefixes (RDH_*);
#   * RDH's box, venv builder, provenance check, release proof and reducer run unchanged, staged byte-identical from
#     bench/rdh/; RDH's reducer's self-test runs in its own process, then rdf_reduce.py (RDF's bands, the CPU floor's VOID
#     term, Q5) writes the verdict;
#   * the CPU floor (RDF-PREREG.md, "What differs from RDH", 1): after the staged files are checked and before the CUDA
#     probe, bench/common/host_facts.py's cpu_loop_mops() three times in the image's python, the largest kept, written to
#     cpu_loop.json; under 30.00 or at a python other than 3.11, exit 33 before anything is installed or fetched, and the
#     loop's own failure exit 9 (Amendment 2, 3). Read again after the last segment, before the closing proofs, into
#     cpu_loop_post.json (REPORTING);
#   * Amendment 1: host RAM floor 96 GiB (exit 16), and each segment runs through rdf_seg.py, which calls RDH's box
#     unchanged and writes seg<k>_rss.json (its /proc/self/status memory lines at the segment's end; REPORTING);
#   * Amendment 2: beside each segment's process, rdf_rss_sampler.py samples its memory every 5 s and writes
#     seg<k>_rss_peak.json (the sample with the largest VmRSS, split; REPORTING).
# Every other step, pin, order and refusal is RDH's: CUDA unusable 18, torch not the pin 28, card class 15, disk 13, host
# RAM 16, the guard fit 41, a lever variable or a launch parameter 78, an install, a proof, a tag or a tripwire 9, the data
# slice 19, a self-test 21, the fetch 11, the deadline 40, the reducer 22; and the CPU floor 33.
set -uo pipefail
W=${RDF_HOME:-/root/rdf}; export W; mkdir -p $W/logs; cd $W || exit 78
say(){ echo "[$(date -u +%FT%TZ)] rdf: $*"; }
NONCE=${RDF_RUN_NONCE:?}; printf '%s\n' "$NONCE" > $W/RDF_RUN_NONCE.tmp && mv $W/RDF_RUN_NONCE.tmp $W/RDF_RUN_NONCE
finish(){ local rc=$1; printf '%s\n' "$rc" > RDF_EXIT_CODE.$NONCE; [ "$rc" = 0 ] && : > RDF_SUCCESS.$NONCE; say "TP_DONE rc=$rc"; : > TP_DONE.$NONCE; exit "$rc"; }
trap 'finish 130' INT TERM
for v in RDF_RUN_ID RDF_DEADLINE_EPOCH RDF_INSTANCE_ID E4B_SHA RDH_NEW_VERSION RDH_NEW_WHEEL_SHA256 RDH_NEW_TAG_COMMIT; do
  [ -n "${!v:-}" ] || { say "refusing: $v unset"; finish 78; }; done
hexlen(){ case "$1" in *[!0-9a-f]*) return 1;; esac; [ ${#1} -eq "$2" ]; }
hexlen "$E4B_SHA" 40 || { say "refusing: E4B_SHA is not a 40-char hex sha ($E4B_SHA)"; finish 78; }
hexlen "$RDH_NEW_WHEEL_SHA256" 64 || { say "refusing: RDH_NEW_WHEEL_SHA256 is not 64 hex characters"; finish 78; }
hexlen "$RDH_NEW_TAG_COMMIT" 40 || { say "refusing: RDH_NEW_TAG_COMMIT is not a 40-char hex sha"; finish 78; }
case "$RDH_NEW_VERSION" in [0-9]*.[0-9]*.[0-9]*) ;; *) say "refusing: RDH_NEW_VERSION $RDH_NEW_VERSION"; finish 78;; esac
# ---- the registered release pins (RDH-PREREG.md, "The run"; unchanged by RDF-PREREG.md)
OLD_VERSION=0.58.1
OLD_WHEEL_SHA256=325fd8727b8191c8e53e45d0bc322720a090d2c5a780fa2f34e7681a9760000a
OLD_TAG_COMMIT=605d21e67958fa94d5e73fc3a95ffcb5c8eae02d
GNF4_VER=0.51.0
TORCH_WANT=2.8.0+cu128
MODEL=Qwen/Qwen3-30B-A3B; REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5   # P140's data slice
SEGMENTS="A N N A N A A N"
MIN_DISK_GB=120; MIN_RAM_GB=96                                         # RDH's disk floor; RAM: RDF Amendment 1
MOPS_FLOOR=30.00; MOPS_PYTHON=311                                      # RDF-PREREG.md, "What differs from RDH", 1
RSS_INTERVAL_S=5                                                       # RDF Amendment 2, 1: the sampler's period
# ---- every lever at its default: no e4b / grouped-nf4-gemm / trainer variable but the launcher's pin
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^(LAYER_MAJOR|OFFLOAD_EXPERTS|OFFLOAD_PIN|TRAIN_ARENA|TRITON_INTERPRET)$' \
      | grep -v -x -E 'E4B_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || { say "ENV REFUSED: lever variable(s) set: $BAD"; echo "refused: env $BAD" > REFUSAL; finish 78; }
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
unset CUBLAS_WORKSPACE_CONFIG PYTHONPATH
: > summary.txt; echo "$RDF_INSTANCE_ID" > INSTANCE_ID
echo "KNOBS lane=RDF run=$RDF_RUN_ID kit=$E4B_SHA old=$OLD_VERSION new=$RDH_NEW_VERSION new_wheel=$RDH_NEW_WHEEL_SHA256 new_tag=$RDH_NEW_TAG_COMMIT gnf4=$GNF4_VER model=$MODEL@$REV segments='$SEGMENTS' min_disk_gb=$MIN_DISK_GB min_ram_gb=$MIN_RAM_GB mops_floor=$MOPS_FLOOR" | tee -a summary.txt
# ---- staged pieces, byte-for-byte
for f in rdf_reduce.py rdf_seg.py rdf_rss_sampler.py rdh_box.py rdh_reduce.py rdh_venv.sh provenance.py release_proof.py p140_box.py host_facts.py staged.sha256; do
  [ -s $W/$f ] || { say "STAGE MISSING: $f"; finish 9; }; done
(cd $W && sha256sum -c staged.sha256 >/dev/null) || { say "STAGED FILES DIFFER FROM bench/rdf/staged.sha256"; finish 9; }
# ---- the CPU floor, before anything else runs on the host: the launcher probe's own function, called from e4b's
# byte-identical bench/common/host_facts.py (staged flat into $W), so the loop runs on a function's locals as the probe's
# does (a module-level copy of the loop reads about half as fast). Three calls, the largest kept (BPH's A6.1 mechanism).
# The image's python, comparable only at 3.11. Under the floor, or another minor: a host refusal, exit 33.
cpu_loop(){ (cd "$W" && python - "$1" "$MOPS_FLOOR" <<'PYC' 2>>"$2" | tail -1
import json, sys
import host_facts
reads = [host_facts.cpu_loop_mops() for _ in range(3)]
rec = {"python": sys.version_info[0] * 100 + sys.version_info[1], "mops": max(reads), "reads": reads,
       "floor": float(sys.argv[2])}
with open(sys.argv[1], "w") as f:
    json.dump(rec, f, sort_keys=True)
print(f"{rec['python']} {rec['mops']:.2f}")
PYC
); }
# Amendment 2, 3: the image's python first (a host fact: not 3.11, or none, is exit 33); then the loop, whose own failure
# is the kit's (exit 9, its error in logs/cpu_loop.log); then the reading against the floor (exit 33).
CPU_PY=$(python -c 'import sys; print(sys.version_info[0] * 100 + sys.version_info[1])' 2>/dev/null)
if [ "$CPU_PY" != "$MOPS_PYTHON" ]; then
  echo "CPU_LOOP python=${CPU_PY:-none} mops=none floor=$MOPS_FLOOR" | tee -a summary.txt
  say "REFUSED: the image's python is ${CPU_PY:-absent}; the floor is read at $MOPS_PYTHON"
  echo "refused: cpu loop python ${CPU_PY:-none}, floor read at $MOPS_PYTHON" > REFUSAL; finish 33
fi
CPU_PROBE=$(cpu_loop "$W/cpu_loop.json" "$W/logs/cpu_loop.log")
read -r CPU_PY_LOOP CPU_MOPS <<< "${CPU_PROBE:-none none}"
if [ "$CPU_PY_LOOP" != "$CPU_PY" ] || [ ! -s "$W/cpu_loop.json" ] || ! python -c "float('$CPU_MOPS')" 2>/dev/null; then
  echo "CPU_LOOP python=$CPU_PY mops=failed floor=$MOPS_FLOOR" | tee -a summary.txt; tail -5 logs/cpu_loop.log
  say "CPU LOOP FAILED: the kit's step, not the host (logs/cpu_loop.log)"; finish 9
fi
echo "CPU_LOOP python=$CPU_PY mops=$CPU_MOPS floor=$MOPS_FLOOR" | tee -a summary.txt
python -c "import sys; sys.exit(0 if float('$CPU_MOPS') >= $MOPS_FLOOR else 1)" \
  || { say "REFUSED: the host's single-thread loop (python $CPU_PY, $CPU_MOPS Mops/s; floor $MOPS_FLOOR at python $MOPS_PYTHON)"
       echo "refused: cpu loop python $CPU_PY $CPU_MOPS Mops/s, floor $MOPS_FLOOR" > REFUSAL; finish 33; }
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
case "$CUDA_PROBE" in *" torch=$TORCH_WANT "*) ;; *) say "REFUSED: the image's torch is not the registered $TORCH_WANT ($CUDA_PROBE)"; echo "refused: torch ($CUDA_PROBE)" > REFUSAL; finish 28;; esac
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | tee forensics.txt
lscpu | grep -E "Model name|^Vendor ID|^CPU\(s\)" | tee -a forensics.txt; free -g | head -2 | tee -a forensics.txt; df -h $W | tail -1 | tee -a forensics.txt
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$GPU_NAME" in *5090*) ;; *) say "REFUSED: card is '$GPU_NAME', the lane registers the RTX 5090 class"; echo "refused: class $GPU_NAME" > REFUSAL; finish 15;; esac
case "$CUDA_PROBE" in *" cc=12.0 "*) ;; *) say "REFUSED: $CUDA_PROBE -- the lane registers sm_120 only"; echo "refused: config $CUDA_PROBE" > REFUSAL; finish 15;; esac
FREE_GB=$(df -BG --output=avail $W 2>/dev/null | tail -1 | tr -dc 0-9)
[ "${FREE_GB:-0}" -ge "$MIN_DISK_GB" ] || { say "REFUSED: ${FREE_GB:-?} GB free < ${MIN_DISK_GB} GB (a 61 GB checkpoint and two venvs)"; echo "refused: disk ${FREE_GB:-?} GB" > REFUSAL; finish 13; }
RAM_GB=$(awk '/^MemTotal:/{print int($2/1048576)}' /proc/meminfo)
[ "${RAM_GB:-0}" -ge "$MIN_RAM_GB" ] || { say "REFUSED: ${RAM_GB:-?} GiB host RAM < ${MIN_RAM_GB} GiB"; echo "refused: ram ${RAM_GB:-?} GiB" > REFUSAL; finish 16; }
# ---- the guard fit (bench/common/README.md, "Guard fit"), before the first install: the two venvs, their proofs and
# tripwires, the self-tests and the fetch (INSTALL_TO_GATE_S: 2 x 600 s for the venvs and proofs, 61.1 GB at 40 MB/s =
# 1,528 s, and margin), the eight segments (NEED_RUN: 375 s each against RPX's slowest host's estimate of 310 s) and the
# 600 s reserve, with 25 % headroom. RDH-PREREG.md, "Runs, cost and the guards".
INSTALL_TO_GATE_S=3000
NEED_RUN=3000
NEED_SEG=450           # each segment's gate (can_run)
RESERVE=600
FIT_HEADROOM_PCT=125   # the guard keeps 25 % headroom over the fit (cross-lane rule)
FIT=$((INSTALL_TO_GATE_S + NEED_RUN + RESERVE)); FIT_NEED=$((FIT * FIT_HEADROOM_PCT / 100)); LEFT=$((RDF_DEADLINE_EPOCH - $(date +%s)))
# rc 41: a refusal before the install, not a strike; two consecutive headroom refusals count as one strike
[ "$LEFT" -ge "$FIT_NEED" ] || { say "REFUSED: needs ${FIT_NEED}s (fit ${FIT}s x ${FIT_HEADROOM_PCT}%), ${LEFT}s left"; echo "refused: fit ${FIT_NEED}s, ${LEFT}s left" > REFUSAL; finish 41; }
echo "GUARD_FIT fit=${FIT}s need=${FIT_NEED}s left=${LEFT}s" | tee -a summary.txt
can_run(){ local need=$1 now; now=$(date +%s); [ $((now + need + RESERVE)) -le "$RDF_DEADLINE_EPOCH" ] || { say "STOP-2: $2 needs ${need}s, only $((RDF_DEADLINE_EPOCH - now))s left -- skipped (host-limited)"; echo "SKIPPED $2 host-limited deadline" >> summary.txt; return 1; }; }
step_alarm(){ local cap=$1 left=$(( RDF_DEADLINE_EPOCH - $(date +%s) - 600 )); [ "$left" -gt "$cap" ] && left=$cap; [ "$left" -lt 300 ] && left=300; echo "$left"; }
# ---- bytecode under a fresh, empty prefix for every python this runner starts (P235): no in-tree .pyc is ever loaded
[ -e "$W/pycache-$NONCE" ] && { say "refusing: $W/pycache-$NONCE exists"; finish 78; }
mkdir "$W/pycache-$NONCE" && export PYTHONPYCACHEPREFIX=$W/pycache-$NONCE RELEASE_PROOF_FRESH_PYCACHE=$W/pycache-$NONCE || { say "refusing: no pycache prefix"; finish 78; }
echo "PYTHONPYCACHEPREFIX $PYTHONPYCACHEPREFIX" >> versions.txt
# ---- the two tags' peeled commits, read from the repository (recorded; a mismatch refuses)
python - "$OLD_TAG_COMMIT" "$RDH_NEW_VERSION" "$RDH_NEW_TAG_COMMIT" <<'PYG' > logs/tags.log 2>&1 || { cat logs/tags.log; say "TAG CHECK FAILED"; finish 9; }
import json, sys, time, urllib.request
old_c, new_v, new_c = sys.argv[1:]


def peeled(tag):
    url = f"https://api.github.com/repos/pjordanandrsn/experts4bit-qlora/commits/{tag}"
    for attempt in range(4):                       # a rate limit or a blip is retried; a wrong commit is not
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"}),
                                        timeout=60) as r:
                return json.load(r)["sha"]
        except Exception as e:
            print(f"tag {tag}: attempt {attempt + 1}: {type(e).__name__} {e}")
            if attempt == 3:
                raise
            time.sleep(20 * (attempt + 1))


for tag, want in (("v0.58.1", old_c), (f"v{new_v}", new_c)):
    got = peeled(tag)
    assert got == want, f"{tag} is {got}, the run says {want}"
    print(f"RDH_TAG {tag} {got}")
PYG
cat logs/tags.log | tee -a summary.txt
# ---- the two venvs, each installed from PyPI and proven by its bytes (rdh_venv.sh)
export RDH_TORCH_PIN=${TORCH_WANT%%+*} RDH_TORCH_WANT=$TORCH_WANT
for t in A N; do
  [ -e $W/venv-$t ] && { say "refusing: $W/venv-$t exists"; finish 9; }
  perl -e 'alarm 300; exec @ARGV' python -m venv --system-site-packages $W/venv-$t > logs/venv_$t.log 2>&1 || { cat logs/venv_$t.log; say "VENV $t: creation failed"; finish 9; }
done
say "venv-A: experts4bit-qlora $OLD_VERSION"
bash $W/rdh_venv.sh A "$OLD_VERSION" "$OLD_WHEEL_SHA256" > logs/venv_A_build.log 2>&1 || { tail -12 logs/venv_A_build.log; say "VENV A FAILED"; finish 9; }
grep -a "PROVENANCE OK\|RELEASE PROOF OK\|RDH_TRIPWIRE" logs/venv_A_build.log | tee -a summary.txt
say "venv-N: experts4bit-qlora $RDH_NEW_VERSION"
bash $W/rdh_venv.sh N "$RDH_NEW_VERSION" "$RDH_NEW_WHEEL_SHA256" > logs/venv_N_build.log 2>&1 || { tail -12 logs/venv_N_build.log; say "VENV N FAILED"; finish 9; }
grep -a "PROVENANCE OK\|RELEASE PROOF OK\|RDH_TRIPWIRE" logs/venv_N_build.log | tee -a summary.txt
for t in A N; do $W/venv-$t/bin/pip freeze 2>/dev/null | grep -i -E "^(torch|triton|transformers|bitsandbytes|huggingface.hub|accelerate|safetensors|numpy|sentencepiece|grouped-nf4-gemm|experts4bit-qlora)[= @]" | sed "s/^/venv-$t /" >> versions.txt; done
PYN=$W/venv-N/bin/python
$PYN $W/rdh_reduce.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { say "REDUCER SELF-TEST FAILED"; finish 21; }
$PYN $W/rdf_reduce.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { say "RDF REDUCER SELF-TEST FAILED"; finish 21; }
$PYN $W/rdh_box.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || { say "BOX SELF-TEST FAILED"; finish 21; }
# ---- the training rows: P140's slice, staged by the driver from the controller, checked against its registered sha256
[ -s $W/data.json ] || { say "DATA FAIL: data.json was not staged"; finish 19; }
GOT_SHA=$(sha256sum $W/data.json | cut -d" " -f1)
[ "$GOT_SHA" = "$DATA_SHA" ] || { say "DATA FAIL: data.json is $GOT_SHA, registered $DATA_SHA"; finish 19; }
echo "RDF_DATA staged, sha256 $GOT_SHA (registered)" | tee -a summary.txt
# ---- the checkpoint
can_run 1800 fetch || finish 40
say "fetch $MODEL @ $REV"
perl -e "alarm $(step_alarm 2700); exec @ARGV" $PYN -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', revision='$REV', allow_patterns=['*.safetensors','*.json','tokenizer*','*.model','*.txt','merges.txt','vocab.json'], max_workers=8))" > logs/fetch.log 2>&1 || { tail -2 logs/fetch.log; say "DL FAIL"; finish 11; }
SNAP=$(tail -1 logs/fetch.log); [ -d "$SNAP" ] || { say "DL FAIL: no snapshot dir"; finish 11; }
echo "FETCH $MODEL@$REV" | tee -a summary.txt
# ---- the eight segments, one process each, in the registered order; a segment that cannot start is skipped (VOID)
k=0
for rel in $SEGMENTS; do
  k=$((k + 1))
  can_run $NEED_SEG "segment $k" || continue
  AL=$(step_alarm 900); say "segment $k: release $rel (alarm=$AL)"
  # the segment in the background (its process id is the python's: the subshell, env and perl each exec), and beside it,
  # never inside it, the memory sampler (Amendment 2, 1); the segment's exit code is wait's
  (cd $W && exec env -u PYTHONPATH E4B_SHA=$E4B_SHA perl -e "alarm $AL; exec @ARGV" $W/venv-$rel/bin/python $W/rdf_seg.py \
     --release $rel --segment $k --model "$SNAP" --revision "$REV" --data $W/data.json --outdir $W) > logs/seg$k.log 2>&1 &
  SEG_PID=$!
  python $W/rdf_rss_sampler.py --pid $SEG_PID --segment $k --out $W/seg${k}_rss_peak.json --interval $RSS_INTERVAL_S \
    > logs/rss_sampler_$k.log 2>&1 &
  SMP_PID=$!
  wait $SEG_PID
  rc=$?
  # the sampler never holds the runner: it sees the exit within one period; past that it is stopped (SIGTERM), and it
  # writes what it sampled
  for _ in $(seq 1 $((RSS_INTERVAL_S + 5))); do kill -0 $SMP_PID 2>/dev/null || break; sleep 1; done
  kill $SMP_PID 2>/dev/null
  wait $SMP_PID || echo "segment $k: the memory sampler exited $? (REPORTING only)" >> summary.txt
  { echo "segment $k ($rel) rc=$rc"; grep -a -h "^RDH_LOAD\|^RDH_STOP\|^RDH_SEGMENT\|^RDF_RSS" logs/seg$k.log logs/rss_sampler_$k.log | cut -c1-400; } | tee -a summary.txt
  [ "$rc" = 0 ] || tail -5 logs/seg$k.log | cut -c1-300 | tee -a summary.txt
done
# ---- the CPU loop again, after the segments and before the closing proofs (REPORTING only; no rule reads it, and its
# failure is recorded, never a refusal)
CPU_POST=$(cpu_loop "$W/cpu_loop_post.json" "$W/logs/cpu_loop_post.log"); echo "CPU_LOOP_POST ${CPU_POST:-failed}" | tee -a summary.txt
# ---- the closing proofs: the installed bytes after the last segment (the reducer requires both files per venv)
for t in A N; do
  if [ "$t" = A ]; then V=$OLD_VERSION; else V=$RDH_NEW_VERSION; fi
  (cd $W && env -u PYTHONPATH perl -e 'alarm 600; exec @ARGV' $W/venv-$t/bin/python $W/release_proof.py "experts4bit-qlora==$V" "grouped-nf4-gemm==$GNF4_VER") \
    > $W/release_proof_${t}_post.jsonl 2> logs/release_proof_${t}_post.log \
    && echo "RELEASE PROOF (post) OK venv-$t" | tee -a summary.txt || { echo "RELEASE PROOF (post) FAILED venv-$t" | tee -a summary.txt; cat logs/release_proof_${t}_post.log; }
done
say "reduce"; $PYN $W/rdf_reduce.py --dir $W --out $W/verdict.json --new-version "$RDH_NEW_VERSION" \
  --new-wheel-sha256 "$RDH_NEW_WHEEL_SHA256" 2>&1 | tee -a summary.txt
[ "${PIPESTATUS[0]}" = 0 ] && [ -s $W/verdict.json ] || { say "REDUCER FAILED"; finish 22; }
finish 0
