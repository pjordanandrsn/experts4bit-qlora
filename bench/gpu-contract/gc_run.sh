#!/bin/bash
# bench/gpu-contract/gc_run.sh -- the GPU contract, BOX side (bench/gpu-contract/README.md). It runs a named grouped-nf4-gemm
# commit's own GPU kernel tests and experts4bit-qlora's served-route premise tests on ONE card of a declared class, at two
# pinned commits, and records pass counts and every skipped test. It is a correctness contract for a kernel PR's review, not
# a registered reading: nothing here times anything.
#   order: nonce; refusals (CUDA 18, torch import 10, torch not the image's pin 28, card class 15, disk 13); installs at the
#          pins and a tripwire; clean source checkouts at the pins; gnf4's kernel tests; e4b's served tests; summary.
#   exit:  0 both suites passed with no failure or error; 30 a suite failed or errored; 9 an install, checkout or tripwire;
#          78 a refused input.
set -uo pipefail
W=/root/gc; mkdir -p $W/logs; cd $W || exit 78
say(){ echo "[$(date -u +%FT%TZ)] gc: $*"; }
NONCE=${GC_RUN_NONCE:?}; printf '%s\n' "$NONCE" > $W/GC_RUN_NONCE.tmp && mv $W/GC_RUN_NONCE.tmp $W/GC_RUN_NONCE
finish(){ local rc=$1; printf '%s\n' "$rc" > GC_EXIT_CODE.$NONCE; [ "$rc" = 0 ] && : > GC_SUCCESS.$NONCE; say "TP_DONE rc=$rc"; : > TP_DONE.$NONCE; exit "$rc"; }
trap 'finish 130' INT TERM
for v in GC_RUN_ID GC_DEADLINE_EPOCH GC_GNF4_SHA GC_E4B_SHA GC_CARD; do [ -n "${!v:-}" ] || { say "refusing: $v unset"; finish 78; }; done
for v in GC_GNF4_SHA GC_E4B_SHA; do
  val=${!v}; case "$val" in *[!0-9a-f]*|"") say "refusing: $v is not a full lowercase commit sha"; finish 78;; esac
  [ ${#val} -eq 40 ] || { say "refusing: $v is not 40 characters (an unpinned ref)"; finish 78; }
done
TORCH_WANT=2.8.0+cu128
# the two suites: gnf4's kernel contract for the bandwidth GEMV and its dispatch tally (run from the clone's kernel/), and
# experts4bit-qlora's served-route premise (run from its clone's root) -- P133's two premise suites, plus gnf4's dispatch file
GNF4_TESTS="test_nf4_gemv_bw.py test_dispatch_counts.py"
E4B_TESTS="tests/test_decode_graph_buckets.py tests/test_kv_step_select.py tests/test_gemv_bw_served_gpu.py"
# GC_GNF4_TESTS (optional) replaces the kernel list the same way: space-separated test_<name>.py names in kernel/
if [ -n "${GC_GNF4_TESTS:-}" ]; then
  case "$GC_GNF4_TESTS" in *$'\n'*) say "refusing: GC_GNF4_TESTS holds a newline"; finish 78;; esac
  read -r -a GNF4T <<< "$GC_GNF4_TESTS"
  [ ${#GNF4T[@]} -gt 0 ] || { say "refusing: GC_GNF4_TESTS is set but names no file"; finish 78; }
  for t in "${GNF4T[@]}"; do [[ "$t" =~ ^test_[a-z0-9_]+\.py$ ]] || { say "refusing: GC_GNF4_TESTS entry '$t' is not test_<name>.py"; finish 78; }; done
  GNF4_TESTS="${GNF4T[*]}"
fi
# GC_BASE_SHA and GC_BASE_GNF4_SHA (optional, together): e4b tests that fail are run again alone, and then on this pair, e4b and the
# kernel it was released with, to tell a new failure from an old one. With the kernel under test left in place a fault of that kernel
# would fail on both and read as an old one.
for v in GC_BASE_SHA GC_BASE_GNF4_SHA; do [[ "${!v:-}" =~ ^([0-9a-f]{40})?$ ]] || { say "refusing: $v is not a full lowercase commit sha"; finish 78; }; done
B=${GC_BASE_SHA:-} BK=${GC_BASE_GNF4_SHA:-}; [ ${#B} = ${#BK} ] || { say "refusing: GC_BASE_SHA and GC_BASE_GNF4_SHA go together"; finish 78; }
# GC_TRANSFORMERS (optional): the transformers to install instead of 5.18.0. From 5.25.0 on it brings the kernels package, held below.
[[ "${GC_TRANSFORMERS:-}" =~ ^([0-9]+\.[0-9]+\.[0-9]+)?$ ]] || { say "refusing: GC_TRANSFORMERS is not a version number"; finish 78; }
# GC_E4B_TESTS (optional) replaces the e4b list for a PR's own GPU smoke: space-separated tests/test_<name>.py paths, or
# @card for every test file of the checkout that can use a card (a release's check)
if [ "${GC_E4B_TESTS:-}" = @card ]; then
  E4B_TESTS=@card
elif [ -n "${GC_E4B_TESTS:-}" ]; then
  case "$GC_E4B_TESTS" in *$'\n'*) say "refusing: GC_E4B_TESTS holds a newline"; finish 78;; esac
  read -r -a E4BT <<< "$GC_E4B_TESTS"   # an array, never globbed; each entry must match before it is used unquoted below
  [ ${#E4BT[@]} -gt 0 ] || { say "refusing: GC_E4B_TESTS is set but names no file (pytest would collect every test)"; finish 78; }
  for t in "${E4BT[@]}"; do [[ "$t" =~ ^tests/test_[a-z0-9_]+\.py$ ]] || { say "refusing: GC_E4B_TESTS entry '$t' is not tests/test_<name>.py"; finish 78; }; done
  E4B_TESTS="${E4BT[*]}"
fi
{ [[ "${GC_NEED_E4B_S:-600}" =~ ^[1-9][0-9]{0,5}$ ]] && [ "${GC_NEED_E4B_S:-600}" -le 1800 ]; } \
  || { say "refusing: GC_NEED_E4B_S='${GC_NEED_E4B_S}' is not 1-1800 whole seconds without a leading zero"; finish 78; }
MIN_DISK_GB=${GC_MIN_DISK_GB:-30}
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false TRITON_INTERPRET=0
{ echo "GC run $GC_RUN_ID nonce ${NONCE:0:12}"; echo "gnf4 $GC_GNF4_SHA"; echo "e4b $GC_E4B_SHA"; echo "card class $GC_CARD"; echo "required ${GC_REQUIRE:-<none>}"; echo "e4b tests $E4B_TESTS"; } | tee summary.txt
CUDA_PROBE=$(python - <<'PYC' 2>/dev/null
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
  no-cuda*) say "REFUSED: torch cannot use the GPU (${CUDA_PROBE})"; echo "refused: cuda unusable" > REFUSAL; finish 18;;
  *) say "DUD BOX (${CUDA_PROBE:-no probe output})"; finish 10;;
esac
case "$CUDA_PROBE" in *" torch=$TORCH_WANT "*) ;; *) say "REFUSED: torch is not the image's $TORCH_WANT"; echo "refused: torch" > REFUSAL; finish 28;; esac
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader | tee forensics.txt
python $W/gc_box.py --card "$CUDA_PROBE" --declared "$GC_CARD" | tee -a summary.txt; crc=${PIPESTATUS[0]}
[ "$crc" = 0 ] || { echo "refused: card class" > REFUSAL; finish "$crc"; }
FREE_GB=$(df -BG --output=avail $W 2>/dev/null | tail -1 | tr -dc 0-9)
[ "${FREE_GB:-0}" -ge "$MIN_DISK_GB" ] || { say "REFUSED: ${FREE_GB:-?} GB free < ${MIN_DISK_GB} GB"; echo "refused: disk" > REFUSAL; finish 13; }
python $W/gc_box.py --self-test | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || finish 9
printf '%s\n' "torch==${TORCH_WANT%%+*}" kernels==0.19.3 > $W/constraints.txt
pipx(){ local log=$1 secs=$2; shift 2
  perl -e "alarm $secs; exec @ARGV" python -m pip install -q --no-input -c $W/constraints.txt "$@" > $log 2>&1 && return 0
  say "pip failed ($(tail -1 $log | cut -c1-120)) -- one retry in 20 s"; sleep 20
  perl -e "alarm $secs; exec @ARGV" python -m pip install -q --no-input -c $W/constraints.txt "$@" >> $log 2>&1; }
say "install e4b @$GC_E4B_SHA, then gnf4 @$GC_GNF4_SHA over it (torch held at $TORCH_WANT)"
pipx logs/pip_e4b.log 1800 --prefer-binary "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$GC_E4B_SHA" \
  "transformers==${GC_TRANSFORMERS:-5.18.0}" "bitsandbytes==0.50.2" datasets accelerate sentencepiece safetensors "huggingface_hub>=0.23" pytest numpy "fastapi>=0.110" "httpx>=0.27" || { tail -4 logs/pip_e4b.log; say "PIP FAIL (e4b)"; finish 9; }
pipx logs/pip_gnf4.log 900 --force-reinstall --no-deps "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GC_GNF4_SHA" || { tail -3 logs/pip_gnf4.log; say "PIP FAIL (gnf4)"; finish 9; }
# clean checkouts at the pins: a depth-1 fetch of the commit itself, refused unless HEAD is the pin and the tree is clean
checkout(){ local url=$1 sha=$2 dir=$3
  rm -rf "$dir" && mkdir -p "$dir" && git -C "$dir" init -q && perl -e 'alarm 600; exec @ARGV' git -C "$dir" fetch -q --depth 1 "$url" "$sha" \
    && git -C "$dir" checkout -q --detach FETCH_HEAD || return 1
  [ "$(git -C "$dir" rev-parse HEAD)" = "$sha" ] && [ -z "$(git -C "$dir" status --porcelain)" ]; }
checkout https://github.com/pjordanandrsn/grouped-nf4-gemm.git "$GC_GNF4_SHA" $W/gnf4src || { say "CHECKOUT FAIL (gnf4): not the pin, or dirty"; finish 9; }
checkout https://github.com/pjordanandrsn/experts4bit-qlora.git "$GC_E4B_SHA" $W/e4bsrc || { say "CHECKOUT FAIL (e4b): not the pin, or dirty"; finish 9; }
WANT_E4B=$GC_E4B_SHA WANT_GNF4=$GC_GNF4_SHA WANT_TORCH=$TORCH_WANT GNF4_SRC=$W/gnf4src python - <<'PYT' || { say "TRIPWIRE FAIL"; finish 9; }
import importlib.metadata as md, json, os
from gc_box import kernel_is                              # the digest check, the base's kernel gets the same one below
d = json.loads(md.distribution("experts4bit-qlora").read_text("direct_url.json") or "{}")
assert d.get("vcs_info", {}).get("commit_id") == os.environ["WANT_E4B"], f"installed e4b is not the pin: {d}"
inst = kernel_is(os.environ["WANT_GNF4"], os.environ["GNF4_SRC"])
import torch, triton, transformers
assert torch.__version__ == os.environ["WANT_TORCH"], torch.__version__
import experts4bit_qlora as e
open("/root/gc/versions.txt", "w").write(
    f"e4b {e.__version__} @{os.environ['WANT_E4B']}\ngnf4 {md.version('grouped-nf4-gemm')} @{os.environ['WANT_GNF4']}\n"
    f"nf4_grouped.py sha256 {inst}\ntorch {torch.__version__}\ntriton {triton.__version__}\ntransformers {transformers.__version__}\n"
    f"bitsandbytes {md.version('bitsandbytes')}\n"
    f"kernels {next((d.version for d in md.distributions(name='kernels')), 'none')}\n")
try:                                                      # the hybrid tests skip without them; they are compiled at first use
    import cpu_grouped
    native = cpu_grouped.cpu_kernels_available()
except ImportError:
    native = False
with open("/root/gc/versions.txt", "a") as f:
    f.write(f"native CPU kernels {'built' if native else 'NOT AVAILABLE'}\n")
print("tripwire OK")
PYT
cat versions.txt | tee -a summary.txt
# ---- the time left (P133's can_run): a suite starts only with its need plus a receipt margin before the deadline, and its alarm
# never runs past that margin, so a tight guard still leaves time to fetch the receipts. A skipped suite fails the contract.
MARGIN_S=300
can_run(){ local need=$1 now; now=$(date +%s); [ $((now + need + MARGIN_S)) -le "$GC_DEADLINE_EPOCH" ] && return 0
  say "STOP: $2 needs ${need}s, only $((GC_DEADLINE_EPOCH - now))s left -- skipped (host-limited)"; echo "SKIPPED $2 host-limited deadline" | tee -a summary.txt; return 1; }
# In a release's check one process gets 900 s at most, so that a test that hangs leaves time for the others.
ALARM_MAX_S=1800; [ "$E4B_TESTS" = @card ] && ALARM_MAX_S=900
alarm(){ local left=$(( GC_DEADLINE_EPOCH - $(date +%s) - MARGIN_S )); [ "$left" -gt $ALARM_MAX_S ] && left=$ALARM_MAX_S; [ "$left" -lt 60 ] && left=60; echo "$left"; }
# Eight threads: a rented host can show 255 CPUs and allow 30, and one thread for each of them makes the small CPU tests slower.
export OMP_NUM_THREADS=8
echo "threads $OMP_NUM_THREADS, CPUs shown $(getconf _NPROCESSORS_ONLN)" | tee -a summary.txt
# ---- the two suites, each with -rs (every skip listed) and a junit report; neither stops the other
# pytest's own exit code: 0 or 1 is a run that reached its last test. Any other (interrupted, ended by a test, nothing collected) can
# leave a report without a failure, so it fails the suite whatever the report says.
STOPPED=
ended(){ [ "$2" -le 1 ] || STOPPED="$STOPPED $1(rc=$2)"; }
if can_run "${GC_NEED_GNF4_S:-900}" "gnf4 kernel tests"; then
  (cd $W/gnf4src/kernel && PYTHONPATH= perl -e "alarm $(alarm); exec @ARGV" python -m pytest $GNF4_TESTS -q -rs -p no:cacheprovider --junitxml=$W/logs/gnf4.xml) > logs/gnf4_tests.log 2>&1
  trc=$?; ended gnf4 $trc
  echo "gnf4 kernel tests rc=$trc: $(tail -1 logs/gnf4_tests.log)" | tee -a summary.txt
  grep -E '^SKIPPED' logs/gnf4_tests.log | tee -a summary.txt
fi
if can_run "${GC_NEED_E4B_S:-600}" "e4b served tests"; then
  if [ "$E4B_TESTS" = @card ]; then python $W/gc_box.py --card-tests $W/e4bsrc --require "${GC_REQUIRE:-}" > e4b_groups.txt; else echo "$E4B_TESTS" > e4b_groups.txt; fi
  E4B_SUITES=
  while read -r E4B_TESTS <&3; do
    s=e4b${E4B_SUITES:+$(($(wc -w <<< "$E4B_SUITES") + 1))}; E4B_SUITES="$E4B_SUITES $s"
    can_run 60 "$s tests" || continue                 # no report, so the contract fails and the summary says which files did not run
    (cd $W/e4bsrc && PYTHONPATH= perl -e "alarm $(alarm); exec @ARGV" python -m pytest $E4B_TESTS -q -rs -p no:cacheprovider --junitxml=$W/logs/$s.xml --continue-on-collection-errors) > logs/${s}_tests.log 2>&1
    trc=$?; ended $s $trc
    echo "$s tests rc=$trc: $(tail -1 logs/${s}_tests.log)" | tee -a summary.txt
    grep -E '^SKIPPED' logs/${s}_tests.log | tee -a summary.txt
  done 3< e4b_groups.txt
fi
rc=0; E4B_FAILED=
[ -z "$STOPPED" ] || { echo "STOPPED before the last test:$STOPPED" | tee -a summary.txt; rc=30; }
# A card that is lost on the way turns every card test after it into a skip, and a skip is no failure. So use it once more.
perl -e 'alarm 120; exec @ARGV' python -c 'import torch; assert torch.ones(8, device="cuda").sum().item() == 8' > logs/card_after.log 2>&1 \
  || { echo "CARD LOST: it does not add up eight ones after the tests; $(tail -1 logs/card_after.log)" | tee -a summary.txt; rc=30; }
for s in gnf4 ${E4B_SUITES:-e4b}; do
  [ -s logs/$s.xml ] || { echo "GC_SUITE {\"suite\": \"$s\", \"ok\": false, \"why\": \"no junit report\"}" | tee -a summary.txt; rc=30; continue; }
  python $W/gc_box.py --junit logs/$s.xml --suite $s | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] && continue
  # a report without a failed test (every test was skipped) has nothing to compare, and fails as it always did
  if [ $s != gnf4 ] && [ -n "${GC_BASE_SHA:-}" ] && [ -n "$(python $W/gc_box.py --failures logs/$s.xml --root $W/e4bsrc)" ]; then E4B_FAILED="$E4B_FAILED logs/$s.xml"; else rc=30; fi
done
# GC_BASE_SHA: each failed e4b test once more by itself, then its whole file on the base pair: that checkout's own e4b, and its kernel
# installed over the one under test (the last thing this script needs that one for is behind it). A test that fails there too is
# reported and does not fail the contract; one that is new, skipped or passes there does, and so does a base that could not be set up.
base_pair(){
  checkout https://github.com/pjordanandrsn/experts4bit-qlora.git "$GC_BASE_SHA" $W/basesrc || { echo "CHECKOUT FAIL (base e4b)"; return 1; }
  checkout https://github.com/pjordanandrsn/grouped-nf4-gemm.git "$GC_BASE_GNF4_SHA" $W/basegnf4src || { echo "CHECKOUT FAIL (base gnf4)"; return 1; }
  pipx logs/pip_base.log 240 --force-reinstall --no-deps "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GC_BASE_GNF4_SHA" || { echo "PIP FAIL (base gnf4)"; return 1; }
  (cd $W/basesrc && PYTHONPATH= python -c 'import os, sys, experts4bit_qlora as e; assert e.__file__.startswith(os.getcwd() + "/"), e.__file__; print("base: e4b", e.__version__, "@" + sys.argv[1])' "$GC_BASE_SHA") \
    && python $W/gc_box.py --kernel "$GC_BASE_GNF4_SHA" --src $W/basegnf4src | sed 's/^/base: /'; }
if [ -n "$E4B_FAILED" ]; then
  python $W/gc_box.py --failures $E4B_FAILED --root $W/e4bsrc > e4b_failed.txt; mapfile -t IDS < <(head -60 e4b_failed.txt)
  if can_run 120 "the failed tests again"; then
    (cd $W/e4bsrc && PYTHONPATH= perl -e "alarm $(alarm); exec @ARGV" python -m pytest "${IDS[@]}" -q -p no:cacheprovider --junitxml=$W/logs/again.xml --continue-on-collection-errors) > logs/again_tests.log 2>&1
    echo "failed tests again rc=$?: $(tail -1 logs/again_tests.log)" | tee -a summary.txt
  fi
  if can_run 180 "the failed tests at the base"; then
    base_pair 2>&1 | tee -a summary.txt
    if [ "${PIPESTATUS[0]}" = 0 ]; then
      mapfile -t FILES < <(cd $W/basesrc && printf '%s\n' "${IDS[@]%%::*}" | sort -u | while read -r f; do [ ! -f "$f" ] || echo "$f"; done)
      [ ${#FILES[@]} -gt 0 ] &&
        (cd $W/basesrc && PYTHONPATH= perl -e "alarm $(alarm); exec @ARGV" python -m pytest "${FILES[@]}" -q -p no:cacheprovider --junitxml=$W/logs/base.xml --continue-on-collection-errors) > logs/base_tests.log 2>&1
      echo "their files at the base: $(tail -1 logs/base_tests.log 2>/dev/null)" | tee -a summary.txt
    else echo "NO BASE: every failure counts as new" | tee -a summary.txt; fi
  fi
  python $W/gc_box.py --against $E4B_FAILED --again logs/again.xml --base logs/base.xml | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || rc=30
fi
# GC_REQUIRE: the tests the review names as the PR's own evidence must PASS, not merely not fail (a skip or an absence fails)
if [ -n "${GC_REQUIRE:-}" ]; then
  python $W/gc_box.py --require "$GC_REQUIRE" --junits logs/gnf4.xml $(printf 'logs/%s.xml ' ${E4B_SUITES:-e4b}) | tee -a summary.txt; [ "${PIPESTATUS[0]}" = 0 ] || rc=30
fi
[ $rc = 0 ] && echo "GC CONTRACT PASSED${E4B_FAILED:+, but for tests that fail at the base too (GC_BASE)}" | tee -a summary.txt || echo "GC CONTRACT FAILED" | tee -a summary.txt
finish $rc
