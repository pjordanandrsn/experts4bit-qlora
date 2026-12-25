#!/usr/bin/env bash
# The untimed card checks of grouped-nf4-gemm #627 and #639, for the end of a box whose own work is finished. Stops itself within 355 s: 335 s, then what still runs is ended.
# Usage: gnf4_card_check_two.sh OUT_DIR WORK_DIR. Always exits 0: the answers are the lines "VERDICT 627 ..." and "VERDICT 639 ..." in
# OUT_DIR/gnf4-card-checks.txt. PY: the box's python with torch, triton and pytest. Its installed grouped-nf4-gemm is not used or changed.
SHA_627=8867ec56081cb75c317d383a7620bc63827c1a2f          # the head of #627
SHA_639=7615b745a61ef9e61d4bf51911838fb9a124ae7b          # #639 with both switches on by default on this card
OUT="$1/gnf4-card-checks.txt"; WORK="$2/gnf4-card-checks"; PY="${PY:-python3}"; LIMIT=335
mkdir -p "$1"
left() { local s=$((LIMIT - SECONDS)); [ "$s" -gt "$1" ] && s=$1; [ "$s" -lt 1 ] && s=1; echo "$s"; }     # at most $1, at most what is left

check() {   # name, commit, seconds for the tests, then the test files; the verdict rules are in VERDICT below
  local name=$1 sha=$2 secs=$3 dir="$WORK/$1" rc; shift 3
  echo "== $name"
  (mkdir -p "$dir" && cd "$dir" && git init -q . && timeout -k 5 "$(left 40)" git fetch -q --depth 1 https://github.com/pjordanandrsn/grouped-nf4-gemm "$sha" &&
   git checkout -q FETCH_HEAD && [ "$(git rev-parse HEAD)" = "$sha" ]) || { echo "VERDICT $name NOT RUN: no copy of $sha"; return; }
  cd "$dir/kernel" || return; echo "commit $sha"
  timeout -k 5 "$(left 20)" "$PY" -c 'import nf4_grouped as n, torch, triton; p = torch.cuda.get_device_properties(0); print(n.__file__, torch.__version__, triton.__version__, p.name, torch.cuda.get_device_capability(0), p.multi_processor_count)'
  timeout -k 5 "$(left "$secs")" "$PY" -m pytest -q -rs --durations=5 -p no:cacheprovider --junitxml="$dir/junit.xml" "$@"; rc=$?
  echo "rc $rc after ${SECONDS} s"
  timeout -k 5 10 "$PY" -c "$VERDICT" "$name" "$dir/junit.xml" "$rc"
}

VERDICT='
import collections, sys, xml.etree.ElementTree as ET
name, path, rc = sys.argv[1:]
need = {"627": {"test_the_cap_computes_the_same_product": 1, "test_this_card_gets_its_own_default_and_the_same_bits": 2, "test_both_rules_compute_the_same_product": 1},
        "639": {"test_on_a_card": 3, "test_on_a_card_no_sync_and_no_higher_peak": 4, "test_on_an_rtx_5090_both_defaults_engage": 1}}[name]
try:
    cases = list(ET.parse(path).iter("testcase"))
except Exception as e:
    print(f"VERDICT {name} NOT PASSED: no readable result (rc {rc}; 124 is out of time)"); sys.exit()
bad = [c.get("name") for c in cases if c.find("failure") is not None or c.find("error") is not None]
skipped = [c.get("name") for c in cases if c.find("skipped") is not None]
good = collections.Counter(c.get("name").split("[")[0] for c in cases if c.get("name") not in bad + skipped)
short = {k: good[k] for k, n in need.items() if good[k] != n}
ok = rc == "0" and not bad and not skipped and not short and (name != "627" or len(cases) == 58)
print(f"VERDICT {name}", "PASSED" if ok else "NOT PASSED", f"passed {sum(good.values())} failed {len(bad)} skipped {len(skipped)} rc {rc}", f"missing {short}" if short else "", f"failed {bad[:6]}" if bad else "")
'
(
  unset GNF4_PREFILL_TILE_MAX GNF4_PREFILL_TILE_RULE GNF4_PREFILL_TILE_D GNF4_ONE_UPLOAD GNF4_DGRAD_TILE_RULE GNF4_TRAIN_GEMM GNF4_HOST_REUSE GNF4_PINNED_RING
  unset NF4_QLORA_ONE_WRITE NF4_QLORA_COMPACT_DELTA NF4_QLORA_LORA_PATH NF4_QLORA_PAD_BUCKETS NF4_QLORA_SINGLE_LADDER TRITON_INTERPRET PYTHONPATH
  timeout -k 5 5 nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  check 627 "$SHA_627" 120 test_prefill_tile_rule.py
  check 639 "$SHA_639" 220 test_one_upload.py test_one_write.py
) > "$OUT" 2>&1 || true
exit 0
