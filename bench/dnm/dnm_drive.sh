#!/bin/bash
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# Lane DNM on a rented box, controller side: bench/wholeruns/whole_drive.sh with this lane's program in place of whole_box.py. It packs the kit at the
# checked-out commit, starts dnm_start.sh there, waits, and brings the receipts home. It creates and destroys nothing.
#   dnm_drive.sh          the lane's box, dnm_box.py
#   dnm_drive.sh loop     e4b's own trainer, dnm_loop_box.py (DNM-AMENDMENT-4.md)
#   dnm_drive.sh pad      the padding left out of the experts, dnm_pad_box.py (DNM-AMENDMENT-5.md)
#   dnm_drive.sh whole    whole trainings, dnm_whole_box.py (DNM-AMENDMENT-6.md)
#   dnm_drive.sh sort     whole trainings with more rows sorted at a time, dnm_sort_box.py (DNM-AMENDMENT-7.md)
#   dnm_drive.sh full     whole trainings with all of it against today's settings, dnm_full_box.py (DNM-AMENDMENT-8.md)
#   dnm_drive.sh eval     the trainer's evaluation with several rows in a forward, dnm_eval_box.py (DNM-AMENDMENT-9.md)
#   dnm_drive.sh bucket   the adapters' calls padded by buckets in short micro-batches too, dnm_bucket_box.py (DNM-AMENDMENT-10.md)
#   dnm_drive.sh default  whole trainings at the trainer's default token budget, today's settings and all four new ones, dnm_default_box.py (DNM-AMENDMENT-12.md)
#   dnm_drive.sh keep     whole decoder layers kept instead of recomputed, dnm_keep_box.py (DNM-AMENDMENT-13.md)
# Ends with the box's own code (dnm_box.py), or 20 the kit did not get there, 21 it did not start, 22 its files did not come home, 23 no exit
# code, 24 a success that the box did not record, 26 a code that dnm_box.py does not have, 78 refused before anything was sent.
set -uo pipefail
say(){ echo "[$(date -u +%FT%TZ)] [dnm_drive] $*"; }
for v in E4B_RENT_SSH_HOST E4B_RENT_SSH_PORT E4B_RENT_SSH_OPTS E4B_RENT_RUN_DIR E4B_RENT_RUN_ID E4B_RENT_DEADLINE_EPOCH; do
  [ -n "${!v:-}" ] || { say "refusing: $v is not set"; exit 78; }
done
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
no(){ say "refusing: $*"; exit 78; }
KIT="bench/dnm bench/wholeruns bench/fullpass bench/sapi/sapi_run.py bench/sapi/sapi_data.py bench/sapi/sapi_reduce.py bench/sapi/sapi_select.py bench/sapi/sapi_ids.json bench/lin/lin_measure.py bench/hp1/hp1_lib.py
     bench/tc1/tc1_arm.py bench/tc1/tc1_trainer_arm.py bench/tc1/pos85.py bench/tc1/tc1_reduce.py bench/tc1/source_proof.py bench/tc1/release_proof.py bench/common/card_clock.py bench/common/card_clock_timed.py bench/common/grad_gate.py"
. "$REPO/bench/common/drive_tail.sh" || no "bench/common/drive_tail.sh is missing"
OUT=$E4B_RENT_RUN_DIR/dnm
[ ! -e "$OUT" ] || no "$OUT is there already, and receipts are never overwritten"
[ -z "$(git -C "$REPO" status --porcelain 2>/dev/null)" ] || no "$REPO is dirty, so no commit describes the kit"
COMMIT=$(git -C "$REPO" rev-parse HEAD) || no "cannot read HEAD of $REPO"
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/dnm.XXXXXX") || no "no temporary folder"
trap 'rm -rf "$STAGE"' EXIT
# macOS's tar leaves at the archive's end mark. The writer still sends its padding then, dies of the closed pipe, and pipefail calls a whole copy a failed one
unpack(){ tar -xf - -C "$1"; local rc=$?; cat > /dev/null; return "$rc"; }
mkdir "$STAGE/kit" && git -C "$REPO" archive "$COMMIT" $KIT | unpack "$STAGE/kit" || no "a file of the kit is missing at $COMMIT"
printf '%s\n' "$COMMIT" > "$STAGE/KIT_COMMIT"
case "$*" in "") PROGRAM=dnm_box.py;; loop) PROGRAM=dnm_loop_box.py;; pad) PROGRAM=dnm_pad_box.py;; whole) PROGRAM=dnm_whole_box.py;; sort) PROGRAM=dnm_sort_box.py;; full) PROGRAM=dnm_full_box.py;; eval) PROGRAM=dnm_eval_box.py;; bucket) PROGRAM=dnm_bucket_box.py;; default) PROGRAM=dnm_default_box.py;; keep) PROGRAM=dnm_keep_box.py;; *) no "it takes no argument but loop, pad, whole, sort, full, eval, bucket, default or keep";; esac
W=${DNM_BOX_FOLDER:-/root/dnm}; POLL=${DNM_POLL_S:-60}; END=$((E4B_RENT_DEADLINE_EPOCH - $(python3 -c "import sys; sys.path.insert(0, '$REPO/bench/wholeruns'); import whole_sides as W; print(W.END_S)"))) || no "whole_sides.py does not read"
NONCE=$(python3 -c 'import secrets; print(secrets.token_hex(16))') || no "no nonce"
box(){ ssh -o BatchMode=yes $E4B_RENT_SSH_OPTS -o ConnectTimeout=30 -o ServerAliveInterval=30 -p "$E4B_RENT_SSH_PORT" "root@$E4B_RENT_SSH_HOST" "$1"; }

say "$E4B_RENT_RUN_ID: kit $COMMIT, done by $END"
COPYFILE_DISABLE=1 tar -czf "$STAGE.tgz" -C "$STAGE" . && box "mkdir '$W' && tar -C '$W' -xzf - --no-same-owner" < "$STAGE.tgz"; rc=$?; rm -f "$STAGE.tgz"
[ "$rc" = 0 ] || { say "the kit did not get there"; exit 20; }
box "cd '$W' || exit 20; nohup bash kit/bench/dnm/dnm_start.sh '$W' $NONCE $END $PROGRAM > start.txt 2>&1 < /dev/null & for i in \$(seq 30); do [ \"\$(cat '$W/NONCE' 2>/dev/null)\" = $NONCE ] && exit 0; sleep 1; done; exit 1" < /dev/null \
  || { say "it did not start"; exit 21; }
gone=0
while [ "$(date +%s)" -lt $((END + POLL)) ]; do
  seen=$(box "cd '$W' && { [ -f DNM_DONE.$NONCE ] && echo done || { kill -0 \$(cat PID) 2> /dev/null && echo runs || echo gone; }; ls -t box/receipts 2>/dev/null | head -n 1; }" 2> /dev/null < /dev/null | tr '\n' ' ')
  say "${seen:-no answer}| $((END - $(date +%s))) s left"
  case "$seen" in done*) break;; gone*) gone=$((gone + 1)); [ "$gone" -lt 2 ] || { say "it ended without an exit code"; break; };; *) gone=0;; esac
  sleep "$POLL"
done
# what it wrote down, and no weights, environments, an ended install's checkouts, tokenizers or data: files of the kinds below, up to 20 MB, and never a link
mkdir -p "$OUT" && box "cd '$W' && find . \\( -path ./kit -o -path ./box/data -o -name env -o -name tmp -o -name home -o -name merged -o -name prepared \\) -prune -o -type f \\( -name '*.json' -o -name '*.txt' -o -name '*.yaml' -o -name 'DNM_*' -o -name KIT_COMMIT \\) ! -name 'tokenizer*' ! -name vocab.json ! -name merges.txt -size -20000k -print0 | tar -cf - --null -T -" < /dev/null | unpack "$OUT" \
  || { say "its files did not come home"; exit 22; }
LINK=$(find "$OUT" -type l | head -n 1)
[ -z "$LINK" ] || { say "a link came home: $LINK"; exit 22; }
[ ! -s "$OUT/box.txt" ] || tail -n 12 "$OUT/box.txt"
drive_finish "$OUT" "$NONCE" DNM "1 10 11 12 130"
