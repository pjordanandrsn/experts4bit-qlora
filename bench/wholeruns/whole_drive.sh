#!/bin/bash
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# The whole runs on a rented box, controller side: packs this kit at the checked-out commit, starts whole_start.sh there, waits, and brings the
# receipts home. It creates and destroys nothing.
#   whole_drive.sh dev e4b|unsloth|axolotl          a development box
#   whole_drive.sh exact                            e4b's gradients against fp32 (WHOLERUNS-AMENDMENT-4.md)
#   whole_drive.sh race PLAN BOX                    box 1 to 6 of the race, by the plan that whole_read.py decide wrote
# Ends with the box's own code (whole_box.py), or 20 the kit did not get there, 21 it did not start, 22 its files did not come home, 23 no exit
# code, 24 a success that the box did not record, 26 a code that whole_box.py does not have, 78 refused before anything was sent.
set -uo pipefail
say(){ echo "[$(date -u +%FT%TZ)] [whole_drive] $*"; }
for v in E4B_RENT_SSH_HOST E4B_RENT_SSH_PORT E4B_RENT_SSH_OPTS E4B_RENT_RUN_DIR E4B_RENT_RUN_ID E4B_RENT_DEADLINE_EPOCH; do
  [ -n "${!v:-}" ] || { say "refusing: $v is not set"; exit 78; }
done
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
no(){ say "refusing: $*"; exit 78; }
KIT="bench/wholeruns bench/fullpass bench/sapi/sapi_run.py bench/sapi/sapi_data.py bench/sapi/sapi_reduce.py bench/sapi/sapi_select.py bench/sapi/sapi_ids.json bench/lin/lin_measure.py bench/hp1/hp1_lib.py
     bench/tc1/tc1_arm.py bench/tc1/tc1_trainer_arm.py bench/tc1/pos85.py bench/tc1/tc1_reduce.py bench/tc1/source_proof.py bench/tc1/release_proof.py bench/common/card_clock.py bench/common/card_clock_timed.py bench/common/grad_gate.py"
. "$REPO/bench/common/drive_tail.sh" || no "bench/common/drive_tail.sh is missing"
OUT=$E4B_RENT_RUN_DIR/whole
[ ! -e "$OUT" ] || no "$OUT is there already, and receipts are never overwritten"
[ -z "$(git -C "$REPO" status --porcelain 2>/dev/null)" ] || no "$REPO is dirty, so no commit describes the kit"
COMMIT=$(git -C "$REPO" rev-parse HEAD) || no "cannot read HEAD of $REPO"
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/whole.XXXXXX") || no "no temporary folder"
trap 'rm -rf "$STAGE"' EXIT
# macOS's tar leaves at the archive's end mark. The writer still sends its padding then, dies of the closed pipe, and pipefail calls a whole copy a failed one
unpack(){ tar -xf - -C "$1"; local rc=$?; cat > /dev/null; return "$rc"; }
mkdir "$STAGE/kit" && git -C "$REPO" archive "$COMMIT" $KIT | unpack "$STAGE/kit" || no "a file of the kit is missing at $COMMIT"
printf '%s\n' "$COMMIT" > "$STAGE/KIT_COMMIT"
case "${1:-} $#" in
  "dev 2") case "$2" in e4b|unsloth|axolotl) ARGS="dev $2";; *) no "'$2' is no side";; esac;;
  "exact 1") ARGS=exact;;
  "race 3") [[ "$3" =~ ^[1-6]$ ]] && [ -s "$2" ] || no "race takes the plan's file and a box from 1 to 6"
            cp "$2" "$STAGE/race.json"; ARGS="race --plan race.json --box $3";;
  *) no "'$*' is neither a development box, nor exact, nor a box of the race";;
esac
W=${WHOLE_BOX_FOLDER:-/root/whole}; POLL=${WHOLE_POLL_S:-60}; END=$((E4B_RENT_DEADLINE_EPOCH - $(python3 -c "import sys; sys.path.insert(0, '$HERE'); import whole_sides as W; print(W.END_S)"))) || no "whole_sides.py does not read"
NONCE=$(python3 -c 'import secrets; print(secrets.token_hex(16))') || no "no nonce"
box(){ ssh -o BatchMode=yes $E4B_RENT_SSH_OPTS -o ConnectTimeout=30 -o ServerAliveInterval=30 -p "$E4B_RENT_SSH_PORT" "root@$E4B_RENT_SSH_HOST" "$1"; }

say "$E4B_RENT_RUN_ID: $ARGS, kit $COMMIT, done by $END"
COPYFILE_DISABLE=1 tar -czf "$STAGE.tgz" -C "$STAGE" . && box "mkdir '$W' && tar -C '$W' -xzf - --no-same-owner" < "$STAGE.tgz"; rc=$?; rm -f "$STAGE.tgz"
[ "$rc" = 0 ] || { say "the kit did not get there"; exit 20; }
box "cd '$W' || exit 20; nohup bash kit/bench/wholeruns/whole_start.sh '$W' $NONCE $END $ARGS > start.txt 2>&1 < /dev/null & for i in \$(seq 30); do [ \"\$(cat '$W/NONCE' 2>/dev/null)\" = $NONCE ] && exit 0; sleep 1; done; exit 1" < /dev/null \
  || { say "it did not start"; exit 21; }
gone=0
while [ "$(date +%s)" -lt $((END + POLL)) ]; do
  seen=$(box "cd '$W' && { [ -f WHOLE_DONE.$NONCE ] && echo done || { kill -0 \$(cat PID) 2> /dev/null && echo runs || echo gone; }; ls -t box/receipts 2>/dev/null | head -n 1; }" 2> /dev/null < /dev/null | tr '\n' ' ')
  say "${seen:-no answer}| $((END - $(date +%s))) s left"
  case "$seen" in done*) break;; gone*) gone=$((gone + 1)); [ "$gone" -lt 2 ] || { say "it ended without an exit code"; break; };; *) gone=0;; esac
  sleep "$POLL"
done
# what it wrote down, and no weights, environments, tokenizers or data: files of the kinds below, up to 20 MB, and never a link
mkdir -p "$OUT" && box "cd '$W' && find . \\( -path ./kit -o -path ./box/data -o -name env -o -name home -o -name merged -o -name prepared \\) -prune -o -type f \\( -name '*.json' -o -name '*.txt' -o -name '*.yaml' -o -name 'WHOLE_*' -o -name KIT_COMMIT \\) ! -name 'tokenizer*' ! -name vocab.json ! -name merges.txt -size -20000k -print0 | tar -cf - --null -T -" < /dev/null | unpack "$OUT" \
  || { say "its files did not come home"; exit 22; }
LINK=$(find "$OUT" -type l | head -n 1)
[ -z "$LINK" ] || { say "a link came home: $LINK"; exit 22; }
[ ! -s "$OUT/box.txt" ] || tail -n 12 "$OUT/box.txt"
drive_finish "$OUT" "$NONCE" WHOLE "1 10 11 12 16 130"
