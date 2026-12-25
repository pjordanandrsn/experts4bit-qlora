#!/bin/bash
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# The full pass, controller side: packs this kit at the checked-out commit and hands over to bench/tc1/tc1_drive.sh, which stages it, starts
# amendment 85's box script with fullpass_box.sh as its body, polls and fetches. e4b on the box is the pinned commit, not this checkout.
#   fullpass_drive.sh          the full pass
#   fullpass_drive.sh bar      the box that reads the gradient check's bars (FULLPASS-PREREG.md, "Amendment 1"), at pins of its own
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
no(){ echo "[fullpass_drive] refusing: $*"; exit 78; }
KIT="bench/fullpass bench/sapi/sapi_run.py bench/sapi/sapi_data.py bench/sapi/sapi_reduce.py bench/sapi/sapi_select.py bench/sapi/sapi_ids.json bench/lin/lin_measure.py bench/hp1/hp1_lib.py bench/tc1/tc1_arm.py bench/tc1/tc1_trainer_arm.py
     bench/tc1/pos85.py bench/tc1/tc1_reduce.py bench/tc1/source_proof.py bench/tc1/release_proof.py bench/common/card_clock.py bench/common/card_clock_timed.py bench/common/grad_gate.py"
case "$*" in "") BODY=fullpass_box.sh; PINNED=fullpass_pins.json;; bar) BODY=fullpass_bar_box.sh; PINNED=fullpass_bar_pins.json;; *) no "'$*' is neither of the two";; esac
[ -z "$(git -C "$REPO" status --porcelain 2>/dev/null)" ] || no "$REPO is dirty, so no commit describes the kit"
COMMIT=$(git -C "$REPO" rev-parse HEAD) || no "cannot read HEAD of $REPO"
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/fullpass.XXXXXX") || no "no temporary folder"
git -C "$REPO" archive --format=tar.gz -o "$STAGE/fullpass_kit.tgz" "$COMMIT" $KIT || no "a file of the kit is missing at $COMMIT"
printf '%s\n' "$COMMIT" > "$STAGE/FULLPASS_KIT_COMMIT"
cp "$HERE/$PINNED" "$STAGE/fullpass_pins.json" || no "no pins"      # the one name that pos85.py looks for on the box
export TC1_POS85_PINS=$STAGE/fullpass_pins.json                     # e4b's own commit for this plan; everything else is amendment 85's
PINS=$(python3 "$REPO/bench/tc1/pos85.py" drive-env) || no "the pins do not read"
export TC1_BOX=A TC1_GPU_CLASS=5090 TC1_FAMILIES=qwen3pos85 TC1_POS85_BODY=$BODY
export TC1_EXTRA_STAGE="$HERE/fullpass_box.sh $STAGE/fullpass_pins.json $STAGE/fullpass_kit.tgz $STAGE/FULLPASS_KIT_COMMIT"
[ $BODY = fullpass_box.sh ] || TC1_EXTRA_STAGE="$TC1_EXTRA_STAGE $HERE/$BODY"
exec env $PINS bash "$REPO/bench/tc1/tc1_drive.sh"
