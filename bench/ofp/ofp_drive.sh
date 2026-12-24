#!/bin/bash
# bench/ofp/ofp_drive.sh -- lane OFP, CONTROLLER side: the launcher's --command (bench/ofp/OFP-PREREG.md). After BIX's
# (bench/bix/bix_drive.sh): runs bench/tc1/tc1_drive.sh unchanged with OFP's runner, and reads a 26 (a box code that driver does
# not register) again under ofp_run.sh's codes. Its own refusal: 78, when HF_TOKEN_FILE is not /dev/null (no credential is staged)
# or the package of the commit the box will install is not the registered tree (ofp_run.sh's PKG_TREE; the box reads its own again).
# Nothing here creates, destroys or approves compute.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
[ "${HF_TOKEN_FILE:-}" = /dev/null ] || { echo "[ofp_drive] refusing: HF_TOKEN_FILE must be /dev/null (the model is not gated)" >&2; exit 78; }
want=$(sed -n 's/^PKG_TREE=\([0-9a-f]\{40\}\) .*/\1/p' "$HERE/ofp_run.sh"); got=$(git -C "$REPO" rev-parse "${E4B_SHA:-HEAD}:experts4bit_qlora" 2>/dev/null)
{ [ -n "$want" ] && [ "$got" = "$want" ]; } || { echo "[ofp_drive] refusing: the package tree is ${got:-unread}, registered ${want:-unread}" >&2; exit 78; }
bash "$REPO/bench/tc1/tc1_drive.sh"; rc=$?
[ "$rc" = 26 ] || exit "$rc"
RUN_DIR=${E4B_RENT_RUN_DIR:?}
NONCE=$(cat "$RUN_DIR/tc1/TC1_RUN_NONCE" 2>/dev/null)
echo "[ofp_drive] tc1_drive.sh exited 26: reading the box's exit code again under OFP's registered codes" >&2
. "$REPO/bench/common/drive_tail.sh"
drive_finish "$RUN_DIR/tc1" "$NONCE" TC1 "9 10 15 16 19 28 30 31 32 33 34 130"
