#!/bin/bash
# bench/bxs/bxs_drive.sh -- lane BXS, CONTROLLER side: the launcher's --command (bench/bxs/BXS-PREREG.md). BIX's wrapper
# (bench/bix/bix_drive.sh) by named substitution: runs TC1's driver (bench/tc1/tc1_drive.sh,
# unchanged) with BXS's runner and hands the box's exit code to the launcher under BXS's OWN registered codes. tc1_drive.sh registers
# TC1's runner's codes ("9 12 15 19 29 78 130"); a box code it does not register leaves it as 26, and here a 26 (it exits
# 26 only from drive_finish) is read again from the same fetched, nonce-checked directory with bxs_run.sh's codes. Every
# other exit of tc1_drive.sh passes through as it is. bxs_run.sh's finish codes: 9 (a lever, a pin, the tripwire, the
# install), 10 (a dud box or the fetch), 13 (disk) and 18 (CUDA unusable), the launcher's host codes, 15 (card class),
# 16 (host RAM), 19 (the data slice), 21 (a self-test), 22 (the reducer), 25 (the premise), 28 (torch not the pin),
# 33 (the host's single-thread loop outside its band), 130 (interrupted).
# Its own refusal: 78, when HF_TOKEN_FILE is not /dev/null (BIX Amendment 2, A2.4; BXS-PREREG.md, "The host").
# Note: tc1_drive.sh also exits 25 itself, for a lane that died on the box; its log line tells the two apart.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
# No credentials staged (BIX Amendment 2, A2.4, kept by BXS): tc1_drive.sh stages a token only from a non-empty HF_TOKEN_FILE.
[ "${HF_TOKEN_FILE:-}" = /dev/null ] || { echo "[bxs_drive] refusing: HF_TOKEN_FILE must be /dev/null (the model is not gated)" >&2; exit 78; }
bash "$REPO/bench/tc1/tc1_drive.sh"; rc=$?
[ "$rc" = 26 ] || exit "$rc"
RUN_DIR=${E4B_RENT_RUN_DIR:?}
NONCE=$(cat "$RUN_DIR/tc1/TC1_RUN_NONCE" 2>/dev/null)
echo "[bxs_drive] tc1_drive.sh exited 26: reading the box's exit code again under BXS's registered codes" >&2
. "$REPO/bench/common/drive_tail.sh"
drive_finish "$RUN_DIR/tc1" "$NONCE" TC1 "9 10 15 16 19 21 22 25 28 33 130"
