#!/bin/bash
# bench/mrp/mrp_drive.sh -- lane MRP, CONTROLLER side: the launcher's --command (bench/mrp/MRP-PREREG.md; #2314). Runs
# TC1's driver (bench/tc1/tc1_drive.sh, unchanged) with MRP's runner and hands the box's exit code to the launcher under
# MRP's OWN registered codes. tc1_drive.sh registers TC1's runner's codes ("9 12 15 19 29 78 130"); a box code it does not
# register leaves it as 26, and here a 26 (it exits 26 only from drive_finish) is read again from the same fetched,
# nonce-checked directory with mrp_run.sh's codes. Every other exit of tc1_drive.sh passes through as it is.
# mrp_run.sh's finish codes: 9 (a pin, a lever variable, a staged file, the install, the tripwire, the premise's
# checkout), 10 (the fetch), 12 (the bake), 13 (disk) and 18 (the driver or CUDA), the launcher's host codes, 15 (the
# card), 16 (host RAM), 22 (the reducer), 25 (the premise), 28 (torch not the pin), 41 (the guard fit), 130 (interrupted).
# Its own refusal: 78, when HF_TOKEN_FILE is not /dev/null (the model is not gated: the run stages no credentials).
# Note: tc1_drive.sh also exits 22 (a fetch failure) and 25 (a lane that died on the box) itself; its log line tells the
# two apart from the box's 22 and 25.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
# No credentials staged: tc1_drive.sh stages a token only from a non-empty HF_TOKEN_FILE.
[ "${HF_TOKEN_FILE:-}" = /dev/null ] || { echo "[mrp_drive] refusing: HF_TOKEN_FILE must be /dev/null (the model is not gated)" >&2; exit 78; }
bash "$REPO/bench/tc1/tc1_drive.sh"; rc=$?
[ "$rc" = 26 ] || exit "$rc"
RUN_DIR=${E4B_RENT_RUN_DIR:?}
NONCE=$(cat "$RUN_DIR/tc1/TC1_RUN_NONCE" 2>/dev/null)
echo "[mrp_drive] tc1_drive.sh exited 26: reading the box's exit code again under MRP's registered codes" >&2
. "$REPO/bench/common/drive_tail.sh"
drive_finish "$RUN_DIR/tc1" "$NONCE" TC1 "9 10 12 15 16 22 25 28 41 130"
