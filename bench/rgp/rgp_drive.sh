#!/bin/bash
# bench/rgp/rgp_drive.sh -- lane RGP, CONTROLLER side (bench/rgp/RGP-PREREG.md, "The run"). BXS's wrapper
# (bench/bxs/bxs_drive.sh) by named substitution: runs TC1's driver (bench/tc1/tc1_drive.sh, unchanged) with RGP's runner and
# hands on the box's exit code under RGP's OWN registered codes. tc1_drive.sh registers TC1's runner's codes only and leaves any
# other as 26; here a 26 is read again from the same fetched, nonce-checked directory with rgp_run.sh's codes. Every other exit
# passes through. rgp_run.sh's finish codes: 9 (a lever, a pin, a staged file, the tripwire, the install), 10 (a dud box or the
# fetch), 13 (disk) and 18 (CUDA unusable), the host codes, 15 (card class), 16 (host RAM), 19 (the data slice), 21 (a
# self-test), 22 (the reducer), 25 (the premise), 28 (torch not the pin), 130 (interrupted).
# Its own refusals, 78, before anything reaches a box: HF_TOKEN_FILE not /dev/null (the model is not gated: no credential is
# staged); GNF4_SHA not the pin rgp_run.sh holds, or TC1_RUNNER not rgp_run.sh (tc1_drive.sh's own defaults are another lane's).
# Nothing here creates, destroys or approves compute.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
[ "${HF_TOKEN_FILE:-}" = /dev/null ] || { echo "[rgp_drive] refusing: HF_TOKEN_FILE must be /dev/null (the model is not gated)" >&2; exit 78; }
[ "${TC1_RUNNER:-}" = rgp_run.sh ] || { echo "[rgp_drive] refusing: TC1_RUNNER=${TC1_RUNNER:-unset} is not rgp_run.sh" >&2; exit 78; }
PIN=$(sed -n 's/^GNF4_PIN=\([0-9a-f]\{40\}\).*/\1/p' "$HERE/rgp_run.sh")
[ -n "$PIN" ] && [ "${GNF4_SHA:-}" = "$PIN" ] || { echo "[rgp_drive] refusing: GNF4_SHA=${GNF4_SHA:-unset} is not the registered ${PIN:-(unreadable)}" >&2; exit 78; }
bash "$REPO/bench/tc1/tc1_drive.sh"; rc=$?
[ "$rc" = 26 ] || exit "$rc"
RUN_DIR=${E4B_RENT_RUN_DIR:?}
NONCE=$(cat "$RUN_DIR/tc1/TC1_RUN_NONCE" 2>/dev/null)
echo "[rgp_drive] tc1_drive.sh exited 26: reading the box's exit code again under RGP's registered codes" >&2
. "$REPO/bench/common/drive_tail.sh"
drive_finish "$RUN_DIR/tc1" "$NONCE" TC1 "9 10 15 16 19 21 22 25 28 130"
