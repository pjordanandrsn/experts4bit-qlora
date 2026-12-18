#!/bin/bash
# bench/bpf/bpf_drive.sh -- lane BPF, CONTROLLER side: the launcher's --command (bench/bpf/BPF-PREREG.md, Amendment 1).
# Runs TC1's driver (bench/tc1/tc1_drive.sh, unchanged) with BPF's runner, as RPX's kit does, and hands the box's exit code
# to the launcher under BPF's OWN registered codes. tc1_drive.sh registers TC1's runner's codes ("9 12 15 19 29 78 130",
# pinned by tests/test_tc1_exit_codes.py and shared by every lane that uses it); bpf_run.sh's are others. So bpf-5090-1's
# premise refusal (box rc 25) left tc1_drive.sh as "box rc 25 is not registered: rc 26" and the launcher recorded a
# HARNESS_ERROR. Here, a 26 from tc1_drive.sh (it exits 26 only from drive_finish: a box code it does not register) is read
# again from the same fetched, nonce-checked directory with bpf_run.sh's codes; every other exit of tc1_drive.sh passes
# through as it is. bpf_run.sh's finish codes: 9 (a lever, a pin, the tripwire, the install), 10 (a dud box or the fetch),
# 13 (disk) and 18 (CUDA unusable), the launcher's host codes, 15 (card class), 16 (host RAM), 19 (the data slice),
# 21 (a self-test), 22 (the reducer), 25 (the premise), 28 (torch not the pin), 130 (interrupted).
# Note: tc1_drive.sh also exits 25 itself, for a lane that died on the box; its log line tells the two apart.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
bash "$REPO/bench/tc1/tc1_drive.sh"; rc=$?
[ "$rc" = 26 ] || exit "$rc"
RUN_DIR=${E4B_RENT_RUN_DIR:?}
NONCE=$(cat "$RUN_DIR/tc1/TC1_RUN_NONCE" 2>/dev/null)
echo "[bpf_drive] tc1_drive.sh exited 26: reading the box's exit code again under BPF's registered codes" >&2
. "$REPO/bench/common/drive_tail.sh"
drive_finish "$RUN_DIR/tc1" "$NONCE" TC1 "9 10 15 16 19 21 22 25 28 130"
