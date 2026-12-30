#!/bin/bash
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# On the rented box: runs dnm_box.py once and leaves its exit code. dnm_drive.sh starts it (bench/wholeruns/whole_start.sh, with this lane's program).
#   dnm_start.sh FOLDER NONCE END [PROGRAM]        END: the second (since 1970) by which it has to be done. PROGRAM: dnm_box.py, dnm_loop_box.py (Amendment 4), dnm_pad_box.py (Amendment 5), dnm_whole_box.py (Amendment 6), dnm_sort_box.py (Amendment 7), or dnm_full_box.py (Amendment 8)
W=$1 NONCE=$2 END=$3 PROGRAM=${4:-dnm_box.py}
cd "$W" || exit 20
echo $$ > PID; printf '%s\n' "$NONCE" > NONCE.new && mv NONCE.new NONCE
finish(){ printf '%s\n' "$1" > "DNM_EXIT_CODE.$NONCE"; [ "$1" = 0 ] && : > "DNM_SUCCESS.$NONCE"; : > "DNM_DONE.$NONCE"; exit "$1"; }
trap 'kill $! 2>/dev/null; wait; finish 130' INT TERM
python3 "kit/bench/dnm/$PROGRAM" --work "$W/box" --hours "$(python3 -c "import time; print(max(0, $END - time.time()) / 3600)")" > box.txt 2>&1 &
wait $!
finish $?
