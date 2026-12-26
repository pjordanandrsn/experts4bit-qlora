#!/bin/bash
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# On the rented box: runs whole_box.py once and leaves its exit code. whole_drive.sh starts it.
#   whole_start.sh FOLDER NONCE END ARGUMENTS OF whole_box.py ...        END: the second (since 1970) by which it has to be done
W=$1 NONCE=$2 END=$3; shift 3
cd "$W" || exit 20
echo $$ > PID; printf '%s\n' "$NONCE" > NONCE.new && mv NONCE.new NONCE
finish(){ printf '%s\n' "$1" > "WHOLE_EXIT_CODE.$NONCE"; [ "$1" = 0 ] && : > "WHOLE_SUCCESS.$NONCE"; : > "WHOLE_DONE.$NONCE"; exit "$1"; }
trap 'kill $! 2>/dev/null; wait; finish 130' INT TERM
python3 kit/bench/wholeruns/whole_box.py "$@" --work "$W/box" --hours "$(python3 -c "import time; print(max(0, $END - time.time()) / 3600)")" > box.txt 2>&1 &
wait $!
finish $?
