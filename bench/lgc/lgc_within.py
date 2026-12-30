# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``python3 lgc_within.py SECONDS NAME COMMAND...``: one step of LGC's box with a limit, by the rule that the full runs are held to.

The code is the command's own, or 124 when it was still running after SECONDS and was then killed with its group. The system's ``timeout`` waits
without limit for a process that no kill ends. Here one that is not gone ``DIES_WITHIN_S`` after the kill is left behind and named in
runs/NAME/stuck.json: it may hold the card."""
import contextlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import lgc_plan as P


def main(seconds: str, name: str, *command: str) -> int:
    p, late = subprocess.Popen(command, preexec_fn=os.setpgrp), False
    try:
        code = p.wait(float(seconds))
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):                            # it may be over by now
            os.killpg(p.pid, signal.SIGKILL)
        try:
            code, late = p.wait(P.DIES_WITHIN_S), True
        except subprocess.TimeoutExpired:
            left = Path("runs", name, "stuck.json")
            left.parent.mkdir(parents=True, exist_ok=True)
            left.write_text(json.dumps({"pid": p.pid, "waited_seconds": P.DIES_WITHIN_S}) + "\n")
            return P.LATE
    return P.LATE if late and code == -signal.SIGKILL else code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
