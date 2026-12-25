# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Both of e4b's packages, held file for file against the wheels that the package index publishes (bench/tc1/release_proof.py).

    python whole_proof.py PROOF.json          with the environment's own Python, right after the install

The gradient check names its packages by this file (whole_train.py). Asked here and not there, because the index can fail to answer for a while,
and a check on the card must not be lost over that. Standard library only."""

import json
import sys
import time
from importlib import metadata
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "tc1"))
import release_proof  # noqa: E402

PACKAGES, WAITS = ("experts4bit-qlora", "grouped-nf4-gemm"), (5, 15, 30, 60)


def proven(package, prove=release_proof.prove, sleep=time.sleep):
    """What the index publishes under this version. An index that doesn't answer is asked again; its last word stands."""
    version = metadata.version(package)                    # not installed: no question for the index
    for wait in (*WAITS, None):
        try:
            got = prove(package, version)
            return {k: got[k] for k in ("version", "wheel", "sha256", "files")}
        except Exception as e:                             # also a wheel cut short, which reads as another one
            if wait is None:
                raise
            print(f"{package}: {type(e).__name__}: {e}. Asked again in {wait} s", flush=True)
            sleep(wait)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps({p: proven(p) for p in PACKAGES}, indent=1), encoding="utf-8")
