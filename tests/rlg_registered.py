# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RLG's fused forward as registered, for RLG's box rehearsal only.

RLG's box installed its pinned commit, and its tripwire refuses a fused forward whose source lacks the registration's
lines (`bench/rlg/rlg_run.sh`, e.g. ``order = torch.argsort(flat, stable=True)``). The shipped
``engines/fast.py`` has moved since (#2248 moved the dispatch plan out of that function), so the rehearsal runs the box
against the registered file: blob :data:`BLOB`, kept byte for byte in ``tests/fixtures/rlg`` by #2248 for RLG's
citation test. The kit, its registration and its receipts are unchanged, and only the rehearsal's sandbox sees it.
"""
import hashlib
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
#: git's object id of ``engines/fast.py`` at RLG's registration (the one RLG's citation test checks).
BLOB = "2aed6612216214d18c3a8259f354477fcbadb786"
REGISTERED = REPO / "tests" / "fixtures" / "rlg" / f"fast.py.{BLOB[:8]}"


def blob_id(data: bytes) -> str:
    """git's object id of a blob holding ``data`` (what ``git hash-object`` prints), computed without git."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def training_source(name: str) -> list[str]:
    """Original source lines cited by RFM and RLG before optional expert allocation."""
    digest = {
        "loader.py": "fd16b2020fae02ad739f77b5c1cd78a552f81c09",
        "lora.py": "c87d439ee1223dea0d8610bb4ae406a8f0bca3ff",
    }[name]
    data = REGISTERED.with_name(f"{name}.{digest[:8]}").read_bytes()
    assert blob_id(data) == digest
    return data.decode().splitlines()


def registered_bytes() -> bytes:
    data = REGISTERED.read_bytes()
    assert blob_id(data) == BLOB, f"{REGISTERED.name} is not blob {BLOB}"
    return data


def package_copy(root: Path) -> Path:
    """A copy of the shipped package under ``root`` whose ``engines/fast.py`` is the registered file: the box's fused
    forward, for the rehearsal's sandbox. Returns ``root``. Build it beside the sandbox, not in it (a box's install
    sits outside /root, and the rehearsal checks what a box leaves there)."""
    shutil.copytree(REPO / "experts4bit_qlora", root / "experts4bit_qlora",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (root / "experts4bit_qlora" / "engines" / "fast.py").write_bytes(registered_bytes())
    return root
