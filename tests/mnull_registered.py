# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane MNULL's gather code as registered, for MNULL's own tests only.

MNULL's box installed its launch commit, and its kit refuses any ``engines/hybrid_train.py`` but the registration's
bytes: ``mnull_run_steps.sh``'s tripwire pins the file's sha256, and ``mnull_null.patched_source`` refuses a
``_train_forward`` whose source is not the registered one (bench/mnull/MNULL-PREREG.md names the file as blob
:data:`BLOB`). The shipped file has moved since (#2205 made ``tokens`` the default gather), so MNULL's tests run the kit
against the registered file, kept byte for byte in ``tests/fixtures/mnull``, as the box ran it. The kit, its
registration and its receipts are unchanged, and no other test sees this module.
"""
import hashlib
import importlib.machinery
import importlib.util
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
#: git's object id of ``engines/hybrid_train.py`` at MNULL's registration (MNULL-PREREG.md, mnull_null.py).
BLOB = "ce918a13a4edd7d627d706fd3bfc0ba0d12753ea"
REGISTERED = REPO / "tests" / "fixtures" / "mnull" / f"hybrid_train.py.{BLOB[:8]}"
BATCHED = REGISTERED.with_name("batched.py.4ec103b9")
NAME = "experts4bit_qlora.engines.hybrid_train"


def blob_id(data: bytes) -> str:
    """git's object id of a blob holding ``data`` (what ``git hash-object`` prints), computed without git."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def registered_bytes() -> bytes:
    data = REGISTERED.read_bytes()
    assert blob_id(data) == BLOB, f"{REGISTERED.name} is not blob {BLOB}"
    return data


def load():
    """The registered hybrid_train.py as a module of the shipped name, in the shipped package (its one relative import,
    ``.hot_residency``, resolves there). It is not put in ``sys.modules``; :func:`install` does that per test."""
    registered_bytes()
    import experts4bit_qlora.engines  # noqa: F401  the parent package must be imported first
    loader = importlib.machinery.SourceFileLoader(NAME, str(REGISTERED))
    spec = importlib.util.spec_from_file_location(NAME, REGISTERED, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def install(monkeypatch, mod):
    """For one test, ``from experts4bit_qlora.engines import hybrid_train`` gives ``mod`` (as arm N's installer does)."""
    import experts4bit_qlora.engines as engines
    monkeypatch.setitem(sys.modules, NAME, mod)
    monkeypatch.setattr(engines, "hybrid_train", mod, raising=False)    # absent until the shipped one is imported


def package_copy(root: Path) -> Path:
    """A copy of the shipped package under ``root`` whose ``engines/hybrid_train.py`` is the registered file: the box's
    gather code, for a sandbox's PYTHONPATH. Returns ``root``."""
    shutil.copytree(REPO / "experts4bit_qlora", root / "experts4bit_qlora",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (root / "experts4bit_qlora" / "engines" / "hybrid_train.py").write_bytes(registered_bytes())
    # The historical rehearsal pins both gathers. Check the original blob
    # before handing it to the kit, which independently checks its SHA-256.
    batched = BATCHED.read_bytes()
    assert blob_id(batched) == "4ec103b918666d6ed6f3648ba9c0eb5c1a478fc0"
    (root / "experts4bit_qlora" / "engines" / "batched.py").write_bytes(batched)
    return root
