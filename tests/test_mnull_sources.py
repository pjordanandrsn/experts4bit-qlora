# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane MNULL's pins (bench/mnull/MNULL-PREREG.md): the FRL files the kit stages are FRL's registered ones, the gather
code is the registration's bytes, arm N's source and patch hashes are the ones the registration and the reducer name,
and the reducer's FRL constants give the numbers the registration declares.

The gather code is read as registered: hybrid_train.py from tests/fixtures/mnull (the shipped file moved after the
registration; see mnull_registered.py), batched.py as shipped."""
import hashlib
import importlib.util
import inspect
import re
import statistics
from pathlib import Path

import mnull_registered as reg

ht = reg.load()

REPO = Path(__file__).resolve().parents[1]
MNULL = REPO / "bench" / "mnull"
PREREG = (MNULL / "MNULL-PREREG.md").read_text()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mr = _load("mnull_reduce_for_sources", MNULL / "mnull_reduce.py")
fr = _load("frl_reduce_for_mnull_sources", REPO / "bench" / "frl" / "frl_reduce.py")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_the_staged_frl_files_are_frls_registered_copies():
    steps = REPO / "bench" / "frl" / "steps"
    assert _sha(steps / "htg_measure.py") == fr.COPY_SHA256["htg_measure.py"]
    assert _sha(steps / "htg_family.py") == fr.COPY_SHA256["htg_family.py"]
    assert _sha(steps / "family-mixtral" / "htg_family.env") == fr.FAMILY_ENV_SHA256[("htg_family.env", "mixtral")]


def test_the_gather_code_is_the_registrations_bytes():
    script = (MNULL / "mnull_run_steps.sh").read_text()
    engines = REPO / "experts4bit_qlora" / "engines"
    for name, path in (("hybrid_train.py", reg.REGISTERED), ("batched.py", engines / "batched.py")):
        want = re.search(rf'\("{re.escape(name)}", "([0-9a-f]{{64}})"\)', script).group(1)
        assert _sha(path) == want, f"{path.name} is not the registration's {name}"
        assert f"`{want}`" in PREREG


def test_the_kept_hybrid_train_is_the_blob_the_registration_names():
    assert reg.blob_id(reg.REGISTERED.read_bytes()) == reg.BLOB
    assert f"blob `{reg.BLOB}`" in PREREG
    assert f"blob ``{reg.BLOB}``" in (MNULL / "mnull_null.py").read_text()


def test_arm_ns_source_and_patch_hashes_are_the_registrations():
    null = _load("mnull_null_for_sources", MNULL / "mnull_null.py")
    src = inspect.getsource(ht._train_forward)
    assert hashlib.sha256(src.encode()).hexdigest() == null.SHIPPED_SHA256 == mr.SHIPPED_SHA256
    patched = hashlib.sha256(null.patched_source(src).encode()).hexdigest()
    assert patched == mr.PATCHED_SHA256
    for h in (null.SHIPPED_SHA256, mr.PATCHED_SHA256):
        assert f"`{h}`" in PREREG
    assert list(null.COLUMNS) == mr.COLUMNS and null.MAX_CALLS >= mr.SHADOW_ROWS
    (old1, new1), (old2, new2) = null.SUBSTITUTIONS
    assert f"`{old1.strip()}` becomes `{new1.strip()}`" in PREREG
    assert "`_lora_delta(x_rows.to(cd), ...` becomes `_lora_delta(x_rows_cd, ...`" in PREREG
    assert "_lora_delta(x_rows.to(cd), " in old2 and "_lora_delta(x_rows_cd, " in new2 and \
        old2.replace("x_rows.to(cd)", "x_rows_cd") == new2


def test_the_reducers_frl_constants_give_the_declared_gaps():
    gaps = [round(mr.gap(mr.FRL_T[s], mr.FRL_R[s]), 4) for s in mr.SEEDS]
    assert gaps == [0.0361, 0.1011, 0.0819]
    assert "| `frl-step-mixtral-l40s-1` (L40S) | 0.0361 / 0.1011 / 0.0819 | **0.0819** |" in PREREG
    assert round(statistics.median(gaps), 4) == 0.0819
    first_and_second = {s: mr.FRL_R[s][:2] for s in mr.SEEDS}
    assert all(mr.FRL_T[s][:2] == first_and_second[s] for s in mr.SEEDS), "FRL's arms part from step 3"


def test_the_frl_loss_constants_have_the_registered_digest():
    import json
    canon = json.dumps({"R": {str(k): v for k, v in mr.FRL_R.items()}, "T": {str(k): v for k, v in mr.FRL_T.items()}},
                       sort_keys=True)
    assert hashlib.sha256(canon.encode()).hexdigest() == mr.FRL_DIGEST
    assert f"`{mr.FRL_DIGEST}`" in PREREG


def test_the_frl_receipt_hashes_the_registration_names_are_six():
    rows = re.findall(r"\| `step_([RT])_b_(\d{4})_1\.json` \| `([0-9a-f]{64})` \|", PREREG)
    assert sorted((a, int(s)) for a, s, _h in rows) == sorted((a, s) for a in "RT" for s in mr.SEEDS)
