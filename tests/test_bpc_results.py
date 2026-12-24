"""Lane BPC's reading (bench/bpc/RESULTS-bpc.md): the committed receipt of bpc-5090-1 re-derives its verdict byte for
byte, every file the run held is accounted for (committed with its sha256, or in STORE-ONLY.sha256), and the staged copies
of code are the tree's bytes."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BPC = ROOT / "bench" / "bpc"
RUN = BPC / "receipts" / "bpc-5090-1"
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
RESULTS = (BPC / "RESULTS-bpc.md").read_text(encoding="utf-8")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sums(name: str) -> dict[str, str]:
    out = {}
    for ln in (RUN / name).read_text(encoding="utf-8").splitlines():
        if ln and not ln.startswith("#"):
            digest, path = ln.split("  ", 1)
            out[path] = digest
    return out


def test_the_verdict_re_derives_byte_for_byte(tmp_path):
    work = tmp_path / "run"
    shutil.copytree(RUN, work)
    out = work / "re.json"
    proc = subprocess.run([sys.executable, str(BPC / "bpc_reduce.py"), "--dir", str(work), "--out", str(out)],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out.read_bytes() == (RUN / "verdict.json").read_bytes()
    line = next(ln for ln in (RUN / "summary.txt").read_text().splitlines() if ln.startswith("BPC_VERDICT "))
    assert line in proc.stdout.splitlines()


def test_the_reading_is_what_results_says():
    v = json.loads((RUN / "verdict.json").read_text())
    assert v["verdict"] == "READ" and v["reasons"] == [] and v["A"]["status"] == "READ"
    assert {k: v["A"][k]["verdict"] for k in ("A1", "A2", "A3", "A1k", "A3k")} == {
        "A1": "FALSIFIED", "A2": "HELD", "A3": "HELD", "A1k": "HELD", "A3k": "FALSIFIED"}
    assert v["Q1"]["verdict"] == "NOT RUN (Part A gate)" and v["P5"]["verdict"] == "NOT RUN (Part A gate)"
    assert v["gate"]["run"] is False
    a = json.loads((RUN / "micro.json").read_text())["analysis"]
    # the numbers RESULTS quotes, to the digits it quotes them
    assert f"{a['A1']['wait_ms']:.4f}" == "0.0154" and f"{a['A1']['remaining_ms']:.3f}" == "5.229"
    assert f"{a['A3']['wait_ms']:.4f}" == "0.0129" and f"{a['A1k']['wait_ms']:.3f}" == "5.227"
    assert f"{a['A3k']['wait_ms']:.3f}" == "5.168" and f"{a['A2']['extra_ms']:.4f}" == "0.0159"
    for n in ("0.0154", "0.0129", "5.227", "5.168", "0.0159", "56.4 GB/s", "USD 0.072", "#2301"):
        assert n in RESULTS, n
    assert a["A1k"]["traces"] == ["agree"] * 3 and a["A3k"]["traces"] == ["disagree"] * 3


def test_every_run_file_is_committed_or_store_only():
    sums, store = _sums("SHA256SUMS"), _sums("STORE-ONLY.sha256")
    assert store and set(store) <= set(sums)
    for path, digest in sums.items():
        if path in store:
            assert store[path] == digest, path
            assert not (RUN / path).exists(), f"{path} is store-only but committed"
        else:
            assert (RUN / path).is_file(), f"{path} is neither committed nor store-only"
            assert _sha(RUN / path) == digest, path


def test_staged_copies_are_the_trees_bytes():
    store = _sums("STORE-ONLY.sha256")
    text = (RUN / "STORE-ONLY.sha256").read_text(encoding="utf-8")
    same = dict(re.findall(r"# same bytes: (\S+)\n([0-9a-f]{64})  ", text))
    assert len(same) == 7
    for path, digest in same.items():
        assert (AT_LAUNCH.get(Path(path).name) or _sha(ROOT / path)) == digest, path
    for name in ("bpc_micro.py", "bpc_reduce.py", "bpc_run.sh", "bph_box.py", "bph_reduce.py"):
        assert store[name] == _sha(BPC / name), name
