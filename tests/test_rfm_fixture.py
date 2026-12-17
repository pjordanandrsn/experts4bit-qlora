# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""RFM Amendment 5's staged fixture file (bench/rfm/RFM-PREREG-AMENDMENT-5.md, #2199), on the measure side.

A staged ``rfm_fixture.env`` holding exactly ``RFM_BATCH=16`` makes rfm_measure.py read the first 4,096 ids (16 x 256) of
the registered text, and record the hash of their first 2,048, which are Amendment 4's fixture. Without the file the
fixture and its record are Amendment 4's, byte for byte. Anything else in the file stops the process before the model
loads. rfm_measure.py imports torch only inside its functions, so these run anywhere."""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RFM = REPO / "bench" / "rfm"
_spec = importlib.util.spec_from_file_location("rfm_measure", RFM / "rfm_measure.py")
rm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rm)


class _Tok:
    """A tokenizer stand-in: one id per character, an eos of 2."""
    eos_token_id = 2

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return type("Enc", (), {"input_ids": [3 + (ord(c) % 997) for c in text]})()


@pytest.fixture
def ds(tmp_path):
    rows = [{"instruction": f"instruction {i} " * 20, "input": "", "output": f"output {i} " * 20} for i in range(60)]
    path = tmp_path / "ds_alpaca.json"
    path.write_text(json.dumps({"train": rows}))
    return path


def test_without_a_fixture_file_the_batch_and_the_record_are_amendment_4s(tmp_path, monkeypatch, ds):
    monkeypatch.chdir(tmp_path)
    assert rm._fixture_batch() == rm.BATCH == 8
    ids, rec = rm.build_fixture(_Tok(), ds)
    assert len(ids) == 2048 and rec["batch"] == 8 and "token_ids_sha256_prefix_2048" not in rec
    assert list(rec) == ["ds_sha256", "rows_used", "eos_token_id", "batch", "seq", "token_ids_sha256", "tokenizer_class"]


def test_the_staged_file_reads_the_first_4096_ids_and_hashes_the_2048_prefix(tmp_path, monkeypatch, ds):
    monkeypatch.chdir(tmp_path)
    (tmp_path / rm.FIXTURE_FILE).write_text("RFM_BATCH=16\n")
    batch = rm._fixture_batch()
    assert batch == 16
    ids16, rec16 = rm.build_fixture(_Tok(), ds, batch)
    ids8, rec8 = rm.build_fixture(_Tok(), ds)
    assert len(ids16) == 4096 and ids16[:2048] == ids8, "the first 2,048 ids are Amendment 4's fixture"
    assert rec16["batch"] == 16 and rec16["seq"] == 256
    assert rec16["token_ids_sha256_prefix_2048"] == rec8["token_ids_sha256"]
    assert rec16["token_ids_sha256"] != rec8["token_ids_sha256"]


@pytest.mark.parametrize("text", ["RFM_BATCH=32\n", "RFM_BATCH=8\n", "", "batch=16\n", "RFM_BATCH=16\nRFM_BATCH=16\n"])
def test_any_other_fixture_file_stops_the_process(tmp_path, monkeypatch, text):
    monkeypatch.chdir(tmp_path)
    (tmp_path / rm.FIXTURE_FILE).write_text(text)
    with pytest.raises(SystemExit, match="RFM_BATCH=16"):
        rm._fixture_batch()


def test_the_staged_file_the_kit_ships_is_the_registered_one():
    assert (RFM / "fixture-4k" / "rfm_fixture.env").read_bytes() == b"RFM_BATCH=16\n"
