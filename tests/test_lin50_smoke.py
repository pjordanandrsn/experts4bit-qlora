# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Rehearse the actual trainer, adapter save and reload, and blind evaluation on a tiny CPU model."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _fixture():
    source = ROOT / "tests" / "test_lin_measure_smoke.py"
    spec = importlib.util.spec_from_file_location("lin_cpu_helpers", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def exercise(tmp, draw):
    # Single-use interpreter. No substitution in the production instrument.
    from bench.lin50 import lin50_reduce as rule
    from bench.lin50 import lin50_run as runner

    mp = pytest.MonkeyPatch()
    fx = _fixture()
    for k in fx.KERNELS:
        mp.setitem(sys.modules, k, None)
    import torch

    torch.set_num_threads(1)
    snapshot = fx.build_tiny(tmp)
    cell = (3, 2, draw)
    directory = tmp / "adapters"
    runner.environment(cell, snapshot, directory)
    fx.install_standins(mp)
    fx.install_fused_standin(mp)
    original = fx.alpaca_rows

    def unique_rows():
        return [dict(row, instruction=f"Sample {i}: " + row["instruction"]) for i, row in enumerate(original(2600))]

    mp.setattr(fx, "alpaca_rows", unique_rows)
    from experts4bit_qlora import train

    mp.setattr(train, "DEVICE", "cpu")
    mp.setattr(train, "TOKEN_BUDGET", 192)
    mp.setattr(train, "DO_GEN", False)
    before = train.encode_alpaca, train.eval_loss, train.save_adapter
    doc = runner.measure(torch, train, cell, directory, {})
    assert before == (train.encode_alpaca, train.eval_loss, train.save_adapter)
    assert doc["rehearsal"] is True
    assert doc["checkpoint"]["step"] == rule.selected(doc["validation"])
    assert doc["checkpoint"]["sha256"] == doc["checkpoint"]["loaded_sha256"]
    assert doc["test_rows"] == len(doc["test_losses"]) == len(doc["base_losses"]) == 256
    assert doc["draw"]["lora_init"] == doc["draw"]["attention_lora_init"] == [draw]
    assert doc["initial_zero_b"] and doc["attention_scaling"] == [2]
    assert doc["path"]["fast_train"] and doc["path"]["fused"]["patched"] == 2
    assert rule.check_steps(doc["steps"])[0] > 0
    with pytest.raises(ValueError, match="rehearsal"):
        rule.read_arm(doc, cell, {})


@pytest.mark.parametrize("draw", ["normal", "fanin_normal"])
def test_cpu_rehearsal(draw, tmp_path):
    for dep in ("torch", "transformers", "bitsandbytes", "safetensors", "nf4_qlora"):
        pytest.importorskip(dep)
    env = _fixture()._inherited_env()
    env.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]),
    )
    subprocess.run([sys.executable, __file__, str(tmp_path), draw], check=True, cwd=ROOT, env=env, timeout=300)


if __name__ == "__main__":
    exercise(Path(sys.argv[1]), sys.argv[2])
