# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""EAD on a tiny CPU model, end to end: the real driver, every run a process of its own through the real trainer, the real
reducer. LIN's CPU stand-ins (tests/test_lin_measure_smoke.py) replace the card, the data set and the frozen grouped kernel; the
adapters, their training, saving, loading and scoring and the decision are the shipped code. The losses are a tiny model's, so
a margin is set where a test needs the box to go on; what it is compared with is measured."""

import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                    # bench/ is imported below; pytest itself adds only tests/
#: Two layers, 8 experts of 64 x 64 in 4 groups; two step sizes and two replicates keep it to a few minutes.
SMALL = dict(MODULES=2, EXPERTS=8, WIDTHS={"gate_up": (64, 128), "down": (64, 64)}, STEPS=4, EVAL_EVERY=2, N_CHOOSE=6, N_TEST=8,
             N_VAL=4, LEARNED=-1e9, REHEARSAL=True, GRID=(16, 64), BEYOND={}, KNOWN={}, FIRST_S=280, AGREE=100.0, SEEDS={1: 6, 2: 7},
             DESIGNS={"own": (2, None, False), "small": (2, 4, False), "fixed": (2, None, True), "none": None})
#: The registered splits, cut down.
CUT = {"train[:2000]": (0, 40), "train[4000:6000]": (100, 140), "train[6000:8000]": (200, 240), "train[2000:2064]": (300, 304),
       "train[2064:2600]": (310, 340), "train[2600:4000]": (350, 400)}


def _fixture():
    spec = importlib.util.spec_from_file_location("lin_cpu_helpers", ROOT / "tests" / "test_lin_measure_smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shrink_constants(mp):
    """The registered rule at the tiny model's sizes, in this process."""
    from bench.ead import ead_reduce as rule

    for k, v in SMALL.items():
        mp.setattr(rule, k, v)
    mp.setattr(rule, "ATTENTION", int(os.environ["EAD_SMOKE_ATTENTION"]))
    mp.setattr(rule, "launched", lambda out: {})                    # the pins are the box's; tests/test_ead.py covers them
    real = rule.settings
    mp.setattr(rule, "settings", lambda job: dict(real(job), TOKEN_BUDGET="256"))
    return rule


def process(argv):
    """One of the driver's own processes, on the CPU."""
    mp = pytest.MonkeyPatch()
    fx = _fixture()
    for k in fx.KERNELS:
        mp.setitem(sys.modules, k, None)
    import torch

    torch.set_num_threads(2)
    rule = shrink_constants(mp)
    from bench.ead import ead_run as runner

    args = runner.parser().parse_args(argv)
    if os.environ.get("EAD_SMOKE_CRASH") == args.process:
        raise SystemExit("the test's injected crash")
    fx.install_standins(mp)
    fx.install_fused_standin(mp)

    def load_dataset(name, split):
        lo, hi = CUT[split]
        return fx._Rows([dict(r, instruction=f"{r['instruction']} {lo + i}") for i, r in enumerate(fx.alpaca_rows(2064)[lo:hi])])
    sys.modules["datasets"].load_dataset = load_dataset

    def setup(train):
        mp.setattr(train, "DEVICE", "cpu")
        if os.environ.get("EAD_SMOKE_NAN") == args.process:         # the trainer meets one loss that is not a number
            real, n, rows = train.eval_loss, [], []

            def spoil(m, a, out):                                   # one row of them all, which the trainer leaves out of its mean
                rows.append(1)
                if len(rows) == 2:
                    out["loss"] = out.loss * float("nan")

            def eval_loss(model, data):
                n.append(1)
                if len(n) == 5:                                     # after training: the choice rows
                    hook = model.register_forward_hook(spoil, prepend=True)     # as from the model: before anything records it
                    try:
                        return real(model, data)
                    finally:
                        hook.remove()
                return real(model, data)
            mp.setattr(train, "eval_loss", eval_loss)
    runner.worker(args, setup)
    del rule


def attention_parameters(snap):
    """The tiny model's own attention adapters, counted from its config: the reducer must be told, as on the box."""
    c = json.loads((snap / "config.json").read_text())
    q = (c["hidden_size"], 2 * c["num_attention_heads"] * c["head_dim"])        # its query projection carries the gate too
    kv = (c["hidden_size"], c["num_key_value_heads"] * c["head_dim"])
    o = (c["num_attention_heads"] * c["head_dim"], c["hidden_size"])
    return 2 * (sum(q) + 2 * sum(kv) + sum(o))                      # rank 2; one full-attention layer


class Box:
    def __init__(self, tmp, snap, **env):
        self.tmp, self.snap = tmp, snap
        self.env = dict(_fixture()._inherited_env(), HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", EAD_SMOKE_ATTENTION=str(attention_parameters(snap)),
                        PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]), **env)

    def start(self, args, job, timeout):
        """The driver's own call, with this file in place of ``-m bench.ead.ead_run``."""
        cmd = [sys.executable, __file__, "--process", job, "--snapshot", str(args.snapshot), "--out", str(args.out),
               "--deadline", str(args.deadline)]
        with (args.out / f"{job}.log").open("x") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=min(timeout, 280), cwd=ROOT, env=self.env)

    def run(self, mp, seconds=10**6):
        for k, v in self.env.items():
            if k.startswith("EAD_SMOKE"):
                mp.setenv(k, v)
        rule = shrink_constants(mp)
        from bench.ead import ead_run as runner

        args = types.SimpleNamespace(out=self.tmp / "out", snapshot=self.snap, deadline=int(time.time()) + rule.RESERVE + seconds)
        self.code = runner.run(args, launch=lambda snapshot: runner.code(), start=self.start)
        self.doc = json.loads((args.out / "verdict.json").read_text())
        self.logs = "\n".join(p.read_text()[-3000:] for p in sorted(args.out.glob("*.log")))
        if "failed" in self.doc:                                    # pytest shows it when the test fails
            print((args.out / f"{self.doc['failed']}.log").read_text()[-4000:])
        return {q: a["verdict"] for q, a in self.doc["answers"].items()}


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    for dep in ("torch", "transformers", "bitsandbytes", "safetensors", "nf4_qlora"):
        pytest.importorskip(dep)
    root = tmp_path_factory.mktemp("tiny")
    subprocess.run([sys.executable, __file__, "build", str(root)], check=True, cwd=ROOT, timeout=120, env=dict(os.environ, PYTHONPATH=str(ROOT)))
    return next((root / "snapshots").iterdir())


def test_the_whole_box(snap, tmp_path, monkeypatch):
    """Both questions to their end: every design, step size and replicate through the real trainer."""
    from bench.ead import ead_reduce as rule

    real = rule.read_run

    def control_reads_worse(doc, job):
        got = real(doc, job)
        return dict(got, test=[x + 100 for x in got["test"]]) if job.startswith("none") and got["test"] else got
    monkeypatch.setattr(rule, "read_run", control_reads_worse)          # by 100, against a bar of 10: nothing stops the box early
    monkeypatch.setattr(rule, "MARGIN", 5.0)
    box = Box(tmp_path, snap)
    got = box.run(monkeypatch)
    assert got == {"small": "AS_GOOD", "fixed": "AS_GOOD"}, (box.doc, box.logs)
    assert box.code == 0 and box.doc["next"] is None and len(box.doc["runs"]) == 11
    runs = {p.stem: json.loads(p.read_text()) for p in (tmp_path / "out" / "runs").iterdir()}
    for rep in (1, 2):                                              # one attention draw and one block of rows per replicate
        mine = [r for j, r in runs.items() if j.endswith(f"-{rep}")]
        assert len({r["attention_sha256"] for r in mine}) == 1 and len({json.dumps(r["rows"], sort_keys=True) for r in mine}) == 1
    assert len({r["attention_sha256"] for r in runs.values()}) == 2 and len({r["rows"]["test"]["sha256"] for r in runs.values()}) == 1
    assert len({r["adapter_sha256"] for r in runs.values()}) == len(runs)
    for design in ("own", "small", "fixed", "none"):                # a step size that lost is not scored on the test rows
        a, b = runs[f"{design}-16-1"], runs[f"{design}-64-1"]
        assert a["test"] and (b["test"] is None) is (sum(a["choose"]) <= sum(b["choose"]))
    params = {d: runs[f"{d}-16-1"]["path"]["trainable_params"] for d in ("own", "small", "fixed", "none")}
    assert params["none"] < params["small"] < params["fixed"] < params["own"]
    size = {d: runs[f"{d}-16-1"]["adapter_bytes"] for d in ("own", "small", "none")}
    assert size["none"] < size["small"] < size["own"]
    # The same evidence with one number spoiled after the fact.
    path = next((tmp_path / "out" / "runs").glob("small-*-2.json"))
    path.write_text(path.read_text().replace('"loss": ', '"loss": NaN, "was": ', 1))
    doc = rule.reduce_dir(tmp_path / "out")
    assert doc["verdict"] == "UNTESTED" and rule.exit_code(doc) == 3


def test_the_registered_rule_reads_a_tiny_model(snap, tmp_path, monkeypatch):
    """The rule itself, unforced. Four steps teach this model little, so the control stops the box or the design misses."""
    box = Box(tmp_path, snap)
    got = box.run(monkeypatch)
    assert got["small"] in ("CANNOT_TELL", "NOT_SHOWN", "AS_GOOD") and box.code == 0, (box.doc, box.logs)
    assert box.doc["answers"]["small"]["none_minus_own"]["each"]


def test_a_crashed_process_stops_the_box(snap, tmp_path, monkeypatch):
    box = Box(tmp_path, snap, EAD_SMOKE_CRASH="none-16-1")
    assert set(box.run(monkeypatch).values()) == {"UNTESTED"} and box.code == 3 and box.doc["failed"] == "none-16-1"
    assert "the test's injected crash" in box.logs and [p.stem for p in sorted((tmp_path / "out" / "runs").iterdir())] == ["own-16-1"]


def test_a_loss_that_is_not_a_number_leaves_no_evidence(snap, tmp_path, monkeypatch):
    box = Box(tmp_path, snap, EAD_SMOKE_NAN="own-16-1")
    assert set(box.run(monkeypatch).values()) == {"UNTESTED"} and box.code == 3 and box.doc["failed"] == "own-16-1"
    assert "a loss is missing or not finite" in box.logs and not list((tmp_path / "out" / "runs").iterdir())


def test_no_time_left(snap, tmp_path, monkeypatch):
    box = Box(tmp_path, snap)
    assert set(box.run(monkeypatch, seconds=0).values()) == {"UNTESTED"} and box.code == 3
    assert box.doc["stop"]["job"] == "own-16-1" and not list((tmp_path / "out" / "runs").iterdir())


if __name__ == "__main__":
    if sys.argv[1] == "build":
        _fixture().build_tiny(Path(sys.argv[2]))
    else:
        process(sys.argv[1:])
