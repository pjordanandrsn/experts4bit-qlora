# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""MCR's kit for real on a tiny CPU model in the released layout: one process per arm through the package trainer and
loader, the cut, answers to every test of a reading, and the verdict. No answer is run as a program here: the sandbox has
its own tests in tests/test_mcr.py."""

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
sys.path.insert(0, str(ROOT))
TINY = dict(BATCHES=(4, 2), REPEAT=2, CONTROL_N=6, CONTROL_SLACK=6, MIN_BASE=-1.0, MAX_FLIPS=1.0, MAX_CAPPED=1.0,
            EXPERTS={"orig256": 8, "razor128": 4})
CAP = 6


def helper(name):
    spec = importlib.util.spec_from_file_location("mcr_" + name, ROOT / "tests" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def more_items():
    from bench.mcr import mcr_data as D

    row = {"gsm8k": lambda i: {"question": f"What is {i} + 1?", "answer": f"#### {i + 1}"},
           "math500": lambda i: {"problem": f"Half of {i}?", "answer": r"\frac{%d}{2}" % i},
           "humaneval": lambda i: {"entry_point": "f", "prompt": f"def f(a):\n    # add {i}\n", "test": "def check(c):\n    pass\n",
                                   "canonical_solution": f"    return a + {i}\n"},
           "mbpp": lambda i: {"task_id": i, "text": f"Add {i}.", "test_list": [f"assert f(0) == {i}"], "code": f"def f(a):\n    return a + {i}\n"},
           "leetcode": lambda i: {"question_id": i, "difficulty": "Easy", "problem_description": f"Add {i}.", "prompt": "",
                                  "starter_code": "class Solution:\n    def f(self, a):\n        ", "entry_point": "Solution().f",
                                  "test": "def check(c):\n    pass\n", "completion": f"class Solution:\n    def f(self, a):\n        return a + {i}\n"}}
    row["mbpp2"] = row["mbpp"]
    return {t: [D.ITEM[t](i, row[t](i)) for i in range(6)] for t in D.TASKS}


def speak():
    """The reading this process was started for (``MCR_SMOKE_READING``), before anything of it is made small."""
    from bench.mcr import mcr_reduce as R

    R.use(os.environ.get("MCR_SMOKE_READING", "first"))
    return R.READING


def build(root):
    """NMOE's tiny checkpoint and kept list, and six items of each new test with their frozen ids."""
    from bench.mcr import mcr_data as D

    speak()
    helper("test_nmoe_smoke").build(root)
    more = more_items()
    (root / "more.json").write_text(json.dumps(more))
    (root / "mcr_ids.json").write_text(json.dumps({"items": {t: {"ids": [it["id"] for it in more[t]], "sha256": D.S.digest(more[t])}
                                                           for t in D.TASKS}}))


def shrink(mp, root):
    C, _ = helper("test_nmoe_smoke").shrink(mp)                     # SAPI's and NMOE's numbers, small
    from bench.mcr import mcr_data as D
    from bench.mcr import mcr_reduce as R

    for k, v in TINY.items():
        mp.setattr(R, k, v)
    mp.setattr(D, "CAPS", dict.fromkeys(D.CAPS, CAP))
    mp.setattr(R, "IDS", root / "mcr_ids.json")
    mp.setattr(R, "launched", lambda out: R.read(out / "launch.json"))      # the pins are the box's; tests/test_mcr.py covers them
    mp.setattr(R, "earlier", lambda arm, task, ids: [0] * len(ids))         # NMOE never read these items
    mp.setattr(D, "run_python", lambda source, wall=None, bare=False: (0, "not run here"))
    mp.setattr(D, "secrets_visible", lambda *a, **k: [])
    return C, R


def child(arm, snapshot, out, batches=None):
    reading = speak()
    mp = pytest.MonkeyPatch()
    fx = helper("test_lin_measure_smoke")
    for k in fx.KERNELS:
        mp.setitem(sys.modules, k, None)
    import torch

    torch.set_num_threads(2)
    root = out.parent
    C, R = shrink(mp, root)
    from bench.mcr import mcr_run
    from bench.nmoe import nmoe_run
    from bench.sapi import sapi_run

    sapi_run.environment("sql", snapshot, out / f"trainer-{arm}")
    fx.install_standins(mp)
    fx.install_fused_standin(mp)
    from transformers import AutoTokenizer

    from experts4bit_qlora import train
    mp.setattr(train, "DEVICE", "cpu")
    load = AutoTokenizer.from_pretrained

    def with_template(*a, **k):
        tok = load(*a, **k)
        tok.chat_template = "{% for m in messages %}<u>{{ m['content'] }}</u>{% endfor %}<a>"
        return tok
    mp.setattr(AutoTokenizer, "from_pretrained", with_template)
    items, more = helper("test_sapi_smoke").tiny_items(), json.loads((root / "more.json").read_text())
    if arm == "launch":                                             # ``snapshot`` is the folder that holds the checkpoint
        mcr_run.six_tests()
        tok = AutoTokenizer.from_pretrained(snapshot / "original")
        sapi_run.write(out / "launch.json", dict(
            {"reading": reading} if reading != "first" else {},
            schema=R.SCHEMA, head="0" * 40, main="0" * 40, gpu="none", gpu_bytes=0, secrets=[], keep=C.sha(snapshot / "razor.json"),
            original={"revision": "original", "config_sha256": C.sha(snapshot / "original" / "config.json")},
            prompts=mcr_run.prompts_digest(tok, mcr_run.work(items, more))))
        return
    bound = nmoe_run.bound
    mp.setattr(nmoe_run, "bound", lambda *a: dict(bound(*a), allocated=1, peak=1))              # no card to read
    mcr_run.measure(torch, train, items, more, types.SimpleNamespace(arm=arm, snapshot=snapshot, out=out, device="cpu", cap=None,
                                                                     batches=batches))


def start(*argv):
    env = helper("test_lin_measure_smoke")._inherited_env()
    env.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", PYTHONPATH=os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]),
               MCR_SMOKE_READING=os.environ.get("MCR_SMOKE_READING", "first"))
    r = subprocess.run([sys.executable, __file__, *map(str, argv)], cwd=ROOT, env=env, timeout=280, text=True, capture_output=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]
    return r.stdout


@pytest.fixture(params=["first"])
def reading(request, monkeypatch):
    """The reading that a test and the processes it starts speak of. The first again after it."""
    from bench.mcr import mcr_data as D
    from bench.mcr import mcr_reduce as R

    for k in ("READING", "ALL", "FAMILIES", "IDS", "FIRST_S"):
        monkeypatch.setattr(R, k, getattr(R, k))
    monkeypatch.setattr(D, "TASKS", D.TASKS)
    monkeypatch.setenv("MCR_SMOKE_READING", request.param)
    R.use(request.param)
    return request.param


@pytest.fixture()
def tiny(tmp_path, reading):
    for dep in ("torch", "transformers", "bitsandbytes", "safetensors"):
        pytest.importorskip(dep)
    start("build", tmp_path)
    (tmp_path / "out" / "passes").mkdir(parents=True)
    return tmp_path


def pinned(mp, C, R, tiny):
    """The tiny checkpoint and kept list as the registered ones, and the run's arguments."""
    mp.setattr(R, "ORIGINAL", {"revision": "original", "config_sha256": C.sha(tiny / "original" / "config.json")})
    mp.setattr(R, "KEEP", C.sha(tiny / "razor.json"))
    names = json.loads((tiny / "original" / "model.safetensors.index.json").read_text())["weight_map"]
    mp.setattr(R.nmoe, "COMPARED", sum(not n.startswith("mtp.") for n in names))
    return types.SimpleNamespace(original=tiny / "original", razor=tiny / "razor.json", scratch=tiny / "scratch", out=tiny / "out",
                                 deadline=time.time() + 1e5)


@pytest.mark.parametrize("reading", ["first", "code"], indirect=True)
def test_the_whole_run(tiny, reading, monkeypatch):
    pytest.importorskip("nf4_qlora")
    C, R = shrink(monkeypatch, tiny)
    from bench.mcr import mcr_data as D
    from bench.mcr import mcr_run

    args = pinned(monkeypatch, C, R, tiny)
    start("arm", "launch", tiny, args.out)
    told = json.loads((args.out / "launch.json").read_text())
    assert told["keep"] == R.KEEP and told["original"] == R.ORIGINAL and told["secrets"] == [] and told.get("reading", "first") == reading
    seen = []

    def call(arm, snapshot, batches, seconds):
        seen.append((arm, batches, sorted(p.name for p in args.scratch.glob("*")) if args.scratch.exists() else []))
        start("arm", arm, snapshot, args.out, *([json.dumps(batches)] if batches else []))
    mcr_run.arms(args, call)
    every = dict.fromkeys(R.ALL, 4)
    assert seen == [("orig256", None, []), ("razor128", every, ["razor128"])] and not list(args.scratch.glob("*"))
    doc = R.reduce_dir(args.out)
    assert doc["verdict"] in ("RECOVER", "NOTHING_TO_RECOVER", "UNCLEAR") and doc["batches"] == every and doc["control"]["ok"], doc
    assert sorted(p.name for p in (args.out / "passes").glob("*.json")) == sorted(
        [f"{a}-chat-{t}.json" for a in R.ARMS for t in R.ALL] + [f"repeat-chat-{t}.json" for t in D.TASKS])
    assert {a: doc["arms"][a]["expert_bytes"] for a in R.ARMS} == {a: R.nmoe.expert_bytes(n) for a, n in R.EXPERTS.items()}
    assert {f: p["items"] for f, p in doc["families"].items()} == {f: 6 * len(ts) for f, ts in R.FAMILIES.items()}
    assert set(doc["families"]) == ({"math", "code"} if reading == "first" else {"code"}) and doc.get("reading", "first") == reading
    rows = {a: {t: json.loads((args.out / "passes" / f"{a}-chat-{t}.json").read_text())["rows"] for t in R.ALL} for a in R.ARMS}
    assert [r["text"] for t in R.ALL for r in rows["orig256"][t]] != [r["text"] for t in R.ALL for r in rows["razor128"][t]]
    assert all(r["tokens"] <= CAP for a in R.ARMS for t in R.ALL for r in rows[a][t])
    assert {r["why"] for a in R.ARMS for t in R.FAMILIES["code"] for r in rows[a][t]} <= {"not run here", "no code"}
    # A second arm in other batch sizes than the original's is refused by the reducer.
    arm = json.loads((args.out / "arm-razor128.json").read_text())
    (args.out / "arm-razor128.json").write_text(json.dumps(dict(arm, batches={**every, D.TASKS[-1]: 2})))
    assert R.reduce_dir(args.out)["verdict"] == "VOID"


def test_a_stop_for_time_is_written_before_the_cut_is_made(tiny, monkeypatch):
    pytest.importorskip("nf4_qlora")
    C, R = shrink(monkeypatch, tiny)
    from bench.mcr import mcr_run

    args = pinned(monkeypatch, C, R, tiny)
    start("arm", "launch", tiny, args.out)
    monkeypatch.setattr(R, "CUT_S", 1e9)                            # the cut alone would take longer than there is
    mcr_run.arms(args, lambda arm, snapshot, batches, seconds: start("arm", arm, snapshot, args.out))
    assert json.loads((args.out / "price.json").read_text())["next"] == "razor128" and not args.scratch.exists()
    doc = R.reduce_dir(args.out)
    assert doc["verdict"] == "REPRICE" and doc["price"]["next"] == "razor128" and "families" not in doc, doc


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    else:
        child(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), json.loads(sys.argv[5]) if len(sys.argv) > 5 else None)
