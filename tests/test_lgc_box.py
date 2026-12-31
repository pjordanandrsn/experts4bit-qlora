# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The rehearsal of LGC's box (bench/lgc/): the real script, every process a real one, from the wheels to the verdict, on a tiny model.

Stood in for: the card (nvidia-smi and the inventory), the size of the model, the rows, the reader's install script, apt-get and, where the
image has none, the ``datasets`` package. The kernel is
the reference one, on the processor. Needs Linux, no network, and in ``LGC_REHEARSAL_WHEELS`` the three packages as wheels
and the candidate's ``tests/test_optimizer_copy.py``."""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from importlib.metadata import version as version_of
from pathlib import Path

import pytest

WHEELS = os.environ.get("LGC_REHEARSAL_WHEELS")
pytestmark = pytest.mark.skipif(not WHEELS or platform.system() != "Linux", reason="LGC_REHEARSAL_WHEELS is not set, or this is not Linux")

HERE = Path(__file__).resolve().parents[1] / "bench" / "lgc"
sys.path[:0] = [str(HERE), str(Path(__file__).resolve().parent)]
import lgc_plan as P  # noqa: E402
from test_lgc_run import IMAGE  # noqa: E402

SMI = r'''#!/bin/bash
case "$*" in
  *compute-apps*) ;;
  *name,driver_version,memory.total,memory.used*) echo "${LGC_CARD:-NVIDIA GeForce RTX 3060}, ${LGC_DRIVER:-580.95.05}, $((${LGC_GIB:-12} * 1024)), ${LGC_USED:-100}, 4, 16";;
  *"memory.used,clocks.sm"*) echo "100, 1800, 60, 150.5, 97";;
  *memory.used*) echo 100;;
  *driver_version*) echo "${LGC_DRIVER:-580.95.05}";;
esac
'''
#: put into the environment the reader's install makes: a made-up card for the planner, the processor for the run
STANDINS = r'''
import functools, os, sys
if "pip" not in " ".join(sys.argv[:3]):
    try:
        import dataclasses
        import experts4bit_qlora.recipe as recipe
        import loggetta
        import loggetta.backends.experts4bit_train as train
        from loggetta import hardware as H
        G, r, size = 1 << 30, lambda v: H.Fact(v, "reported"), int(os.environ.get("LGC_GIB", 12))
        card = H.GPU(index=0, vendor="nvidia", name=os.environ.get("LGC_CARD", "NVIDIA GeForce RTX 3060"), uuid=None, compute_capability=r((8, 6)), memory_total=r(size * G), memory_free=r(size * G),
                     driver=r("580.95.05"), pcie_gen_max=r(4), pcie_width_max=r(16), pcie_gen_current=r(4), pcie_width_current=r(16))
        host = H.Host(cpu_model=r("cpu"), cpus=r(8), memory_total=r(64 * G), memory_available=r(60 * G), memory_limit=r(64 * G))
        loggetta.probe = H.probe = lambda **k: H.HardwareProfile(gpus=(card,), host=host, platform="Linux x86_64")
        train.run = functools.partial(train.run, device="cpu")
        import torch, types                                            # the extra run whose card gives it less: from then on 8 rows at a time do not fit
        torch.cuda.get_device_properties = lambda i=0: types.SimpleNamespace(total_memory=size * G)
        on = {}
        def less(share):
            was = torch.nn.Embedding.forward
            def forward(self, x):
                if (on.get("experts") == "device" or size == 12 and x.shape[0] >= 8) and torch.is_grad_enabled():
                    raise torch.OutOfMemoryError("CUDA out of memory (stand-in)")
                return was(self, x)
            torch.nn.Embedding.forward = forward
        torch.cuda.set_per_process_memory_fraction = less
        if size == 24:                                                 # a model this small is no close fit on any card: its plan is given the way back that one has
            import time
            from pathlib import Path
            import loggetta.choose as chooser
            choose, go = chooser.choose, train.run
            def with_a_way_back(topology, hardware, recipe, constraints=loggetta.Constraints(), **k):
                p = choose(topology, hardware, recipe, constraints, **k)
                if constraints.fixed or constraints.expert_residency or p.status != "feasible" or p.selected.setup["expert_residency"] != "device":
                    return p
                back = choose(topology, hardware, recipe, dataclasses.replace(constraints, expert_residency=("host",)), **k)
                return dataclasses.replace(p, provenance={**p.provenance, "way_back": dataclasses.replace(back, alternatives=()).to_dict()})
            def crowded(plan, *a, **k):
                on["experts"] = plan.selected.setup["expert_residency"]
                if on["experts"] == "device" and "crowded" in " ".join(sys.argv):
                    since, taken = time.monotonic(), Path(os.environ["LGC_ROOT"]) / "lgc-work" / "taken"
                    while not taken.exists() and time.monotonic() - since < 60:       # a real load takes far longer than the helper
                        time.sleep(0.1)
                    raise torch.OutOfMemoryError("CUDA out of memory (stand-in)")
                return go(plan, *a, **k)
            chooser.choose = with_a_way_back
            if hasattr(loggetta, "choose") and callable(loggetta.choose):
                loggetta.choose = with_a_way_back
            train.run = crowded
        real = recipe.prepare_qlora_training
        recipe.prepare_qlora_training = lambda model, setup, **k: real(model, dataclasses.replace(setup, expert_kernel="reference", pin=False), **k)
        if hasattr(train, "prepare_qlora_training"):
            train.prepare_qlora_training = recipe.prepare_qlora_training
    except ImportError:
        pass
'''
#: the reader of a user's file, where the image has none: rows of one JSON Lines file, with a shuffle that depends on the seed alone
DATASETS = r'''
import json, random
class Rows(list):
    column_names = property(lambda self: list(self[0]))
    def shuffle(self, seed=0):
        out = Rows(self); random.Random(seed).shuffle(out); return out
class Dataset:
    def __init__(self, data):
        self.data = data
    def shuffle(self, seed=0):
        order = list(range(len(self.data["i"]))); random.Random(seed).shuffle(order); return Dataset({"i": [self.data["i"][j] for j in order]})
    __getitem__ = lambda self, k: self.data[k]
    from_dict = classmethod(lambda cls, data: cls(data))
def load_dataset(kind, data_files, split):
    assert kind == "json" and split == "train"
    return Rows(json.loads(x) for x in open(data_files["train"], encoding="utf-8"))
'''
FIRST_RUN = r'''#!/bin/bash
# stand-in for the reader's script: the same environment, wheels and record, without the network and the small model
D=$1; mkdir -p "$D"
say(){ printf '{"exit": %s, "refusal": %s, "gpu": "NVIDIA GeForce RTX 3060, 580.95.05", "torch_index": "cu130", "versions": {}, "seconds_to_trained": 1, "steps": [{"step": "plan", "exit": 0, "seconds": 1}]}' "$1" "$2" > "$D/first_run.json"; }
if [ -n "${LGC_NO_COMPILER_UNTIL:-}" ] && [ ! -e "$LGC_NO_COMPILER_UNTIL" ]; then say 4 '"no working C compiler: gcc and clang are missing"'; exit 4; fi
[ -z "${LGC_INSTALL_FAILS:-}" ] || { say 5 '"could not install"'; exit 5; }
"$PYTHON" -m venv --system-site-packages "$D/venv" && "$D/venv/bin/python" -m pip install -q --no-index --no-deps --force-reinstall "$PIP_FIND_LINKS"/*.whl || exit 5
SITE=$("$D/venv/bin/python" -c 'import site; print(site.getsitepackages()[0])')
cp "$(dirname "$0")/standins.py" "$SITE/sitecustomize.py"; "$PYTHON" -c 'import datasets' 2>/dev/null || cp "$(dirname "$0")/datasets_standin.py" "$SITE/datasets.py"
say 0 null
'''
ROWS = r'''
import json
from pathlib import Path
SOURCE = {"dataset": "org/rows", "file": "data.json", "revision": "main"}
IDS = Path(__file__).with_name("lgc_ids.json")
WORDS = "red green blue one two three four".split()
def line(i, n):
    return {"messages": [{"role": "user", "content": " ".join(WORDS[(i + j) % 7] for j in range(3))},
                         {"role": "assistant", "content": " ".join(WORDS[(i * j) % 7] for j in range(1, n))}]}
def build(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    for part, count in (("train", 820), ("screen", 60), ("held", 64)):     # one long example a row: 103 updates of 8 rows of 1,024 tokens
        (out / f"{part}.jsonl").write_text("".join(json.dumps(line(i, 930 + i % 80)) + "\n" for i in range(count)))
    return "built"
def items(raw, ids):
    return {"scored": [{"id": f"api:{i}", "question": "red green blue one two three four red", "reference": "blue"} for i in range(6)]}
class D:
    prompt = staticmethod(lambda it: it["question"])
    score_api = staticmethod(lambda it, text: (int(it["reference"] in text), ""))
def scorer():
    return D
'''


def tiny_model(cache: Path) -> None:
    """The registered model's name and revision in the cache, as a small random model of its family."""
    import torch
    from safetensors import safe_open
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM

    repo = cache / ("models--" + P.MODEL.replace("/", "--"))
    snap = repo / "snapshots" / P.REVISION
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(P.REVISION)
    words = "<|im_end|> <unk> <|im_start|> user assistant red green blue one two three four <think> </think>".split()
    torch.manual_seed(7)
    model = Qwen3MoeForCausalLM(Qwen3MoeConfig(hidden_size=64, intermediate_size=128, moe_intermediate_size=128, num_experts=4, num_experts_per_tok=2, num_hidden_layers=2,
                                               num_attention_heads=2, num_key_value_heads=1, head_dim=16, vocab_size=32, max_position_embeddings=2048, decoder_sparse_step=1))
    model.save_pretrained(snap)
    with safe_open(snap / "model.safetensors", "pt") as f:             # the names as they are saved, which the loader reads
        (snap / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {k: "model.safetensors" for k in f.keys()}}))
    raw = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>", unk_token="<unk>", pad_token="<|im_end|>")
    tok.chat_template = ("{% for m in messages %}{{ ' <|im_start|> ' + m['role'] + ' ' + m['content'] + ' <|im_end|> ' }}{% endfor %}"
                         "{% if add_generation_prompt %}{{ ' <|im_start|> assistant ' }}{% endif %}")
    tok.save_pretrained(snap)
    data = cache / "datasets--org--rows"
    (data / "refs").mkdir(parents=True)
    (data / "refs" / "main").write_text("0" * 40)
    (data / "snapshots" / ("0" * 40)).mkdir(parents=True)
    (data / "snapshots" / ("0" * 40) / "data.json").write_text("[]")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """The staged folder and the cache, once; and the digests of the rehearsal's own rows, made by the package that is under test."""
    root = tmp_path_factory.mktemp("lgc")
    tiny_model(root / "hf")
    staged, tools = root / "staged", root / "bin"
    staged.mkdir()
    tools.mkdir()
    for name in ("lgc_run.sh", "lgc_box.py", "lgc_cli.py", "lgc_extra.py", "lgc_reduce.py", "lgc_within.py", "lgc_ids.json"):
        shutil.copy(HERE / name, staged / name)
    for name, text in (("lgc_rows.py", ROWS), ("first_run.sh", FIRST_RUN), ("standins.py", STANDINS), ("datasets_standin.py", DATASETS)):
        (staged / name).write_text(text)
    for name, text in (("nvidia-smi", SMI), ("apt-get", '#!/bin/bash\n: > "$LGC_NO_COMPILER_UNTIL"\n')):
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    shutil.copy(Path(WHEELS) / P.OPTIMIZER_TEST[0], staged)              # from the same commit as the wheel
    pins = {}
    for w in sorted(Path(WHEELS).glob("*.whl")):
        shutil.copy(w, staged / w.name)
        name, version = w.name.split("-")[:2]
        pins[name.replace("_", "-")] = {"version": version, "wheel": w.name, "sha256": hashlib.sha256(w.read_bytes()).hexdigest()}
    assert set(pins) == {"loggetta", "experts4bit-qlora", "grouped-nf4-gemm"}
    here = {n: version_of(n) for n in P.PACKAGES}                        # this image's own, which made the digests below
    # HELD_BACK: this machine does other work beside the rehearsal, so its finalist is not held to its screen; the figure is still made
    override = f"\nDEVICE, LAYERS, MIN_DISK_GB, MIN_RAM_GIB, AROUND_S, HELD_BACK, CANDIDATES, PACKAGES = 'cpu', 2, 1, 1, 5, 10, {pins!r}, {here!r}\n"
    (staged / "lgc_plan.py").write_text((HERE / "lgc_plan.py").read_text() + override)
    env = {**os.environ, **IMAGE, "HF_HOME": str(root), "HF_HUB_CACHE": str(root / "hf"), "HF_HUB_OFFLINE": "1", "PATH": f"{tools}:{os.environ['PATH']}", "OMP_NUM_THREADS": "2"}
    # what the registration freezes for the real rows: made here once, by the package's own packing, in the environment the box makes
    subprocess.run(["bash", str(staged / "first_run.sh"), str(root / "made")], env={**env, "PIP_FIND_LINKS": str(staged), "PYTHON": sys.executable}, check=True)
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import lgc_rows; from pathlib import Path; from transformers import AutoTokenizer\n"
            "from loggetta.data import TrainingData, prepare_data\nout = Path(sys.argv[2]); lgc_rows.build(None, out)\n"
            f"tok = AutoTokenizer.from_pretrained({P.MODEL!r})\n"
            "plan = json.loads(Path(sys.argv[3]).read_text()); w = plan['workload']\n"
            "with prepare_data(tok, w['rows'], w['seq_len'], TrainingData.from_dict(w['data']), seed=w['seed'] or 0, max_passes=1) as d:\n"
            "    print(json.dumps({**d.info, 'rows': w['rows'], 'steps': w['steps']}))")
    python, rows = str(root / "made" / "venv" / "bin" / "python"), root / "rows"
    subprocess.run([python, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import lgc_rows; from pathlib import Path; lgc_rows.build(None, Path(sys.argv[2]))",
                    str(staged), str(rows)], env=env, check=True)
    for part, names in (("train", "RECIPE, UPDATES"), ("screen", "SHORT, SHORT_UPDATES")):
        plan = str(root / f"plan-{part}.json")
        subprocess.run([python, "-m", "loggetta", "plan", P.MODEL, "--dataset", str(rows / f"{part}.jsonl"), "--out", plan], env=env, check=True, capture_output=True)
        made = subprocess.run([python, "-c", code, str(staged), str(rows), plan], env=env, capture_output=True, text=True)
        assert made.returncode == 0, made.stderr[-3000:]
        info = json.loads(made.stdout.splitlines()[-1])
        with (staged / "lgc_plan.py").open("a") as f:
            f.write(f"{names} = {({k: info[k] for k in P.RECIPE})!r}, {info['steps']}\n")
    return {"root": root, "staged": staged, "env": env}


def go(prepared, tmp_path, run_id="lgc4-3060-1", seconds=3000, change=None, **more):
    root = tmp_path / "root"
    shutil.copytree(prepared["staged"], root / "tc1")
    if change:
        change(root / "tc1")
    env = {**prepared["env"], "LGC_ROOT": str(root), "TC1_RUN_NONCE": "n0", "TC1_RUN_ID": run_id, "TC1_DEADLINE_EPOCH": str(int(time.time()) + seconds), "LGC_RESERVE_S": "5",
           "LGC_LEAST_S": "10", "LGC_SCORE_S": "10", "LGC_LEAST_SCORE_S": "10", **more}
    done = subprocess.run(["bash", "lgc_run.sh"], cwd=root / "tc1", env=env, capture_output=True, text=True, timeout=seconds)
    w = root / "tc1"
    said = (w / "TC1_EXIT_CODE.n0").read_text().strip()
    assert said == str(done.returncode) and (w / "TP_DONE.n0").exists() and (w / "TC1_SUCCESS.n0").exists() == (said == "0")
    verdict = json.loads((w / "verdict.json").read_text()) if (w / "verdict.json").exists() and (w / "verdict.json").stat().st_size else None
    return done, w, verdict


def logs(done, w) -> str:
    return "\n".join([done.stdout[-1500:], done.stderr[-1500:], *(f"== {p.name}\n{p.read_text()[-1500:]}" for p in sorted((w / "logs").glob("*.log")))])


def other(name, text):
    return lambda w: (w / name).write_text((w / name).read_text() + text)


@pytest.mark.parametrize("host", (1, 2))
def test_the_whole_box(prepared, tmp_path, host):
    done, w, v = go(prepared, tmp_path, f"lgc4-3060-{host}", LGC_NO_COMPILER_UNTIL=str(tmp_path / "gcc") if host == 2 else "")
    if out := os.environ.get("LGC_REHEARSAL_OUT"):
        shutil.copytree(w, Path(out) / f"tc1-{host}", dirs_exist_ok=True)
    assert v is not None and v["verdict"] == "READ" and done.returncode == 0, json.dumps(v)[:3000] + logs(done, w)
    assert "VERDICT READ" in (w / "summary.txt").read_text() and "looks_wrong=0" in (w / "summary.txt").read_text() and v["looks_wrong"] == [], v["looks_wrong"]
    bars = {n: b["verdict"] for n, b in v["bars"].items()}
    assert bars["recipe"] == bars["result"] == bars["memory"] == "PASS" and {bars["choice"], bars["forecast"]} <= {"PASS", "FAIL"}, json.dumps(v["bars"])
    if host == 2:
        assert v["first_use"]["no compiler"]["verdict"] == "PASS" and (tmp_path / "gcc").exists(), v["first_use"]
    assert v["tool_calls"]["items"] == 6, json.dumps(v["tool_calls"]) + logs(done, w)
    assert len(v["tool_calls"]["by_step"]) == P.ASKED and set(v["screens"]) == {"host", "attention"}, logs(done, w)
    assert v["optimizer_test"]["verdict"] == "UNRESOLVED" and any("requires CUDA" in x for x in json.loads((w / "optimizer.json").read_text())["tests"]), logs(done, w)
    for name in ("automatic", "finalist"):
        ran = json.loads((w / "runs" / name / "run.json").read_text())
        assert P.learned({"setup": ran["planned_setup"]}) == P.learned(ran["receipt"]) and ran["planned_setup"]["r"], ran["planned_setup"]
        assert (ran["code"], ran["ending"], ran["stuck"], ran["memory_lines"]) == (0, None, False, []) and ran["steady_ended"] > ran["steady_began"], ran
        assert ran["system_kills"][0] == ran["system_kills"][1] and (ran["system_kills"][0] is not None or not Path("/sys/fs/cgroup/memory.events").exists()), ran
        assert ran["unreadable"] == [] and 0 < ran["alive_seconds"] <= ran["seconds"] and set(v["bars"]["choice"]["card"]) == {"automatic", "finalist"}, ran
    chosen = json.loads((w / "finalist.json").read_text())
    assert chosen["screen"] == "" and chosen["refused"] == [] and "against" not in v["bars"]["choice"] and v["bars"]["choice"]["finalist_against_its_screen"]["times"] > 0.5, v["bars"]
    assert (w / "runs" / "automatic" / "receipt.json").exists() and not list(w.rglob("*.safetensors"))      # nothing big goes back
    if host == 1:
        check_a_refused_finalist(prepared, tmp_path, w)


def check_a_refused_finalist(prepared, tmp_path, w):
    """The same evidence as it would be had the planner refused the best way, or every way: the finalist's step again, with a setting for them
    that Loggetta does not know."""
    was, again, step, v = json.loads((w / "finalist.json").read_text()), *planned_again(prepared, tmp_path, w, "best", "name_of(way) == name_of(finalists(SCREENS)[0])")
    now = json.loads((again / "finalist.json").read_text())
    assert step.returncode == 0 and [P.name_of(r) for r in now["refused"]] == [P.name_of(was)] != [P.name_of(now)], f"{step.stdout}{step.stderr[-2000:]}{now}"
    assert "no_such_setting" in now["refused"][0]["why"] and now["refused"][0]["median_step_seconds"] == was["median_step_seconds"] and now["screen"] == "", now
    assert v["bars"]["choice"]["why"] == "the planner refused 1 faster way; the finalist not started" and v["finalist"] == now, v
    again, step, v = planned_again(prepared, tmp_path, w, "every", "True")
    why, none = v["bars"]["choice"]["why"], json.loads((again / "no_finalist.json").read_text())
    assert step.returncode == 29 and why.startswith("there was no finalist: the planner took none of the 7 ways that were timed") and "no_such_setting" in why, f"{step.stdout}{step.stderr[-2000:]}{v}"
    assert len(none["refused"]) == 7 and all("no_such_setting" in r["why"] for r in none["refused"]), none
    assert v["verdict"] == "PART" and [n for n, b in v["bars"].items() if b["verdict"] == "UNRESOLVED"] == ["choice", "recipe"], v["bars"]


def planned_again(prepared, tmp_path, w, name, which) -> tuple:
    """``(evidence, the step, the verdict)`` of the finalist's step on a copy without the finalist's run, where the planner refuses ``which`` ways."""
    again, work = tmp_path / name, tmp_path / "root" / "lgc-work"
    shutil.copytree(w, again)
    shutil.rmtree(again / "runs" / "finalist")
    (again / "finalist.json").unlink()
    other("lgc_plan.py", f"import json\nSCREENS = {{'host': json.loads(open({str(again / 'screens' / 'host.json')!r}).read())}}\nREAL = options\n"
                         f"options = lambda way: REAL(way) + (['--fix', 'no_such_setting=1'] if {which} else [])\n")(again)
    step = subprocess.run([str(work / "first" / "venv" / "bin" / "python"), "lgc_box.py", "finalist", "--run-id", "lgc4-3060-1", "--out", str(again), "--work", str(work)],
                          cwd=again, env=prepared["env"], capture_output=True, text=True)
    other("lgc_plan.py", "options = REAL\n")(again)                          # the reducer reads the settings that a way would be given
    return again, step, json.loads(subprocess.run([sys.executable, "lgc_reduce.py", str(again)], cwd=again, capture_output=True, text=True, check=True).stdout)


def older_runtime(w):
    """The staged runtime as it was before it could price an update layer by layer, and pinned as if it were the candidate."""
    wheel = next(w.glob("experts4bit_qlora-*.whl"))
    with zipfile.ZipFile(wheel) as z:
        files = [(i, z.read(i)) for i in z.infolist()]
    assert any(b"layer_major_microbatches" in data for i, data in files if i.filename.endswith("recipe.py")), "the candidate cannot price it either"
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as z:
        for i, data in files:
            z.writestr(i, data.replace(b"layer_major_microbatches", b"not_known_yet"))
    other("lgc_plan.py", f"CANDIDATES['experts4bit-qlora']['sha256'] = {hashlib.sha256(wheel.read_bytes()).hexdigest()!r}\n")(w)


def test_a_runtime_that_cannot_plan_a_way_of_the_screen_is_refused_before_the_model_is_fetched(prepared, tmp_path):
    done, w, v = go(prepared, tmp_path, change=older_runtime)
    said = (w / "summary.txt").read_text()
    assert done.returncode == 9 and "REFUSED: the install" in said and v is None and not (w / "fetched.json").exists(), said + logs(done, w)
    assert "cannot plan a way of the screen: this experts4bit-qlora cannot price a layer-major step" in (w / "logs" / "pins.log").read_text(), logs(done, w)


def test_a_host_that_does_not_count_what_it_ends_is_refused_before_anything_is_installed(prepared, tmp_path):
    def uncounted(w):
        assert (text := (w / "lgc_box.py").read_text()).count('"memory.events"') == 1
        (w / "lgc_box.py").write_text(text.replace('"memory.events"', '"not_there"'))
    done, w, v = go(prepared, tmp_path, change=uncounted)
    said = (w / "summary.txt").read_text()
    assert done.returncode == 18 and "REFUSED: this host shows no count of the processes that the system ended for want of memory" in said and v is None, said + logs(done, w)
    assert not (w / "first").exists() and not (w / "pins.json").exists(), sorted(x.name for x in w.iterdir())


def test_the_extra_box(prepared, tmp_path):
    """Needs a container with a hard memory limit: its helper takes all but 4 GiB of it."""
    free = Path("/sys/fs/cgroup/memory.max")
    if not free.exists() or not free.read_text().strip().isdigit() or int(free.read_text()) > 16 << 30:
        pytest.skip("this container has no hard memory limit of at most 16 GiB")
    done, w, v = go(prepared, tmp_path, "lgc4-3060-x", LGC_DRIVER="615.71.09", change=other("lgc_plan.py", "FREE_GIB, CUT_AFTER = 4.0, 5\n"))
    if out := os.environ.get("LGC_REHEARSAL_OUT"):
        shutil.copytree(w, Path(out) / "tc1-x", dirs_exist_ok=True)
    assert v is not None and {n: b["verdict"] for n, b in (v.get("bars") or {}).items()} == dict.fromkeys(P.EXTRA, "PASS"), json.dumps(v)[:4000] + logs(done, w)
    assert v["verdict"] == "READ" and done.returncode == 0 and v["bars"]["killed"]["went_on_after"] and v["score"]["adapter"] < v["score"]["base"]
    assert len(v["bars"]["cut"]["ways"]) == 2 and v["largest_loss_difference_from_tight"]["killed"] == 0      # on a processor the continued run is the same run
    assert not list(w.rglob("*.safetensors"))


def test_a_24_gb_box_starts_over_twice(prepared, tmp_path):
    """The real command becomes another program in its own process, with the box looking on: once before the load, once in the middle."""
    done, w, v = go(prepared, tmp_path, "lgc4-4090-1", LGC_CARD="NVIDIA GeForce RTX 4090", LGC_GIB="24", change=other("lgc_plan.py", "CUT_AFTER = 5\n"))      # these rows are 8 updates
    if out := os.environ.get("LGC_REHEARSAL_OUT"):
        shutil.copytree(w, Path(out) / "tc1-24", dirs_exist_ok=True)
    bars = {n: b["verdict"] for n, b in (v or {}).get("bars", {}).items()}
    assert {n: bars.get(n) for n in P.OVER} == dict.fromkeys(P.OVER, "PASS"), json.dumps(v)[:4000] + logs(done, w)
    assert set(v["screens"]) == {"host", "card"} and v["automatic"]["way"]["experts"] == "device" and v["looks_wrong"] == [], json.dumps(v)[:4000]
    assert {b: x for b, x in bars.items() if b not in ("choice", "forecast")} == dict.fromkeys(("recipe", "result", "memory", *P.OVER), "PASS"), bars
    for name in P.OVER:                                                # one process number for the outside, one receipt, and the plan that it became
        assert v["bars"][name]["way"]["experts"] == "host" and "started over" in (w / "runs" / name / "output.txt").read_text()
        assert (w / "runs" / name / "start-over.json").exists() and v["bars"][name]["started_over"]["why"]
    assert v["bars"]["squeezed"]["cut"]["again"] and not list(w.rglob("*.safetensors"))


def test_a_box_whose_time_runs_out_keeps_the_bars_it_has(prepared, tmp_path):
    """The second full run is not started: the choice has no answer, the rest stands. One way of the screen crashes too: the others go on, and
    the best of them is written down with what the screen missed."""
    def late(w):
        was, now = "score automatic; full finalist 0;", "score automatic; TC1_DEADLINE_EPOCH=$(($(date +%s) + 8)); full finalist 0;"
        assert (text := (w / "lgc_run.sh").read_text()).count(was) == 1
        (w / "lgc_run.sh").write_text(text.replace(was, now))
        was, line = "                out = train_loop(", "                if way == {'micro_batch': 4, 'loop': 'stock'}: raise RuntimeError('made to')\n"
        assert (text := (w / "lgc_box.py").read_text()).count(was) == 1
        (w / "lgc_box.py").write_text(text.replace(was, line + was))
    done, w, v = go(prepared, tmp_path, change=late)
    bars = {n: b["verdict"] for n, b in v["bars"].items()}
    assert done.returncode == 29 and v["verdict"] == "PART" and bars["choice"] == "UNRESOLVED" and bars["result"] == bars["memory"] == "PASS", json.dumps(v)[:3000] + logs(done, w)
    assert "finalist not started" in (w / "summary.txt").read_text() and "no tool calls" in (w / "summary.txt").read_text()
    crashed, chosen = "screen host: crashed in its first look: stock 4", json.loads((w / "finalist.json").read_text())
    assert chosen["screen"] == crashed and v["bars"]["choice"]["why"] == f"{crashed}; the finalist not started", json.dumps(v["bars"]) + logs(done, w)


@pytest.mark.parametrize("code,says,args", [
    (9, "settings already in the environment", {"E4B_CHUNKED_LM_LOSS": "1"}),
    (9, "not one of this lane's run ids", {"run_id": "lgc4-3060-3"}),
    (9, "not the three candidate wheels", {"change": lambda w: next(w.glob("loggetta-*.whl")).unlink()}),
    (9, "the reader's install", {"LGC_INSTALL_FAILS": "1"}),
    (9, "the install, the card or the host", {"change": other("lgc_plan.py", "CANDIDATES['loggetta']['sha256'] = '0' * 64\n")}),
    (9, "the install, the card or the host", {"change": other("lgc_plan.py", "PACKAGES['tokenizers'] = '0.0.1'\n")}),
    (15, "other rows or tokens than the frozen ones", {"change": other("lgc_plan.py", "RECIPE = {**RECIPE, 'token_stream_sha256': '0' * 64}\n")}),
    (15, "other rows or tokens than the frozen ones", {"change": other("lgc_plan.py", "SHORT_UPDATES += 1\n")}),
    (12, "the install, the card or the host", {"LGC_CARD": "NVIDIA GeForce RTX 4090"}),
    (13, "GB free", {"change": other("lgc_plan.py", "MIN_DISK_GB = 10 ** 7\n")}),
    (15, "the rows could not be fetched", {"change": other("lgc_plan.py", "REVISION = '0' * 40\n")}),
    (18, "the driver's version cannot be read", {"LGC_DRIVER": "[N/A]"}),
    (18, "the install, the card or the host", {"LGC_USED": "2000"}),
    (18, "the install, the card or the host", {"change": other("lgc_plan.py", "MIN_RAM_GIB = 10 ** 6\n")}),
])
def test_what_is_refused_before_anything_is_measured(prepared, tmp_path, code, says, args):
    done, w, v = go(prepared, tmp_path, **args)
    said = (w / "summary.txt").read_text()
    assert done.returncode == code and "REFUSED" in said and says in said and v is None and not (w / "fetched.json").exists(), said + logs(done, w)
