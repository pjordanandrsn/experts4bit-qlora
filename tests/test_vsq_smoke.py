# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""VSQ's measurement (bench/vsq/vsq_run.py) from end to end on a CPU: its own processes, a tiny Qwen3-MoE, rows made up here.

Real: the package's own preparation of both sides, the kept layers and their price, both trainings, the saved adapters, the readings, the gates and the verdict.
Stand-ins: the grouped kernel (the same arithmetic without a card) and PyTorch's AdamW for bitsandbytes'. Fewer steps, items and pairs.

This file is also the worker: ``python test_vsq_smoke.py train|read ...`` is vsq_run.py with the stand-ins in place."""

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT, HERE = Path(__file__).resolve().parents[1], Path(__file__).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "bench" / "vsq")]
import vsq_data as D  # noqa: E402
import vsq_reduce as R  # noqa: E402
import vsq_run as V  # noqa: E402

SMALL = dict(STEPS=6, READ_AT=(3, 6), SEEDS=(21, 22), ROWS_A_STEP=4)
CONFIG = dict(hidden_size=64, intermediate_size=64, moe_intermediate_size=64, num_attention_heads=2, num_key_value_heads=2, head_dim=32, num_hidden_layers=3, num_experts=8,
              num_experts_per_tok=2, vocab_size=512, max_position_embeddings=8192, use_cache=False, tie_word_embeddings=False)


def shrink(mp):
    for k, v in SMALL.items():
        mp.setattr(R, k, v)


# ---- the worker -----------------------------------------------------------------------------------------------------
def worker(argv):
    mp, case = pytest.MonkeyPatch(), json.loads(os.environ.get("VSQ_CASE", "{}"))
    shrink(mp)
    spec = importlib.util.spec_from_file_location("lin_smoke", ROOT / "tests" / "test_lin_measure_smoke.py")
    lin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lin)
    for k in lin.KERNELS:
        mp.setitem(sys.modules, k, None)
    import torch
    torch.set_num_threads(2)
    lin.install_fused_standin(mp)
    from experts4bit_qlora.engines import moe_keep, rmsnorm_train, rope_train
    mp.setattr(moe_keep, "_experts_offloaded", lambda layer: False)            # it asks for a card; here the CPU's experts are the resident ones
    rmsnorm_train.triton, rope_train.triton = rmsnorm_train.triton or object(), rope_train.triton or object()
    mp.setattr(V, "optimizer", lambda params: torch.optim.AdamW(params, lr=R.TRAINING["lr"], weight_decay=R.TRAINING["weight_decay"]))
    mp.setitem(R.TRAINING, "optimizer", "adamw")
    me = "-".join(argv[argv.index(k) + 1] for k in ("--arm", "--seed")) if argv[0] == "train" else argv[0]
    if case.get("dies once") == me and not (flag := Path(argv[argv.index("--scratch") + 1]) / "died").exists():
        flag.touch()
        os._exit(9)
    if case.get("no layers kept") and me.startswith("fast"):
        from experts4bit_qlora import recipe
        mp.setattr(recipe, "kept_layers", lambda *a, **k: (0, 0, 0))
    if case.get("other start") == me:
        seed = torch.manual_seed
        mp.setattr(torch, "manual_seed", lambda s: seed(s + 1))
    return V.main(argv)


# ---- the tiny model and the rows ------------------------------------------------------------------------------------
def tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(letters)}, merges=[]))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")


def raw():
    """Made-up games. Training has every function, and no meaning of the test or the development part, so nothing is shared."""
    names = ["Moss", "Tin Harbour", "Nine Lanterns", "Copper Reef", "Low Orbit"]
    made = [({"gem_id": f"f{i}", "mr": f"{f}(name[Old Mill {i}], rating[poor])", "ref": f"Line {i * 37} speaks of Old Mill {i}, {f.replace('_', ' ')}."}, "train")
            for i, f in enumerate(D.FUNCTIONS) if f != "inform"]
    made += [({"gem_id": f"t{i}", "mr": f"inform(name[{names[i % 5]} {i}], rating[good])", "ref": f"Number {i} of {names[i % 5]} is {'very ' * (i % 4)}good."}, "train") for i in range(40)]
    made += [({"gem_id": f"d{i}", "mr": f"suggest(name[{names[i]}])", "ref": f"Ever tried {names[i]}?"}, "dev") for i in range(4)]
    made += [({"gem_id": f"e{i}", "mr": f"confirm(name[{names[i // 2]}], genres[a, b])", "ref": f"{'So' * (i % 2)} you mean {names[i // 2]}?"}, "test") for i in range(6)]
    return made


def rows():
    out = {"train": [], "dev": [], "test": []}
    for r, part in raw():
        out[part].append(D.item(r, part)[0])
    out["examples"] = [out["train"].pop()]
    return out


def build(at):
    import torch
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    torch.manual_seed(1)
    tok = tokenizer()
    Qwen3MoeForCausalLM(Qwen3MoeConfig(**CONFIG, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)).to(torch.bfloat16).save_pretrained(at)
    tok.save_pretrained(at)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    for dep in ("torch", "transformers", "tokenizers", "bitsandbytes", "safetensors", "nf4_qlora"):
        pytest.importorskip(dep)
    at = tmp_path_factory.mktemp("tiny")
    build(at / "model")
    (at / "items.json").write_text(json.dumps(rows()))
    return at


@pytest.fixture()
def run(tiny, tmp_path, monkeypatch, capsys):
    """``run(what, case, *more)`` -> (exit code, what it said); the files are under ``run.out``."""
    shrink(monkeypatch)
    monkeypatch.setitem(R.TRAINING, "optimizer", "adamw")

    def go(what, *more, **case):
        monkeypatch.setenv("VSQ_CASE", json.dumps({k.replace("_", " "): v for k, v in case.items()}))
        code = V.main([what, "--items", str(tiny / "items.json"), "--out", str(go.out), "--scratch", str(tmp_path / "scratch"), "--model", str(tiny / "model"), "--revision", "main",
                       "--device", "cpu", "--worker", str(HERE), "--deadline", str(time.time() + 9000), *map(str, more)])
        said = capsys.readouterr().out
        go.logs = {f.stem: f.read_text() for f in (go.out / "logs").glob("*.log")} if (go.out / "logs").exists() else {}
        return code, said
    go.out, go.items, go.scratch = tmp_path / "out", json.loads((tiny / "items.json").read_text()), tmp_path / "scratch"
    return go


def everything(run, said):
    return said + "".join(f"\n== {k}\n{v[-2500:]}" for k, v in run.logs.items())


def test_only_the_answer_is_trained_and_no_padding_is_seen(tiny):
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny / "model")
    its = sorted(rows()["train"], key=lambda it: len(it["sentence"]))
    data = V.encode(tok, [its[0], its[-1]])
    ids, mask, labels = V.collate(torch, data, tok.pad_token_id, "cpu")
    assert len(data[0][0]) < len(data[1][0]) == ids.shape[1]
    for it, (full, head), i, m, y in zip([its[0], its[-1]], data, ids.tolist(), mask.tolist(), labels.tolist()):
        n = len(full)
        assert i == full + [tok.pad_token_id] * (len(i) - n) and m == [1] * n + [0] * (len(i) - n)
        assert y == [-100] * head + full[head:] + [-100] * (len(i) - n)
        assert tok.decode(full[:head]) == D.prompt(it) and tok.decode(full[head:-1]) == it["meaning"] and full[-1] == tok.eos_token_id


def test_gradients_are_clipped_together_and_the_norm_before_is_told():
    torch = pytest.importorskip("torch")
    a, b = (torch.nn.Parameter(torch.zeros(1)) for _ in range(2))
    a.grad, b.grad = torch.tensor([30.0]), torch.tensor([40.0])
    assert float(V.clip(torch, [a, b])) == pytest.approx(50.0) and (float(a.grad), float(b.grad)) == (pytest.approx(0.6, abs=1e-4), pytest.approx(0.8, abs=1e-4))


def test_an_answer_does_not_depend_on_what_is_read_beside_it(tiny, monkeypatch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(tiny / "model"), AutoModelForCausalLM.from_pretrained(tiny / "model", dtype=torch.float32).eval()
    prompts = [D.prompt(it) for it in rows()["test"]] + ["Moss", "A longer line about Moss"]
    together = V.complete(torch, model, tok, prompts, 12, "cpu")
    alone = [V.complete(torch, model, tok, [p], 12, "cpu")[0] for p in prompts]
    assert together == alone and len(set(together)) > 1
    monkeypatch.setattr(V, "BATCH", 3)
    assert V.complete(torch, model, tok, prompts, 12, "cpu") == together


def test_a_whole_run_of_pairs(run):
    code, said = run("pairs")
    assert code == 0, everything(run, said)
    got = R.from_folders([run.out], run.items["test"])
    assert got["done"] == 2 and got["verdict"] in ("AS GOOD", "NOT DECIDED", "WORSE") and set(got["untrained"]) == {"short", "full"}
    for seed in R.SEEDS:
        plain, fast = (R.read(run.out / f"train-{arm}-{seed}.json") for arm in R.ARMS)
        assert plain["start_sha256"] == fast["start_sha256"] and plain["losses"] != fast["losses"]            # one start, two paths
        assert plain["losses"] == pytest.approx(fast["losses"], abs=0.05) and plain["losses"][-1] < plain["losses"][0]
        assert fast["path"]["kept_passes"] == fast["path"]["layer_passes"] == 3 * R.STEPS and fast["path"]["fused"] == 3 and plain["path"]["fused"] == 0
        assert len(plain["norms"]) == R.STEPS and all(x > 0 for x in plain["norms"] + fast["norms"]) and plain["lr"] == fast["lr"] and len(set(plain["lr"])) > 1
        assert [x["id"] for x in R.read(run.out / f"read-plain-{seed}.json")["rows"]] == [it["id"] for it in run.items["test"]]
    a, b = (R.read(run.out / f"train-plain-{s}.json") for s in R.SEEDS)
    assert a["start_sha256"] != b["start_sha256"] and a["rows_sha256"] != b["rows_sha256"] and a["base_sha256"] == b["base_sha256"]
    names = [line.split()[0] for line in said.splitlines() if " rc=" in line]
    assert names == ["read-untrained", "train-plain-21", "train-fast-21", "read-21", "train-fast-22", "train-plain-22", "read-22"]          # the order turns with each pair
    assert not list(run.scratch.glob("*.pt"))


def test_a_pilot_that_finds_no_gain_says_that_the_task_does_not_serve(run):
    code, said = run("pilot")
    assert code == 0, everything(run, said)
    got = R.read(run.out / "pilot.json")
    assert got["serves"] is False and got["gain"] < R.GAIN and set(got["by_step"]) == {"3", "6"} and got["a_pair_s"] > 390 and "does not serve" in said
    assert len(R.read(run.out / "train-fast-20.json")["losses"]) == 5 and not list(run.out.glob("read-fast*"))                             # five steps, and no score
    assert all(r["id"].startswith("d") for f in run.out.glob("read-*.json") for r in R.read(f)["rows"])                                     # no test item is read


def test_a_slow_machine_ends_the_pilot_after_four_steps(run, monkeypatch):
    monkeypatch.setattr(R, "SLOW_STEP_S", 1e-6)
    code, said = run("pilot")
    assert code == V.SLOW, everything(run, said)
    assert len(R.read(run.out / "slow-plain-20.json")["step_s"]) == 4 and not (run.out / "pilot.json").exists() and not (run.out / "train-plain-20.json").exists()


def test_a_pair_that_does_not_fit_is_not_started_and_there_is_no_verdict(run, monkeypatch):
    real = R.fits
    monkeypatch.setattr(R, "fits", lambda left, spent: real(left, []) and not spent)
    code, said = run("pairs")
    assert code == 12 and "seed 22 is not started" in said, everything(run, said)
    got = R.from_folders([run.out], run.items["test"])
    assert got["verdict"] == "INCOMPLETE" and got["done"] == 1 and "mean" not in got


def test_a_training_that_dies_is_run_once_more_with_its_seed(run):
    code, said = run("pairs", "--seeds", 21, dies_once="plain-21")
    assert code == 0 and "train-plain-21 rc=9" in said and "train-plain-21 rc=0" in said, everything(run, said)


@pytest.mark.parametrize("case, why", [({"no_layers_kept": True}, "no layer was kept"), ({"other_start": "fast-21"}, "differ in start_sha256")])
def test_a_pair_that_is_not_the_plan_s_ends_the_run_before_its_scores(run, case, why):
    code, said = run("pairs", "--seeds", 21, **case)
    assert code == V.REFUSED and why in said, everything(run, said)
    assert not list(run.out.glob("read-plain*")) and not list(run.out.glob("read-fast*"))


if __name__ == "__main__":
    sys.exit(worker(sys.argv[1:]))
