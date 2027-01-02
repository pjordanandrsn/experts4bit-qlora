# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The whole runs' training and scoring scripts (bench/wholeruns/whole_train.py, whole_score.py).

e4b trains, saves and loads for real here, on a tiny saved Qwen3-MoE on the CPU with ``test_moe_keep_attention``'s stand-in for the expert
kernel. Unsloth and Axolotl are not installed: their tests show what we ask of them, not that they do it."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("accelerate")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "wholeruns"))

import test_fullpass_answer as answers  # noqa: E402
import test_fullpass_set as sets  # noqa: E402
import test_moe_keep_attention as kept  # noqa: E402
import whole_clock as C  # noqa: E402
import whole_proof as P  # noqa: E402
import whole_rows as Y  # noqa: E402
import whole_score as Z  # noqa: E402
import whole_sides as W  # noqa: E402
import whole_train as T  # noqa: E402

checkpoint, _env, made, world = kept.checkpoint, kept._env, answers.made, sets.world
START = W.START["e4b"]


def rows(n=24):
    out = []
    for i in range(n):
        ids = [1 + (7 * i + 3 * j) % (kept.VOCAB - 1) for j in range(6 + (i * 5) % 40)]
        out.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * 3 + ids[3:]})
    return out


def proof(version=None):
    """What whole_proof.py writes about the two packages, without asking the index."""
    def prove(package, installed):
        return {"dist": package, "version": version or installed, "wheel": f"{package}.whl", "sha256": "ab" * 32, "files": 106, "record": "RECORD equal"}
    return {p: P.proven(p, lambda package: P.published(package, prove)) for p in P.PACKAGES}


@pytest.fixture()
def tiny(checkpoint, monkeypatch):
    import transformers
    monkeypatch.setattr("bitsandbytes.nn.modules.has_avx512bf16", lambda: False, raising=False)
    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(pad_token_id=0, eos_token_id=0)))
    monkeypatch.setitem(W.MODEL, "e4b", str(checkpoint))
    return str(checkpoint)


# ---- e4b ----------------------------------------------------------------------------------------------------------------------
def test_e4b_trains_every_row_once_and_its_file_loads_again(tiny, tmp_path, capsys):
    settings = {**START, "micro_tokens": 128, "accum": 2}
    model, facts = T.e4b(rows(), settings, 3, tmp_path, model_id=tiny, device="cpu")
    printed = [C.LOSS.search(line.encode()) for line in capsys.readouterr().out.splitlines()]
    assert facts["rows"] == 24 and facts["updates"] == sum(map(bool, printed)) and not facts["packed"]
    file = Path(W.result("e4b", settings, str(tmp_path)))
    assert file.is_file() and any(v.any() for k, v in torch.load(file, weights_only=True).items() if "lora_B" in k)
    again, _ = Z.own({"side": "e4b", "settings": settings, "result": str(file)}, tmp_path, device="cpu")                      # refuses if a value differs
    ids = torch.tensor([rows()[7]["input_ids"]])
    with torch.no_grad():
        assert torch.equal(again(input_ids=ids).logits, model.eval()(input_ids=ids).logits)


def test_the_batches_hold_each_row_once_within_the_budget():
    given = rows(200)
    for budget in (64, 128, 512):
        got = T.micro_batches(given, budget)
        assert sorted(map(id, given)) == sorted(id(r) for b in got for r in b) and all(len(b) == 1 or len(b) * max(len(r["input_ids"]) for r in b) <= budget for b in got)


def test_the_gradient_check_takes_whole_micro_batches_of_short_rows():
    given = [{"input_ids": [1] * n} for n in [600, 512, 100] * 60]
    for micro, accum, each in ((2048, 4, 4), (4096, 2, 8), (8192, 1, 16)):
        got, n = T.check_rows(given, {"micro_tokens": micro, "accum": accum})
        assert n == each and len(got) == 48 and max(len(r["input_ids"]) for r in got) == 512
    with pytest.raises(W.Refused):
        T.check_rows(given[:30], START)


# ---- its gradient check, the real one ------------------------------------------------------------------------------------------
@pytest.fixture()
def checked(tiny, tmp_path, monkeypatch):
    """``whole_train.check`` as the box runs it, over rows of the tiny model. The harness, its loader, its gate and e4b's own switches are the real
    ones. The expert kernel is test_moe_keep_attention's stand-in, and the packages come from an index, so pip has no commit of them."""
    A, _ = T.harness()
    monkeypatch.setattr(A.T, "DEV", "cpu")
    monkeypatch.setattr(A, "installed_commit", lambda package: None)
    monkeypatch.setattr(T, "CHECK_ROW", 16)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    given = [{k: v[:16] for k, v in r.items()} for r in rows(60)]
    return lambda held=None, **settings: T.check(given, {**START, "micro_tokens": 64, "accum": 4, **settings}, tmp_path, held or proof())


def test_the_gradient_check_passes_on_releases_from_the_index(checked, monkeypatch):
    """The gate asks for the commit that a package was installed from. An install from the index has none, so no check could pass, and e4b lost its tuning."""
    got = checked()
    assert got["holds"] and got["against_plain"]["verdict"] == "PASS", got["wrong"]
    assert sorted(got["packages"]) == ["experts4bit-qlora", "grouped-nf4-gemm"] and got["packages"]["experts4bit-qlora"]["sha256"] == "ab" * 32
    assert got["against_plain"]["fused_calls"]["q/k/v"] >= kept.LAYERS * 4                                                 # on a card the full pass asks for one a layer and micro-batch


def test_the_check_takes_no_proof_of_another_release(checked):
    with pytest.raises(W.Refused, match="is not what was proven after the install"):
        checked(proof("0.0.1"))


def test_the_check_names_the_commit_that_was_proven_and_takes_no_other(checked, monkeypatch):
    """On a development box. pip writes the commit down, and the proof has to be of the same one."""
    given = {p: {**v, "commit": "c" * 40} for p, v in proof().items()}
    A, F = T.harness()
    monkeypatch.setattr(T, "harness", lambda: (A, F))
    monkeypatch.setattr(A, "installed_commit", lambda package: "c" * 40)
    got = checked(given)
    assert got["holds"] and {v["commit"] for v in got["packages"].values()} == {"c" * 40}, got["wrong"]
    for other in (proof(), {p: {**v, "commit": "d" * 40} for p, v in given.items()}):
        with pytest.raises(W.Refused, match="is not what was proven after the install"):
            checked(other)


def test_an_index_that_does_not_answer_is_asked_again():
    """It was asked once, on the card, after the gradients."""
    asked, waited = [], []

    def prove(package, version):
        asked.append(package)
        if len(asked) < 3:
            raise OSError("no answer")
        return {"version": version, "wheel": "w", "sha256": "s", "files": 1, "record": "RECORD equal"}
    with pytest.MonkeyPatch.context() as m:
        m.setattr(P, "metadata", SimpleNamespace(version=lambda package: "1"))
        assert P.proven("experts4bit-qlora", lambda p: P.published(p, prove), waited.append) == {"version": "1", "wheel": "w", "sha256": "s", "files": 1} and waited == [5, 15]

        def never(package, version):
            asked.append(package)
            raise P.release_proof.ReleaseProofError("another wheel")
        asked.clear()
        with pytest.raises(P.release_proof.ReleaseProofError):
            P.proven("grouped-nf4-gemm", lambda p: P.published(p, never), waited.append)
    with pytest.raises(P.metadata.PackageNotFoundError):   # and what is not installed at all is not waited for
        P.proven("no-such-package-of-ours", never, lambda s: pytest.fail("it waited"))
    with pytest.raises(P.Another):                         # nor is it asked again what is installed
        P.proven("pytest", lambda p: (_ for _ in ()).throw(P.Another(p)), lambda s: pytest.fail("it waited"))
    assert len(asked) == 5 and len(P.PACKAGES) * sum(P.WAITS) + 60 < W.LIMIT_S["proof"]


# ---- a development box before the release: both packages against git's own record of their commits ------------------------------------
FILES = {"experts4bit-qlora": ("our_package/__init__.py", "our_package/deep/x.py", "our_package/py.typed"), "grouped-nf4-gemm": ("flat.py", "native/__init__.py", "native/k.c")}


@pytest.fixture()
def installed(tmp_path, monkeypatch):
    """Two small repositories with a commit each, and what pip would have installed from them."""
    commits, site = {}, tmp_path / "site"
    for package, files in FILES.items():
        repo, dist = tmp_path / package, site / f"{package.replace('-', '_')}-1.2.dist-info"
        dist.mkdir(parents=True)
        for name in files:
            for where in (repo / ("kernel" if name == "flat.py" else ""), site):
                (where / name).parent.mkdir(parents=True, exist_ok=True)
                (where / name).write_text(f"# {package} {name}\n", encoding="utf-8")
        (repo / "kernel").mkdir(exist_ok=True)
        (repo / "kernel/bench_of_ours.py").write_text("no wheel ships this\n", encoding="utf-8")
        flat = '["flat"]' if "flat.py" in files else "[]"
        (repo / "pyproject.toml").write_text(f'[project]\nname = "{package}"\nversion = "1.2"\n[tool.setuptools]\npy-modules = {flat}\n', encoding="utf-8")
        for args in (("init", "-q"), ("config", "uploadpack.allowFilter", "true"), ("add", "."), ("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x")):
            P.git(repo, *args)
        commits[package] = P.git(repo, "rev-parse", "HEAD").decode().strip()
        (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: 1.2\n", encoding="utf-8")
        (dist / "RECORD").write_text("".join(f"{n},,\n" for n in (*files, f"{dist.name}/METADATA", "../../../bin/tool", "__pycache__/flat.cpython-311.pyc")), encoding="utf-8")
        (dist / "direct_url.json").write_text(json.dumps({"url": "u", "vcs_info": {"vcs": "git", "commit_id": commits[package]}}), encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    held = lambda package: P.at_commit(package, commits[package], lambda p, c: P.recorded(p, c, f"file://{tmp_path}/{{}}"))  # noqa: E731
    return SimpleNamespace(site=site, commits=commits, held=held)


def test_a_development_boxs_packages_are_the_commits_own_files(installed):
    for package in P.PACKAGES:
        got = installed.held(package)
        assert (got["version"], got["commit"], got["from"], got["files"]) == ("1.2", installed.commits[package], "git", 3) and len(got["sha256"]) == 64
    said = installed.site / "grouped_nf4_gemm-1.2.dist-info/direct_url.json"
    said.write_text('{"url": "file:///x.whl", "archive_info": {}}', encoding="utf-8")                                      # a wheel of ours is not the published one
    assert installed.held("grouped-nf4-gemm")["from"] == "a file or an address"
    said.unlink()                                          # later the published package, by the same program
    assert installed.held("grouped-nf4-gemm") == {**got, "from": "the index"}


@pytest.mark.parametrize("name", ["our_package/deep/x.py", "our_package/py.typed", "flat.py", "native/k.c"])
def test_a_changed_installed_file_is_refused(installed, name):
    package = next(p for p, files in FILES.items() if name in files)
    (installed.site / name).write_text("changed after the install\n", encoding="utf-8")
    with pytest.raises(P.Another, match=f"the installed {name} is not the file of {installed.commits[package]}"):
        installed.held(package)


def test_a_file_too_many_a_module_too_few_and_another_commit_are_refused(installed):
    record, said = (installed.site / f"grouped_nf4_gemm-1.2.dist-info/{n}" for n in ("RECORD", "direct_url.json"))
    whole = record.read_text(encoding="utf-8")
    (installed.site / "added.py").write_text("", encoding="utf-8")
    for text, why in ((whole + "added.py,,\n", "the installed added.py is not the file"), (whole.replace("flat.py,,\n", ""), "not installed: kernel/flat.py"),
                      (whole.replace("native/__init__.py,,\n", ""), "not installed: native/__init__.py"), ("", "not installed: any file")):
        record.write_text(text, encoding="utf-8")
        with pytest.raises(P.Another, match=why):
            installed.held("grouped-nf4-gemm")
    record.write_text(whole, encoding="utf-8")
    said.write_text(json.dumps({"vcs_info": {"commit_id": "e" * 40}}), encoding="utf-8")
    with pytest.raises(P.Another, match=f"1.2 from {'e' * 40} is installed"):
        installed.held("grouped-nf4-gemm")


def test_attention_in_16_bits_makes_none_of_the_calls_that_the_check_asks_for(checked):
    assert W.START["e4b"]["attn_4bit"] is True and checked(attn_4bit=False)["against_plain"]["fused_calls"]["q/k/v"] == 0


def test_the_gradient_check_compares_nothing_without_the_releases_identity(checked, monkeypatch):
    monkeypatch.setattr(T, "released", lambda A, proof: (A, {}))
    got = checked()
    assert not got["holds"] and got["against_plain"]["verdict"] == "VOID" and any("not full hashes" in w for w in got["wrong"])


def test_only_distances_count_as_too_far():
    far = "the output of model.layers.0.self_attn is 0.3 away"
    said = {"against_plain": {"too_far": [far]}, "wrong": [f"against the plain loop: {far}"]}
    assert T.only_too_far(said) and not T.only_too_far({**said, "wrong": [*said["wrong"], "47 of 48 expert modules went back to the plain loop"]})
    assert not T.only_too_far({**said, "wrong": []}) and not T.only_too_far({"against_plain": None, "wrong": ["no step"]}) and not T.only_too_far({"against_plain": {}, "wrong": ["against the plain loop: x"]})


def test_the_gradient_check_still_finds_a_wrong_kernel(checked, monkeypatch):
    def wrong(module, h, i, w):
        y = module._e4b_train_ref(h, i, w)
        return y * 1.05 - (y * 0.05).detach()                                                                             # the right output, with a gradient 5% too long
    monkeypatch.setattr(kept.fast, "fused_experts_train_forward", wrong)
    got = checked()
    assert not got["holds"] and got["against_plain"]["verdict"] == "DIFFER"


# ---- Unsloth ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def seen(monkeypatch):
    s = SimpleNamespace(load=None, peft=None, args=None, data=None, saved=None)

    class Config:
        __dataclass_fields__ = {}

        def __init__(self, **k):
            s.args = self
            self.__dict__.update({"packing": True, "optim": "x", **k})

    class Trainer:
        def __init__(self, model, processing_class, train_dataset, args):
            s.data, self.args, self.train_dataset, self.state = train_dataset, args, range(5), SimpleNamespace(global_step=2)

        def train(self):
            print({"loss": "1.5"})
    model = SimpleNamespace(save_pretrained=lambda out: setattr(s, "saved", out))
    fast = SimpleNamespace(from_pretrained=lambda name, **k: (setattr(s, "load", (name, k)), (model, "tok"))[1], get_peft_model=lambda m, **k: (setattr(s, "peft", k), m)[1])
    monkeypatch.setitem(sys.modules, "unsloth", types.SimpleNamespace(FastLanguageModel=fast))
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(Dataset=SimpleNamespace(from_dict=lambda d: d)))
    monkeypatch.setitem(sys.modules, "trl", types.SimpleNamespace(SFTConfig=Config, SFTTrainer=Trainer))
    monkeypatch.setattr(T.dataclasses, "fields", lambda c: [])
    return s


def test_unsloth_keeps_its_defaults_and_trains_the_answers_alone(seen, tmp_path):
    _, facts = T.unsloth(rows(), W.START["unsloth"], 5, tmp_path)
    asked = vars(seen.args)
    assert seen.load == ("Qwen/Qwen3-30B-A3B", {"max_seq_length": 2048, "load_in_4bit": True}) and seen.peft["r"] == 16 and seen.peft["lora_alpha"] == 32
    assert "router_aux_loss_coef" not in asked and asked["packing"] is True and asked["warmup_steps"] == 0.1 and asked["seed"] == 5        # the stand-in's own packing
    assert (asked["per_device_train_batch_size"], asked["gradient_accumulation_steps"], asked["num_train_epochs"]) == (2, 8, 1)
    assert seen.data["completion_mask"][0] == [0, 0, 0] + [1] * (len(rows()[0]["input_ids"]) - 3) and seen.saved == str(tmp_path)
    assert facts["packed"] and facts["updates"] == 2 and facts["rows"] == 5


def test_unsloths_changes_reach_its_trainer(seen, tmp_path):
    T.unsloth(rows(), {**W.START["unsloth"], "packing": False, "router_aux": 0.0, "model": "unsloth/x"}, 5, tmp_path)
    assert vars(seen.args)["packing"] is False and vars(seen.args)["router_aux_loss_coef"] == 0.0 and seen.load[0] == "unsloth/x"


def test_a_run_without_the_common_form_still_stands(monkeypatch, tmp_path):
    (tmp_path / "rows").write_text("".join(json.dumps(r) + "\n" for r in rows(2)))

    def fails(*a):
        raise RuntimeError("no")
    monkeypatch.setattr(T, "e4b", lambda *a: ("model", {"updates": 1}))
    monkeypatch.setattr(T, "common_form", fails)
    assert T.main(["e4b", "--rows", str(tmp_path / "rows"), "--settings", json.dumps(START), "--out", str(tmp_path / "o")]) == 0
    assert json.loads((tmp_path / "o" / "facts.json").read_text())["no_common_form"] == "RuntimeError: no"


def test_the_counts_are_on_disk_before_what_is_ours_begins(monkeypatch, tmp_path):
    """They came after the export and the digest of every base weight. Cut off there by our own limit, the box was to be rented again."""
    (tmp_path / "rows").write_text("".join(json.dumps(r) + "\n" for r in rows(2)))

    def cut_off(*a):
        assert json.loads((tmp_path / "o" / "facts.json").read_text()).items() >= {"rows": 2, "updates": 1}.items()      # and the threads, where torch is loaded
        raise SystemExit("killed")
    monkeypatch.setattr(T, "unsloth", lambda *a: ("model", {"rows": 2, "updates": 1}))
    monkeypatch.setattr(T, "common_form", cut_off)
    args = ["unsloth", "--rows", str(tmp_path / "rows"), "--settings", json.dumps(W.START["unsloth"]), "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit, match="killed"):
        T.main(args)
    assert json.loads((tmp_path / "o" / "facts.json").read_text())["rows"] == 2
    monkeypatch.setenv(W.NOT_SCORED, "1")                  # a trial that nobody scores has nothing of ours to wait for
    assert T.main(args) == 0


# ---- the score ------------------------------------------------------------------------------------------------------------------------
def test_axolotl_is_scored_on_what_it_delivered():
    c = W.axolotl_config(W.START["axolotl"], rows="r", out="o", seed=1)
    merged = Z.axolotl_scoring(c, {"settings": W.START["axolotl"], "result": "o/merged"})
    assert merged["base_model"] == "o/merged" and not [k for k in merged if k == "adapter" or k.startswith("lora_")] and "nvfp4_merge_aware" not in merged and merged["datasets"] == c["datasets"]
    scatter = {**W.START["axolotl"], "kernel": "scattermoe"}
    adapter = Z.axolotl_scoring(W.axolotl_config(scatter, rows="r", out="o", seed=1), {"settings": scatter, "result": "o/adapter_model.safetensors"})
    assert adapter["base_model"] == W.MODEL["axolotl"] and adapter["lora_model_dir"] == "o" and adapter["adapter"] == "lora"


def test_development_answers_the_first_items_and_the_test_all(made, monkeypatch):  # noqa: F811
    from bench.fullpass import fullpass_answer as F
    monkeypatch.setattr(Z, "DEV_ANSWERS", 40)
    monkeypatch.setattr(F, "losses", lambda torch, model, rows, device: {"loss": 0.5, "rows": rows})
    given = {**made.rows, "development": made.rows["calibration"], "development_rows": ["dev"]}
    got = Z.score(torch, answers.Scripted(made.says()), answers.Tok(), given, made.doc, "development", "e4b", "cpu")
    assert got["right"] == got["parsed"] == 40 and got["loss"]["rows"] == ["dev"] and "chat" not in got
    prose = answers.Scripted({k: "I can't do that." for k in made.says()})
    got = Z.score(torch, prose, answers.Tok(), given, made.doc, "development", "e4b", "cpu")
    assert got["right"] == got["parsed"] == 0              # an answer that is no call at all, apart from one that is a wrong call
    alone = Z.score(torch, answers.Scripted({}), answers.Tok(), given, made.doc, "loss", "untrained", "cpu")
    assert alone == {"who": "untrained", "loss": {"loss": 0.5, "rows": ["dev"]}, "right": None, "parsed": None}              # not one answer
    given["development_rows"] = list(range(20))            # the look at the first trained model: eight items, and the loss on the same eight
    got = Z.score(torch, answers.Scripted(made.says()), answers.Tok(), given, made.doc, "few", "e4b", "cpu")
    assert got["right"] == Z.FEW == len(got["loss"]["rows"]) == 8
    got = Z.score(torch, answers.Scripted({**made.says(), **made.says("chat")}), answers.Tok(), given, made.doc, "held", "untrained", "cpu", chat=True)
    assert got["right"] == got["chat"]["right"] == got["parsed"] == got["chat"]["parsed"] == 70


class Slow:
    """Every batch runs to the cap, at a tenth of a second a step on a clock that only this model moves."""
    training = False

    def __init__(self, monkeypatch):
        self.now = 0.0
        monkeypatch.setattr(Z.time, "monotonic", lambda: self.now)

    def __call__(self, x):
        self.now += 0.5
        return x

    def generate(self, input_ids, **k):
        self.now += 0.1 * 320
        return torch.zeros(input_ids.shape[0], input_ids.shape[1] + 320)


def test_the_log_says_how_far_a_score_is_and_an_untrained_one_stops_that_cannot_end(monkeypatch, capsys):
    """One ran into its limit without a line, and nobody knew how far it had come."""
    prompts, most = torch.zeros(32, 9), dict(rows=230, batches=13, cap=320)
    slow = Slow(monkeypatch)
    told = Z.Told(slow, **most, left=lambda: 385.0 - slow.now, stop=True)
    assert [told(i) for i in range(230)][-1] == 229 and not told.training
    assert told.lost_s == 115.0
    slow.now = 0.0
    with pytest.raises(SystemExit) as e:                   # the other 12 batches take 384 s, and 353 are left
        told.generate(input_ids=prompts)
    said = capsys.readouterr().out.splitlines()
    assert e.value.code == W.TOO_LONG and said == ["loss 100 of 230 after 50 s", "loss 200 of 230 after 100 s", "loss 230 of 230 after 115 s", "batch 1 of 13: 32 answers, 320 steps in 32.0 s, 0.100 s a step",
                                                 "forecast: the other 12 batches take 384 s if every one runs to the cap, and 353 s are left"]
    for left, stop in ((385.0, False), (420.0, True), (None, True)):                       # a trained model's answers end sooner, so it goes on
        slow.now = 0.0
        told = Z.Told(slow, **most, left=lambda left=left: left and left - slow.now, stop=stop)
        assert [told.generate(input_ids=prompts).shape[1] for _ in range(2)] == [329, 329]
        told(0)
        assert told.whole() == pytest.approx(800 * 0.5 + 13 * 320 * 0.1)
    assert sum(line.startswith("forecast") for line in capsys.readouterr().out.splitlines()) == 2


def test_the_threads_of_what_nobody_times_are_the_containers(tmp_path, monkeypatch):
    monkeypatch.setattr(W.os, "cpu_count", lambda: 256)
    assert W.processors(tmp_path) == 256
    for text, n in (("3072000 100000", 30), ("max 100000", 256), ("50000 100000", 1), ("", 256)):
        (tmp_path / "cpu.max").write_text(text + "\n", encoding="ascii")
        assert W.processors(tmp_path) == n
    (tmp_path / "cpu.max").unlink()
    (tmp_path / "cpu").mkdir()
    for quota, n in (("800000", 8), ("-1", 256)):
        (tmp_path / "cpu/cpu.cfs_quota_us").write_text(quota + "\n", encoding="ascii")
        (tmp_path / "cpu/cpu.cfs_period_us").write_text("100000\n", encoding="ascii")
        assert W.processors(tmp_path) == n
    assert W.threads() == {"OMP_NUM_THREADS": str(W.processors())}


def test_the_rows_and_items_are_the_frozen_ones(world, tmp_path):
    doc = sets.freeze(world)[0]
    given, items = Y.make(world.folder, world.tok, world.tk, doc=doc, frozen=world.frozen)
    from bench.fullpass import fullpass_set as F
    development = F.load(world.folder, world.frozen)[1]["test"]
    assert len(items["development"]) == len(items["development_rows"]) == len(development) and {p["id"] for p in items["held"] + items["development"]} <= set(items["items"])
    Y.write(given, items, tmp_path / "w")
    assert [len((tmp_path / "w" / f"rows-{n}.jsonl").read_text().splitlines()) for n in (480, 1000, 3000)] == [min(len(given), n) for n in (480, 1000, 3000)]
    assert all(set(r) == {"input_ids", "attention_mask", "labels"} for r in given)
