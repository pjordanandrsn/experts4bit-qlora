"""bench/fullpass/fullpass_answer.py on CPU: a stand-in that writes scripted answers, and the tiny e4b layout of TC1's self-test.

What this shows: which prompts the model really got, what each pass records, that an adapter goes in whole and unrounded, and that switching
adapters leaves nothing of the one before. What it cannot show: a real decoder, either library on a card, or how long an answer takes.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import test_tc1_trainer_arm as arm_tests  # noqa: E402
from test_tc1_trainer_arm import R  # noqa: E402, F401  (the arm, on a private copy that is set to CPU)

from bench.fullpass import fullpass_answer as W  # noqa: E402
from bench.fullpass import fullpass_set as F  # noqa: E402

PAD, END = 0, 1


class Tok:
    """One token a letter. ``convert_tokens_to_ids`` and the rest are what SAPI's decoder asks of a tokenizer."""
    pad_token_id, eos_token_id = PAD, END

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(c) for c in text]}

    def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        before, after = F.FORMS["chat"]
        return before + turns[0]["content"] + after

    def get_vocab(self):
        return {}

    def convert_tokens_to_ids(self, names):
        return []

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i > 1)

    def batch_decode(self, rows, skip_special_tokens=True):
        return [self.decode(r.tolist()) for r in rows]


class Scripted(torch.nn.Module):
    """Answers each prompt from ``says`` (prompt text to answer), one letter a step, until every row is done."""

    def __init__(self, says):
        super().__init__()
        self.says, self.seen, self.modes = says, [], []

    def generate(self, input_ids, attention_mask, max_new_tokens, stopping_criteria, **kw):
        self.modes.append(self.training)
        texts = [Tok().decode(r[m.bool()].tolist()) for r, m in zip(input_ids, attention_mask, strict=True)]
        self.seen.append(texts)
        out, done = input_ids, torch.zeros(len(texts), dtype=torch.bool)
        for step in range(max_new_tokens):
            nxt = [ord(self.says[t][step]) if step < len(self.says[t]) else END for t in texts]
            nxt = torch.where(done, torch.tensor(PAD), torch.tensor(nxt))
            out = torch.cat([out, nxt[:, None]], 1)
            done |= (nxt == END) | stopping_criteria(out, None)
            if done.all():
                break
        return out


def item(i, wide=0):
    return {"task": "api", "id": f"i{i}", "tools": '[{"name": "f"}]', "question": f"Call f with {i}." + "x" * wide, "reference": f"[f(x={i})]"}


@pytest.fixture()
def made():
    held, val = [item(i, (i * 7) % 5) for i in range(70)], [item(i, i % 3) for i in range(100, 164)]
    tok = Tok()

    def prompts(form, items):
        return [{"id": it["id"], "input_ids": tok(F.prompt(form, it))["input_ids"]} for it in items]
    rows = {"held": prompts("raw", held), "calibration": prompts("raw", val), "untrained_also": prompts("chat", held), "items": {it["id"]: it for it in held + val}}
    doc = {"template": {"form": "raw"}}
    for part in ("held", "calibration", "untrained_also"):
        doc[part] = {"ids": [p["id"] for p in rows[part]], "prompts_sha256": F.digest([p["input_ids"] for p in rows[part]]), "batches_sha256": F.digest(F.batches(rows[part]))}
    doc["held"]["groups"] = list(range(70))
    doc["untrained_also"] = {"form": "chat", **{k: v for k, v in doc["untrained_also"].items() if k != "ids"}}
    return SimpleNamespace(rows=rows, doc=doc, says=lambda form="raw", wrong=(): {F.prompt(form, it): "[f(x=0)]!" if it["id"] in wrong else it["reference"] + " and more"
                                                                                  for it in rows["items"].values()})


def one(made, part="held", model=None, **k):
    form = "chat" if part == "untrained_also" else "raw"
    return W.one_pass(torch, model or Scripted(made.says(form)), Tok(), made.rows, made.doc, part, "e4b", device="cpu", **k)


# ---- one pass -------------------------------------------------------------------------------------------------------------
def test_a_pass_holds_every_answer_in_the_frozen_order_and_batches(made):
    model = Scripted(made.says(wrong=("i3", "i60")))
    got = one(made, model=model)
    assert [r["id"] for r in got["rows"]] == made.doc["held"]["ids"] and sum(r["ok"] for r in got["rows"]) == 68
    assert [r["id"] for r in got["rows"] if not r["ok"]] == ["i3", "i60"] and got["rows"][3]["text"] == "[f(x=0)]"
    assert (got["part"], got["form"], got["who"], got["batch"], got["cap"]) == ("held", "raw", "e4b", 32, 320)
    assert got["prompts_sha256"] == made.doc["held"]["prompts_sha256"] and got["batches_sha256"] == made.doc["held"]["batches_sha256"]
    assert [len(b) for b in model.seen] == [32, 32, 6] and model.modes == [False] * 3 and got["steps"] == sum(got["steps_per_batch"]) and len(got["steps_per_batch"]) == 3
    assert len(got["batch_s"]) == 3 and got["wall_s"] >= sum(got["batch_s"])
    json.dumps(got)


def test_the_answer_stops_at_the_first_complete_list_of_calls(made):
    assert {r["text"] for r in one(made)["rows"]} == {made.rows["items"][i]["reference"] for i in made.doc["held"]["ids"]}


def test_the_chat_form_is_another_part_with_its_own_prompts(made):
    got = one(made, "untrained_also")
    assert got["form"] == "chat" and got["prompts_sha256"] == made.doc["untrained_also"]["prompts_sha256"] != made.doc["held"]["prompts_sha256"]
    assert sum(r["ok"] for r in got["rows"]) == 70 and got["batches_sha256"] == made.doc["untrained_also"]["batches_sha256"]


def test_the_rows_of_the_loader_test_are_the_first_32_calibration_rows(made):
    whole, small = one(made, "calibration", first=32), one(made, "calibration", first=32, batch=8)
    assert [r["id"] for r in whole["rows"]] == [f"i{i}" for i in range(100, 132)] == [r["id"] for r in small["rows"]]
    assert len(whole["steps_per_batch"]) == 1 and len(small["steps_per_batch"]) == 4 and small["batch"] == 8
    assert whole["prompts_sha256"] == small["prompts_sha256"] == F.digest([p["input_ids"] for p in made.rows["calibration"][:32]])


def test_other_prompts_than_the_frozen_ones_are_refused(made):
    changed = copy.deepcopy(made)
    changed.rows["held"][5]["input_ids"][0] += 1                                             # the file says one thing and the tokenizer another
    with pytest.raises(F.Refused, match="other prompts"):
        one(changed, model=Scripted(made.says()))
    changed = copy.deepcopy(made)
    changed.doc["held"]["prompts_sha256"] = "x"
    with pytest.raises(F.Refused, match="other prompts"):
        one(changed, model=Scripted(made.says()))
    changed = copy.deepcopy(made)
    changed.doc["held"]["batches_sha256"] = "x"
    with pytest.raises(F.Refused, match="batches"):
        one(changed, model=Scripted(made.says()))


def test_the_scorer_reads_a_pass_as_it_is_handed_over(made):
    doc = made.doc
    ours, theirs = one(made, model=Scripted(made.says(wrong=("i1",))), adapter="sha-1"), one(made, adapter="sha-2")
    raw, chat = one(made, model=Scripted(made.says(wrong=[f"i{i}" for i in range(60)]))), one(made, "untrained_also")
    sides = {"e4b": "sha-1", "unsloth": "sha-2"}
    got = F.reading(ours, theirs, raw, chat, doc, sides)
    assert (got["sides"]["only_e4b"], got["sides"]["only_unsloth"]) == (0, 1) and got["not_behind"] == {"e4b": True, "unsloth": True}
    for wrong, why in (((ours, theirs, chat, raw), "not a pass"), ((theirs, ours, raw, chat), "another adapter")):
        with pytest.raises(F.Refused, match=why):
            F.reading(*wrong, doc, sides)


# ---- the time left -------------------------------------------------------------------------------------------------------------
def test_a_pass_that_would_not_fit_is_not_started(made):
    first = one(made, first=32)
    assert W.seconds_per_step([first]) == pytest.approx(first["batch_s"][0] / first["steps_per_batch"][0])
    assert W.seconds_per_step([{"batch_s": [2.0, 9.0], "steps_per_batch": [2, 3]}, {"batch_s": [4.0], "steps_per_batch": [2]}]) == 3.0     # the slowest batch counts
    assert W.worst(821, 0.2) == 26 * 320 * 0.2 and W.worst(32, 0.1, batch=8) == 4 * 320 * 0.1
    assert W.fits(821, 0.2, left=26 * 320 * 0.2 + 1) and not W.fits(821, 0.2, left=26 * 320 * 0.2 - 1)


# ---- the adapter -----------------------------------------------------------------------------------------------------------
def tiny(R, tmp_path, side):  # noqa: F811
    model, _ = arm_tests.loader(R, side)(arm_tests.args_for(R, tmp_path, side))
    real = model.forward
    model.forward = lambda input_ids, labels=None, **k: real(input_ids, labels=input_ids if labels is None else labels, **k)      # the stand-in wants labels
    return model


def filled(R, model, seed):  # noqa: F811
    g = torch.Generator().manual_seed(seed)
    for n, p in model.named_parameters():
        if "lora" in n:
            p.data = torch.randn(p.shape, generator=g).to(p.dtype)
    return model


def common(R, tmp_path, side, seed):  # noqa: F811
    from bench.hp1 import hp1_lib as H
    model = filled(R, tiny(R, tmp_path, side), seed)
    path = tmp_path / f"{side}-{seed}.safetensors"
    H.export_canonical(model, R.T.lora_slots(model, R.T.hidden_size_of(model)[0])[0], str(path), {"framework": side})
    return path


@pytest.mark.parametrize("side", ["e4b", "unsloth"])
def test_either_sides_adapter_goes_in_whole_and_in_fp32(R, tmp_path, side):  # noqa: F811
    path, again = common(R, tmp_path, side, 5), tmp_path / "again.safetensors"
    model = tiny(R, tmp_path, "e4b")
    got = W.put(R.T, model, path)
    assert got["types"] == ["torch.float32"] and got["n_slots"] == len(R.T.lora_slots(model, R.T.hidden_size_of(model)[0])[0]) and len(got["sha256"]) == 64
    from safetensors.torch import load_file

    from bench.hp1 import hp1_lib as H
    H.export_canonical(model, R.T.lora_slots(model, R.T.hidden_size_of(model)[0])[0], str(again), {})
    a, b = load_file(path), load_file(again)
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_a_switch_leaves_nothing_of_the_adapter_before(R, tmp_path):  # noqa: F811
    one_, two = common(R, tmp_path, "e4b", 5), common(R, tmp_path, "unsloth", 6)
    x = torch.tensor([[3, 4, 5, 6]])

    def out(model):
        model.eval()
        with torch.no_grad():
            return model(x).logits.clone()
    model, alone = tiny(R, tmp_path, "e4b"), tiny(R, tmp_path, "e4b")
    W.fp32(alone)
    bare = out(alone)
    W.put(R.T, alone, two)
    W.put(R.T, model, one_)
    first = out(model)
    W.put(R.T, model, two)
    assert torch.equal(out(model), out(alone)) and not torch.equal(first, out(alone))
    W.clear(R.T, model)
    assert torch.equal(out(model), bare)


def test_a_switch_forgets_that_the_adapter_was_zero(R, tmp_path):  # noqa: F811
    """e4b remembers that an adapter is zero and then answers with the base alone. Copying values in does not clear that; ``train()`` does."""
    model, path = tiny(R, tmp_path, "e4b"), common(R, tmp_path, "e4b", 5)
    asked = []
    for m in model.modules():
        m.register_forward_pre_hook(lambda *a: None)
    real = type(model).train
    model.train = lambda mode=True: asked.append(mode) or real(model, mode)
    W.put(R.T, model, path)
    W.clear(R.T, model)
    assert asked == [True, False] * 2 and not model.training


def test_an_adapter_that_does_not_fit_is_refused(R, tmp_path):  # noqa: F811
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    path = common(R, tmp_path, "e4b", 5)
    with safe_open(path, "pt") as f:
        meta = f.metadata()
    whole = load_file(path)
    key = sorted(whole)[0]
    for name, bad, md, why in (("less", {k: v for k, v in whole.items() if k != key}, meta, "missing"), ("more", {**whole, "9.q.A": whole[key].clone()}, meta, "no place"),
                               ("shape", {**whole, key: whole[key][..., :1].clone()}, meta, "shape"),
                               ("scale", whole, {**meta, "scalings": json.dumps({k: 7.0 for k in json.loads(meta["scalings"])})}, "scaling")):
        save_file(bad, tmp_path / name, metadata=md)
        with pytest.raises(F.Refused, match=why):
            W.put(R.T, tiny(R, tmp_path, "e4b"), tmp_path / name)


# ---- the loss on the calibration rows ---------------------------------------------------------------------------------------
def test_the_loss_is_over_the_answers_tokens_alone(R, tmp_path):  # noqa: F811
    model = filled(R, tiny(R, tmp_path, "e4b"), 3)
    rows = [{"id": "a", "input_ids": [3, 4, 5, 6, 7], "labels": [-100, -100, 5, 6, 7]}, {"id": "b", "input_ids": [9, 8, 7], "labels": [-100, -100, 7]}]
    got = W.losses(torch, model, rows, "cpu")
    with torch.no_grad():
        want = [torch.nn.functional.cross_entropy(model(torch.tensor([r["input_ids"]])).logits[0, :-1].float(), torch.tensor(r["labels"][1:]), reduction="none", ignore_index=-100).sum().item()
                for r in rows]
    assert got["trained"] == [3, 1] and got["per_row"] == pytest.approx([want[0] / 3, want[1]], abs=1e-5) and got["loss"] == pytest.approx(sum(want) / 4, abs=1e-5)


# ---- the rule for each library's own loader ------------------------------------------------------------------------------------
def scored(bits):
    return {"prompts_sha256": "p", "rows": [{"id": f"c{i}", "ok": b} for i, b in enumerate(bits)]}


def flip(bits, *at):
    return [1 - b if i in at else b for i, b in enumerate(bits)]


def test_the_loader_rule_counts_changed_scores_and_names_the_shared_ones():
    base = [1, 0] * 16
    got = W.loader_rule(scored(base), scored(flip(base, 3)), scored(flip(base, 3, 4, 5, 6)))
    assert (got["a"], got["b"], got["passes"]) == (["c3"], ["c3", "c4", "c5", "c6"], True) and got["both"] == ["c3"]
    assert not W.loader_rule(scored(base), scored(flip(base, 3)), scored(flip(base, 3, 4, 5, 6, 7)))["passes"]
    for own, count in ((base, 4), (flip(base, 0), 4), (flip(base, 0, 1, 2, 3), 4)):          # a program that disagrees with itself passes nobody
        assert not W.loader_rule(scored(base), scored(flip(base, 0, 1, 2, 3)), scored(own))["passes"], count
    assert "its own" in W.loader_rule(scored(base), scored(flip(base, 0, 1, 2, 3)), scored(base))["why"] and W.loader_rule(scored(base), scored(flip(base, 0, 1, 2)), scored(base))["passes"]
    assert W.loader_rule(scored(base), scored(base), scored(flip(base, 0, 1, 2)))["passes"] and not W.loader_rule(scored(base), scored(base), scored(flip(base, 0, 1, 2, 3)))["passes"]


@pytest.mark.parametrize("own", [None, {"prompts_sha256": "p", "rows": []}, {"prompts_sha256": "other", "rows": scored([1, 0] * 16)["rows"]}, scored([1] * 31)])
def test_a_loader_test_without_all_32_answers_does_not_pass(own):
    base = scored([1, 0] * 16)
    got = W.loader_rule(base, base, own)
    assert got["passes"] is False and got["b"] is None and got["why"]


# ---- the processes -------------------------------------------------------------------------------------------------------------
class Bench:
    """The stages with a stand-in for each library: which passes ran, in which order, with which adapter, and what was written."""

    def __init__(self, monkeypatch, made, tmp_path, left=1e9, own_fails=()):
        self.made, self.out, self.model, self.on = made, tmp_path / "answers", Scripted({**made.says(), **made.says("chat")}), None
        self.log = []
        monkeypatch.setattr(W, "load_common", lambda A, doc, out: (self.model, SimpleNamespace(DEV="cpu"), {"digest": "base"}))
        monkeypatch.setattr(W, "load_own", self.own)
        monkeypatch.setattr(W, "put", self.put)
        monkeypatch.setattr(W, "clear", lambda T, model: self.log.append("clear"))
        monkeypatch.setattr(W, "losses", lambda torch, model, rows, device: self.log.append(f"loss {len(rows)}") or {"loss": 1.0, "per_row": [], "trained": []})
        real = W.one_pass
        monkeypatch.setattr(W, "one_pass", lambda *a, **k: self.log.append(f"{a[6]} {a[5]} {k.get('batch', 32)}") or real(*a, **k))
        self.own_fails, self.left = own_fails, left

    def own(self, A, doc, out, library, adapters):
        if library in self.own_fails:
            raise RuntimeError("no such adapter")
        return self.model, SimpleNamespace(DEV="cpu"), {"differs": None}

    def put(self, T, model, path):
        self.log.append(f"put {path.parent.name}")
        return {"sha256": f"sha-{path.parent.name}", "n_slots": 1, "types": ["torch.float32"], "meta": {}}

    def go(self, what, library=None, rest=0.0):
        import time
        self.out.mkdir(exist_ok=True)
        rows = [F.encode(SimpleNamespace(encode=lambda t, **k: SimpleNamespace(ids=[ord(c) for c in t])), "raw", self.made.rows["items"][p["id"]]) for p in self.made.rows["calibration"]]
        return W.run(torch, None, Tok(), self.made.rows, rows, self.made.doc, what, library, adapters=self.out.parent / "adapters", out=self.out, deadline=time.monotonic() + self.left, rest=rest)

    def files(self):
        return sorted(p.stem for p in self.out.glob("*.json"))

    def read(self, name):
        return json.loads((self.out / f"{name}.json").read_text())


def test_the_first_batch_is_timed_and_its_answers_are_thrown_away(monkeypatch, made, tmp_path):
    b = Bench(monkeypatch, made, tmp_path)
    b.go("first")
    got = b.read("first")
    assert b.log == ["clear", "untrained held 32"] and got["steps"] > 0 and got["step_s"] > 0 and got["base"] == {"digest": "base"}
    frozen = F.batches(made.rows["held"])[0]                                                  # the longest prompts, and not the first 32 items
    assert got["batch"] == frozen != [f"i{i}" for i in range(32)] and b.model.seen == [[F.prompt("raw", made.rows["items"][i]) for i in frozen]]
    assert "rows" not in got and "text" not in json.dumps(got) and "right" not in got


def test_the_box_is_told_when_the_rest_would_not_fit(monkeypatch, made, tmp_path):
    b = Bench(monkeypatch, made, tmp_path)
    monkeypatch.setattr(W, "seconds_per_step", lambda passes: 1.0)
    passes = (2 * (1 + 4 + 3) + 2 * 3) * 320                                                  # 70 items are three batches here
    assert W.everything(made.rows, 1.0) == passes
    for left, fits in ((passes + 1100, True), (passes + 900, False)):
        b.left = left
        assert b.go("first", rest=1000.0) is fits and b.read("first")["fits"] is fits and b.read("first")["need_s"] == {"passes": passes, "rest": 1000.0}


def test_the_common_program_answers_in_the_registered_order(monkeypatch, made, tmp_path):
    b = Bench(monkeypatch, made, tmp_path)
    b.go("first")
    b.log.clear()
    b.go("all")
    side = ["put {0}", "{0} calibration 32", "{0} calibration 8", "loss 64", "{0} held 32"]
    assert b.log == [x.format(s) for s in ("e4b", "unsloth") for x in side] + ["clear", "untrained held 32", "untrained untrained_also 32"]
    assert b.files() == sorted(["first", "common", "e4b-calibration-32", "e4b-calibration-8", "e4b-held", "unsloth-calibration-32", "unsloth-calibration-8", "unsloth-held",
                                "untrained-held", "untrained-untrained_also"])
    assert b.read("e4b-held")["adapter"] == "sha-e4b" and b.read("unsloth-calibration-8")["adapter"] == "sha-unsloth" and b.read("untrained-held")["adapter"] is None
    common = b.read("common")
    assert common["base"] == {"digest": "base"} and common["stopped"] is None and set(common["sides"]) == {"e4b", "unsloth"} and common["sides"]["e4b"]["loss"]["loss"] == 1.0
    sides = {n: common["sides"][n]["adapter"]["sha256"] for n in ("e4b", "unsloth")}
    assert F.reading(b.read("e4b-held"), b.read("unsloth-held"), b.read("untrained-held"), b.read("untrained-untrained_also"), made.doc, sides)["within_bar"]


def test_it_stops_before_a_pass_that_would_not_fit_and_says_which(monkeypatch, made, tmp_path):
    b = Bench(monkeypatch, made, tmp_path)
    b.go("first")
    monkeypatch.setattr(W, "seconds_per_step", lambda passes: 1.0 if len(passes) < 3 else 2.0)     # the box gets slower than its first batch said
    b.left, b.log = W.worst(70, 2.0) - 1, []                                                 # enough for the calibration rows, not for the test items
    b.go("all")
    assert b.log == ["put e4b", "e4b calibration 32", "e4b calibration 8", "loss 64"] and b.read("common")["stopped"] == "e4b held"
    assert "e4b-held" not in b.files()


@pytest.mark.parametrize("library", ["e4b", "unsloth"])
def test_a_library_answers_the_32_rows_with_its_own_loader(monkeypatch, made, tmp_path, library):
    b = Bench(monkeypatch, made, tmp_path)
    b.go("own", library)
    got = b.read(f"own-{library}")
    assert b.log == [f"{library} calibration 32", "loss 64"] and [r["id"] for r in got["pass"]["rows"]] == [f"i{i}" for i in range(100, 132)]
    assert got["loaded"] == {"differs": None} and got["error"] is None and got["seconds"] >= got["pass"]["wall_s"]


class Alarm(BaseException):
    """The box's alarm ends a process where it stands."""


def test_the_answers_are_on_disk_before_a_loss_that_decides_nothing(monkeypatch, made, tmp_path):
    b = Bench(monkeypatch, made, tmp_path)

    def fails(torch, model, rows, device):
        raise RuntimeError("out of memory")

    def alarm(torch, model, rows, device):
        raise Alarm
    monkeypatch.setattr(W, "losses", fails)
    b.go("own", "unsloth")
    got = b.read("own-unsloth")
    assert len(got["pass"]["rows"]) == 32 and got["error"] is None and got["loss"] == {"loss": None, "error": "RuntimeError: out of memory"}
    b.go("first")
    b.go("all")
    assert b.read("common")["stopped"] is None and "untrained-untrained_also" in b.files() and "out of memory" in b.read("common")["sides"]["e4b"]["loss"]["error"]
    monkeypatch.setattr(W, "losses", alarm)
    for f in b.out.glob("*.json"):
        if f.stem != "first":
            f.unlink()
    for what in (("own", "unsloth"), ("all",)):
        with pytest.raises(Alarm):
            b.go(*what)
    assert len(b.read("own-unsloth")["pass"]["rows"]) == 32 and b.read("own-unsloth")["loss"] is None and b.read("own-unsloth")["seconds"] > 0
    assert b.read("common")["stopped"] == "e4b calibration" and "e4b-calibration-8" in b.files() and b.read("common")["sides"]["e4b"]["adapter"]["sha256"] == "sha-e4b" and not list(b.out.glob("*.new"))


def test_a_process_that_is_stopped_leaves_the_name_of_the_pass_it_was_in(monkeypatch, made, tmp_path):
    b = Bench(monkeypatch, made, tmp_path)
    b.go("first")
    real = W.one_pass

    def alarm(*a, **k):
        if (a[6], a[5]) == ("unsloth", "held"):
            raise Alarm
        return real(*a, **k)
    monkeypatch.setattr(W, "one_pass", alarm)
    with pytest.raises(Alarm):
        b.go("all")
    assert b.read("common")["stopped"] == "unsloth held" and set(b.read("common")["sides"]) == {"e4b", "unsloth"} and "e4b-held" in b.files()


def test_the_loaders_clock_stops_at_its_answers(monkeypatch, made, tmp_path):
    b, now = Bench(monkeypatch, made, tmp_path), [0.0]
    monkeypatch.setattr(W.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(W, "losses", lambda *a: now.__setitem__(0, now[0] + 1000) or {"loss": 1.0})
    monkeypatch.setattr(W, "load_own", lambda *a: now.__setitem__(0, now[0] + 7) or b.own(*a))
    W.run(torch, None, Tok(), made.rows, [], made.doc, "own", "e4b", adapters=tmp_path, out=b.out.mkdir() or b.out, deadline=1e9)
    assert b.read("own-e4b")["seconds"] == 7.0 and b.read("own-e4b")["loss"] == {"loss": 1.0}


def test_a_library_that_does_not_load_leaves_a_receipt(monkeypatch, made, tmp_path):
    b = Bench(monkeypatch, made, tmp_path, own_fails=("unsloth",))
    b.go("own", "unsloth")
    got = b.read("own-unsloth")
    assert got["pass"] is None and got["error"] == "RuntimeError: no such adapter" and b.log == []
