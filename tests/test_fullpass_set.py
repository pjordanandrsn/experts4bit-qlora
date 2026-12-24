"""The shared set of the full-pass comparisons: which items are new, the rows both sides train on, and the comparison by id.
A small made-up data file in ToolACE's layout stands in for the real one."""

import copy
import hashlib
import json
import math
import re
import sys
import zlib
from types import SimpleNamespace

import pytest

from bench.fullpass import fullpass_set as F
from bench.sapi import sapi_data as D
from bench.sapi import sapi_select as S

WORDS = "amber birch cedar delta ember frost grove hazel iris jade krill lotus maple north olive pearl quartz river stone tulip".split()


class Toy:
    """Words, single spaces and single signs; ``glue`` makes the line break before an answer one token with its bracket."""

    def __init__(self, glue=False):
        self.pattern = r"\n\[|\w+|\s|[^\w\s]" if glue else r"\w+|\s|[^\w\s]"

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return SimpleNamespace(ids=[zlib.crc32(t.encode()) for t in re.findall(self.pattern, text)])


def ask(i):
    return " ".join(hashlib.sha256(f"{i}-{k}".encode()).hexdigest()[:9] for k in range(4)) + f" {WORDS[i % 20]}"


def row(i, names, question=None, reference=None):
    tools = [{"name": n, "description": "d", "parameters": {"type": "dict", "properties": {"x": {"type": "int"}}}} for n in names]
    return {"system": "Tools: " + json.dumps(tools), "conversations": [{"from": "user", "value": question or ask(i)},
                                                                       {"from": "assistant", "value": reference or f"[{names[0]}(x={i})]"}]}


N_TRAIN, N_VAL, N_TEST = 16, 4, 8
USED = N_TRAIN + N_VAL + N_TEST


@pytest.fixture
def world(tmp_path):
    """28 used rows, 12 new ones, and five that must go: a used question, a used function, a near copy, a repeat and prose."""
    data = [row(i, [f"used_{i}"]) for i in range(USED)] + [row(i, [f"new_{i}"]) for i in range(USED, USED + 12)]
    data += [row(90, ["other_a"], question=ask(3).upper() + "?"), row(91, ["other_b", "Used-5"]), row(92, ["other_c"], question=ask(7)[:-2]),
             row(93, ["other_d"], question=ask(USED)), row(94, ["other_e"], reference="Sorry, I can't.")]
    folder, tok = tmp_path / "data", tmp_path / "tok"
    folder.mkdir()
    tok.mkdir()
    (folder / "data.json").write_text(json.dumps(data))
    (tok / "tokenizer.json").write_text("{}")
    (tok / "tokenizer_config.json").write_text(json.dumps({"eos_token": F.END}))
    items = [D.api_item(i, r)[0] for i, r in enumerate(data)]
    spans = {"train": range(N_TRAIN), "val": range(N_TRAIN, N_TRAIN + N_VAL), "test": range(N_TRAIN + N_VAL, USED)}
    frozen = {"sources": {"api": {"dataset": "toy", "file": "data.json", "revision": "r", "sha256": S.sha(folder / "data.json")}},
              "items": {"api": {p: {"ids": [f"api-{i}" for i in s], "sha256": D.digest([items[i] for i in s])} for p, s in spans.items()}}}
    return SimpleNamespace(folder=folder, tok=tok, frozen=frozen, items={it["id"]: it for it in items if it}, tk=Toy())


def freeze(w, form="raw", lists=(), tk=None, **kw):
    return F.freeze(w.folder, w.tok, form, list(lists), tk=tk or w.tk, frozen=w.frozen, **{"least": 3, **kw})


def put(w, doc):
    path = w.tok / "list.json"
    path.write_text(json.dumps(doc))
    return path


def a_list(w, ids):
    items = [w.items[i] for i in ids]
    return {"by": "another test", "source": {"sha256": w.frozen["sources"]["api"]["sha256"]}, "ids": {"screen": ids[:2], "scored": ids[1:]},
            "question_sha256": [F.question_sha(it) for it in items], "function_names": sorted(set().union(*map(F.functions, items)))}


# ---- which items are new --------------------------------------------------------------------------------------------------
def test_only_items_that_share_nothing_with_a_used_one_are_taken(world):
    doc, counts = freeze(world)
    new = {f"api-{i}" for i in range(USED, USED + 12)}
    twin = f"api-{USED + 16 - 1}"                                                      # row 93 asks what row 28 asks: one of the two stays
    assert set(doc["held"]["ids"]) in (new, new - {f"api-{USED}"} | {twin})
    assert counts["left_out"] == {"used before": USED, "same question as a used item": 1, "shares a function name with a used item": 1,
                                  "near copy of a used question": 1, "same question as another new item": 1}
    assert counts["within_length"] == counts["new"] + sum(counts["left_out"].values()) == USED + 16 and counts["taken"] == counts["new"] == 12
    held, used = [world.items[i] for i in doc["held"]["ids"]], [world.items[f"api-{i}"] for i in range(USED)]
    assert not set().union(*map(D.keys, held)) & set().union(*map(D.keys, used))


def test_the_aim_cuts_a_fixed_order_and_too_few_freeze_nothing(world):
    whole, _ = freeze(world)
    some, counts = freeze(world, aim=5)
    assert some["held"]["ids"] == whole["held"]["ids"][:5] and (counts["new"], counts["taken"]) == (12, 5)
    assert freeze(world, least=12)[0] is not None
    doc, counts = freeze(world, least=13)
    assert doc is None and counts["new"] == 12


def test_an_item_that_is_too_long_is_no_candidate(world, monkeypatch):
    monkeypatch.setattr(S, "MAX_REFERENCE", 5)
    doc, counts = freeze(world)
    assert doc is None and counts["within_length"] == counts["new"] == 0


def test_another_tests_items_are_left_out_too(world):
    ids = [f"api-{USED + k}" for k in (1, 2, 3)]
    doc, counts = freeze(world, lists=[put(world, a_list(world, ids))])
    assert not set(ids) & set(doc["held"]["ids"]) and counts["used_before"] == USED + 3 and counts["taken"] == 9
    assert doc["excluded"] == [{"items": 3, "sha256": S.sha(world.tok / "list.json")}] and "another test" not in json.dumps(doc)     # its hash, never whose it is


@pytest.mark.parametrize("change, why", [
    (lambda d: d["source"].update(sha256="0" * 64), "another data file"),
    (lambda d: d["function_names"].pop(), "normalises in another way"),
    (lambda d: d["question_sha256"].append("0" * 64), "normalises in another way"),
])
def test_an_exclusion_list_that_does_not_fit_the_data_refuses(world, change, why):
    doc = a_list(world, [f"api-{USED + k}" for k in (1, 2, 3)])
    change(doc)
    with pytest.raises(F.Refused, match=why):
        freeze(world, lists=[put(world, doc)])


def test_items_joined_by_a_function_share_a_group_also_through_others():
    items = [dict(task="api", id=str(i), question=f"q{i}", tools=json.dumps([{"name": n} for n in names]))
             for i, names in enumerate((["a"], ["b"], ["c", "A"], ["d"], ["b", "C_"]))]
    assert F.groups(items) == [0, 0, 0, 1, 0]


# ---- the rows ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("form", ["raw", "chat"])
def test_a_row_trains_the_answer_and_the_end_token_only(world, form):
    it = world.items["api-3"]
    r = F.encode(world.tk, form, it)
    head = F.ids(world.tk, F.prompt(form, it))
    assert r["labels"][:len(head)] == [-100] * len(head) and r["labels"][len(head):] == r["input_ids"][len(head):] == F.ids(world.tk, it["reference"] + F.END)
    assert D.prompt(it) in F.prompt(form, it) and (F.prompt(form, it) == D.prompt(it)) == (form == "raw")


def test_a_row_is_refused_and_never_cut(world, monkeypatch):
    it = world.items["api-3"]
    with pytest.raises(F.Refused, match="a token spans"):
        F.encode(Toy(glue=True), "raw", it)
    monkeypatch.setattr(F, "MAX_ROW", len(F.encode(world.tk, "raw", it)["input_ids"]) - 1)
    with pytest.raises(F.Refused, match="tokens"):
        F.encode(world.tk, "raw", it)


def test_an_update_is_four_times_two_rows_in_order_with_its_own_divisor():
    rows = [{"id": str(i), "input_ids": [0] * 9, "labels": [-100] * 4 + [1] * (i + 1)} for i in range(16)]
    steps = F.updates(rows)
    assert [s["micro_batches"] for s in steps] == [[["0", "1"], ["2", "3"], ["4", "5"], ["6", "7"]], [["8", "9"], ["10", "11"], ["12", "13"], ["14", "15"]]]
    assert [s["trained"] for s in steps] == [sum(range(1, 9)), sum(range(9, 17))]
    with pytest.raises(F.Refused, match="last update"):
        F.updates(rows[:15])


def test_prompts_are_decoded_longest_first_in_fixed_batches(monkeypatch):
    monkeypatch.setattr(F, "BATCH", 2)
    assert F.batches([{"id": i, "input_ids": [0] * n} for i, n in (("a", 3), ("b", 5), ("c", 3), ("d", 9), ("e", 5))]) == [["d", "b"], ["e", "a"], ["c"]]


# ---- the frozen file, and making it again -----------------------------------------------------------------------------------
def test_the_file_holds_ids_and_digests_and_builds_the_same_rows(world):
    doc, _ = freeze(world, form="chat")
    doc = json.loads(json.dumps(doc))
    made = F.build(world.folder, world.tok, doc, tk=world.tk, frozen=world.frozen)
    assert [r["id"] for r in made["train"]] == doc["train"]["ids"] == [f"api-{i}" for i in range(N_TRAIN)] and len(made["updates"]) == doc["updates"]["steps"] == 2
    assert [p["id"] for p in made["held"]] == doc["held"]["ids"] and [p["id"] for p in made["calibration"]] == [f"api-{i}" for i in range(N_TRAIN, N_TRAIN + N_VAL)]
    assert set(made["items"]) == set(doc["held"]["ids"]) | set(doc["calibration"]["ids"])
    text = json.dumps(doc)
    assert not any(it["question"] in text or it["reference"] in text for it in world.items.values())             # no text of the data set
    assert doc["train"]["trained"] == sum(u["trained"] for u in made["updates"]) and doc["scorer"]["sha256"] == S.sha(D.__file__)


@pytest.mark.parametrize("path, value", [
    (("template", "after"), " "), (("template", "prompt"), "x"), (("decoding", "batch"), 1), (("decoding", "max_new_tokens"), 9), (("scorer", "sha256"), "0"),
    (("tokenizer", "tokenizer.json"), "0"), (("model", "revision"), "main"), (("train", "inputs_sha256"), "0"), (("train", "labels_sha256"), "0"),
    (("updates", "sha256"), "0"), (("held", "prompts_sha256"), "0"), (("held", "batches_sha256"), "0"), (("held", "groups"), []), (("calibration", "items_sha256"), "0"),
    (("untrained_also", "prompts_sha256"), "0"), (("untrained_also", "batches_sha256"), "0"), (("untrained_also", "after"), "x")])
def test_a_box_refuses_a_file_that_differs_in_any_part(world, path, value):
    doc = json.loads(json.dumps(freeze(world)[0]))
    doc[path[0]][path[1]] = value
    with pytest.raises(F.Refused, match=path[0]):
        F.build(world.folder, world.tok, doc, tk=world.tk, frozen=world.frozen)


def test_a_box_refuses_other_test_items_another_order_and_another_data_file(world):
    doc = json.loads(json.dumps(freeze(world)[0]))
    turned = copy.deepcopy(doc)
    turned["held"]["ids"].reverse()
    with pytest.raises(F.Refused, match="held"):
        F.build(world.folder, world.tok, turned, tk=world.tk, frozen=world.frozen)
    turned["held"]["ids"][0] = "api-9999"
    with pytest.raises(F.Refused, match="missing"):
        F.build(world.folder, world.tok, turned, tk=world.tk, frozen=world.frozen)
    path = world.folder / "data.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(F.Refused, match="data file differs"):
        F.build(world.folder, world.tok, doc, tk=world.tk, frozen=world.frozen)


@pytest.mark.parametrize("form, other", [("raw", "chat"), ("chat", "raw")])
def test_the_untrained_model_gets_the_same_items_in_the_other_form_too(world, form, other):
    doc = json.loads(json.dumps(freeze(world, form=form)[0]))
    made = F.build(world.folder, world.tok, doc, tk=world.tk, frozen=world.frozen)
    assert doc["template"]["form"] == form and (doc["untrained_also"]["form"], doc["untrained_also"]["after"]) == (other, F.FORMS[other][1])
    assert [p["id"] for p in made["untrained_also"]] == doc["held"]["ids"]
    assert all(p["input_ids"] == F.ids(world.tk, F.prompt(other, world.items[p["id"]])) for p in made["untrained_also"])


def test_the_training_rows_must_be_sapis(world):
    world.frozen["items"]["api"]["train"]["sha256"] = "0"
    with pytest.raises(F.Refused, match="SAPI's train items differ"):
        freeze(world)


def test_the_command_writes_once_and_only_when_told(world, monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda p: world.tk)))
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(world.frozen))
    monkeypatch.setattr(S, "IDS", ids)
    monkeypatch.setattr(F, "SET", tmp_path / "set.json")
    args = ["freeze", str(world.folder), str(world.tok), "--form", "raw"]
    assert F.main(args) == 3 and "NOTHING FROZEN" in capsys.readouterr().out and not F.SET.exists()              # 12 items are fewer than 600
    monkeypatch.setattr(F, "freeze", lambda *a, _f=F.freeze, **k: _f(*a, **{**k, "least": 3}))
    assert F.main(args) == 0 and not F.SET.exists()
    assert F.main([*args, "--write"]) == 0 and S.sha(F.SET) in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        F.main([*args, "--write"])
    assert F.main(["build", str(world.folder), str(world.tok), "--out", str(tmp_path / "rows.json")]) == 0
    assert "16 rows, 2 updates, 12 test items, all as frozen" in capsys.readouterr().out


def test_the_frozen_set_is_the_one_both_comparisons_name():
    """Without the data file: its hash, SAPI's training rows in their order, and no id in two places."""
    assert S.sha(F.SET) == "e76510db2a8a12fbd9df23f8944bbfe94f5ad558ba1d4ead83dfa9e8c243f5f6"
    doc, sapi = json.loads(F.SET.read_text()), json.loads(S.IDS.read_text())
    api = sapi["items"]["api"]
    assert doc["source"] == sapi["sources"]["api"] and doc["scorer"]["sha256"] == S.sha(D.__file__) and doc["template"]["form"] == "raw"
    assert (doc["untrained_also"]["form"], doc["untrained_also"]["before"], doc["untrained_also"]["after"]) == ("chat", *F.FORMS["chat"])
    assert doc["train"]["ids"] == api["train"]["ids"] and doc["calibration"]["ids"] == api["val"]["ids"] and doc["updates"]["steps"] == 375
    held = doc["held"]["ids"]
    assert len(held) == len(set(held)) == len(doc["held"]["groups"]) == doc["counts"]["taken"] == 821
    assert not set(held) & {i for p in api.values() for i in p["ids"]} and doc["train"]["longest"] <= F.MAX_ROW
    assert set(doc["excluded"][0]) == {"items", "sha256"}


# ---- scoring ----------------------------------------------------------------------------------------------------------------
def test_an_answer_is_scored_by_the_one_scorer_and_its_form_is_kept_apart(world):
    it = world.items["api-3"]
    rows = [F.score_row(it, t) for t in ("[used_3(x=3)]", "Here it is:\n```python\n[used_3(x=3)]\n```", "[used_3(x=4)]", "I can't do that.")]
    assert [(r["ok"], r["form"]) for r in rows] == [(1, "direct"), (1, "fenced"), (0, "direct"), (0, None)]
    assert F.format_counts(rows) == {"right": 2, "right_as_written": 1, "taken_out_of_a_block": 1, "did_not_parse": 1}


def passes(a, b, groups=None):
    ids = [f"i{k}" for k in range(len(a))]
    doc = {"held": {"ids": ids, "groups": groups or list(range(len(a)))}}
    return [{"id": i, "ok": v} for i, v in zip(ids, a)], [{"id": i, "ok": v} for i, v in zip(ids, b)], doc


def test_two_passes_are_joined_by_id_not_by_position():
    a, b, doc = passes([1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 1, 0, 0])
    got = F.compare(a, b[::-1], doc, ("ours", "theirs"))                                # by position it would be 1, 4, 3, 0
    assert got == F.compare(a[::-1], b, doc, ("ours", "theirs"))
    assert (got["both"], got["only_ours"], got["only_theirs"], got["neither"]) == (3, 2, 1, 2) and got["difference"] == 12.5
    assert (got["ours"], got["theirs"], got["items"]) == (62.5, 50.0, 8)
    assert got["half_width_items"] == pytest.approx(196 * math.sqrt((3 - 1 / 8) / 8 / 8)) and got["half_width"] == pytest.approx(got["half_width_groups"])


def test_items_that_share_functions_widen_the_interval():
    a, b, doc = passes([1] * 6 + [0] * 6, [0] * 6 + [0] * 6)
    apart = F.compare(a, b, doc)
    doc["held"]["groups"] = [0] * 6 + [1] * 6
    together = F.compare(a, b, doc)
    assert together["half_width_items"] == apart["half_width"] < together["half_width"] == pytest.approx(196 * math.sqrt(2 * 3 ** 2) / 12)
    doc["held"]["groups"] = [0] * 12                                                    # one group alone would claim certainty: the wider one counts
    assert F.compare(a, b, doc)["half_width"] == apart["half_width"]


@pytest.mark.parametrize("change", [lambda r: r.pop(), lambda r: r.append({"id": "x", "ok": 1}), lambda r: r.append(dict(r[0])), lambda r: r.__setitem__(1, dict(r[0])),
                                    lambda r: r[0].update(ok=None), lambda r: r[0].update(ok=2), lambda r: r[0].update(ok=True)],
                         ids=["missing", "extra", "doubled", "replaced", "unscored", "two", "a bool"])
@pytest.mark.parametrize("side", [0, 1])
def test_a_pass_that_is_not_one_scored_row_for_each_item_refuses(change, side):
    a, b, doc = passes([1, 0, 1], [0, 0, 1])
    change((a, b)[side])
    with pytest.raises(F.Refused, match=("a", "b")[side] + ": "):
        F.compare(a, b, doc)


# ---- the model's own template ---------------------------------------------------------------------------------------------------
def test_the_chat_form_is_the_models_own_template():
    """Needs the pinned tokenizer on this machine; the set file also pins its two files by hash."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(F.MODEL[0], revision=F.MODEL[1], local_files_only=True)
    except Exception:
        pytest.skip("the pinned tokenizer is not on this machine")
    it = dict(task="api", id="i", tools='[{"name": "f"}]', question="Call f with x = 1.", reference="[f(x=1)]")
    turn = [{"role": "user", "content": D.prompt(it)}]
    assert F.prompt("chat", it) == tok.apply_chat_template(turn, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    whole = tok.apply_chat_template([*turn, {"role": "assistant", "content": it["reference"]}], tokenize=False, enable_thinking=False)
    assert F.prompt("chat", it) + it["reference"] + F.END + "\n" == whole
    for form in F.FORMS:
        r = F.encode(tok.backend_tokenizer, form, it)
        assert r["input_ids"] == tok(F.prompt(form, it) + it["reference"] + F.END)["input_ids"] and r["input_ids"][-1] == tok.eos_token_id
