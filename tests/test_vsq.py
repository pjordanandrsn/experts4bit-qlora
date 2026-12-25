# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""VSQ's scorer, item rules, gates and verdict, on rows made up for these tests. No row of the data set is in this file."""

import copy
import csv
import json
import math
import os
import random
import statistics
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench", "vsq"))
import vsq_data as D  # noqa: E402
import vsq_reduce as R  # noqa: E402
import vsq_select as S  # noqa: E402

REF = "inform(name[Moss, Fern & Co.], esrb[E 10+ (for Everyone 10 and Older)], genres[action, puzzle], platforms[PC], has_multiplayer[no])"
ITEM = {"meaning": REF}


def row(i, mr, ref):
    return {"gem_id": f"made-up-{i}", "mr": mr, "ref": ref}


def made(i, mr, ref, part="train"):
    it, why = D.item(row(i, mr, ref), part)
    assert why is None, why
    return it


def said(text, item=ITEM):
    got = D.score(item, text)
    return got["right"], got["strict"], got["parsed"]


@pytest.mark.parametrize("text", [
    REF, "  " + REF + "\n", REF.upper(), REF.replace(", ", ",").replace("Moss,Fern", "Moss, Fern"), REF + "\n\n### Sentence:\nrecommend(name[X])",
    REF + " recommend(name[X])", "```\n" + REF + "\n```", "The meaning is:\n\n" + REF, "**" + REF + "**", REF.replace("inform(", "inform ( "),
])
def test_the_reference_itself_is_right_however_it_is_dressed(text):
    assert said(text) == (True, True, True)


@pytest.mark.parametrize("text", [
    "inform(platforms[PC], has_multiplayer[no], name[Moss, Fern & Co.], genres[action, puzzle], esrb[E 10+ (for Everyone 10 and Older)])",
    REF.replace("action, puzzle", "puzzle, action"),
])
def test_another_order_is_right_and_not_strict(text):
    assert said(text) == (True, False, True)


@pytest.mark.parametrize("text", [
    REF.replace("inform", "confirm"), REF.replace("[no]", "[yes]"), REF.replace("[no]", "[]"), REF.replace(", has_multiplayer[no]", ""),
    REF.replace("action, puzzle", "action"), REF.replace("action, puzzle", "action, puzzle, indie"), REF.replace("action, puzzle", "action, action, puzzle"),
    REF.replace("[no])", "[no], rating[good])"), REF.replace("[no])", "[no], has_multiplayer[no])"), REF.replace("Moss, Fern & Co.", "Fern & Co., Moss"),
    REF.replace("platforms", "platform"), REF.replace("Moss, Fern & Co.", "Moss Fern & Co."),
])
def test_one_thing_wrong_is_wrong(text):
    assert text != REF and said(text) == (False, False, True)


@pytest.mark.parametrize("text", [
    "", "I cannot tell.", REF[:-1], REF[:40], REF.replace("[PC]", "PC"), REF.replace("], genres", "] genres"), "describe" + REF[6:], "function(attribute[value])",
    "### Meaning:\n", "\n### Meaning:\n" + REF, "misinform" + REF[6:], REF.replace("[PC]", "[[PC]]"),
])
def test_what_is_no_answer_is_neither_parsed_nor_right(text):
    assert said(text) == (False, False, False)


def test_the_first_complete_call_counts_and_a_later_one_does_not():
    assert said("recommend(name[X])\n" + REF) == (False, False, True)
    assert said("I would inform (the reader) of this: " + REF) == (True, True, True)


def test_empty_brackets_are_an_attribute_and_no_attribute_is_a_call():
    it = {"meaning": "request_attribute(player_perspective[])"}
    assert said("request_attribute(player_perspective[ ])", it) == (True, True, True)
    assert not said("request_attribute(player_perspective[first person])", it)[0]
    assert not said("request_attribute(genres[])", it)[0]
    assert said("request_attribute()", it) == (False, False, True)


def test_a_comma_splits_a_list_and_nothing_else():
    got = D.scan(REF)
    assert dict(got[1]) == {"name": ("Moss, Fern & Co.",), "esrb": ("E 10+ (for Everyone 10 and Older)",), "genres": ("action", "puzzle"), "platforms": ("PC",),
                            "has_multiplayer": ("no",)}
    assert got[2] == len(REF)


def test_finished_never_comes_before_the_score_is_settled():
    full = "Here it is: " + REF + "\n\n### Sentence:\nsomething else recommend(name[X])"
    ends = [n for n in range(len(full) + 1) if D.finished(full[:n])]
    assert ends == list(range(ends[0], len(full) + 1)) and full[:ends[0]].endswith("[no])")
    assert {tuple(D.score(ITEM, full[:n]).values()) for n in ends} == {(True, True, True)}
    assert D.finished("no idea\n### Sentence:") and not D.finished("no idea\n##")


@pytest.mark.parametrize("mr, why", [
    ("inform(name[X]", "does not parse"), ("inform(name[X]) and more", "does not parse"), ("inform(name[X[1]])", "does not parse"),
    ("describe(name[X])", "does not name"), ("inform(name[X], price[3])", "does not name"),
])
def test_a_reference_that_cannot_be_scored_is_no_item(mr, why):
    it, said_why = D.item(row(1, mr, "A sentence."), "test")
    assert it is None and why in said_why


def test_an_item_without_a_sentence_is_left_out_and_white_space_is_evened():
    assert D.item(row(1, "inform(name[X])", "  "), "test") == (None, "no sentence")
    it = made(1, " inform(name[X],  rating[good]) ", "A  good\ngame. ")
    assert it["sentence"] == "A good game." and it["meaning"] == "inform(name[X], rating[good])" and D.score(it, it["meaning"])["strict"]


def test_a_structure_is_the_meaning_and_not_its_spelling():
    a, b, c = (D.structure(m) for m in ("inform(name[X], genres[a, b])", "INFORM(genres[b,a], name[x])", "inform(name[Y], genres[a, b])"))
    assert a == b != c and len(a) == 16
    for name in ("genres", "platforms", "player_perspective"):                                   # these hold several values, in any order; anywhere else a comma belongs to the value
        assert D.structure(f"inform({name}[a, b])") == D.structure(f"inform({name}[b, a])")
    assert D.structure("inform(developer[a, b])") != D.structure("inform(developer[b, a])")


def test_training_rows_share_nothing_with_held_out_ones():
    held = [made(0, "inform(name[Copper Reef], rating[good], genres[puzzle])", "Copper Reef is a good puzzle game about pipes and tides.", "test"),
            made(9, "give_opinion(name[Low Orbit], developer[Oak Works], rating[good])", "Oak Works did well there.", "test")]
    rows = [made(1, "recommend(name[Nine Lanterns])", "copper reef is a GOOD puzzle game about pipes, and tides"),
            made(2, "inform(genres[puzzle], rating[good], name[copper reef])", "People enjoyed the riddles in it."),
            made(3, "inform(name[Nine Lanterns], rating[good], genres[puzzle])", "Nine Lanterns has riddles that many liked."),
            made(4, "suggest(name[Nine Lanterns])", "Copper Reef is a good puzzle game about pipes and tides, isn't it?"),
            made(5, "suggest(name[Nine Lanterns])", "Have you ever tried Nine Lanterns?"),
            made(6, "confirm(name[Nine Lanterns])", "Have you ever tried nine lanterns"),
            made(7, "inform(name[Copper Reef], rating[poor], genres[puzzle])", "Sadly the riddles in this one fall flat."),
            made(8, "give_opinion(name[Tin Harbour], developer[Elm Street], rating[good])", "I liked every minute.")]
    kept, why = D.apart(rows, held)
    assert [it["id"] for it in kept] == ["made-up-5", "made-up-7"]
    assert why == {"sentence": 1, "meaning": 1, "meaning without names": 2, "near copy": 1, "repeated": 1}


def test_the_order_of_rows_belongs_to_the_seed():
    rows = [made(i, "inform(name[X])", f"Sentence {i}.") for i in range(40)]
    a, b = D.ordered(rows, 11), D.ordered(rows, 12)
    assert a == D.ordered(rows[::-1], 11) and a != b and sorted(map(str, a)) == sorted(map(str, b))
    assert D.digest(a) != D.digest(b) and D.digest(a) == D.digest(D.ordered(rows, 11))


def test_the_prompts_show_the_sentence_and_never_its_meaning():
    it, other = made(1, "inform(name[X], rating[good])", "X is good."), made(2, "suggest(name[Y])", "Ever tried Y?")
    short, full = D.prompt(it), D.prompt(it, [other])
    for p in (short, full):
        assert p.endswith("### Sentence:\nX is good.\n\n### Meaning:\n") and it["meaning"] not in p
    assert "Ever tried Y?\n\n### Meaning:\nsuggest(name[Y])\n\n" in full and "Ever tried" not in short
    assert all(w in full for w in D.FUNCTIONS + D.ATTRIBUTES)


# ---- the items from three files -------------------------------------------------------------------------------------
def folder(at, extra=()):
    parts = {"train": [row(f"t{i}", f"{D.FUNCTIONS[i % 9]}(name[Game {i}], rating[good])", f"The {i}th game of our long list, called Game {i}, was {'really ' * (i % 7)}good.") for i in range(900)],
             "validation": [row(f"v{i}", f"inform(name[Vale {i}], genres[puzzle])", f"Vale {i} puzzles.") for i in range(5)],
             "test": [row(f"e{i}", f"confirm(name[Elm {i // 2}])", f"{'So, ' * (i % 2)}Elm {i // 2}?") for i in range(6)]}
    for part, r in extra:
        parts[part].append(r)
    for name, rs in parts.items():
        with open(at / f"{name}.csv", "w", encoding="utf-8-sig", newline="") as f:           # the real files begin with the same mark
            w = csv.DictWriter(f, ("gem_id", "mr", "ref"))
            w.writeheader()
            w.writerows(rs)
    return at


def test_the_items_come_from_the_files_and_are_frozen_by_digest(tmp_path):
    items, account = S.build(folder(tmp_path, [("test", row("bad", "inform(name[X", "Broken.")), ("train", row("same", "confirm(name[elm 1])", "Is it that one?"))]))
    assert account["items"] == {"train": 891, "dev": 5, "test": 6, "examples": 9} and account["structures"]["test"] == 3
    assert account["left out"]["test"] == {"the reference does not parse": 1} and account["left out of training"]["meaning"] == 1
    assert [D.meaning(it["meaning"])[0] for it in items["examples"]] == list(D.FUNCTIONS) and not {it["id"] for it in items["examples"]} & {it["id"] for it in items["train"]}
    (tmp_path / "frozen.json").write_text(json.dumps(account))
    assert S.frozen(tmp_path, tmp_path / "frozen.json") == items
    folder(tmp_path)                                       # the two rows that were left out are gone from the files, and nothing changes
    assert S.frozen(tmp_path, tmp_path / "frozen.json") == items
    folder(tmp_path, [("train", row("new", "suggest(name[Quay])", "Have you tried Quay?"))])
    with pytest.raises(R.Void, match="not the frozen items.*train"):
        S.frozen(tmp_path, tmp_path / "frozen.json")


def test_a_development_item_whose_meaning_is_tested_is_left_out(tmp_path):
    items, account = S.build(folder(tmp_path, [("validation", row("v", "confirm(name[Elm 1])", "Is it Elm 1?"))]))
    assert "made-up-v" not in {it["id"] for it in items["dev"]} and account["items"]["dev"] == 5 and account["items"]["test"] == 6
    assert account["left out"]["dev"] == {"its meaning is in the test": 1}


def test_a_meaning_without_a_value_may_be_shared_but_its_sentences_may_not(tmp_path):
    assert D.label("request_attribute(esrb[])") and not D.label("request_attribute(esrb[], rating[good])") and not D.label("inform(name[X])")
    ask = "request_attribute(esrb[])"
    items, _ = S.build(folder(tmp_path, [("test", row("asked", ask, "Do you care about age ratings at all?")), ("validation", row("dev", ask, "Which rating do you look for?")),
                                         ("train", row("new", ask, "Is there a label on the box that you check first?")), ("train", row("copy", ask, "do you care about age ratings, at all")),
                                         ("train", row("near", ask, "Do you care about age ratings at all now?"))]))
    where = {it["id"].removeprefix("made-up-"): p for p in items for it in items[p]}
    assert where["asked"] == "test" and where["dev"] == "dev" and where["new"] == "train" and not {"copy", "near"} & set(where)


def test_a_function_that_nobody_can_learn_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "apart", lambda train, held: ([it for it in train if not it["meaning"].startswith("suggest")], {}))
    with pytest.raises(R.Void, match="a function has no training sentence"):
        S.build(folder(tmp_path))


# ---- the settings ---------------------------------------------------------------------------------------------------
def test_the_two_sides_differ_in_the_speed_settings_only():
    plain, fast = R.setup("plain"), R.setup("fast")
    assert {k for k in {*plain, *fast} if plain.get(k) != fast.get(k)} == {"expert_kernel", "keep_layers_under_gb"}
    assert plain["expert_kernel"] == "reference" and fast["expert_kernel"] == "grouped_nf4"
    assert R.PILOT_SEED not in R.SEEDS and len(set(R.SEEDS)) == 8 and [R.order(k)[0] for k in range(8)].count("plain") == 4


def test_the_rate_warms_up_and_ends_above_zero():
    r = [R.rate(s) for s in range(1, R.STEPS + 1)]
    assert r[:6] == [0.2, 0.4, 0.6, 0.8, 1.0, 95 / 96] and all(a > b for a, b in zip(r[4:], r[5:])) and r[-1] == 1 / 96


# ---- the verdict ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("diffs, word", [
    ([0.0] * 8, "AS GOOD"), ([-2.4] * 8, "AS GOOD"), ([-2.5] * 8, "NOT DECIDED"), ([-2.6] * 8, "WORSE"), ([9.0] * 8, "AS GOOD"),
    ([-4, 1, -3, 2, -5, 0, -4, 1], "NOT DECIDED"), ([-6, -5, -7, -6, -5, -8, -6, -5], "WORSE"), ([-1, 1, -1, 1, -1, 1, -1, 1], "AS GOOD"),
])
def test_the_verdict(diffs, word):
    assert R.verdict(diffs)["verdict"] == word


def test_the_bound_is_students():
    d = [1.0, -2.0, 0.5, 3.0, -1.0, 0.0, 2.0, -0.5]
    mean, low, high = R.interval(d)
    half = 1.894578605 * statistics.stdev(d) / math.sqrt(8)
    assert mean == pytest.approx(0.375) and (low, high) == pytest.approx((mean - half, mean + half), abs=1e-6)


def test_seven_pairs_have_no_verdict():
    with pytest.raises(R.Void, match="7 of 8"):
        R.verdict([0.0] * 7)


def test_a_true_loss_of_the_whole_margin_passes_one_time_in_twenty():
    rng = random.Random(3)
    words = [R.verdict([rng.gauss(-R.MARGIN, 1.5) for _ in range(8)])["verdict"] for _ in range(6000)]
    assert 0.042 < words.count("AS GOOD") / 6000 < 0.058 and 0.042 < words.count("WORSE") / 6000 < 0.058


def test_the_pilot_asks_for_twenty_points():
    rows = lambda n: [{"right": i < n} for i in range(200)]  # noqa: E731
    assert R.pilot(rows(100), rows(140))["serves"] and not R.pilot(rows(100), rows(139))["serves"] and R.pilot(rows(100), rows(139))["gain"] == 19.5


# ---- a run's files --------------------------------------------------------------------------------------------------
N, SHAPES = 60, [f"s{i // 3}" for i in range(60)]
ITEMS = [{"id": f"e{i}", "structure": s, "meaning": "request_attribute(esrb[])" if i < 6 else "inform(name[X])"} for i, s in enumerate(SHAPES)]
FREE = [i < 6 for i in range(N)]


def record(arm, seed):
    return {"schema": R.SCHEMA, "arm": arm, "seed": seed, "steps": R.STEPS, "setup": R.setup(arm), "training": dict(R.TRAINING), "losses": [1.0] * R.STEPS, "lr": [2e-4 * R.rate(s) for s in range(1, R.STEPS + 1)],
            "step_s": [18.0 if arm == "plain" else 1.6] * R.STEPS, "peak_gb": 20.0, "start_sha256": f"a{seed}", "rows_sha256": f"r{seed}", "base_sha256": "b", "text_tokens": 9,
            "end_sha256": f"{arm}{seed}",
            "path": {"stacks": 48, "fused": 48 if arm == "fast" else 0, "kept_passes": 900 if arm == "fast" else 0, "layer_passes": 4800, "without_gradient": 0}}


def answers(right, who="x", sha=None):
    return {"schema": R.SCHEMA, "who": who, "adapter_sha256": sha, "rows": [{"id": it["id"], "right": i < right, "strict": i < right - 1, "parsed": True} for i, it in enumerate(ITEMS)]}


def a_run(plain=48, fast=48):
    side = lambda arm, seed, n: (record(arm, seed), answers(n, arm, f"{arm}{seed}"))  # noqa: E731
    return {seed: {"plain": side("plain", seed, plain), "fast": side("fast", seed, fast)} for seed in R.SEEDS}, {"short": answers(0), "full": answers(24)}


def reduced(pairs, base):
    return R.reduce(pairs, base, SHAPES, [it["id"] for it in ITEMS], FREE)


def test_the_items_without_a_value_have_a_line_of_their_own():
    pairs, base = a_run(48, 48)
    for pair in pairs.values():                            # the fast side loses four of the six, and wins four others: the total hides it
        for i in (0, 1, 2, 3, 50, 51, 52, 53):
            pair["fast"][1]["rows"][i]["right"] = i >= 50
    got = reduced(pairs, base)
    assert got["mean"] == 0 and got["verdict"] == "AS GOOD"
    own, rest = got["by_kind"]["without_a_value"], got["by_kind"]["the_rest"]
    assert (own["items"], own["plain"], own["fast"]) == (6, 100, pytest.approx(100 / 3)) and own["difference"] == pytest.approx(-200 / 3) and own["untrained"] == {"short": 0, "full": 100}
    assert (rest["items"], rest["plain"], rest["fast"]) == (54, pytest.approx(4200 / 54), pytest.approx(4600 / 54)) and rest["untrained"]["full"] == pytest.approx(1800 / 54)
    assert own["items"] * own["difference"] + rest["items"] * rest["difference"] == pytest.approx(N * got["mean"], abs=1e-9)
    one = got["pairs"][21]["by_kind"]
    assert one["plain"]["without_a_value"] == 100 and one["fast"]["without_a_value"] == pytest.approx(100 / 3)
    pairs.pop(28)
    short = reduced(pairs, base)
    assert short["verdict"] == "INCOMPLETE" and "by_kind" not in short and short["pairs"][21]["by_kind"] == one
    none = R.reduce(*a_run(), SHAPES, [it["id"] for it in ITEMS], [False] * N)["by_kind"]
    assert set(none) == {"the_rest"} and none["the_rest"]["items"] == N


def test_a_whole_run_is_reduced():
    got = reduced(*a_run(48, 47))
    assert got["verdict"] == "AS GOOD" and got["mean"] == pytest.approx(-100 / 60) and got["lower_within_the_margin"] and "a little lower" in got["sentence"]
    assert got["untrained"] == {"short": 0.0, "full": 40.0} and got["plain_gain"] == pytest.approx(40.0) and got["done"] == 8
    one = got["pairs"][21]
    assert one["only_plain"] == 1 and one["only_fast"] == 0 and one["step_s"] == {"plain": 18.0, "fast": 1.6} and one["plain"]["strict"] == pytest.approx(4700 / 60)
    low, high = got["new_sentences"]
    assert low < got["mean"] < high and low < got["low"]                                       # one sentence out of sixty is a rare thing: its share is far from sure


def test_seven_pairs_are_incomplete_and_show_no_bound():
    pairs, base = a_run()
    del pairs[24]
    got = reduced(pairs, base)
    assert got["verdict"] == "INCOMPLETE" and got["done"] == 7 and not {"mean", "low", "high", "new_sentences"} & set(got) and "no verdict" in got["sentence"]


FAULTS = {
    "other settings": lambda p: p["fast"][0]["setup"].update(keep_layers_under_gb=20.0), "a speed setting was on": lambda p: p["plain"][0]["path"].update(fused=48),
    "47 of 48": lambda p: p["fast"][0]["path"].update(fused=47), "no layer was kept": lambda p: p["fast"][0]["path"].update(kept_passes=0),
    "2 adapters got no gradient": lambda p: p["plain"][0]["path"].update(without_gradient=2), "not a number": lambda p: p["fast"][0]["losses"].__setitem__(5, float("nan")),
    "another learning rate": lambda p: p["fast"][0]["lr"].__setitem__(50, 2e-4), "not 100 steps": lambda p: p["fast"][0]["losses"].pop(), "differ in start_sha256": lambda p: p["fast"][0].update(start_sha256="z"),
    "differ in rows_sha256": lambda p: p["fast"][0].update(rows_sha256="z"), "differ in base_sha256": lambda p: p["fast"][0].update(base_sha256="z"),
    "differ in text_tokens": lambda p: p["fast"][0].update(text_tokens=8), "reading is of another adapter": lambda p: p["fast"][1].update(adapter_sha256="plain23"),
    "not the frozen items": lambda p: p["plain"][1]["rows"].pop(), "without its score": lambda p: p["plain"][1]["rows"][3].update(right=None),
    "another training's record": lambda p: p["plain"][0].update(seed=22), "or both are one file": lambda p: p["plain"][0].update(end_sha256="fast23"),
}


@pytest.mark.parametrize("why", FAULTS)
def test_a_pair_that_is_not_the_plan_s_is_refused(why):
    pairs, base = copy.deepcopy(a_run())
    FAULTS[why](pairs[23])
    with pytest.raises(R.Void, match=why):
        reduced(pairs, base)


def test_pairs_on_two_bases_or_of_another_seed_are_refused():
    pairs, base = copy.deepcopy(a_run())
    for arm in R.ARMS:
        pairs[23][arm][0]["base_sha256"] = "c"
    with pytest.raises(R.Void, match="different base models"):
        reduced(pairs, base)
    pairs, base = a_run()
    pairs[99] = pairs.pop(28)
    with pytest.raises(R.Void, match="does not name"):
        reduced(pairs, base)


def test_eight_pairs_without_the_untrained_reading_are_refused():
    with pytest.raises(R.Void, match="untrained model's test reading is missing"):
        reduced(a_run()[0], {"short": answers(0)})


def test_two_machines_make_one_run_and_a_seed_counts_once(tmp_path):
    pairs, base = a_run()
    at = [tmp_path / "one" / "run", tmp_path / "two" / "run"]
    for f in at:
        f.mkdir(parents=True)
    (tmp_path / "two" / "draws").mkdir()
    (tmp_path / "two" / "draws" / "box.json").write_text('{"cpu": "of the second"}')
    for k, seed in enumerate(R.SEEDS):
        f = at[k // 4]
        for arm in R.ARMS:
            for what, doc in zip(("train", "read"), pairs[seed][arm]):
                (f / f"{what}-{arm}-{seed}.json").write_text(json.dumps(doc))
    for form, doc in base.items():
        (at[0] / f"read-untrained-{form}.json").write_text(json.dumps(doc))
    got, want = R.from_folders(at, ITEMS), reduced(pairs, base)
    assert [got["pairs"][s].pop("machine") for s in R.SEEDS] == [1, 1, 1, 1, 2, 2, 2, 2] and got.pop("machines") == [None, {"cpu": "of the second"}]
    assert json.dumps(got) == json.dumps(want)
    assert R.from_folders(at[:1], ITEMS)["verdict"] == "INCOMPLETE"
    for arm in R.ARMS:
        for what in ("train", "read"):
            (at[1] / f"{what}-{arm}-21.json").write_text((at[0] / f"{what}-{arm}-21.json").read_text())
    with pytest.raises(R.Void, match="seed 21 is there twice"):
        R.from_folders(at, ITEMS)


def test_the_second_interval_is_wider_where_the_sentences_disagree():
    rng = random.Random(1)
    pairs = []
    for _ in R.SEEDS:
        p = [{"right": rng.random() < 0.8} for _ in SHAPES]
        f = [{"right": x["right"] if rng.random() < 0.7 else rng.random() < 0.8} for x in p]
        pairs.append((p, f))
    low, high = R.by_structure(pairs, SHAPES)
    mean, a, b = R.interval([R.percent(f) - R.percent(p) for p, f in pairs])
    assert low < mean < high and high - low > 0.7 * (b - a) and R.by_structure(pairs, SHAPES) == (low, high)


def test_the_second_interval_draws_the_seeds_again_too():
    none, every = answers(0)["rows"], answers(len(ITEMS))["rows"]
    low, high = R.by_structure([(none, every), (every, none)] * 4, SHAPES)                     # every sentence agrees, so only the seeds scatter
    assert low < -20 and high > 20


def test_a_pair_starts_only_if_it_fits():
    assert R.fits(R.FIRST_PAIR_S + R.RESERVE_S + 1, []) and not R.fits(R.FIRST_PAIR_S + R.RESERVE_S, [])
    assert R.fits(1.1 * 3000 + R.RESERVE_S + 1, [2000, 3000]) and not R.fits(1.1 * 3000 + R.RESERVE_S - 1, [3000, 2000])
