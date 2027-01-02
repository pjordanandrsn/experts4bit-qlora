# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The one set of rows and test items that both full-pass comparisons name by hash.

    python -m bench.fullpass.fullpass_set freeze DATA TOKENIZER --form raw|chat --exclude LIST.json ... [--write]
    python -m bench.fullpass.fullpass_set build DATA TOKENIZER --out SET.json

``freeze`` chooses the items once, before any score, and prints the counts; ``--write`` also writes ``fullpass_set.json``,
which holds ids and digests only. ``build`` makes the rows again on a box and refuses any difference. ``score_row``,
``compare`` and ``reading`` are the scoring and the rule that both comparisons use. Training rows are SAPI's 3,000 tool-calling items in their frozen
order, and the scorer is SAPI's. Nothing here needs torch."""

import argparse
import ast
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from bench.sapi import sapi_data as D
from bench.sapi import sapi_select as S

HERE = Path(__file__).resolve().parent
SET = HERE / "fullpass_set.json"
SCHEMA = "fullpass-set/1"
MODEL = ("Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
#: what stands around the prompt. ``chat`` is the model's own template for one user turn with thinking off
FORMS = {"raw": ("", ""), "chat": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")}
END = "<|im_end|>"
MICRO, ACCUM = 2, 4
MAX_ROW = 1088                  # tokens. No row is ever cut, and a longer one refuses the set
AIM, LEAST = 2000, 600          # test items: the aim, and the count below which nothing is frozen
BATCH, CAP = 32, 320            # test prompts decoded together, and the most new tokens each
BAR, GAIN = 2, 5                # points: the most that two sides may be apart, and the least that each must gain over the untrained model
#: test items that a review after the freeze found close to a used question: the first asks what a training row asks, in other
#: words. The set's rule allows them, so they stay, and the difference is reported once more without them
CLOSE = ("api-9960", "api-10412", "api-5209", "api-2337", "api-2886")
#: what only runs an SQL query in SAPI's scorer file. A tool call never reaches it, so it may change after the freeze
SQL_ONLY = {"math", "_Median", "_has_median", "HAS_MEDIAN", "run_sql"}
#: the scorer file's sha256 at the freeze, and that of the rest of the file (``scorer_rest``)
SCORER = ("09f99cdccd48c38a091961b28dc2b8c41b24208ababd3c5486517e70033686fd", "098213209302279a4fba30f7dba8d098a4cdb8efa562ae784e9ef60cdd22abb7")


class Refused(ValueError):
    pass


def require(ok, why):
    if not ok:
        raise Refused(why)


def digest(rows):
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


def scorer_rest(text):
    """The sha256 of the scorer file's lines without SQL_ONLY and without empty lines."""
    lines = text.splitlines()
    for node in ast.parse(text).body:
        named = getattr(node, "names", None) or getattr(node, "targets", None) or [node]
        if {getattr(n, "name", getattr(n, "id", None)) for n in named} <= SQL_ONLY:
            lines[node.lineno - 1:node.end_lineno] = [""] * (node.end_lineno - node.lineno + 1)
    return hashlib.sha256("\n".join(x for x in lines if x.strip()).encode()).hexdigest()


def scorer_sha(path=None):
    """The hash the set names, as long as everything that can score a tool call is the frozen file's. Otherwise the file's own hash."""
    path = Path(path or D.__file__)
    return SCORER[0] if scorer_rest(path.read_text(encoding="utf-8")) == SCORER[1] else S.sha(path)


# ---- rows -----------------------------------------------------------------------------------------------------------
def prompt(form, item):
    before, after = FORMS[form]
    return before + D.prompt(item) + after


def ids(tk, text):
    return tk.encode(text, add_special_tokens=False).ids


def encode(tk, form, item):
    """One training row: the prompt is masked, the answer and the end token are trained."""
    head = ids(tk, prompt(form, item))
    full = ids(tk, prompt(form, item) + item["reference"] + END)
    require(full[:len(head)] == head and len(full) > len(head), f"{item['id']}: a token spans the prompt and the answer")
    require(len(full) <= MAX_ROW, f"{item['id']}: {len(full)} tokens")
    return {"id": item["id"], "input_ids": full, "labels": [-100] * len(head) + full[len(head):]}


def updates(rows):
    """One entry per optimizer step: the ids of each micro-batch in order, and the trained tokens the loss is divided by."""
    per = MICRO * ACCUM
    require(rows and len(rows) % per == 0, "the rows don't fill the last update")
    return [{"micro_batches": [[r["id"] for r in rows[i + m:i + m + MICRO]] for m in range(0, per, MICRO)],
             "trained": sum(t != -100 for r in rows[i:i + per] for t in r["labels"])} for i in range(0, len(rows), per)]


def batches(prompts):
    """The decoding batches: longest prompt first, equal lengths in frozen order. The same for every model that is scored."""
    order = sorted(range(len(prompts)), key=lambda i: (-len(prompts[i]["input_ids"]), i))
    return [[prompts[i]["id"] for i in order[k:k + BATCH]] for k in range(0, len(order), BATCH)]


# ---- which items are new ----------------------------------------------------------------------------------------------
def question_sha(item):
    return hashlib.sha256(D._norm(item["question"]).encode()).hexdigest()


def functions(item):
    return {k for kind, k in D.keys(item) if kind == "f"}


def listed(doc, by_id, source):
    """The items another test used, from its exclusion list. What the list says of them must be what the data file says."""
    require(doc["source"]["sha256"] == source["sha256"], "an exclusion list comes from another data file")
    items = [by_id[i] for i in dict.fromkeys(i for part in doc["ids"].values() for i in part)]
    require(set(doc["question_sha256"]) == {question_sha(it) for it in items}
            and set(doc["function_names"]) == set().union(*map(functions, items)), "an exclusion list normalises in another way")
    return items


def fresh(pool, used):
    """(items that share no question and no function name with ``used`` and are no near copy of one, why the others left)."""
    taken = {it["id"] for it in used}
    asked, offered = {question_sha(it) for it in used}, set().union(*map(functions, used))
    near = [D._grams(it["question"]) for it in used]
    kept, why, mine = [], Counter(), set()
    for it in sorted(pool, key=lambda it: hashlib.sha256(("fullpass/1:" + it["id"]).encode()).digest()):
        q = question_sha(it)
        reason = ("used before" if it["id"] in taken else "same question as a used item" if q in asked else
                  "shares a function name with a used item" if functions(it) & offered else
                  "near copy of a used question" if D.alike(D._grams(it["question"]), near) else
                  "same question as another new item" if q in mine else None)
        if reason:
            why[reason] += 1
            continue
        mine.add(q)
        kept.append(it)
    return kept, dict(why)


def groups(items):
    """A number for each item: items joined by a function name, directly or through others, share one."""
    root = list(range(len(items)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    first = {}
    for i, it in enumerate(items):
        for f in functions(it):
            root[find(i)] = find(first.setdefault(f, i))
    number = {}
    return [number.setdefault(find(i), len(number)) for i in range(len(items))]


# ---- freeze and build ---------------------------------------------------------------------------------------------------
def load(folder, frozen):
    """(every usable item of the pinned data file, by id; SAPI's three parts, checked against their digests)."""
    source = frozen["sources"]["api"]
    require(S.sha(Path(folder) / source["file"]) == source["sha256"], "the data file differs")
    made = (D.api_item(i, row)[0] for i, row in enumerate(S.rows(folder, "api")))
    by_id = {it["id"]: it for it in made if it}
    parts = {p: [by_id.get(i) for i in v["ids"]] for p, v in frozen["items"]["api"].items()}
    for p, items in parts.items():
        require(None not in items and D.digest(items) == frozen["items"]["api"][p]["sha256"], f"SAPI's {p} items differ")
    return by_id, parts


def describe(tk, form, train, held, calibration):
    """What the set file says about the rows, all of it recomputed on the box."""
    rows = [encode(tk, form, it) for it in train]
    steps = updates(rows)
    out = {"train": {"ids": [r["id"] for r in rows], "items_sha256": D.digest(train), "inputs_sha256": digest([r["input_ids"] for r in rows]),
                     "labels_sha256": digest([r["labels"] for r in rows]), "longest": max(len(r["input_ids"]) for r in rows),
                     "tokens": sum(len(r["input_ids"]) for r in rows), "trained": sum(s["trained"] for s in steps)},
           "updates": {"steps": len(steps), "rows": MICRO, "micro_batches": ACCUM, "sha256": digest(steps),
                       "loss": "the sum over an update's trained tokens, divided by their number"}}
    other, = set(FORMS) - {form}
    prompts = {}
    for part, items, how in (("held", held, form), ("calibration", calibration, form), ("untrained_also", held, other)):
        prompts[part] = [{"id": it["id"], "input_ids": ids(tk, prompt(how, it))} for it in items]
        out[part] = {"ids": [it["id"] for it in items], "items_sha256": D.digest(items), "prompts_sha256": digest([p["input_ids"] for p in prompts[part]]),
                     "batches_sha256": digest(batches(prompts[part])), "longest": max(len(p["input_ids"]) for p in prompts[part])}
    out["held"]["groups"] = groups(held)
    #: the same test items in the other form, for the untrained model alone and reported only
    out["untrained_also"] = {"form": other, "before": FORMS[other][0], "after": FORMS[other][1],
                             **{k: v for k, v in out["untrained_also"].items() if k not in ("ids", "items_sha256")}}
    return out, {"train": rows, "updates": steps, **prompts}


def rules(form, tokenizer):
    config = json.loads((Path(tokenizer) / "tokenizer_config.json").read_text())
    require(config["eos_token"] == END, "another end token")
    return {"schema": SCHEMA, "model": dict(zip(("id", "revision"), MODEL)), "tokenizer": {f: S.sha(Path(tokenizer) / f) for f in TOKENIZER_FILES},
            "template": {"form": form, "before": FORMS[form][0], "prompt": D.API_HEAD, "after": FORMS[form][1], "end": END},
            "decoding": {"sampling": "greedy", "max_new_tokens": CAP, "batch": BATCH, "order": "longest prompt first, equal lengths in frozen order",
                         "padding": "left", "stop": "the end token, or when sapi_data.finished says that the scored answer can't change"},
            "scorer": {"file": "bench/sapi/sapi_data.py", "function": "score_api", "sha256": scorer_sha()}}


def freeze(folder, tokenizer, form, lists, *, tk, frozen=None, aim=AIM, least=LEAST):
    """(the set file's content, or None when too few items are new; the counts). ``lists`` are exclusion lists, as paths."""
    frozen = frozen or json.loads(S.IDS.read_text())
    by_id, parts = load(folder, frozen)
    used = {it["id"]: it for p in ("train", "val", "test") for it in parts[p]}
    excluded = []
    for path in lists:
        items = listed(json.loads(Path(path).read_text()), by_id, frozen["sources"]["api"])
        used.update((it["id"], it) for it in items)
        excluded.append({"items": len(items), "sha256": S.sha(path)})                          # the list's hash and no name
    short = [it for it in by_id.values() if len(ids(tk, D.prompt(it))) <= S.MAX_PROMPT and len(ids(tk, it["reference"])) <= S.MAX_REFERENCE]
    kept, why = fresh(short, list(used.values()))
    held = kept[:aim]
    require(all(D.score_api(it, it["reference"])[0] == 1 and D.score_api(it, "[]")[0] == 0 for it in held), "a reference doesn't score as right")
    counts = {"usable_rows": len(by_id), "within_length": len(short), "used_before": len(used), "left_out": why, "new": len(kept), "taken": len(held),
              "groups": len(set(groups(held))), "largest_group": max(Counter(groups(held)).values(), default=0)}
    if len(kept) < least:
        return None, counts
    made, _ = describe(tk, form, parts["train"], held, parts["val"])
    return {**rules(form, tokenizer), "source": frozen["sources"]["api"], "counts": counts,
            "excluded": excluded, **made}, counts


def build(folder, tokenizer, doc, *, tk, frozen=None):
    """The rows, updates and prompts of a frozen set, made again from the data file. Any difference refuses."""
    form = doc["template"]["form"]
    for k, v in rules(form, tokenizer).items():
        require(doc.get(k) == v, f"the set file's {k} differs")
    by_id, parts = load(folder, frozen or json.loads(S.IDS.read_text()))
    require(all(i in by_id for i in doc["held"]["ids"]), "a test item is missing")
    made, rows = describe(tk, form, parts["train"], [by_id[i] for i in doc["held"]["ids"]], parts["val"])
    for part, want in made.items():
        require(doc.get(part) == want, f"the rows differ: {part}")
    return dict(rows, items={i: by_id[i] for p in ("held", "calibration") for i in doc[p]["ids"]})


# ---- scoring ------------------------------------------------------------------------------------------------------------
def score_row(item, text):
    """``ok``: right by the one scorer. ``form``: 'direct', or 'fenced' when the answer had to be taken out of a block, or None."""
    try:
        ok, why = D.score_api(item, text)
    except TypeError as e:                                          # a list or a dict in a set, "{[1]}": SAPI's frozen scorer raises on it
        require(D.score_api(item, item["reference"])[0] == 1, f"{item['id']}: the item itself doesn't score")
        ok, why = 0, f"parse: {e}"
    return {"id": item["id"], "ok": ok, "why": why, "form": D._body(text, D.API_STARTS)[1]}


def answered(one, doc, part, name, adapter):
    """The rows of one pass, after a look at which prompts it answered and with which adapter. ``part`` is where the set file names the
    prompts. ``one`` holds ``rows``; ``prompts_sha256``, the digest of the token ids the program really gave the model, in the frozen
    order of the items; and ``adapter``, the digest of the adapter file it had loaded, or None for the untrained model."""
    require(isinstance(one, dict) and one.get("prompts_sha256") == doc[part]["prompts_sha256"], f"{name}: not a pass over the {doc[part].get('form', 'raw')} prompts")
    require("adapter" in one and one["adapter"] == adapter, f"{name}: answered with another adapter")
    return one.get("rows")


def by_item(rows, want, name):
    """{id: right}. A row that is missing, extra, doubled or not scored refuses the whole pass."""
    require(isinstance(rows, list), f"{name}: no rows")
    out = {r["id"]: r["ok"] for r in rows}
    require(len(rows) == len(out) == len(want) and set(out) == set(want), f"{name}: not exactly one row for each item")
    require(all(type(v) is int and v in (0, 1) for v in out.values()), f"{name}: a row without a score")
    return out


def spread(d, group):
    """The mean of ``d`` in points and the half-width of its 95 % interval: each item on its own, items of one group together, the wider."""
    n, mean, together = len(d), sum(d) / len(d), Counter()
    for g, v in zip(group, d, strict=True):
        together[g] += v - mean
    half = [196 * math.sqrt(sum(v * v for v in part)) / n for part in ([v - mean for v in d], together.values())]
    return {"items": n, "difference": 100 * mean, "half_width_items": half[0], "half_width_groups": half[1], "half_width": max(half)}


def compare(a, b, doc, names=("a", "b")):
    """Two passes over the same test items, joined by id. Shares and differences are in points, a minus b. The wider of the two
    intervals counts. ``without_close`` is the same difference without the ``CLOSE`` items, and decides nothing."""
    want, group = doc["held"]["ids"], doc["held"]["groups"]
    x, y = by_item(a, want, names[0]), by_item(b, want, names[1])
    n, d = len(want), [x[i] - y[i] for i in want]
    out = spread(d, group)
    rest = [(v, g) for i, v, g in zip(want, d, group, strict=True) if i not in CLOSE]
    out.update({"both": sum(x[i] and y[i] for i in want), "neither": sum(not x[i] and not y[i] for i in want),
                "interval": [out["difference"] - out["half_width"], out["difference"] + out["half_width"]],
                "leaves_out_zero": abs(out["difference"]) > out["half_width"], "without_close": spread(*zip(*rest)) if rest else None})
    sides = [(names[0], 100 * sum(x.values()) / n), (names[1], 100 * sum(y.values()) / n), (f"only_{names[0]}", d.count(1)), (f"only_{names[1]}", d.count(-1))]
    require(len({k for k, _ in sides} - set(out)) == len(sides), f"the names {names} would overwrite a result")
    return {**out, **dict(sides)}


def limits(half):
    """What the bar can't do at this half-width (normal approximation): how often two equal sides would miss it, and how often
    sides that are 3 points apart would pass it."""
    def below(v):
        return (1 + math.erf(v * 1.96 / half / math.sqrt(2))) / 2
    return {"equal_sides_miss": 2 * below(-BAR), "3_points_apart_pass": below(BAR - 3) - below(-BAR - 3)} if half else None


def reading(a, b, raw, chat, doc, sides):
    """The registered rule for two trained sides, over four passes (see ``answered``). ``sides`` names them with their adapters'
    digests, in the order of ``a`` and ``b``. ``raw`` and ``chat`` are the untrained model's in the two prompt forms. The difference and its interval come first, then the bar. A miss is called a difference only when the interval
    leaves out zero, and a pass is never called equal. The gain is judged on the prompt both sides trained on; the chat form is shown.

    ``not_behind``: a side gained enough and scored no more than the bar below the other one on these items. It does not mean as good. A
    side that took less time may say so in any case; only the words about its score need this. ``format_share``: how much of a side's gain
    the untrained model gets from the chat form alone, and None without a gain. It can be below 0 or above 1."""
    names = tuple(sides)
    require(len(set(sides.values()) - {None}) == len(sides) == 2, "two sides need two adapters")
    require(doc["template"]["form"] == "raw" and doc["untrained_also"]["form"] == "chat", "the rule is for sides trained on the raw prompt")
    a, b = (answered(p, doc, "held", name, sides[name]) for p, name in zip((a, b), names, strict=True))
    raw, chat = answered(raw, doc, "held", "untrained", None), answered(chat, doc, "untrained_also", "untrained, chat form", None)
    both = compare(a, b, doc, names)
    lead = both[f"only_{names[0]}"] - both[f"only_{names[1]}"]                             # in whole items, so that a tie is a tie
    n = both["items"]
    gains = {name: {f"over_{how}": compare(side, base, doc, ("trained", "untrained")) for how, base in (("raw", raw), ("chat", chat))}
             for name, side in zip(names, (a, b), strict=True)}
    items = {name: {how: g[how]["only_trained"] - g[how]["only_untrained"] for how in g} for name, g in gains.items()}
    useful = {name: 100 * g["over_raw"] >= GAIN * n for name, g in items.items()}
    share = {name: (g["over_raw"] - g["over_chat"]) / g["over_raw"] if g["over_raw"] > 0 else None for name, g in items.items()}
    within, (low, high) = 100 * abs(lead) <= BAR * n, both["interval"]
    text = (f"{names[0]} minus {names[1]}: {both['difference']:+.1f} points, 95 % interval {low:+.1f} to {high:+.1f}. " +
            (f"Inside the {BAR}-point bar, which does not show that the two are equal" + ("; the interval leaves out zero." if both["leaves_out_zero"] else ".")
             if within else f"Outside the {BAR}-point bar" + (", and a difference: the interval leaves out zero." if both["leaves_out_zero"]
                                                               else ", and not shown to be a difference: the interval holds zero.")) +
            " The interval covers these test items, not a second training run.")
    return {"sides": both, "within_bar": within, "limits": limits(both["half_width"]), "gains": gains, "useful": useful,
            "not_behind": {name: useful[name] and 100 * ahead >= -BAR * n for name, ahead in zip(names, (lead, -lead), strict=True)},
            "format_share": share, "mostly_format": {name: v is not None and v > 0.5 for name, v in share.items()}, "text": text}


def format_counts(rows):
    """How the answers came, apart from whether they are right."""
    return {"right": sum(r["ok"] for r in rows), "right_as_written": sum(r["ok"] for r in rows if r["form"] == "direct"),
            "taken_out_of_a_block": sum(r["form"] == "fenced" for r in rows), "did_not_parse": sum(r["why"].startswith("parse") for r in rows)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("freeze", "build"))
    p.add_argument("data", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("--form", choices=sorted(FORMS))
    p.add_argument("--exclude", type=Path, nargs="*", default=[])
    p.add_argument("--write", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(a.tokenizer / "tokenizer.json"))
    if a.what == "build":
        require(a.out is not None, "build needs --out")
        made = build(a.data, a.tokenizer, json.loads(SET.read_text()), tk=tk)
        with a.out.open("x") as f:
            json.dump(made, f)
        print(f"{len(made['train'])} rows, {len(made['updates'])} updates, {len(made['held'])} test items, all as frozen")
        return 0
    require(a.form is not None, "freeze needs --form")
    doc, counts = freeze(a.data, a.tokenizer, a.form, a.exclude, tk=tk)
    print(json.dumps(counts, indent=1))
    if doc is None:
        print(f"NOTHING FROZEN: fewer than {LEAST} new items")
        return 3
    if a.write:
        with SET.open("x") as f:                                    # never over a set that exists
            f.write(json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n")
        print(f"{SET.name} sha256 {S.sha(SET)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
