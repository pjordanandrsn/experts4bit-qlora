# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""VSQ's task: a sentence about a video game becomes ``function(attribute[value, ...], ...)``. Prompts, scorer and item rules.

Pure Python: no torch, no model, no network. An answer is right when it means what the reference means: the same function and the
same attributes with the same values, in any order, whatever the case and the spacing. ``strict`` asks for the reference's order as well."""

import hashlib
import json
import re

FUNCTIONS = ("inform", "confirm", "give_opinion", "recommend", "request", "request_attribute", "request_explanation", "suggest", "verify_attribute")
LISTS = ("genres", "platforms", "player_perspective")          # a comma separates values here; anywhere else it belongs to the value
ATTRIBUTES = ("name", "release_year", "exp_release_date", "developer", "esrb", "rating", "genres", "player_perspective", "has_multiplayer", "platforms",
              "available_on_steam", "has_linux_release", "has_mac_release", "specifier")

SHORT = "Write what the sentence says about video games as function(attribute[value], ...).\n\n### Sentence:\n{sentence}\n\n### Meaning:\n"
FULL = ("Write what the sentence says about video games as one function(attribute[value], ...) and nothing else.\n\n"
        "Functions: " + ", ".join(FUNCTIONS) + ".\nAttributes: " + ", ".join(ATTRIBUTES) + ".\n"
        "Take only attributes that the sentence mentions. An attribute that is asked about without a value has empty brackets. "
        "Several values are separated by commas.\n\n{examples}### Sentence:\n{sentence}\n\n### Meaning:\n")

HEAD = re.compile(r"\s*([A-Za-z_]\w*)\s*\(")
KNOWN = re.compile(r"(?<!\w)(?:" + "|".join(FUNCTIONS) + r")\s*\(", re.IGNORECASE)
END = re.compile(r"\s*\)")
SLOT = re.compile(r"\s*([A-Za-z_]\w*)\s*\[([^\[\]]*)\]\s*")


def _fold(text):
    return " ".join(text.split()).casefold()


def scan(text):
    """``(function, ((attribute, (value, ...)), ...), end)`` of a call at the very start of ``text``, or None. ``end`` is where it closes."""
    m = HEAD.match(text)
    if not m:
        return None
    slots, at = [], m.end()
    if (e := END.match(text, at)):
        return m.group(1), (), e.end()
    while (s := SLOT.match(text, at)):
        name, raw = s.group(1), s.group(2)
        values = raw.split(",") if _fold(name) in LISTS else [raw]
        slots.append((name, tuple(" ".join(v.split()) for v in values if v.strip())))
        at = s.end()
        if text[at:at + 1] == ")":
            return m.group(1), tuple(slots), at + 1
        if text[at:at + 1] != ",":
            return None
        at += 1
    return None


def answer(text):
    """The answer in a completion, read as ``scan`` does: the first complete call of a known function before the next section. What stands in front of
    it is not held against a model: the untrained one likes to introduce its answer, and the gain from training must not be a gain in manners."""
    text = text.split("\n###")[0]
    for m in KNOWN.finditer(text):
        if (got := scan(text[m.start():])):
            return got
    return None


def loose(got):
    """What a call says, without order, case or spacing: ``(function, sorted attributes with their sorted values)``."""
    return _fold(got[0]), tuple(sorted((_fold(a), tuple(sorted(map(_fold, v)))) for a, v in got[1]))


def tight(got):
    """The same with the order kept."""
    return _fold(got[0]), tuple((_fold(a), tuple(map(_fold, v))) for a, v in got[1])


def meaning(mr):
    return loose(scan(mr))


def score(item, text):
    """``{'right', 'strict', 'parsed'}`` of one completion."""
    got, want = answer(text), scan(item["meaning"])
    return {"right": got is not None and loose(got) == loose(want), "strict": got is not None and tight(got) == tight(want), "parsed": got is not None}


def finished(text):
    """True once nothing that follows can change the score: the answer has closed, or a new section has begun."""
    return answer(text) is not None or "\n###" in text


def item(row, part):
    """An item of one row (``gem_id``, ``mr``, ``ref``), or the reason it is left out. A reference that the scorer cannot read never becomes a test."""
    mr, ref = " ".join(row["mr"].split()), " ".join(row["ref"].split())
    got = scan(mr)
    if got is None or got[2] != len(mr):
        return None, "the reference does not parse"
    if _fold(got[0]) not in FUNCTIONS or any(_fold(a) not in ATTRIBUTES for a, _ in got[1]):
        return None, "a function or attribute that the prompt does not name"
    if not ref:
        return None, "no sentence"
    return {"id": row["gem_id"], "part": part, "sentence": ref, "meaning": mr, "structure": structure(mr)}, None


def structure(mr):
    """The id under which sentences that say the same thing are counted together when errors are computed."""
    return hashlib.sha256(json.dumps(meaning(mr)).encode()).hexdigest()[:16]


def bare(mr):
    """The meaning without the names of the game and its maker: what the authors' split never shares between its parts."""
    f, slots = meaning(mr)
    return f, tuple((a, None if a in ("name", "developer") else v) for a, v in slots)


def label(mr):
    """True for a meaning without a single value, like ``request_attribute(esrb[])``. There are ten of them in the whole set, so the parts cannot
    but share them, and knowing one gives no answer away. A rule against shared meanings would take the function out of training altogether."""
    return not any(v for _, v in meaning(mr)[1])


def _norm(text):
    return re.sub(r"\W+", " ", text).strip().casefold()


def _grams(text):
    t = _norm(text)
    return frozenset(t[i:i + 3] for i in range(len(t) - 2))


def apart(train, held, bar=0.6):
    """The training items that share nothing with ``held``, and a count of what was dropped for which reason: the sentence, the meaning, the meaning
    without the two names, or at least ``bar`` of the sentence's character trigrams. A ``label`` may be shared; its sentences may not."""
    sentences, told = {_norm(it["sentence"]) for it in held}, [it for it in held if not label(it["meaning"])]
    meanings, bares = {it["structure"] for it in told}, {bare(it["meaning"]) for it in told}
    grams = [_grams(it["sentence"]) for it in held]
    kept, why = [], {"sentence": 0, "meaning": 0, "meaning without names": 0, "near copy": 0, "repeated": 0}
    seen = set()
    for it in train:
        g, s = _grams(it["sentence"]), _norm(it["sentence"])
        if s in sentences:
            why["sentence"] += 1
        elif it["structure"] in meanings:
            why["meaning"] += 1
        elif bare(it["meaning"]) in bares:
            why["meaning without names"] += 1
        elif any(min(len(g), len(h)) >= bar * max(len(g), len(h)) and len(g & h) >= bar * len(g | h) for h in grams):
            why["near copy"] += 1
        elif s in seen:
            why["repeated"] += 1
        else:
            kept.append(it)
            seen.add(s)
    return kept, why


def ordered(items, seed):
    """The rows of one seed in their order. Both sides of a pair get the same."""
    return sorted(items, key=lambda it: hashlib.sha256(f"vsq/1:{seed}:{it['id']}".encode()).digest())


def digest(items):
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(it, sort_keys=True, ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()


def prompt(it, examples=None):
    """The training prompt, or with ``examples`` the described one that gives the untrained model its best chance."""
    if examples is None:
        return SHORT.format(sentence=it["sentence"])
    shown = "".join(f"### Sentence:\n{e['sentence']}\n\n### Meaning:\n{e['meaning']}\n\n" for e in examples)
    return FULL.format(examples=shown, sentence=it["sentence"])
