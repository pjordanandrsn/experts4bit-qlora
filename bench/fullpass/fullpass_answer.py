# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The answers of the full pass (FULLPASS-PREREG.md): one program for both sides, and the test in each library's own loader.

    first           the untrained model answers the first batch. That times a decoding step, and the answers are thrown away
    own LIBRARY     the library loads its own saved adapter and answers the first 32 calibration rows
    all             one process on e4b's 4-bit model: the calibration rows twice and the test items once with each adapter, then the
                    test items with no adapter, on the raw prompt and on the chat prompt

The decoder is SAPI's (``bench/sapi/sapi_run.py``, ``complete``). What a pass records about its prompts is read from what the model was
given, not from the files that the prompts came from.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / "bench" / "tc1", ROOT / "bench" / "hp1"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from bench.fullpass import fullpass_set as F  # noqa: E402
from bench.fullpass.fullpass_set import require  # noqa: E402

LOADER_ROWS, SMALL, ALLOWED = 32, 8, 3                     # the loader test: its rows, the common program's second batch size, and its two limits
STOPPED = 3                                                # the exit code of a process that stopped for the time left


# ---- one pass -----------------------------------------------------------------------------------------------------------
class Given:
    """The model as the decoder sees it, with a record of every batch it was given and how long that took."""

    def __init__(self, torch, model):
        self.torch, self.model, self.batches, self.batch_s, self.steps = torch, model, [], [], []

    training = property(lambda self: self.model.training)

    def eval(self):
        return self.model.eval()

    def train(self, mode=True):
        return self.model.train(mode)

    def generate(self, input_ids, attention_mask, **k):
        self.batches.append([ids[m.bool()].tolist() for ids, m in zip(input_ids, attention_mask, strict=True)])
        t = time.monotonic()
        out = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **k)
        if out.is_cuda:
            self.torch.cuda.synchronize()
        self.batch_s.append(time.monotonic() - t)
        self.steps.append(int(out.shape[1] - input_ids.shape[1]))
        return out


def one_pass(torch, model, tok, made, doc, part, who, *, device, first=None, batches=None, batch=F.BATCH, adapter=None):
    """Greedy answers to one part of the set, scored. ``first`` takes only its first rows, and ``batches`` only the first of its frozen batches.
    Prompts or batches other than the frozen ones refuse."""
    from bench.sapi import sapi_run as S
    prompts, form, whole = made[part][:first], doc["untrained_also"]["form"] if part == "untrained_also" else doc["template"]["form"], first is batches is None
    if batches is not None:
        keep = {i for b in F.batches(prompts)[:batches] for i in b}
        prompts = [p for p in prompts if p["id"] in keep]
    items, order = [made["items"][p["id"]] for p in prompts], [i for b in F.batches(prompts) for i in b]
    given = Given(torch, model)
    t = time.monotonic()
    texts, steps = S.complete(torch, given, tok, items, form, batch=batch, cap=F.CAP, device=device)
    wall = time.monotonic() - t
    seen = dict(zip(order, (ids for b in given.batches for ids in b), strict=True))
    want, digest = {p["id"]: p["input_ids"] for p in prompts}, F.digest([seen[p["id"]] for p in prompts])
    require(seen == want and (not whole or digest == doc[part]["prompts_sha256"]), f"{who} {part}: the model was given other prompts than the frozen ones")
    ids = [order[k:k + batch] for k in range(0, len(order), batch)]
    require([len(b) for b in given.batches] == [len(b) for b in ids] and (not whole or batch != F.BATCH or F.digest(ids) == doc[part]["batches_sha256"]),
            f"{who} {part}: other batches than the frozen ones")
    rows = [{**F.score_row(it, m["text"]), "tokens": m["tokens"], "text": m["text"]} for it, m in zip(items, texts, strict=True)]
    return {"who": who, "part": part, "form": form, "batch": batch, "cap": F.CAP, "adapter": adapter, "prompts_sha256": digest, "batches_sha256": F.digest(ids),
            "rows": rows, "right": sum(r["ok"] for r in rows), "steps": steps, "steps_per_batch": given.steps, "batch_s": given.batch_s, "wall_s": wall}


def losses(torch, model, rows, device):
    """The loss of each row over its trained tokens, and over all of them. One row a forward. Reported only."""
    was, sums, counts = model.training, [], []
    model.eval()
    with torch.no_grad():
        for r in rows:
            logits = model(input_ids=torch.tensor([r["input_ids"]], device=device), use_cache=False).logits[0, :-1].float()
            labels = torch.tensor(r["labels"][1:], device=logits.device)
            sums.append(float(torch.nn.functional.cross_entropy(logits, labels, ignore_index=-100, reduction="sum")))
            counts.append(int((labels != -100).sum()))
    model.train(was)
    return {"loss": sum(sums) / sum(counts), "per_row": [s / n for s, n in zip(sums, counts, strict=True)], "trained": counts}


def loss_or_why(*a):
    """``losses``, or why there is none. It decides nothing, so nothing may be lost over it."""
    try:
        return losses(*a)
    except Exception as e:
        return {"loss": None, "error": f"{type(e).__name__}: {e}"[:2000]}


# ---- the time left ---------------------------------------------------------------------------------------------------------
def seconds_per_step(passes):
    """The slowest batch so far, in seconds a decoding step."""
    return max(s / n for p in passes for s, n in zip(p["batch_s"], p["steps_per_batch"], strict=True))


def worst(items, step_s, batch=F.BATCH):
    """Every batch runs to the cap."""
    return -(-items // batch) * F.CAP * step_s


def everything(made, step_s):
    """All passes of ``all``: 32 rows twice and the test items once a side, then the test items twice without an adapter."""
    n = len(made["held"])
    return 2 * (worst(LOADER_ROWS, step_s) + worst(LOADER_ROWS, step_s, SMALL) + worst(n, step_s)) + 2 * worst(n, step_s)


def fits(items, step_s, left, batch=F.BATCH):
    return worst(items, step_s, batch) <= left


# ---- adapters in the common program ---------------------------------------------------------------------------------------------
def slots(T, model):
    out, unmapped, _ = T.lora_slots(model, T.hidden_size_of(model)[0])
    require(out and not unmapped and all(s["sel"][0] in ("index", "all") for s in out), "this is not e4b's adapter layout")
    return out


def fp32(model):
    """Both sides' adapters are held in fp32 here, whatever they were trained in."""
    for n, p in model.named_parameters():
        if "lora" in n:
            p.data = p.data.float()


def forget(model):
    """e4b remembers whether an adapter is zero, and then answers with the base alone. Copied values don't clear that. ``train()`` does."""
    model.train(True)
    model.eval()


def put(T, model, path):
    """One side's adapter, from its common form, into e4b's model. Every value is compared after the copy."""
    import hp1_lib as H
    torch = T.torch
    fp32(model)
    tensors, scalings, meta = H.load_canonical(str(path), "cpu")
    used, modules = set(), {}
    with torch.no_grad():
        for s in slots(T, model):
            layer, kind, expert = s["key"]
            key = f"{layer}.{kind}"
            require(key + ".A" in tensors and key + ".B" in tensors, f"{key} is missing from the adapter")
            if s["module"] not in modules:
                modules[s["module"]] = H.slot_scaling(model, s)
            require(modules[s["module"]] == scalings[key], f"{key}: another scaling")
            for half, there in ((".A", H._slot_A(s)), (".B", H._slot_B(s))):
                v = tensors[key + half]
                used.add(key + half)
                if expert >= 0:
                    require(v.ndim == 3 and expert < v.shape[0], f"{key}: another shape")
                    v = v[expert]
                require(v.shape == there.shape, f"{key}: another shape")
                there.copy_(v)
                require(there.dtype == torch.float32 and torch.equal(there.cpu(), v), f"{key}: the values changed on their way in")
    require(used == set(tensors), f"{len(set(tensors) - used)} tensors of the adapter have no place in this model")
    forget(model)
    return {"sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "n_slots": len(slots(T, model)), "meta": meta,
            "types": sorted({str(p.dtype) for n, p in model.named_parameters() if "lora" in n})}


def clear(T, model):
    """No adapter: every B is zero, so nothing is added to the base."""
    fp32(model)
    for s in slots(T, model):
        s["B"].data.zero_()
    forget(model)


# ---- the test in each library's own loader -------------------------------------------------------------------------------------
def loader_rule(whole, small, own):
    """*a*: rows whose score differs between the common program's two passes. *b*: rows whose score differs between the library's own
    answers and the common program's one batch. The side passes when a is at most 3 and b at most a + 3: against a program that disagrees with
    itself the test would mean little. Without all 32 answers it does not pass."""
    def right(p):
        return {r["id"]: r["ok"] for r in p["rows"]}
    base, other = right(whole), right(small)
    require(len(base) == LOADER_ROWS and set(base) == set(other) and whole["prompts_sha256"] == small["prompts_sha256"], "the common program's two passes differ in their rows")
    a = [i for i in base if base[i] != other[i]]
    if own is None or own["prompts_sha256"] != whole["prompts_sha256"] or set(right(own)) != set(base):
        return {"a": a, "b": None, "both": None, "passes": False, "why": "the library did not answer these 32 rows"}
    mine = right(own)
    b = [i for i in base if base[i] != mine[i]]
    why = (f"the common program changed {len(a)} of its own scores between two batch sizes" if len(a) > ALLOWED else
           f"{len(b)} scores differ from the library's own, more than {len(a)} + {ALLOWED}" if len(b) > len(a) + ALLOWED else None)
    return {"a": a, "b": b, "both": sorted(set(a) & set(b)), "passes": why is None, "why": why}


# ---- the processes ---------------------------------------------------------------------------------------------------------------
def load_common(A, doc, out):
    """e4b's 4-bit model as its training loads it, its kernels on every expert stack, and the digest of its base weights."""
    from bench.fullpass import fullpass_train as TR
    T = A.T
    a = TR.options(A, "e4b", model=doc["model"]["id"], revision=doc["model"]["revision"], out=out, steps=1, micro=F.MICRO, accum=F.ACCUM)
    model, x = T.load_e4b(a)
    require(x["n_patched"] == x["n_layers"], f"e4b's kernels took {x['n_patched']} of {x['n_layers']} expert stacks")
    clear(T, model)
    return model, T, TR.base_weights(T, model)


def load_own(A, doc, out, library, adapters):
    """The library's own loader on the file it saved itself. (model, the harness, what was loaded)."""
    from bench.fullpass import fullpass_train as TR
    T, folder = A.T, Path(adapters) / library
    if library == "e4b":
        a = TR.options(A, "e4b", model=doc["model"]["id"], revision=doc["model"]["revision"], out=out, steps=1, micro=F.MICRO, accum=F.ACCUM)
        model, x = T.load_e4b(a)
        require(x["n_patched"] == x["n_layers"], f"e4b's kernels took {x['n_patched']} of {x['n_layers']} expert stacks")
        path = folder / "adapter_fullpass.pt"
        saved = TR.saved_tensors(T.torch, path)
        _, unexpected = model.load_state_dict(saved, strict=False)
        require(not unexpected, f"{len(unexpected)} tensors of the file have no place in the model")
    else:
        from unsloth import FastLanguageModel
        path = folder / "adapter_model.safetensors"
        saved = TR.saved_tensors(T.torch, path)
        model, _ = FastLanguageModel.from_pretrained(model_name=str(folder), max_seq_length=2048, dtype=T.torch.bfloat16, load_in_4bit=True)
        FastLanguageModel.for_inference(model)
    model.eval()
    return model, T, {"file": path.name, "differs": TR.same_values(T.torch, saved, TR.live_tensors(library, model))}


def run(torch, A, tok, made, rows, doc, what, library, *, adapters, out, deadline, rest=0.0):
    """One process. Each pass is written as soon as it is done, so a box that ends early leaves what it has. ``first`` says whether all passes
    and ``rest``, the seconds that everything else on the box may take, still fit."""
    def write(name, d):
        new = Path(out) / f"{name}.json.new"
        new.write_text(json.dumps(d))
        os.replace(new, Path(out) / f"{name}.json")        # a process that is stopped here leaves the file before this one, whole
    t0 = time.monotonic()
    if what == "own":
        got = {"library": library, "pass": None, "loss": None, "loaded": None, "error": None}
        try:
            model, T, got["loaded"] = load_own(A, doc, out, library, adapters)
            got["pass"] = one_pass(torch, model, tok, made, doc, "calibration", library, device=T.DEV, first=LOADER_ROWS)
        except Exception as e:                             # whatever a library raises here is the test's answer
            got["error"] = f"{type(e).__name__}: {e}"[:2000]
        got["seconds"] = time.monotonic() - t0             # the test's own time ends with the answers
        write(f"own-{library}", got)
        if got["pass"]:
            write(f"own-{library}", {**got, "loss": loss_or_why(torch, model, rows, T.DEV)})
        return True
    model, T, base = load_common(A, doc, out)
    if what == "first":
        clear(T, model)
        p = one_pass(torch, model, tok, made, doc, "held", "untrained", device=T.DEV, batches=1)
        step_s, left = seconds_per_step([p]), deadline - time.monotonic()
        need = {"passes": everything(made, step_s), "rest": rest}
        ok = sum(need.values()) <= left
        write("first", {"base": base, "batch": F.batches(made["held"])[0], "load_s": time.monotonic() - t0 - p["wall_s"], "steps": p["steps"], "batch_s": p["batch_s"], "steps_per_batch": p["steps_per_batch"],
                        "step_s": step_s, "need_s": need, "left_s": left, "fits": ok})
        print(f"a step of {F.BATCH} takes {step_s:.3f} s: {need['passes']:.0f} s for all passes at the cap and {rest:.0f} s for the rest, {left:.0f} s left", flush=True)
        return ok
    timed = [json.loads((Path(out) / "first.json").read_text())]
    common = {"base": base, "sides": {}, "stopped": None}

    def go(part, who, adapter, name, **k):
        n = len(made[part][:k.get("first")])
        if common["stopped"] is None and not fits(n, seconds_per_step(timed), deadline - time.monotonic(), k.get("batch", F.BATCH)):
            common["stopped"] = f"{who} {part}"
        if common["stopped"] is None:
            write("common", {**common, "stopped": f"{who} {part}"})                             # what stands if this process is stopped in this pass
            p = one_pass(torch, model, tok, made, doc, part, who, device=T.DEV, adapter=adapter, **k)
            timed.append(p)
            write(name, p)
            print(f"{who} {part}: {p['right']} of {n} right in {p['wall_s']:.0f} s", flush=True)
    for who in ("e4b", "unsloth"):
        if common["stopped"] is None:
            side = common["sides"][who] = {"adapter": put(T, model, Path(adapters) / who / "common.safetensors")}
            sha = side["adapter"]["sha256"]
            go("calibration", who, sha, f"{who}-calibration-{F.BATCH}", first=LOADER_ROWS)
            go("calibration", who, sha, f"{who}-calibration-{SMALL}", first=LOADER_ROWS, batch=SMALL)
            side["loss"] = loss_or_why(torch, model, rows, T.DEV)
            go("held", who, sha, f"{who}-held")
    if common["stopped"] is None:
        clear(T, model)
        go("held", "untrained", None, "untrained-held")
        go("untrained_also", "untrained", None, "untrained-untrained_also")
    write("common", common)
    return common["stopped"] is None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("first", "own", "all"))
    ap.add_argument("library", nargs="?", choices=("e4b", "unsloth"))
    ap.add_argument("--made", required=True, help="what fullpass_set.py build wrote")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, required=True, help="this machine's time.monotonic() when the last pass must be over")
    ap.add_argument("--rest", type=float, default=0.0, help="first: the seconds that everything but the passes may still take")
    o = ap.parse_args(argv)
    require((o.what == "own") == (o.library is not None), "own needs a library, and only own takes one")
    if o.library == "unsloth":
        import unsloth  # noqa: F401  (before transformers, as its own users import it)
    import tc1_trainer_arm as A
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    doc, made = json.loads((Path(__file__).parent / "fullpass_set.json").read_text()), json.loads(Path(o.made).read_text())
    tk = Tokenizer.from_file(str(Path(o.tokenizer) / "tokenizer.json"))
    rows = [F.encode(tk, doc["template"]["form"], made["items"][p["id"]]) for p in made["calibration"]]
    require(A.torch.cuda.is_available(), "no CUDA device")
    Path(o.out).mkdir(parents=True, exist_ok=True)
    done = run(A.torch, A, AutoTokenizer.from_pretrained(o.tokenizer), made, rows, doc, o.what, o.library, adapters=o.adapters, out=o.out, deadline=o.deadline, rest=o.rest)
    return 0 if done else STOPPED


if __name__ == "__main__":
    sys.exit(main())
