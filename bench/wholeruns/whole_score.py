# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The score of one trained model, or of the untrained one (bench/fullpass/WHOLERUNS-PREREG.md, *The race*). No race times anything here.

    python whole_score.py untrained --part development|loss|held --items ITEMS.json --tokenizer FOLDER --out FILE
    python whole_score.py common|own --run RUN.json --part ...                   an adapter in the common program, or a model in its own library

``development``: the loss on the 800 development items and answers to the first 400. ``held``: the same loss, and answers to all 821 test items.
``loss``: the loss on the 800 alone, for the untrained model on the two boxes that take its answers from e4b's.
``few``: the first eight development items alone, to see that a trained model can be scored at all before more is trained. Nothing is decided by it.
The untrained model answers those on the chat prompt too. Prompts, decoder, batches and scoring are the full pass's.

The losses come first, then the answers, with a line for every hundred losses and for every batch. ``--seconds``: how long this process may take. After
the first batch the log says how long the answers take if all of them run to the cap. The untrained model's do, since it rarely ends one by itself, so
its score stops right there (exit code 5) if that is longer than the time left. A trained model's end sooner, and its score goes on."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent)]

import whole_sides as W  # noqa: E402

W.kit_last(ROOT)

DEV_ANSWERS, FEW = 400, 8
DEV_ROWS, BATCH = 800, 32                                  # of the losses, and of the full pass's answers
BEGAN = time.monotonic()


class Told:
    """The model as the full pass's program uses it, with a line in the log for what it has done. ``batches`` and ``cap``: the answers still to come.
    ``left``: gives the seconds that are left, or None. ``stop``: end the process if the answers at the cap need more."""

    def __init__(self, model, *, rows, batches, cap, left=lambda: None, stop=False):
        self.model, self.rows, self.batches, self.cap, self.left, self.stop = model, rows, batches, cap, left, stop
        self.lost, self.answered, self.began, self.lost_s, self.step_s = 0, 0, time.monotonic(), 0.0, 0.0

    training = property(lambda self: self.model.training)

    def eval(self):
        return self.model.eval()

    def train(self, mode=True):
        return self.model.train(mode)

    def __call__(self, *a, **k):
        t = time.monotonic()
        out, self.lost = self.model(*a, **k), self.lost + 1
        self.lost_s += time.monotonic() - t
        if self.lost % 100 == 0 or self.lost == self.rows:
            print(f"loss {self.lost} of {self.rows} after {time.monotonic() - self.began:.0f} s", flush=True)
        return out

    def generate(self, input_ids, **k):
        t = time.monotonic()
        out = self.model.generate(input_ids=input_ids, **k)
        steps, took, left = int(out.shape[1] - input_ids.shape[1]), time.monotonic() - t, self.left()
        self.answered, self.step_s = self.answered + 1, max(self.step_s, took / max(1, steps))
        print(f"batch {self.answered} of {self.batches}: {input_ids.shape[0]} answers, {steps} steps in {took:.1f} s, {took / max(1, steps):.3f} s a step", flush=True)
        if self.answered == 1 and left is not None:
            needs = (self.batches - 1) * self.cap * took / max(1, steps)
            print(f"forecast: the other {self.batches - 1} batches take {needs:.0f} s if every one runs to the cap, and {left:.0f} s are left", flush=True)
            if self.stop and needs > left:
                raise SystemExit(W.TOO_LONG)
        return out

    def whole(self):
        """What a whole development score takes at this pace if every answer runs to the cap, without the load."""
        return DEV_ROWS * self.lost_s / max(1, self.lost) + math.ceil(DEV_ANSWERS / BATCH) * self.cap * self.step_s


def axolotl_scoring(config, run):
    """The run's own config, turned to what it delivered: the merged checkpoint as a model of its own, or the adapter on its base. The rest stays as it was
    trained with, the rows as well: Axolotl's page says so, and it refuses a config that names none, also where it only reads (WHOLERUNS-AMENDMENT-5.md)."""
    c = {k: v for k, v in config.items() if k != "nvfp4_merge_aware"}
    if W.merges(run["settings"]):
        return {**{k: v for k, v in c.items() if k != "adapter" and not k.startswith("lora_")}, "base_model": run["result"]}
    return {**c, "lora_model_dir": str(Path(run["result"]).parent)}


def own(run, tmp, device="cuda"):
    """The model as its own library loads it. (model, device). e4b's branch gives no score (``whole_sides.scorer``): it shows that its file loads again."""
    side, settings, result = run["side"], run["settings"], Path(run["result"])
    if side == "e4b":
        import torch
        import whole_train as TR
        from bench.fullpass import fullpass_train as F
        from experts4bit_qlora.recipe import prepare_qlora_training
        model = prepare_qlora_training(W.MODEL["e4b"], TR.setup({**settings, "keep_layers_under_gb": None}), device=device).model
        saved = F.saved_tensors(torch, result)
        _, unexpected = model.load_state_dict(saved, strict=False)
        differs = f"{len(unexpected)} tensors have no place in the model" if unexpected else F.same_values(torch, saved, F.live_tensors("e4b", model))
        W.require(not differs, f"e4b did not load its own adapter: {differs}")
    elif side == "unsloth":
        from unsloth import FastLanguageModel
        model, _ = FastLanguageModel.from_pretrained(str(result.parent), max_seq_length=W.RECIPE["seq"], load_in_4bit=True)
        FastLanguageModel.for_inference(model)
    else:
        from axolotl.cli.config import load_cfg
        from axolotl.cli.utils import load_model_and_tokenizer
        path = Path(tmp) / "scoring.yaml"
        path.write_text(json.dumps(axolotl_scoring(json.loads((Path(run["folder"]) / "config.yaml").read_text(encoding="utf-8")), run)), encoding="utf-8")
        cfg = load_cfg(str(path), inference=True, rl=None)
        cfg.sample_packing = False
        model, *_ = load_model_and_tokenizer(cfg=cfg, inference=True)
        model, device = model.to(cfg.device, dtype=cfg.torch_dtype), cfg.device
    model.eval()
    return model, device


def common_model(A, doc, out):
    """The full pass's common program, with this plan's alpha: (model, the digest of its base weights). No adapter is in it."""
    from bench.fullpass import fullpass_answer as F
    from bench.fullpass import fullpass_train as TR
    a = TR.options(A, "e4b", model=doc["model"]["id"], revision=doc["model"]["revision"], out=out, steps=1, micro=1, accum=1)
    a.alpha = W.RECIPE["alpha"]
    model, x = A.T.load_e4b(a)
    W.require(x["n_patched"] == x["n_layers"], f"e4b's kernels took {x['n_patched']} of {x['n_layers']} expert stacks")
    F.clear(A.T, model)
    return model, TR.base_weights(A.T, model)


def score(torch, model, tok, made, doc, part, who, device, *, chat=False, left=lambda: None):
    from bench.fullpass import fullpass_answer as F
    from bench.fullpass import fullpass_set as S

    def parsed(p):
        """How many answers are calls at all, right or not."""
        return len(p["rows"]) - S.format_counts(p["rows"])["did_not_parse"]
    few, alone = part == "few", part == "loss"
    rows, asked = made["development_rows"][:FEW if few else None], 0 if alone else FEW if few else DEV_ANSWERS if part == "development" else len(made[part])
    model = Told(model, rows=len(rows), batches=-(-asked // S.BATCH) * (2 if chat else 1), cap=S.CAP, left=left, stop=who == "untrained")
    loss = F.losses(torch, model, rows, device)
    if alone:
        return {"who": who, "loss": loss, "right": None, "parsed": None}
    p = F.one_pass(torch, model, tok, made, doc, "development" if few else part, who, device=device, first=FEW if few else DEV_ANSWERS if part == "development" else None)
    out = {"who": who, "loss": loss, "right": p["right"], "parsed": parsed(p), "answers": p, "whole_s": model.whole()}
    if chat:
        q = F.one_pass(torch, model, tok, made, doc, "untrained_also", who, device=device)
        out["chat"] = {**q, "parsed": parsed(q)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("untrained", "common", "own"))
    ap.add_argument("--run", type=Path)
    ap.add_argument("--part", choices=("development", "loss", "held", "few"), required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, help="how long this process may take")
    ap.add_argument("--model", help="the rehearsal's small model, in place of the common program's own")
    o = ap.parse_args(argv)
    run = json.loads(o.run.read_text(encoding="utf-8")) if o.run else None
    W.require((run is None) == (o.what == "untrained"), "a trained model needs --run, and only a trained one")
    W.require(o.part != "loss" or run is None, "a trained model is never scored by its loss alone")
    if o.what == "own" and run["side"] == "unsloth":
        import unsloth  # noqa: F401  (before transformers, as its own users import it)
    import torch
    from transformers import AutoTokenizer
    made, doc, base = json.loads(o.items.read_text(encoding="utf-8")), json.loads((ROOT / "bench/fullpass/fullpass_set.json").read_text(encoding="utf-8")), None
    if o.model:
        doc = {**doc, "model": {"id": o.model, "revision": "main"}}
    o.out.parent.mkdir(parents=True, exist_ok=True)
    if o.what == "own":
        model, device = own(run, o.out.parent)
    else:
        import whole_train as TR
        from bench.fullpass import fullpass_answer as F
        A, _ = TR.harness()
        model, base = common_model(A, doc, str(o.out.parent))
        print(f"the base weights: {base['bytes'] / 1e9:.0f} GB, digest {base['digest'][:16]}, {base['seconds']} s", flush=True)
        device = A.T.DEV
        if run:
            F.put(A.T, model, run["facts"]["common"])
    who = run["side"] if run else "untrained"
    got = {"how": o.what, "base": base, "e4b": W.e4b_used(ROOT), **score(torch, model, AutoTokenizer.from_pretrained(o.tokenizer), made, doc, o.part, who, device, chat=o.part == "held" and not run,
                                                                             left=lambda: o.seconds and o.seconds - (time.monotonic() - BEGAN))}
    o.out.write_text(json.dumps(got), encoding="utf-8")
    print(f"{who} ({o.what}): loss {got['loss']['loss']:.4f}" + (f", {got['right']} of {len(got['answers']['rows'])} right" if "answers" in got else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
