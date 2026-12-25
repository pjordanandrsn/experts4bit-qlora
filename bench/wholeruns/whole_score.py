# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The score of one trained model, or of the untrained one (bench/fullpass/WHOLERUNS-PREREG.md, *The race*). Nothing here is timed.

    python whole_score.py untrained --part development|held --items ITEMS.json --tokenizer FOLDER --out FILE
    python whole_score.py common|own --run RUN.json --part ...                   an adapter in the common program, or a model in its own library

``development``: the loss on the 800 development items and answers to the first 400. ``held``: the same loss, and answers to all 821 test items.
``few``: the first eight development items alone, to see that a trained model can be scored at all before more is trained. Nothing is decided by it.
The untrained model answers those on the chat prompt too. Prompts, decoder, batches and scoring are the full pass's."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent)]

import whole_sides as W  # noqa: E402

W.kit_last(ROOT)

DEV_ANSWERS, FEW = 400, 8


def axolotl_scoring(config, run):
    """The run's own config, turned to what it delivered: the merged checkpoint as a model of its own, or the adapter on its base."""
    c = {k: v for k, v in config.items() if k not in ("nvfp4_merge_aware", "datasets", "dataset_prepared_path")}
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


def score(torch, model, tok, made, doc, part, who, device, *, chat=False):
    from bench.fullpass import fullpass_answer as F
    from bench.fullpass import fullpass_set as S

    def parsed(p):
        """How many answers are calls at all, right or not."""
        return len(p["rows"]) - S.format_counts(p["rows"])["did_not_parse"]
    few = part == "few"
    p = F.one_pass(torch, model, tok, made, doc, "development" if few else part, who, device=device, first=FEW if few else DEV_ANSWERS if part == "development" else None)
    out = {"who": who, "loss": F.losses(torch, model, made["development_rows"][:FEW if few else None], device), "right": p["right"], "parsed": parsed(p), "answers": p}
    if chat:
        q = F.one_pass(torch, model, tok, made, doc, "untrained_also", who, device=device)
        out["chat"] = {**q, "parsed": parsed(q)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("untrained", "common", "own"))
    ap.add_argument("--run", type=Path)
    ap.add_argument("--part", choices=("development", "held", "few"), required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args(argv)
    run = json.loads(o.run.read_text(encoding="utf-8")) if o.run else None
    W.require((run is None) == (o.what == "untrained"), "a trained model needs --run, and only a trained one")
    if o.what == "own" and run["side"] == "unsloth":
        import unsloth  # noqa: F401  (before transformers, as its own users import it)
    import torch
    from transformers import AutoTokenizer
    made, doc, base = json.loads(o.items.read_text(encoding="utf-8")), json.loads((ROOT / "bench/fullpass/fullpass_set.json").read_text(encoding="utf-8")), None
    o.out.parent.mkdir(parents=True, exist_ok=True)
    if o.what == "own":
        model, device = own(run, o.out.parent)
    else:
        import whole_train as TR
        from bench.fullpass import fullpass_answer as F
        A, _ = TR.harness()
        model, base = common_model(A, doc, str(o.out.parent))
        device = A.T.DEV
        if run:
            F.put(A.T, model, run["facts"]["common"])
    who = run["side"] if run else "untrained"
    got = {"how": o.what, "base": base, "e4b": W.e4b_used(ROOT), **score(torch, model, AutoTokenizer.from_pretrained(o.tokenizer), made, doc, o.part, who, device, chat=o.part == "held" and not run)}
    o.out.write_text(json.dumps(got), encoding="utf-8")
    print(f"{who} ({o.what}): loss {got['loss']['loss']:.4f}, {got['right']} of {len(got['answers']['rows'])} right")
    return 0


if __name__ == "__main__":
    sys.exit(main())
