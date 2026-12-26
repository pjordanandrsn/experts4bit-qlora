# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The training script of e4b and of Unsloth (bench/fullpass/WHOLERUNS-PREREG.md). Axolotl has a command of its own.

    python whole_train.py e4b|unsloth --rows ROWS.jsonl --settings JSON --seed N --out FOLDER
    python whole_train.py e4b --check --proof PROOF.json --rows ... --out FOLDER      the chosen settings against e4b's plain loop, nothing timed

``e4b`` and ``unsloth`` hold what a user of that library writes. When the adapter is on disk the clock has stopped (``whole_clock.py`` reads the
time of that file). What follows is ours: the adapter in the common form, and the digest of the weights it was trained on."""

import argparse
import dataclasses
import json
import math
import os
import random
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent)]

import whole_sides as W  # noqa: E402

MASKED, CHECK_ROW = -100, 512                              # a label that is not trained on; the longest row of the gradient check
R = W.RECIPE


def saved():
    """The file is closed. The clock reads this line, and a limit that comes later finds a finished run."""
    print(W.SAVED.decode(), flush=True)


def read(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


# ---- e4b --------------------------------------------------------------------------------------------------------------------
def setup(settings):
    from experts4bit_qlora.recipe import QLoRASetup
    return QLoRASetup(r=R["r"], alpha=R["alpha"], attn_4bit=settings["attn_4bit"], keep_layers_under_gb=settings["keep_layers_under_gb"])


def micro_batches(rows, budget):
    """The library's own batches by length and padded tokens, over the rows once."""
    from experts4bit_qlora.train import _BatchStream
    stream, out = _BatchStream(rows, budget, 0, "cpu"), []
    while batch := stream.rows():
        out.append(batch)
    return out


def e4b(rows, settings, seed, out, *, model_id=W.MODEL["e4b"], device="cuda", load_only=False):
    import torch
    from experts4bit_qlora.recipe import prepare_qlora_training
    from experts4bit_qlora.train import _pad_batch, save_adapter
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
    torch.manual_seed(seed)
    pad = AutoTokenizer.from_pretrained(model_id).pad_token_id
    ready = prepare_qlora_training(model_id, setup(settings), device=device)
    if load_only:
        return
    model, trained = ready.model, ready.trainable
    rows = random.Random(seed).sample(rows, len(rows))
    batches, accum = micro_batches(rows, settings["micro_tokens"]), settings["accum"]
    updates = math.ceil(len(batches) / accum)
    optimizer = torch.optim.AdamW(trained, lr=R["lr"], weight_decay=R["weight_decay"])
    schedule = get_cosine_schedule_with_warmup(optimizer, math.ceil(R["warmup"] * updates), updates)
    model.train()
    for i in range(updates):
        part, total = batches[i * accum:(i + 1) * accum], 0.0
        for batch in part:
            ids, labels, mask = _pad_batch(batch, pad, device)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / len(part)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        print({"loss": round(total, 5), "update": i + 1, "of": updates}, flush=True)
    save_adapter(model, str(out), "whole")
    saved()
    if settings["keep_layers_under_gb"] is not None:                         # the setup's report was written before the first forward, so its counts are all 0
        ready.report["kept_layers"] = model._e4b_kept_layers.report()
    return model, {"rows": sum(map(len, batches)), "updates": updates, "packed": False, "setup": ready.report}


# ---- Unsloth ----------------------------------------------------------------------------------------------------------------
def unsloth(rows, settings, seed, out, *, load_only=False):
    from unsloth import FastLanguageModel                  # before the others, as its pages say
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    model, tokenizer = FastLanguageModel.from_pretrained(settings["model"], max_seq_length=R["seq"], load_in_4bit=True)
    if load_only:
        return
    model = FastLanguageModel.get_peft_model(model, r=R["r"], lora_alpha=R["alpha"], lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=seed,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "down_proj"])
    data = Dataset.from_dict({"input_ids": [r["input_ids"] for r in rows], "completion_mask": [[int(t != MASKED) for t in r["labels"]] for r in rows]})
    ratio = {"warmup_ratio": R["warmup"]} if "warmup_ratio" in {f.name for f in dataclasses.fields(SFTConfig)} else {"warmup_steps": R["warmup"]}         # newer releases take the share as a number of steps under 1
    asked = {"packing": settings["packing"], "router_aux_loss_coef": settings["router_aux"]}
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=data, args=SFTConfig(
        output_dir=str(Path(out) / "trainer"), per_device_train_batch_size=settings["micro"], gradient_accumulation_steps=settings["accum"], num_train_epochs=R["epochs"], learning_rate=R["lr"],
        weight_decay=R["weight_decay"], lr_scheduler_type=R["schedule"], logging_steps=1, seed=seed, report_to="none", save_strategy="no", completion_only_loss=True, **ratio,
        **{k: v for k, v in asked.items() if v is not None}))
    trainer.train()
    model.save_pretrained(str(out))
    saved()
    a, given = trainer.args, len(trainer.train_dataset)
    return model, {"rows": given, "updates": trainer.state.global_step, "packed": given < len(rows), "packing_setting": getattr(a, "packing", None),
                   "batch": [a.per_device_train_batch_size, a.gradient_accumulation_steps], "optimizer": str(getattr(a.optim, "value", a.optim))}


# ---- after the clock ----------------------------------------------------------------------------------------------------------
def harness():
    """The benchmark's own code. Imported only once the clock has stopped."""
    sys.path[:0] = [str(ROOT / "bench" / name) for name in ("tc1", "hp1", "common")]
    W.kit_last(ROOT)
    from bench.fullpass import fullpass_train as F
    import tc1_trainer_arm as A
    return A, F


def common_form(model, side, out):
    """The adapter under the names that every library's adapter has here, and the digest of the frozen weights under it."""
    A, F = harness()
    import hp1_lib
    slots, unmapped, _ = A.T.lora_slots(model, A.T.hidden_size_of(model)[0])
    W.require(slots and not unmapped, f"{len(unmapped)} adapter tensors have no place in the common form")
    A.torch.set_num_threads(W.processors())
    path = Path(out) / "common.safetensors"
    hp1_lib.export_canonical(model, slots, str(path), {"framework": side})
    base = F.base_weights(A.T, model)
    print(f"the base weights: {base['bytes'] / 1e9:.0f} GB, digest {base['digest'][:16]}, {base['seconds']} s", flush=True)
    return {"common": str(path), "base": base}


def check_rows(rows, settings, skip=0):
    """Three updates of 16 rows, in the micro-batches of these settings: (rows, rows a micro-batch). A full micro-batch never exceeds the token budget.
    ``skip``: how many such threes come before these."""
    micro = settings["micro_tokens"] // CHECK_ROW
    n = 3 * micro * settings["accum"]
    short = [r for r in rows if len(r["input_ids"]) <= CHECK_ROW][skip * n:(skip + 1) * n]
    W.require(len(short) == n, "too few short rows for the gradient check")
    return short, micro


def released(A, proof):
    """The harness as the check needs it here, and what it was told of each package. The check wants the commit that a package was installed from.
    ``proof`` is what whole_proof.py found right after the install: the package is, file for file, that commit's, or the wheel that the index
    publishes. An install from the index names no commit, and the first 40 digits of that wheel's sha256 stand in its place."""
    from importlib import metadata
    own, seen = types.ModuleType(A.__name__), {}
    vars(own).update(vars(A))

    def identity(package):
        if package not in seen:
            W.require(A.installed_commit(package) in (None, proof[package].get("commit")) and proof[package]["version"] == metadata.version(package), f"{package} is not what was proven after the install")
            seen[package] = proof[package]
        return seen[package].get("commit") or seen[package]["sha256"][:40]
    own.installed_commit = identity
    return own, seen


def check(rows, settings, out, proof, *, model_of=None, skip=0, loop=None, plain=None):
    """The full pass's gradient check, on the model as these settings make it: every module of the fast path against e4b's plain loop. ``loop``, ``plain``:
    in place of the training loop and of the way back to the plain one, for planted faults (whole_exact.py)."""
    A, F = harness()
    A, packages = released(A, proof)
    rows, micro = check_rows(rows, settings, skip)

    def ours(a):
        from experts4bit_qlora.recipe import prepare_qlora_training
        from transformers import AutoTokenizer
        ready = prepare_qlora_training(W.MODEL["e4b"], setup(settings), device=A.T.DEV)
        print("the model is loaded, now the fast path", flush=True)
        return ready.model, {"n_layers": A.T.n_layers_of(ready.model.config)[0], "n_patched": ready.report["fused_expert_modules"], "tokenizer_obj": AutoTokenizer.from_pretrained(W.MODEL["e4b"])}

    def back(model):
        from experts4bit_qlora import disable_fast_train
        print("the fast path is done, now the plain loop, twice", flush=True)
        return (plain or disable_fast_train)(model)
    a = F.options(A, "e4b", model=W.MODEL["e4b"], revision="main", out=out, steps=F.GRADIENT_STEPS, micro=micro, accum=settings["accum"])
    a.alpha = R["alpha"]
    return {**F.gradients(A, a, model_of or ours, [{**r, "id": i} for i, r in enumerate(rows)], loop, out=out, plain=back), "packages": packages}


def only_too_far(got):
    """Whether a check failed by nothing but distances beyond the bars, which nobody has calibrated for whole modules on the full model yet."""
    far = {f"against the plain loop: {w}" for w in (got["against_plain"] or {}).get("too_far") or ()}
    return bool(got["wrong"]) and set(got["wrong"]) <= far


def note(out, facts):
    new = Path(out) / "facts.json.new"
    new.write_text(json.dumps(facts, default=str), encoding="utf-8")
    new.replace(Path(out) / "facts.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("side", choices=("e4b", "unsloth"))
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--settings", type=json.loads, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--proof", type=Path, help="what whole_proof.py wrote, for --check")
    ap.add_argument("--load-only", action="store_true", help="download and load the model, and stop")
    o = ap.parse_args(argv)
    o.out.mkdir(parents=True, exist_ok=True)
    if o.check:
        got = {**check(read(o.rows), o.settings, o.out, json.loads(o.proof.read_text(encoding="utf-8"))), "e4b": W.e4b_used(ROOT)}
        got["only_too_far"] = only_too_far(got)
        (o.out / "gradients.json").write_text(json.dumps(got, default=str), encoding="utf-8")
        print("the gradients hold" if got["holds"] else "THE GRADIENTS DO NOT HOLD: " + "; ".join(got["wrong"]))
        return 0 if got["holds"] else 1
    train = {"e4b": e4b, "unsloth": unsloth}[o.side]
    if o.load_only:
        train([], o.settings, o.seed, o.out, load_only=True)
        return 0
    model, facts = train(read(o.rows), o.settings, o.seed, o.out)
    if "torch" in sys.modules:
        facts["threads"] = sys.modules["torch"].get_num_threads()                    # what the side itself trained with
    note(o.out, facts)                                     # what follows has a time limit of its own, and the counts must not be lost with it
    if W.NOT_SCORED in os.environ:
        return 0
    try:
        facts.update(common_form(model, o.side, o.out))
    except Exception as e:                                 # the run is over and stands
        facts["no_common_form"] = f"{type(e).__name__}: {e}"[:2000]
    note(o.out, facts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
