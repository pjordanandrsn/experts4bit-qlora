# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBL's two hooks into the training arm: ``TC1_ARM_HOOK=kbl_hook:make`` observes a timed draw, ``kbl_hook:gate`` checks an arm's gradients and
trains nothing. Both are lane KML's (kml_hook.py), with three things of its own:

- ``KBL_KEEP`` switches the package's setting on, once the arm has loaded its model: :func:`keep_layers_under`;
- after every training forward it writes down the padded positions and the layers that were kept, as the package counted them;
- the gradient checks run the step that ``kbl_reduce.CHECKED_STEP`` names, whose four micro-batches keep four different numbers of layers."""
import os

import kbl_reduce as red

kml = red.own_copy("kml_hook")
KEPT = []                                                  # [positions, layers kept] of every training forward of this process


def lora_setup(args):
    """The recipe's setup, in the package's words: the training arm builds its model without one."""
    from experts4bit_qlora import QLoRASetup
    return QLoRASetup(r=int(args.r), alpha=int(args.alpha), attn_4bit=True, adapter_dtype="bf16", attention_adapter_dtype="fp32")


def switch_on(model, args):
    arm = os.environ.get("KBL_KEEP")
    if not arm:
        return
    from experts4bit_qlora.engines.keep_layers import keep_layers_under
    # the training arm reads the loss alone and holds no logits
    kept = keep_layers_under(model, red.LIMIT_GB, lora_setup(args), optimizer=args.optim, output_kept=False)
    seen = [0]

    def after(*_):
        if kept.forwards != seen[0]:                       # a held-out forward keeps nothing and is not counted
            seen[0] = kept.forwards
            KEPT.append(list(kept.last))
    model.model.register_forward_hook(after)


def as_it_is(model, whole, _kml=kml.as_it_is):
    kept = getattr(model, "_e4b_kept_layers", None)
    return {**_kml(model, whole), "kept_layers": None if kept is None else {
        "limit_bytes": kept.limit_bytes, "layers": len(kept.layers), "arm": os.environ.get("KBL_KEEP")}}


def checked_step(args, device="cpu"):
    """The optimizer step whose gradients are checked: lane KML's ``first_step``, at ``red.CHECKED_STEP``. Every draw writes the same down from its
    own rows; its micro-batches in that step have to be these."""
    import kml_grad_gate as grad_gate
    rows, m, accum = kml.read_rows(args), int(args.micro_batch), int(args.accum)
    batches = [kml.padded(rows, (red.CHECKED_STEP - 1) * accum + k, m, device) for k in range(accum)]
    items, tensors = sum(kml.trained_tokens(b) for b in batches), {f"{k} {name}": t for k, b in enumerate(batches) for name, t in b.items()}
    return batches, items, tensors, {
        "base": {"model": f"{args.model}@{args.revision}", "quantization": "nf4", "attention": "nf4"}, "batch_sha256": grad_gate.batch_sha256(tensors),
        "objective": f"cross entropy summed over the trained tokens of {len(batches)} micro-batches, over their number, {int(items)}"}


class AttentionRuns(kml.AttentionRuns):
    def a_pass(self, passes):
        """Every layer's own count: here the passes differ."""
        return list(self.runs)


kml.as_it_is, kml.first_step, kml.AttentionRuns = as_it_is, checked_step, AttentionRuns


class Observer(kml.Observer):
    def post_load(self, args, model):
        switch_on(model, args)
        super().post_load(args, model)

    def _twice(self, rows, k):
        n = len(KEPT)
        out = super()._twice(rows, k)
        return {**out, "kept": KEPT[n:]}

    def record(self):
        kept = list(KEPT)                                  # of the timed steps: nothing below has run yet
        return {**super().record(), "kept_by_micro_batch": kept, "table": {"up_to": red.TABLE["up_to"]}}


def make():
    return Observer()


class Gate(kml.Gate):
    def read(self, args, model):
        switch_on(model, args)
        doc, reading = super().read(args, model)
        return {**doc, "kept_by_micro_batch": list(KEPT), "checked_step": red.CHECKED_STEP}, reading


def gate():
    return Gate()
