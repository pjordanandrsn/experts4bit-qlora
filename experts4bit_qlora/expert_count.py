# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""One check: the experts a checkpoint, an arena or an adapter was made for are the experts the model has per layer (#2325).

Expert ``e`` is only a position: the router's row ``e`` and the stacks' row ``e``. When the stored count is not the
model's, those positions mean different experts, and nothing else notices: too many rows compute finite, wrong numbers,
and too few fail in the first forward. So every path that puts stored experts under a model compares the two counts first.

The model's side is read from its own module tree, never from a config key, because families spell that key differently.
"""
import os

import torch

from .arch.moe_conventions import MoEConventionError

#: a layer's expert tensors that hold one row per expert, by the leaf names the loader reads
_STACKED = tuple(f"{proj}{part}" for proj in ("gate_up_proj", "down_proj") for part in ("", "_blocks", "_scales", "_bias"))

#: the entry an adapter file holds when none of its tensors has the base's experts in its shape
BASE_EXPERTS_KEY = "base_experts_per_layer"


class ExpertCountError(MoEConventionError):
    """The stored experts per layer are not the model's."""


def refuse_other_count(stored, model, *, source, fix):
    """Raise :class:`ExpertCountError` when ``stored`` is not ``model``; ``source`` opens the message, ``fix`` ends it."""
    if int(stored) != int(model):
        raise ExpertCountError(
            f"{source} has {int(stored)} experts per layer, but the model has {int(model)}. The router would send tokens "
            f"to the wrong experts. {fix}")


def declared_experts(model, path):
    """How many experts the module at ``path`` in the built tree has, or None: a dense layer, or a layout with no count."""
    try:
        mod = model.get_submodule(path)
    except AttributeError:
        return None
    for name in ("down_proj", "gate_up_proj", "up_proj"):
        stack = getattr(mod, name, None)
        if getattr(stack, "ndim", 0) == 3:
            return int(stack.shape[0])
    return sum(name.isdigit() for name, _ in mod.named_children()) or None


def refuse_checkpoint_count(model, expert_rel, n_layers, weight_map, shape_of, ckpt_experts, *, arena=None, arena_index=None):
    """Refuse a checkpoint whose expert tensors are not the model's count, from key names and file headers alone.

    ``weight_map`` holds the checkpoint's keys in the model's spelling, ``shape_of(key)`` reads a shape without its
    weights, and ``ckpt_experts`` is the convention's ``{layer: {role: {expert: key}}}``. A stack has one row per expert; a
    checkpoint with one tensor per expert has its highest expert number plus one. A gap below that number stays the
    fuser's own refusal, which names the missing experts. ``arena``, when the experts come from one, is held to the same
    layers."""
    listed = {}
    for key in weight_map:
        head, _, rest = key.partition(f".{expert_rel}.")
        layer = head.removeprefix("model.layers.")
        if rest and layer != head and layer.isdigit():
            listed.setdefault(int(layer), set()).add(rest)
    for i in range(n_layers):
        path = f"model.layers.{i}.{expert_rel}"
        rests = listed.get(i, ())
        numbers = {int(r.split(".", 1)[0]) for r in rests if r.split(".", 1)[0].isdigit()}
        numbers |= {e for byidx in ckpt_experts.get(i, {}).values() for e in byidx}
        stacked = [r for r in _STACKED if r in rests]
        if not (numbers or stacked):
            continue
        have = declared_experts(model, path)
        if have is None:
            continue
        counts = [(name, shape_of(f"{path}.{name}")[0]) for name in stacked]
        counts += [("its numbered experts", max(numbers) + 1)] if numbers else []
        for name, stored in counts:
            refuse_other_count(
                stored, have, source=f"layer {i}: the checkpoint ({name})",
                fix="config.json and the weights are not from the same model: a model cut to fewer experts needs its own "
                    "config, router and expert tensors. Fetch both from one revision of one repository.")
        if arena_index is not None:
            _refuse_arena(arena_index, have, arena)


def _refuse_arena(index, model, arena):
    if index.get("n_experts_per_layer") is not None:
        refuse_other_count(
            index["n_experts_per_layer"], model, source=f"the arena {arena}",
            fix="Bake an arena from this model's own checkpoint, with every expert (limit_experts bakes only a part).")


def refuse_arena_count(index, modules, arena):
    """Refuse an arena whose rows per layer are not the experts of every module in ``modules`` that it would serve."""
    for n in sorted({int(m.num_experts) for m in modules}):
        _refuse_arena(index, n, arena)


def refuse_arena_count_path(modules, arena):
    """:func:`refuse_arena_count` for a caller that opens the arena through a reader, before that reader allocates. With
    no index there is nothing to compare: the reader refuses that arena with its own error."""
    if os.path.exists(f"{arena}.index.json"):
        from nvme_arena import load_index
        refuse_arena_count(load_index(arena), modules, arena)


def model_experts(model):
    """Experts per layer of a loaded model, or None: it has no fused experts, or its layers differ."""
    from ._vendor.experts import ExpertsNbit
    counts = set()
    for mod in model.modules():
        if isinstance(mod, ExpertsNbit):
            counts.add(int(mod.num_experts))
        elif getattr(getattr(mod, "down_proj", None), "ndim", 0) == 3:      # a layer that was left unquantized
            counts.add(int(mod.down_proj.shape[0]))
    return counts.pop() if len(counts) == 1 else None


def _adapter_experts(lora, extra, model):
    """The base's experts as the adapter's own tensors show them: expert LoRA (one row per expert, or a map with one entry
    per expert), or a trained router. None for attention LoRA alone."""
    for leaf in ("lora_group_of", "gate_up_lora_A"):
        for name, t in lora.items():
            if name.rsplit(".", 1)[-1] == leaf:
                return int(t.shape[0])
    if extra:
        from .lora import router_param_ids
        routers = router_param_ids(model)
        for name, p in model.named_parameters():
            if id(p) in routers and name in extra:
                return int(extra[name].shape[0])
    return None


def base_experts_entry(model, lora, extra):
    """What a saved adapter needs so that its base's size is known: nothing when its tensors already show it."""
    have = None if _adapter_experts(lora, extra, model) is not None else model_experts(model)
    return {} if have is None else {BASE_EXPERTS_KEY: torch.tensor(have)}


def refuse_adapter_count(model, lora, source, extra=()):
    """Take the recorded count out of ``lora`` and refuse an adapter that was trained on a base with another number of
    experts per layer. A file that neither records nor shows one, as older attention-only files, loads with a log line."""
    from .util import log
    recorded, have = lora.pop(BASE_EXPERTS_KEY, None), model_experts(model)
    stored = _adapter_experts(lora, extra, model) if recorded is None else int(recorded)
    if have is None:
        return
    if stored is None:
        log(f"  {source} does not say how many experts per layer its base had, so this cannot be checked (the model has {have})")
        return
    refuse_other_count(stored, have, source=f"the base of {source}", fix="Load it on the model it was trained on.")
