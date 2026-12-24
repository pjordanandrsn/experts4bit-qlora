# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""One check: the experts a checkpoint or an arena stores per layer are the experts the model has per layer (#2325).

Expert ``e`` is only a position: the router's row ``e`` and the stacks' row ``e``. When the stored count is not the
model's, those positions mean different experts, and nothing else notices: too many rows compute finite, wrong numbers,
and too few fail in the first forward. So every path that puts stored experts under a model compares the two counts first.

The model's side is read from its own module tree, never from a config key, because families spell that key differently.
"""
from .arch.moe_conventions import MoEConventionError

#: a layer's expert tensors that hold one row per expert, by the leaf names the loader reads
_STACKED = tuple(f"{proj}{part}" for proj in ("gate_up_proj", "down_proj") for part in ("", "_blocks", "_scales", "_bias"))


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


def _router_refusal(model, layer, stored, have, weight_map, shape_of):
    """The loader's own, exact refusal of ``layer``'s router when it too has a row for each stored expert; else ''."""
    import torch

    from .loader import _fit
    for key in weight_map:
        if not key.startswith(f"{layer}."):
            continue
        try:
            want = model.get_parameter(key)
        except AttributeError:
            continue
        if want.dim() == 2 and want.shape[0] == have and tuple(shape_of(key)) == (stored, want.shape[1]):
            try:
                _fit(key, torch.empty(stored, want.shape[1], device="meta"), want)
            except ValueError as e:
                return f"{e} "
    return ""


def refuse_checkpoint_count(model, expert_rel, n_layers, weight_map, shape_of, ckpt_experts, *, arena=None, arena_index=None):
    """Refuse a checkpoint whose expert tensors are not the model's count, from key names and file headers alone.

    ``weight_map`` holds the checkpoint's keys in the model's spelling, ``shape_of(key)`` reads a shape without its
    weights, and ``ckpt_experts`` is the convention's ``{layer: {role: {expert: key}}}``. A stack has one row per expert; a
    checkpoint with one tensor per expert has its highest expert number plus one. A gap below that number stays the
    fuser's own refusal, which names the missing experts. A router that does not fit either is named first, in the
    loader's own words. ``arena``, when the experts come from one, is compared at every layer that has experts, whatever
    the checkpoint lists for it."""
    listed = {}
    for key in weight_map:
        head, _, rest = key.partition(f".{expert_rel}.")
        layer = head.removeprefix("model.layers.")
        if rest and layer != head and layer.isdigit():
            listed.setdefault(int(layer), set()).add(rest)
    for i in range(n_layers):
        path = f"model.layers.{i}.{expert_rel}"
        have = declared_experts(model, path)
        if have is None:
            continue
        rests = listed.get(i, ())
        numbers = {int(r.split(".", 1)[0]) for r in rests if r.split(".", 1)[0].isdigit()}
        numbers |= {e for byidx in ckpt_experts.get(i, {}).values() for e in byidx}
        stacked = [r for r in _STACKED if r in rests]
        counts = [(name, shape_of(f"{path}.{name}")[0]) for name in stacked]
        counts += [("its numbered experts", max(numbers) + 1)] if numbers else []
        for name, stored in counts:
            router = _router_refusal(model, f"model.layers.{i}", stored, have, weight_map, shape_of) if stored != have else ""
            refuse_other_count(
                stored, have, source=f"{router}layer {i}: the checkpoint ({name})",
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
    """Refuse an arena whose rows per layer are not the experts of every module in ``modules`` that it would serve. Without
    an ``index`` (None) there is nothing to compare: the reader refuses that arena with its own error."""
    for n in sorted({int(m.num_experts) for m in modules}):
        _refuse_arena(index or {}, n, arena)
