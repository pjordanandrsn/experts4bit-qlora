"""Selective Qwen3-MoE training with a bounded, process-local activation cache.

Construct after placement, patching and adapter loading, before making an optimizer.
Only fixed, deterministic, non-interleaved text prefixes are supported. A cache
belongs to one live model. Recreate it when replacing the model or its placement.
"""

from collections import OrderedDict
from copy import copy

import torch
from torch import nn

from ..lora import ExpertsLoRA, router_param_ids


def _view(module, **children):
    # Shallow module views keep identical parameter and hook identities. The
    # original decoder and checkpoint key space stay intact.
    out = copy(module)
    out._modules = module._modules.copy()
    # A copied bound forward still calls the original object. In particular
    # e4b's automatic chunked loss would otherwise execute the prefix twice.
    bound = vars(module).get("forward")
    if bound is not None:
        if getattr(bound, "__self__", None) is not module or not hasattr(bound, "__func__"):
            raise ValueError("cannot rebind a custom decoder forward")
        out.forward = bound.__func__.__get__(out, type(out))
    for key, child in children.items():
        setattr(out, key, child)
    return out


def _tensor_key(t):
    if t is None:
        return None
    if not torch.is_tensor(t) or t.ndim != 2 or t.requires_grad:
        raise ValueError("only fixed rank-2 token IDs, masks and position IDs are supported")
    raw = t.detach().cpu().contiguous()
    return tuple(raw.shape), str(raw.dtype), raw.view(torch.uint8).numpy().tobytes()


class FrozenPrefix:
    """Train an expert-only suffix of a Qwen3-MoE causal LM.

    Pass ``expert_adapters=range(start, depth)`` to the streaming loader.
    ``parameters`` is the exact list for the optimizer: the suffix's expert
    adapters that require grad when this is built, and the suffix's routers with
    ``train_routers``. Everything else is frozen. Pass ``cache=False``
    to execute the complete model for validation. Cache hits do not run prefix
    layers. Labels deliberately stay outside the cache and can change per step.

    A new config value, a weight changed in place and ``eval()`` empty the
    cache by themselves. It cannot see a change made on a prefix module: another
    ``top_k`` on a gate, ``attention_dropout`` on an attention layer, a hook that
    was added, or a replaced forward. Call ``clear()`` after one of these, or the
    old hidden states are used again.
    """

    def __init__(self, model, start, *, train_routers=False, max_bytes=256 << 20):
        core = model.model
        if getattr(model.config, "model_type", "") != "qwen3_moe":
            raise ValueError("frozen-prefix training currently requires Qwen3-MoE")
        if type(start) is not int or not 0 < start < len(core.layers):
            raise ValueError("start must be inside the decoder")
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        self.model, self.start, self.max_bytes = model, start, max_bytes
        self.prefix = _view(core, layers=core.layers[:start], norm=nn.Identity())
        self.suffix = _view(model, model=_view(core, layers=core.layers[start:]))
        self._layers = tuple(core.layers)
        tail = self.suffix.model.layers
        chosen = []
        for i, layer in enumerate(tail, start):
            stacks = [m for m in layer.modules() if isinstance(m, ExpertsLoRA)]
            if len(stacks) != 1 or not stacks[0].r:
                raise ValueError("each suffix layer needs one allocated expert adapter")
            # What was frozen stays frozen: the adapter design's fixed A (E4B_EXPERT_ADAPTER freeze_a=1), or the caller's choice.
            adapter = [p for p in stacks[0].parameters(recurse=False) if p.requires_grad]
            if not adapter:
                raise ValueError(f"the expert adapter of suffix layer {i} is frozen (an earlier FrozenPrefix freezes every layer "
                                 "before its own start): call requires_grad_(True) on what should train, then build the prefix")
            chosen.extend(adapter)
            if train_routers:
                ids = router_param_ids(layer)
                if len(ids) != 1:
                    raise ValueError("expected one unambiguous router per suffix layer")
                chosen.extend(p for p in layer.parameters() if id(p) in ids)
        if len(set(map(id, chosen))) != len(chosen) or set(chosen).intersection(self.prefix.parameters()):
            raise ValueError("shared prefix or suffix parameter")
        self._check_mode()
        model.requires_grad_(False)
        for p in chosen:
            p.requires_grad_(True)
        self.parameters = tuple(chosen)
        self._cache = OrderedDict()
        self.hits = self.misses = self.bytes = 0
        self._generation = None

    def _check_mode(self):
        cfg = self.model.config
        if (getattr(cfg, "attention_dropout", 0) or getattr(cfg, "router_jitter_noise", 0)
                or getattr(cfg, "output_router_logits", False)
                or any(isinstance(m, nn.Dropout) and m.p for m in self.prefix.modules())):
            raise ValueError("requires a deterministic prefix and no router auxiliary loss")
        core = self.model.model
        if (tuple(core.layers) != self._layers or core.embed_tokens is not self.prefix.embed_tokens
                or core.rotary_emb is not self.prefix.rotary_emb):
            raise RuntimeError("decoder was replaced, rebuild the frozen prefix")

    def _versions(self):
        # An offloaded base changes its placeholder every time a layer is
        # staged. Its immutable source is the host home, not that placeholder.
        refs = []
        ignored = set()
        for m in self.prefix.modules():
            h = getattr(m, "_offload", None)
            if h is not None:
                ignored.add(id(h.base))
                refs.extend(h.home.values())
        for m in self.prefix.modules():
            if id(m) not in ignored:
                refs.extend(m.parameters(recurse=False))
                refs.extend(m.buffers(recurse=False))
        if any(p.requires_grad for p in self.prefix.parameters()):
            raise RuntimeError("a prefix parameter became trainable")
        return (tuple((id(t), t._version, t.dtype, t.device, t.data_ptr()) for t in refs),
                self.model.config.to_json_string(), self.model.training)

    def clear(self):
        self._cache.clear()
        self.bytes = 0

    def __call__(self, input_ids, *, labels, attention_mask=None, position_ids=None, cache=True):
        kw = dict(attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
        if not cache:
            return self.model(input_ids=input_ids, labels=labels, **kw)
        self._check_mode()
        if torch.is_autocast_enabled() or torch.is_inference_mode_enabled():
            raise ValueError("use a fixed model dtype outside autocast and inference_mode")
        version = self._versions()
        if self._generation != version:
            self.clear()
            self._generation = version
        key = tuple(_tensor_key(v) for v in (input_ids, attention_mask, position_ids))
        dev = input_ids.device
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            state = self._cache[key].to(dev, copy=True)
        else:
            self.misses += 1
            with torch.no_grad():
                state = self.prefix(input_ids=input_ids, **kw).last_hidden_state.detach()
            size = state.numel() * state.element_size()
            if size <= self.max_bytes:
                while self.bytes + size > self.max_bytes:
                    _, v = self._cache.popitem(last=False)
                    self.bytes -= v.numel() * v.element_size()
                self._cache[key] = state.to("cpu", copy=True)
                self.bytes += size
        # A leaf makes the suffix compatible with reentrant checkpointing.
        state.requires_grad_(torch.is_grad_enabled())
        return self.suffix(inputs_embeds=state, labels=labels, **kw)
