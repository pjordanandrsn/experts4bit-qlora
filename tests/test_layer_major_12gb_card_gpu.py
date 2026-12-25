# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""One training update at full size in the room PyTorch had on a 12 GB card: the one that ended lane CC12's run there (its step 43).

Qwen3-30B-A3B's shapes with made-up weights, so nothing is downloaded: its 48 layers through the real loader and the trainer's own
set-up (experts offloaded, rank-8 adapters on experts and attention, AdamW with its state in place), then four micro-batches of 1,548
to 1,722 positions in one layer-major step. Their whole logits take 3.66 GiB, and ``E4B_CHUNKED_LM_LOSS=auto`` has to put them in
chunks by itself. Then the same update with whole logits, as before that rule: whether it runs out is recorded, not required.

On a larger card PyTorch's allocator is held to what it had on the 12 GB card, and the rule is told that card's size. What this does
not show: memory outside PyTorch, another card's choice of kernel tiles (4.5 MB apart), or speed. If the whole logits finish too, the
card held both, and the update shows only that the rule chose chunks. The CPU test runs the same code on a tiny model.
"""
import gc
import json
import os
import shutil
import struct

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from experts4bit_qlora.engines import chunked_lm_loss as C  # noqa: E402
from experts4bit_qlora.engines.fast import enable_fast_train  # noqa: E402
from experts4bit_qlora.engines.layer_major import layer_major_step  # noqa: E402
from experts4bit_qlora.loader import load_moe_4bit_streaming  # noqa: E402
from experts4bit_qlora.lora import ExpertsLoRA, add_attention_lora, trainable_lora_param_ids  # noqa: E402

GIB = 1 << 30
STEP_43 = ((3, 516), (3, 525), (3, 540), (3, 574))          # rows x width of its four micro-batches
CARD = int(11.63 * GIB)                                     # what lane CC12's card reported in all, and what was left there for PyTorch:
ROOM = int((9.56 + 1.37 + 494.31 / 1024) * GIB)             # allocated + reserved + free when step 43 ran out
QWEN3_VOCAB = 151_936
HOST_NEEDED = 40 * GIB                                      # 16 for the pinned experts; the rest so that a small host is not driven into swap


def _config(**kw):
    base = dict(hidden_size=2048, intermediate_size=6144, moe_intermediate_size=768, num_experts=128, num_experts_per_tok=8,
                num_hidden_layers=48, num_attention_heads=32, num_key_value_heads=4, head_dim=128, vocab_size=QWEN3_VOCAB,
                max_position_embeddings=40960, decoder_sparse_step=1, norm_topk_prob=True, rope_theta=1e6, tie_word_embeddings=False)
    return tr.Qwen3MoeConfig(**{**base, **kw}, architectures=["Qwen3MoeForCausalLM"], dtype="bfloat16")


def _write(path, tensors, holes):
    """One safetensors file. ``holes``: ``{name: shape}`` of bf16 tensors that take no room on the disk and read as zeros."""
    header, at = {}, 0
    for name, shape in [*((n, t.shape) for n, t in tensors.items()), *holes.items()]:
        size = 2 * torch.Size(shape).numel()
        header[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        start = f.tell()
        for t in tensors.values():
            f.write(t.contiguous().view(torch.uint8).numpy().tobytes())
        f.truncate(start + at)


def _checkpoint(root, config):
    """A checkpoint as the Hub ships this family: one tensor an expert, a file a layer. The experts are holes; :func:`_fill` gives them values."""
    with torch.device("meta"):
        shapes = {k: v.shape for k, v in tr.AutoModelForCausalLM.from_config(config).state_dict().items() if ".mlp.experts." not in k}
    g, where = torch.Generator().manual_seed(43), {}
    h, m = config.hidden_size, config.moe_intermediate_size
    for i in [None, *range(config.num_hidden_layers)]:
        own = {k: s for k, s in shapes.items() if (f".layers.{i}." in k if i is not None else ".layers." not in k)}
        dense = {k: (torch.ones(s) if len(s) == 1 else torch.randn(s, generator=g) * 0.02).to(torch.bfloat16) for k, s in own.items()}
        holes = {} if i is None else {f"model.layers.{i}.mlp.experts.{e}.{p}_proj.weight": (h, m) if p == "down" else (m, h)
                                      for e in range(config.num_experts) for p in ("gate", "up", "down")}
        name = f"layer-{i}.safetensors"
        _write(root / name, dense, holes)
        where.update(dict.fromkeys([*dense, *holes], name))
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": where}))
    config.save_pretrained(root)
    return root


def _fill(model):
    """Random 4-bit codes and scales for every layer's experts (one layer's, copied), so that routing and gradients are not all zero."""
    stacks = [m._offload.home if hasattr(m, "_offload") else {**dict(m.base.named_parameters()), **dict(m.base.named_buffers())}
              for m in model.modules() if isinstance(m, ExpertsLoRA)]
    g = torch.Generator().manual_seed(44)
    for name in ("gate_up_proj", "down_proj", "gate_up_absmax", "down_absmax"):
        t = stacks[0][name].data
        if name.endswith("proj"):
            assert t.dtype == torch.uint8
            t.random_(0, 256, generator=g)
        else:
            t.copy_(torch.rand(t.shape, generator=g) * 0.02 + 0.04)
        for other in stacks[1:]:
            other[name].data.copy_(t)
    return len(stacks)


def _model(path, device):
    """The trainer's set-up, in its order (``experts4bit_qlora/train.py``, ``OFFLOAD_EXPERTS=1 LAYER_MAJOR=1``)."""
    card = device == "cuda"
    model, _ = load_moe_4bit_streaming(str(path), device, torch.bfloat16, 8, 16, offload=card)
    assert _fill(model) == model.config.num_hidden_layers
    add_attention_lora(model, 8, 16, torch.bfloat16)
    ids = set().union(*trainable_lora_param_ids(model))
    for p in model.parameters():
        p.requires_grad_(id(p) in ids)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if card:                                                # the fused kernels need one
        assert enable_fast_train(model, dgrad=True, absmax_dq=False) == model.config.num_hidden_layers
    C.enable_chunked_lm_loss(model, C.chunked_lm_loss_requested(), min_logits_bytes=C.chunked_lm_loss_min_bytes(), quiet_refusal=True)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.train()
    return model


def _batches(shapes, vocab, device):
    """Random tokens; the last row of each is a third padding, as the trainer pads."""
    g, out = torch.Generator().manual_seed(45), []
    for rows, width in shapes:
        ids, mask = torch.randint(1, vocab, (rows, width), generator=g), torch.ones(rows, width, dtype=torch.long)
        mask[-1, width - width // 3:] = 0
        out.append({k: v.to(device) for k, v in (("input_ids", ids), ("labels", ids.masked_fill(mask == 0, -100)), ("attention_mask", mask))})
    return out


def _update(model, opt, shapes, device):
    """One update; what it chose, its losses, and the peaks of memory in GiB (0 without a card)."""
    before = dict(C.CHUNKED_LM_LOSS_STATS)
    if device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    opt.zero_grad()
    losses = layer_major_step(model, _batches(shapes, model.config.vocab_size, device), [1 / len(shapes)] * len(shapes))
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    trained = list(named.values())
    sound = all(torch.isfinite(x) for x in losses) and all(p.grad is not None and p.grad.isfinite().all() for p in trained)
    still = [n for n, p in named.items() if not p.grad.count_nonzero()]
    torch.nn.utils.clip_grad_norm_(trained, 1.0)            # as the trainer does
    opt.step()
    peak = (torch.cuda.max_memory_allocated() / GIB, torch.cuda.max_memory_reserved() / GIB) if device == "cuda" else (0.0, 0.0)
    return {**{k: C.CHUNKED_LM_LOSS_STATS[k] - before[k] for k in ("updates_chunked", "updates_whole")},
            "sound": bool(sound), "still": still, "allocated": peak[0], "reserved": peak[1]}


def _both(path, device, monkeypatch, vocab=None):
    """``(the update as shipped, the same one with whole logits or None if it ran out of memory)``."""
    monkeypatch.delenv("E4B_CHUNKED_LM_LOSS", raising=False)
    monkeypatch.setattr(C, "_card_bytes", lambda device: CARD)
    model = _model(path, device)
    if vocab:
        model._e4b_chunked_lm_loss.vocab = vocab            # the rule counts with the real vocabulary, the tiny model has a small one
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    first = _update(model, opt, ((1, 16),) * 4, device)     # a model's first step also runs its guard, and makes the optimizer's state
    assert first["sound"] and (first["updates_chunked"], first["updates_whole"]) == (0, 1)
    shipped = _update(model, opt, STEP_43, device)
    # with experts or routing of zeros part of the backward would have nothing to do, and its memory would say little
    assert not shipped["still"], f"adapters without a gradient: {shipped['still'][:6]} ..."
    monkeypatch.setattr(C, "auto_chunks_update", lambda *a, **k: False)
    try:
        return shipped, _update(model, opt, STEP_43, device)
    except torch.OutOfMemoryError:
        return shipped, None


def test_the_same_code_on_a_tiny_model(tmp_path, monkeypatch):
    small = _config(hidden_size=64, intermediate_size=64, moe_intermediate_size=64, num_experts=4, num_experts_per_tok=2, num_hidden_layers=2,
                    num_attention_heads=2, num_key_value_heads=1, head_dim=32, vocab_size=97)
    shipped, whole = _both(_checkpoint(tmp_path, small), "cpu", monkeypatch, vocab=QWEN3_VOCAB)
    assert shipped["sound"] and (shipped["updates_chunked"], shipped["updates_whole"]) == (1, 0)
    assert whole["sound"] and (whole["updates_chunked"], whole["updates_whole"]) == (0, 1)


def _host_memory():
    try:
        with open("/proc/meminfo") as f:
            return int(next(ln for ln in f if ln.startswith("MemAvailable")).split()[1]) * 1024
    except (OSError, StopIteration):
        return 0


@pytest.fixture
def twelve_gb_card():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA with BF16")
    pytest.importorskip("nf4_qlora")
    total = torch.cuda.get_device_properties(0).total_memory
    if total < ROOM:
        pytest.skip(f"needs a card with {ROOM / GIB:.1f} GiB, this one has {total / GIB:.1f}")
    if _host_memory() < HOST_NEEDED:
        pytest.skip(f"needs {HOST_NEEDED // GIB} GiB of free host memory, this host has {_host_memory() / GIB:.0f}")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(ROOM / total)
    yield
    torch.cuda.set_per_process_memory_fraction(1.0)
    gc.collect()
    torch.cuda.empty_cache()


def test_the_update_that_ran_out_on_a_12gb_card_fits(twelve_gb_card, tmp_path, monkeypatch, record_property):
    path = _checkpoint(tmp_path, _config())
    try:
        real = sum(os.stat(f).st_blocks * 512 for f in path.iterdir())
        if real > 8 * GIB:
            pytest.skip(f"this file system stores the holes ({real / GIB:.0f} GiB)")
        shipped, whole = _both(path, "cuda", monkeypatch)
    finally:
        shutil.rmtree(path)
    record_property("room for PyTorch", f"{ROOM / GIB:.2f} GiB")
    for name, got in (("as shipped", shipped), ("whole logits", whole)):
        record_property(name, "ran out of memory" if got is None else
                        f"finished, peak {got['allocated']:.2f} GiB allocated, {got['reserved']:.2f} reserved")
    assert shipped["sound"] and (shipped["updates_chunked"], shipped["updates_whole"]) == (1, 0)
    assert shipped["reserved"] <= ROOM / GIB                # the limit above was in force
