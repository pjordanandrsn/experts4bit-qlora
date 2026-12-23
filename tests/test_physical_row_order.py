# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Where an expert's packed rows sit is not which expert they are. CPU only.

The frozen rows of a stack can be stored in an order other than their logical expert ids: an arena's file order, a tier
stack's slot order (``swap_expert`` retargets a slot), and grouped-nf4-gemm's ``ExpertRowOrder``. The adapter is always
indexed by logical id. So the whole life of an adapter must not depend on the placement: train, save, export, merge,
reload. Each run here trains the same adapter over the same weights placed another way and every artifact is compared
byte for byte with the run in native order.

What is real: the arena is grouped-nf4-gemm's own bake (then its rows are moved in the file and the offset table with
them), the tier is ``enable_hybrid_train``'s, the DRAM rows run the native CPU kernels, and saving, fingerprinting,
exporting, merging and reloading are the shipped functions. What is stood in for, because CI has no GPU: the two Triton
kernels of the hot and cold buses (:func:`_gpu_kernels`), which decode the SAME packed rows with bitsandbytes, and the
CUDA-pinned landing buffer.

A comparison between two runs cannot see a mapping that is wrong in both, so the native-order run is also held to
``ExpertsLoRA``'s own per-expert loop, and its artifacts to the live parameters, expert by expert. The wrong mappings at the end are what each check must catch: every one of them
leaves shapes, counts and finiteness intact.
"""
import functools
import hashlib
import importlib
import json
import math
import os
import types

import pytest

IN_CI = os.environ.get("CI") == "true"


def _need(name):
    return importlib.import_module(name) if IN_CI else pytest.importorskip(name)


torch = _need("torch")
_need("bitsandbytes")
st = _need("safetensors.torch")
_need("nvme_arena")
cpu_grouped = _need("cpu_grouped")
if not cpu_grouped.cpu_kernels_available():
    assert not IN_CI, "grouped-nf4-gemm's native CPU kernels did not build"
    pytest.skip("needs grouped-nf4-gemm's native CPU kernels", allow_module_level=True)

from experts4bit_qlora import adapter_schema as S  # noqa: E402
from experts4bit_qlora import merged_arena as MA  # noqa: E402
from experts4bit_qlora.adapter_peft import PEFT_CONFIG, PEFT_WEIGHTS, PREFIX, export_peft  # noqa: E402
from experts4bit_qlora.engines import hybrid_train as ht  # noqa: E402

L, E, INTER, H, R, ALPHA, K, TOKENS, STEPS = 2, 6, 64, 128, 2, 4, 2, 24, 3
REV = "d" * 40
STACK = "model.layers.{}.mlp.experts"
LORA = ("gate_up_lora_A", "gate_up_lora_B", "down_lora_A", "down_lora_B")
#: physical slot -> logical expert. SHUFFLED is not its own inverse, so a mapping applied the wrong way round is a
#: different mapping; REVERSED is its own inverse and cannot tell.
SHUFFLED = (3, 5, 0, 1, 4, 2)
REVERSED = tuple(reversed(range(E)))
ALL_DRAM = {"vram": (), "dram": tuple(range(E)), "nvme": ()}
THREE_TIERS = {"vram": (1, 4), "dram": (0, 5), "nvme": (2, 3)}
#: What bf16 rounding may cost against the per-expert loop, relative to the norm. Measured on this fixture: at most
#: 0.017 for any output or gradient when every row is the right one. On step 0, which routes every expert, exchanging two
#: experts of one tier moves the output by at least 0.16.
ROUNDING = 0.05


# --------------------------------------------------------------------------- #
# the model, its arena, and the arena's rows moved in the file
# --------------------------------------------------------------------------- #

def _weights():
    """Every expert has its own scale, and up is 3x gate: moving codes without their scales, or one half for the other,
    changes values that a symmetric fixture would leave close."""
    g = torch.Generator().manual_seed(0)
    return {(li, e, p): (torch.randn(*shape, generator=g) * 0.02 * (1 + e) * mul).to(torch.bfloat16)
            for li in range(L) for e in range(E)
            for p, shape, mul in (("gate_proj", (INTER, H), 1.0), ("up_proj", (INTER, H), 3.0),
                                  ("down_proj", (H, INTER), 1.5))}


@pytest.fixture(scope="module")
def baked(tmp_path_factory):
    nb = _need("nvme_bake_nf4")
    W = _weights()
    root = tmp_path_factory.mktemp("bake")
    snap = root / "models--org--tiny-moe" / "snapshots" / REV
    snap.mkdir(parents=True)
    tensors = {f"model.layers.{li}.mlp.experts.{e}.{p}.weight": t for (li, e, p), t in W.items()}
    st.save_file(tensors, str(snap / "model-00001-of-00001.safetensors"))
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}), encoding="utf-8")
    arena = str(root / "nf4.arena")
    nb.bake_nf4(str(snap), arena, quantize_fn=nb.default_quantize_expert(dev="cpu"), log=lambda *a, **k: None)
    return W, arena


def _index(arena):
    with open(arena + ".index.json", encoding="utf-8") as f:
        return json.load(f)


def _store(out, blob, index):
    with open(out, "wb") as f:
        f.write(blob)
    with open(out + ".index.json", "w", encoding="utf-8") as f:
        json.dump(index, f)
    return out


def _moved(arena, out, order):
    """``arena`` with physical slot ``s`` of every layer holding logical expert ``order[s]``, the index naming where
    each logical expert went."""
    index, blob = _index(arena), open(arena, "rb").read()
    at = {(lay, e): off for lay, e, off in index["rows"]}
    new, rows, stride = bytearray(blob), [], int(index["row_stride"])
    for lay in range(L):
        for slot, e in enumerate(order):
            src, dst = at[(lay, e)], at[(lay, slot)]
            new[dst:dst + stride] = blob[src:src + stride]
            rows.append([lay, e, dst])
    assert order == tuple(range(E)) or bytes(new) != blob
    return _store(out, bytes(new), dict(index, rows=rows))


def _model(W):
    """Training's tree: each layer an ``ExpertsLoRA`` over its own NF4 stack, B nonzero so every factor has a gradient."""
    from torch import nn

    from experts4bit_qlora._vendor.experts import Experts4bit
    from experts4bit_qlora.lora import ExpertsLoRA
    g = torch.Generator().manual_seed(3)
    root = nn.Module()
    root.model = nn.Module()
    root.model.layers = nn.ModuleList()
    for li in range(L):
        gu = torch.stack([torch.cat([W[(li, e, "gate_proj")], W[(li, e, "up_proj")]], 0) for e in range(E)])
        dn = torch.stack([W[(li, e, "down_proj")] for e in range(E)])
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.experts = ExpertsLoRA(Experts4bit.from_float(gu, dn, quant_type="nf4", blocksize=64), r=R, alpha=ALPHA)
        with torch.no_grad():
            for n in LORA:
                p = getattr(layer.mlp.experts, n)
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
        root.model.layers.append(layer)
    return root


def _experts(model):
    return [layer.mlp.experts for layer in model.model.layers]


# --------------------------------------------------------------------------- #
# the tier on a CPU
# --------------------------------------------------------------------------- #

def _gpu_kernels(monkeypatch):
    """The hot and cold buses' two kernels on the CPU: each group's packed rows decoded by bitsandbytes, at the id the
    plan names. They read the storage, so a wrong id, a wrong row or a scale from another expert changes the values."""
    from bitsandbytes import functional as F

    def run(x, packed, absmax, sizes, eids, back):
        n, k = packed.shape[1], packed.shape[2] * 2
        outs, r = [], 0
        for size, e in zip(sizes, eids.tolist() if torch.is_tensor(eids) else eids):
            qs = F.QuantState(absmax=absmax[e].reshape(-1), shape=torch.Size((n, k)), dtype=torch.float32, blocksize=64,
                              quant_type="nf4", code=F.get_4bit_type("nf4", device="cpu"))
            w = F.dequantize_4bit(packed[e].reshape(-1, 1), quant_state=qs)
            outs.append((x[r:r + size].float() @ (w if back else w.t())).to(torch.bfloat16))
            r += size
        assert r == x.shape[0]
        return torch.cat(outs)

    mod = types.ModuleType("nf4_grouped")
    mod.gemm_4bit_grouped = functools.partial(run, back=False)
    mod.dgrad_4bit_grouped = functools.partial(run, back=True)
    monkeypatch.setitem(importlib.sys.modules, "nf4_grouped", mod)


@pytest.fixture
def cpu_tier(monkeypatch):
    """``enable_hybrid_train`` as shipped, but for the CUDA-pinned landing buffer and the Triton kernels."""
    import nvme_residency as nr
    real = nr.ColdTier
    monkeypatch.setattr(nr, "ColdTier", lambda *a, **kw: real(*a, **dict(kw, pinned=False)))
    _gpu_kernels(monkeypatch)

    def enable(model, arena, tiers, **kw):
        manifest = {"schema": "e4b-placement/1", "masses": {"vram_frac": 0, "dram_frac": 0, "nvme_frac": 0},
                    "tiers": {t: [[li, e] for li in range(L) for e in ids] for t, ids in tiers.items()}}
        assert ht.enable_hybrid_train(model, arena, manifest, hot_rows=L * E, threads=2, device="cpu", pool=False,
                                      **kw) == L
        return [m.base._hot_residency for m in _experts(model)]

    return enable


def _batch(step):
    """No two experts get the same number of rows. Even steps route every expert; odd ones leave out 0 and 3, so an
    expert's rank among the routed is not its id."""
    g = torch.Generator().manual_seed(100 + step)
    p = torch.tensor([0.0, 2.0, 3.0, 0.0, 6.0, 9.0] if step % 2 else [1.0, 2.0, 3.0, 4.0, 6.0, 9.0])
    idx = [torch.multinomial(p.expand(TOKENS, E), K, generator=g) for _ in range(L)]
    if step % 2 == 0:
        for i in idx:
            i[:3] = torch.arange(E).view(3, K)
    return (torch.randn(TOKENS, H, generator=g).to(torch.bfloat16), idx,
            [torch.softmax(torch.randn(TOKENS, K, generator=g), -1) for _ in range(L)],
            torch.randn(TOKENS, H, generator=g))


def _step(model, step):
    """One forward and backward: ``(output, input gradient, routing-weight gradients, adapter gradients)``."""
    x, idx, w, target = _batch(step)
    x, w = x.requires_grad_(), [t.requires_grad_() for t in w]
    model.zero_grad(set_to_none=True)
    y = x
    for mod, i, t in zip(_experts(model), idx, w):
        y = y + mod(y, i, t)
    y.float().backward(target)
    return [y.detach(), x.grad] + [t.grad for t in w] + [getattr(m, n).grad.clone() for m in _experts(model) for n in LORA]


def _train(model):
    opt = torch.optim.AdamW([getattr(m, n) for m in _experts(model) for n in LORA], lr=1e-2)
    seen = []
    for step in range(STEPS):
        seen.append(_step(model, step))
        opt.step()
    return seen


# --------------------------------------------------------------------------- #
# the artifacts of one run
# --------------------------------------------------------------------------- #

def _adapter_dir(root, tensors, fingerprint):
    """A ``backend-adapter/2`` directory around ``tensors``, recording ``fingerprint`` as the base it was trained on."""
    root.mkdir()
    st.save_file(tensors, str(root / "adapter.safetensors"))
    data = (root / "adapter.safetensors").read_bytes()
    (root / "adapter_manifest.json").write_text(json.dumps({
        "schema": "backend-adapter/2", "backend": "experts4bit", "weights": "adapter.safetensors",
        "files": {"adapter.safetensors": {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}},
        "resolved_model_revision": REV,
        "setup": {"quant_type": "nf4", "blocksize": 64, "r": R, "alpha": ALPHA, "attn_4bit": False,
                  "train_experts": True, "train_attention": False},
        "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items()},
        "expert_absmax": {"form": "fp32"}, "train_fused_qkv": 0, "attn_quant": {"form": "bf16"}, "versions": {},
        "lora_scale_applied": {"attention": None, "experts": ALPHA / R}, "fingerprints": {"experts": fingerprint},
        "run_id": "physical-row-order", "created_at": "2026-12-23T00:00:00Z"}), encoding="utf-8")
    return str(root)


def _logical_rows(arena):
    """``{(layer, expert, segment): bytes}``, read where the index says each logical expert is."""
    index, blob = _index(arena), open(arena, "rb").read()
    return {(lay, e, g["suffix"]): blob[off + g["seg_off"]:off + g["seg_off"] + g["length"]]
            for lay, e, off in index["rows"] for g in index["segments"]}


def _manifest_rows(arena):
    """``{(layer, expert): segment hashes}`` as the arena's manifest records them."""
    with open(arena + ".manifest.json", encoding="utf-8") as f:
        return {(r["layer"], r["expert"]): r["segments"] for r in json.load(f)["rows"]}


def _saved(model, root):
    """The adapter as the trainer writes it and as it is read back."""
    from experts4bit_qlora.train import save_adapter
    assert save_adapter(model, str(root), "final") == L * len(LORA)
    return torch.load(str(root / "adapter_final.pt"), weights_only=True)


def _life(model, arena, W, root):
    """Everything downstream of training: the saved file, the export, the merged arena and the reloaded function."""
    root.mkdir(exist_ok=True)
    saved = _saved(model, root)
    ad = _adapter_dir(root / "adapter", {k: v.contiguous() for k, v in saved.items()},
                      S.quant_fingerprint(model, "experts", source="arena", arena=arena))
    export_peft(ad, root / "peft")
    merged = str(root / "merged.arena")
    block = MA.write(arena, ad, merged, log=lambda *a: None)
    assert {(a, b): c for a, b, c in _index(merged)["rows"]} == {(a, b): c for a, b, c in _index(arena)["rows"]}
    again = _model(W)
    got = again.load_state_dict(saved, strict=False)
    assert not got.unexpected_keys and not [k for k in got.missing_keys if "lora" in k]
    return {"saved": saved, "export": st.load_file(str(root / "peft" / PEFT_WEIGHTS)),
            "export_bytes": (root / "peft" / PEFT_WEIGHTS).read_bytes(),
            "export_config": (root / "peft" / PEFT_CONFIG).read_bytes(),
            "merged_rows": _logical_rows(merged), "merged_manifest": _manifest_rows(merged),
            "merged_fingerprint": block["merged_qfp_v1"], "base_fingerprint": block["base_qfp_v1"], "reloaded": _step(again, 50),
            "retention": block["retention_summary"]}


def _same(a, b, what=""):
    """Equal in structure and in every byte. Raises by hand: pytest's own diff of two weight files never ends.

    A bare float is a line of the merge's retention receipt, not of the adapter: a float64 sum taken in file order, so
    its last digit follows the order."""
    if isinstance(a, dict):
        ok = a.keys() == b.keys()
        parts = [(k, a[k], b[k]) for k in a] if ok else ()
    elif isinstance(a, (list, tuple)):
        ok = len(a) == len(b)
        parts = [(i, x, y) for i, (x, y) in enumerate(zip(a, b))]
    else:
        parts = ()
        if torch.is_tensor(a):
            ok = a.dtype == b.dtype and torch.equal(a, b)
        elif isinstance(a, float):
            ok = math.isclose(a, b, rel_tol=1e-12)
        else:
            ok = a == b
    if not ok:
        raise AssertionError(f"differs at {what or 'the top'}")
    for k, x, y in parts:
        _same(x, y, f"{what}/{k}")


def _run(enable, W, arena, tiers, root, place=None, **kw):
    """Train on ``arena`` placed as ``tiers`` say, then take the adapter through its life."""
    model = _model(W)
    states = enable(model, arena, tiers, **kw)
    if place is not None:
        place(states)
    seen = _train(model)
    ht.disable_hybrid_train(model)
    return seen, _life(model, arena, W, root)


# --------------------------------------------------------------------------- #
# the native order is right, and every other order is the same
# --------------------------------------------------------------------------- #

def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.mark.parametrize("tiers", [ALL_DRAM, THREE_TIERS], ids=["dram", "three_tiers"])
def test_the_native_order_is_the_per_expert_loop(baked, cpu_tier, tiers):
    """The anchor. The tier in native order computes ``ExpertsLoRA``'s own loop, output and every gradient, to bf16
    rounding; a wrong slot is past that bound (the wrong-slot test measures it)."""
    W, arena = baked
    model = _model(W)
    loop = [_step(model, i) for i in (0, 1)]
    cpu_tier(model, arena, tiers)
    tier = [_step(model, i) for i in (0, 1)]
    ht.disable_hybrid_train(model)
    for got, want in zip(tier, loop):
        assert all(t.count_nonzero() for t in want)
        assert max(_rel(a, b) for a, b in zip(got, want)) < ROUNDING


def test_every_artifact_of_the_native_order_is_each_experts_own(baked, tmp_path):
    """The other half of the anchor, expert by expert against the live parameters: what is saved, what is exported, and
    the merged row, which is this expert's base plus this expert's delta, quantized again by bitsandbytes."""
    from bitsandbytes import functional as F
    W, arena = baked
    model = _model(W)
    life = _life(model, arena, W, tmp_path / "native")
    for li, m in enumerate(_experts(model)):
        stack = STACK.format(li)
        for proj, packed, absmax in (("gate_up", m.base.gate_up_proj, m.base.gate_up_absmax),
                                     ("down", m.base.down_proj, m.base.down_absmax)):
            A, B = getattr(m, f"{proj}_lora_A").detach(), getattr(m, f"{proj}_lora_B").detach()
            out, k = B.shape[1], A.shape[2]
            for e in range(E):
                for ab, t in (("A", A), ("B", B)):
                    assert torch.equal(life["saved"][f"{stack}.{proj}_lora_{ab}"][e], t[e])
                    assert torch.equal(life["export"][f"{PREFIX}{stack}.{proj}_proj.lora_{ab}.weight"][e], t[e])
                qs = F.QuantState(absmax=absmax[e].reshape(-1).float(), shape=torch.Size((out, k)), dtype=torch.float32,
                                  blocksize=64, quant_type="nf4", code=F.get_4bit_type("nf4", device="cpu"))
                base = F.dequantize_4bit(packed[e].reshape(-1, 1), quant_state=qs)
                q, st4 = F.quantize_4bit(base + ALPHA / R * (B[e].float() @ A[e].float()), blocksize=64,
                                         compress_statistics=False, quant_type="nf4")
                row = [life["merged_rows"][(li, e, f"nf4.{proj}_{x}")] for x in ("blocks", "absmax")]
                assert row[0] == q.numpy().tobytes(), "the merged codes are another row's"
                assert row[1] == st4.absmax.float().numpy().tobytes(), "the merged scales are another row's"


@pytest.mark.parametrize("tiers", [ALL_DRAM, THREE_TIERS], ids=["dram", "three_tiers"])
@pytest.mark.parametrize("order", [SHUFFLED, REVERSED], ids=["shuffled", "reversed"])
def test_an_adapters_life_does_not_depend_on_the_arenas_file_order(baked, cpu_tier, tmp_path, tiers, order):
    W, arena = baked
    moved = _moved(arena, str(tmp_path / "moved.arena"), order)
    assert _logical_rows(moved) == _logical_rows(arena)
    ref = _run(cpu_tier, W, arena, tiers, tmp_path / "native")
    _same(_run(cpu_tier, W, moved, tiers, tmp_path / "moved"), ref)
    assert ref[1]["merged_fingerprint"] != ref[1]["base_fingerprint"], "the adapter must move the merged rows"
    first = _model(W).state_dict()
    assert all(not torch.equal(first[k], v) for k, v in ref[1]["saved"].items()), "training must move every factor"


def _swap_to_4_1(states):
    """The hot slots retargeted from experts 0 and 2 to 4 and 1: the hot set of a fresh ``(1, 4)`` placement, in the
    other order."""
    for s in states:
        s.swap_expert(4, 0)
        s.swap_expert(1, 2)
        assert s.g2h.tolist() == [-1, 1, -1, -1, 0, -1]


def test_an_adapters_life_does_not_depend_on_the_hot_slot_order(baked, cpu_tier, tmp_path):
    W, arena = baked
    warm = tuple(range(E))
    ref = _run(cpu_tier, W, arena, {"vram": (1, 4), "dram": warm, "nvme": ()}, tmp_path / "fresh", swappable=True)
    got = _run(cpu_tier, W, arena, {"vram": (0, 2), "dram": warm, "nvme": ()}, tmp_path / "swapped", _swap_to_4_1,
               swappable=True)
    _same(got, ref)


# --------------------------------------------------------------------------- #
# wrong mappings: each keeps every shape, count and dtype, and each must fail
# --------------------------------------------------------------------------- #

def _invert(table):
    """An ``expert -> slot`` table read as if it were ``slot -> expert``."""
    held = (table >= 0).nonzero().view(-1)
    out = table.clone()
    out[held] = table[held].roll(1)
    return out


@pytest.mark.parametrize("table", ["g2h", "g2d_cpu", "g2c_cpu"])
def test_a_wrong_slot_table_changes_the_trained_adapter(baked, cpu_tier, tmp_path, table):
    """Two experts of one tier exchange slots in the table but not in the stack."""
    W, arena = baked

    def corrupt(states):
        for s in states:
            setattr(s, table, _invert(getattr(s, table)))

    ref = _run(cpu_tier, W, arena, THREE_TIERS, tmp_path / "native")
    got = _run(cpu_tier, W, arena, THREE_TIERS, tmp_path / "wrong", corrupt)
    assert _rel(got[0][0][0], ref[0][0][0]) > ROUNDING
    for k in ("saved", "export", "export_bytes", "merged_rows", "merged_fingerprint", "reloaded"):
        with pytest.raises(AssertionError):
            _same(got[1][k], ref[1][k])


def _swap_segments(arena, out, kinds, a=1, b=4):
    """Experts ``a`` and ``b`` of layer 0 exchange the segments of ``kinds`` on disk; the index does not say so."""
    index, blob = _index(arena), bytearray(open(arena, "rb").read())
    at = {(lay, e): off for lay, e, off in index["rows"]}
    for g in index["segments"]:
        if g["suffix"].rsplit("_", 1)[1] in kinds:
            i, j, n = at[(0, a)] + g["seg_off"], at[(0, b)] + g["seg_off"], g["length"]
            blob[i:i + n], blob[j:j + n] = blob[j:j + n], blob[i:i + n]
    return _store(out, bytes(blob), index)


def _swap_halves(arena, out, kinds):
    """Gate and up exchange places inside every gate_up segment of ``kinds``."""
    index, blob = _index(arena), bytearray(open(arena, "rb").read())
    for g in index["segments"]:
        if g["suffix"].startswith("nf4.gate_up") and g["suffix"].rsplit("_", 1)[1] in kinds:
            for _lay, _e, off in index["rows"]:
                i, h = off + g["seg_off"], g["length"] // 2
                blob[i:i + 2 * h] = blob[i + h:i + 2 * h] + blob[i:i + h]
    return _store(out, bytes(blob), index)


@pytest.mark.parametrize("kinds", [("blocks",), ("absmax",), ("blocks", "absmax")], ids=["codes", "scales", "both"])
@pytest.mark.parametrize("swap", [_swap_segments, _swap_halves], ids=["experts", "gate_and_up"])
def test_codes_or_scales_in_the_wrong_place_are_refused_and_change_the_training(baked, cpu_tier, tmp_path, swap, kinds):
    """Codes alone, scales alone, or both: the arena no longer fingerprints as the base the adapter was trained on, so
    it is never merged into, and training on it trains another adapter."""
    W, arena = baked
    wrong = swap(arena, str(tmp_path / "wrong.arena"), kinds)
    trained_on = S.quant_fingerprint(_model(W), "experts")
    assert S.quant_fingerprint(_model(W), "experts", source="arena", arena=arena)["sha256"] == trained_on["sha256"]
    assert S.quant_fingerprint(_model(W), "experts", source="arena", arena=wrong)["sha256"] != trained_on["sha256"]

    ref, model = _model(W), _model(W)
    cpu_tier(ref, arena, ALL_DRAM)
    cpu_tier(model, wrong, ALL_DRAM)
    good, bad = _train(ref), _train(model)
    assert _rel(bad[0][0], good[0][0]) > ROUNDING
    ht.disable_hybrid_train(ref), ht.disable_hybrid_train(model)
    (tmp_path / "a").mkdir()
    with pytest.raises(AssertionError):
        _same(_saved(model, tmp_path / "a"), _saved(ref, tmp_path / "a"))

    ad = _adapter_dir(tmp_path / "adapter", {k: v.contiguous() for k, v in _saved(ref, tmp_path / "a").items()}, trained_on)
    with pytest.raises(MA.MergeRefused, match="not the adapter's recorded expert fingerprint"):
        MA.write(wrong, ad, str(tmp_path / "merged.arena"), log=lambda *a: None)


def test_an_offset_table_that_names_the_wrong_rows_is_refused(baked, cpu_tier, tmp_path):
    """The rows moved and the table kept: a reader of a reordered file that forgets the order."""
    W, arena = baked
    moved = _moved(arena, str(tmp_path / "moved.arena"), SHUFFLED)
    stale = _store(str(tmp_path / "stale.arena"), open(moved, "rb").read(), _index(arena))
    fp = S.quant_fingerprint(_model(W), "experts")
    ad = _adapter_dir(tmp_path / "adapter", _saved(_model(W), tmp_path), fp)
    MA.write(moved, ad, str(tmp_path / "ok.arena"), log=lambda *a: None)
    with pytest.raises(MA.MergeRefused, match="not the adapter's recorded expert fingerprint"):
        MA.write(stale, ad, str(tmp_path / "merged.arena"), log=lambda *a: None)


@pytest.mark.parametrize("order", [SHUFFLED, REVERSED], ids=["shuffled", "reversed"])
def test_an_adapter_saved_in_slot_order_is_another_adapter(baked, tmp_path, order):
    """The factors written by physical slot instead of logical id: no field of the file says so, and the export, the
    merge and the reloaded function all differ."""
    W, arena = baked
    good, wrong = _model(W), _model(W)
    with torch.no_grad():
        for m in _experts(wrong):
            for n in LORA:
                getattr(m, n).copy_(getattr(m, n)[list(order)])
    a, b = _life(good, arena, W, tmp_path / "a"), _life(wrong, arena, W, tmp_path / "b")
    assert _rel(b["reloaded"][0], a["reloaded"][0]) > 1e-3
    for k in ("saved", "export", "export_bytes", "merged_rows", "merged_fingerprint", "reloaded"):
        with pytest.raises(AssertionError):
            _same(b[k], a[k])
