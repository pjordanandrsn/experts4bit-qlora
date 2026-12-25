# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Text read step by step through a KV cache is the text read in one pass, for every forward of this package that stands in for one
of transformers'.

transformers 5.24.0 renamed the argument that carries the cache from ``past_key_values`` to ``cache``. The fused forwards read the old
name only, so the cache fell into ``**kwargs``: every new token attended to itself alone and the text was wrong, without a word. Each
case therefore checks how many tokens every layer holds after every step, not the logits alone, and an unknown name must raise.
Continuous batching (``generate_batch``) hands over a cache of its own, in another way in each version: same tokens as unfused.

On the CPU with tiny models of the real transformers classes. The decode kernels are stand-ins that compute the same formulas."""
from __future__ import annotations

import inspect
import sys
import types
import warnings

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers", minversion="5.0")

from test_chunked_lm_loss import _config  # noqa: E402

from experts4bit_qlora.engines import glue_r2, qkv_fuse  # noqa: E402
from experts4bit_qlora.engines import train_qkv_fuse as tq  # noqa: E402
from experts4bit_qlora.engines.cache_arg import pass_cache, refuse_paged_batch, takes_cache, update_cache  # noqa: E402
from experts4bit_qlora.lora import LoRALinear  # noqa: E402

DynamicCache = transformers.DynamicCache
STEPS = 4
#: One text of 70 tokens and more: over the decode folds' cap of 64 rows, so its prompt runs the forward underneath. Two short ones: under
#: the cap, but they share one row of positions, so an attention fold hands the prompt on after its projections. Single steps are folded.
LONG, PAIR = (torch.randint(1, 60, shape, generator=torch.Generator().manual_seed(1)) for shape in ((1, 70 + STEPS), (2, 8 + STEPS)))
#: How far rounding may move a logit, as a share of the largest one. A generated token counts only where the best logit leads the second by
#: CLEAR: twice that, or one processor picks another token than the next.
BAR, CLEAR, NEW = 2 ** -5, 2 ** -4, 6
NO_FOLDS = {"E4B_FUSE_T1_GLUE": "0", "E4B_FUSE_T1_GLUE_R2": "0", "E4B_FUSE_ROUTER_EPI": "0"}


@pytest.fixture
def kernels(monkeypatch):
    """The four decode kernels round 2 calls, by their formulas; returns how often each kind ran."""
    ran = {"layer": 0, "attention": 0}

    def norm(x, w, eps):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()

    def rotate(x, cos, sin):
        ran["attention"] += 1
        x, half = x.float(), x.shape[-1] // 2
        turned = torch.cat([-x[..., half:], x[..., :half]], -1)
        return (x * cos.float()[:, None] + turned * sin.float()[:, None]).to(torch.bfloat16)

    def rmsnorm_resid_rows(x, resid, w, eps, scale=1.0):
        ran["layer"] += 1
        total = ((x * scale if scale != 1.0 else x).float() + resid.float()).to(torch.bfloat16)
        return norm(total, w, eps).to(torch.bfloat16), total

    stub = types.ModuleType("int4_b32")
    stub.rmsnorm_resid_rows = rmsnorm_resid_rows
    stub.scaled_resid_add_rows = lambda x, resid, scale: resid + x * scale
    stub.rope_heads = rotate
    stub.rope_norm_heads = lambda x, w, cos, sin, eps: rotate(norm(x, w, eps).to(torch.bfloat16), cos, sin)
    monkeypatch.setitem(sys.modules, "int4_b32", stub)
    return ran


def _model(family, dtype=torch.bfloat16):
    cls, cfg = _config(family)
    torch.manual_seed(0)
    m = cls(cfg)
    for name, p in m.named_parameters():
        if "norm" in name:                  # transformers starts every norm at one, where swapping two of them changes nothing
            p.data.uniform_(0.5, 1.5)
    return m.to(dtype).eval()


def _fuse_qkv(m, round2="0"):
    assert qkv_fuse.fuse_qkv(m, fold_modes={**NO_FOLDS, "E4B_FUSE_T1_GLUE_R2": round2}) == m.config.num_hidden_layers


def _round2(m, want):
    assert glue_r2.fuse_t1_glue_r2(m, mode="auto") == want


def _adapters(m):
    """Attention as 4-bit QLoRA training sets it up: NF4 projections under adapters away from zero."""
    bnb = pytest.importorskip("bitsandbytes")
    g = torch.Generator().manual_seed(5)
    attns = [layer.self_attn for layer in m.model.layers]
    for attn in attns:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(attn, name)
            q = bnb.nn.Linear4bit(lin.in_features, lin.out_features, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
            q.weight = bnb.nn.Params4bit(lin.weight.data.clone(), requires_grad=False, quant_type="nf4")
            q.support_avx512bf16_for_cpu = False    # else a processor with AVX512-BF16 repacks the weight at its first pass, before the fusion
            lora = LoRALinear(q.to("cpu"), 4, 4, torch.float32)
            lora.lora_B.data.copy_(torch.randn(lora.lora_B.shape, generator=g) * 0.02)
            setattr(attn, name, lora)


def _fuse_training(m):
    assert tq.enable_train_fuse_qkv(m) == 2 and all(hasattr(layer.self_attn, "qkv_proj") for layer in m.model.layers)


def _lengths(cache, n):
    return [int(cache.get_seq_length(i)) for i in range(n)]


@torch.no_grad()
def _stepwise(m, text, cache=None):
    """The logits of the prompt in one call and of each later token in a call of its own, after checking what every layer holds."""
    n, prompt = m.config.num_hidden_layers, text.shape[1] - STEPS
    out = m(text[:, :prompt], use_cache=True, **({} if cache is None else {"past_key_values": cache}))
    # a model's own keyword and output carry the cache under this version's name
    name = "cache" if getattr(out, "cache", None) is not None else "past_key_values"
    cache, logits = getattr(out, name), [out.logits]
    assert _lengths(cache, n) == [prompt] * n
    for i in range(prompt, prompt + STEPS):
        out = m(text[:, i:i + 1], use_cache=True, **{name: cache})
        cache = getattr(out, name)
        logits.append(out.logits)
        assert _lengths(cache, n) == [i + 1] * n, f"token {i} was read without the ones before it"
    return torch.cat(logits, 1)


def _clear_prompts(m, n, rows=1, **kw):
    """Of 512 random prompts of ``n`` tokens the ``rows`` whose next ones ``m`` chooses by the widest margin. At least four of the six
    differ: a text that has run into one repeated token would go on without its past."""
    texts = torch.randint(1, 60, (512, n), generator=torch.Generator().manual_seed(9))
    out = m.generate(texts, max_new_tokens=NEW, do_sample=False, pad_token_id=0, output_logits=True, return_dict_in_generate=True, **kw)
    logits = torch.stack(out.logits, 1).float()
    first, second = logits.topk(2).values.unbind(-1)
    varied = 1 if m.config.model_type == "ernie4_5_moe" else 4      # this one, so small, repeats its last token whatever came before
    varied = torch.tensor([len(set(row)) >= varied for row in out.sequences[:, n:].tolist()])
    margin, best = ((first - second).amin(1) / logits.abs().amax((1, 2)) * varied).topk(rows)
    assert float(margin.min()) > CLEAR
    return texts[best]


def _reads_the_same(m, stock=None, cache=None, text=LONG):
    """Step by step, in one pass and (with ``stock``) through the model before the fusion: the same logits within bf16 rounding, and
    the same generated tokens with a cache as without. Reading a token without its past misses by the logits' own size."""
    with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        whole = m(text, use_cache=False).logits
        steps = _stepwise(m, text, None if cache is None else cache())
        prompts = _clear_prompts(m, 12, len(text), use_cache=False)
        tokens = [m.generate(prompts, max_new_tokens=NEW, do_sample=False, pad_token_id=0, **kw).tolist() for kw in
                  ({"use_cache": False}, {} if cache is None else {"past_key_values": cache()})]
    bar = BAR * float(whole.abs().max())
    assert float((steps - whole).abs().max()) <= bar
    assert stock is None or float((whole - stock).abs().max()) <= bar
    assert tokens[0] == tokens[1]
    if cache is None:                       # with `cache`, this test itself uses the old name on the model
        said = [str(w.message) for w in caught if "past_key_values" in str(w.message)]
        assert not said, said[:1]


def _whole(m, text=LONG):
    with torch.no_grad():
        return m(text, use_cache=False).logits


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_the_fused_projection(dtype):
    m = _model("qwen3_moe", dtype)
    stock = _whole(m)
    _fuse_qkv(m)
    _reads_the_same(m, stock)


TEXTS = pytest.mark.parametrize("text", [LONG, PAIR], ids=["long", "pair"])


@TEXTS
def test_the_fused_projection_under_the_decode_folds(kernels, text):
    m = _model("qwen3_moe")
    stock = _whole(m, text)
    _fuse_qkv(m, round2="auto")
    _reads_the_same(m, stock, text=text)
    assert kernels["layer"] and kernels["attention"]


#: family -> the decoder layers and attentions round 2 patches in the two-layer model: with q/k norms, without, scaled residuals
ROUND2 = {"qwen3_moe": (2, 2), "qwen3": (2, 2), "mixtral": (2, 2), "granitemoe": (2, 2), "granitemoeshared": (0, 2),
          "olmoe": (2, 0), "gpt_oss": (2, 0), "ernie4_5_moe": (2, 0)}


@TEXTS
@pytest.mark.parametrize("family", ROUND2)
def test_the_decode_folds(kernels, family, text):
    m = _model(family)
    stock = _whole(m, text)
    _round2(m, ROUND2[family])
    _reads_the_same(m, stock, text=text)
    assert (kernels["layer"] > 0, kernels["attention"] > 0) == tuple(n > 0 for n in ROUND2[family])


def test_the_training_fusion():
    m = _model("qwen3_moe")
    _adapters(m)
    _fuse_training(m)
    _reads_the_same(m)


#: every stand-in for an attention's forward: the family, what is done to the model first, how it is fused
ATTENTIONS = {"fused projection": ("qwen3_moe", None, _fuse_qkv), "training fusion": ("qwen3_moe", _adapters, _fuse_training),
              "fused projection, norm and rotary": ("qwen3_moe", None, lambda m: _fuse_qkv(m, "auto")),
              "norm and rotary": ("qwen3_moe", None, lambda m: _round2(m, (2, 2))), "rotary alone": ("mixtral", None, lambda m: _round2(m, (2, 2)))}


def _batched(m, prompts, impl, attended):
    """The tokens ``generate_batch`` gives these prompts, all in flight at once, with this attention. Left to itself it prefers flash
    attention, which it fetches from the network and which does not run on a CPU: older versions leave a paged name alone. Each call shows what ran."""
    from transformers.generation.configuration_utils import ContinuousBatchingConfig, GenerationConfig
    asks = "auto_switch_to_flash" in inspect.signature(ContinuousBatchingConfig).parameters
    m.set_attn_implementation(impl if asks else "paged|" + impl)
    attended.clear()
    out = m.generate_batch(prompts, warmup=False, generation_config=GenerationConfig(max_new_tokens=NEW, do_sample=False, pad_token_id=0, eos_token_id=-1),
                           continuous_batching_config=ContinuousBatchingConfig(num_blocks=32, max_batch_tokens=128, **({"auto_switch_to_flash": False} if asks else {})))
    assert len(out) == len(prompts) and not [r.error for r in out.values() if r.error]
    assert attended == {"paged|" + impl} or attended == {"sdpa"} == {impl}      # sdpa has no paged form of its own in newer versions
    return [out[name].generated_tokens for name in sorted(out)]


@pytest.fixture
def attended(monkeypatch):
    """The names of the attention functions that ran."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as functions
    ran = set()

    def noted(name, attend):
        def run(*args, **kwargs):
            ran.add(name)
            return attend(*args, **kwargs)
        return run
    monkeypatch.setattr(functions, "_local_mapping", {name: noted(name, functions[name]) for name in functions})
    return ran


@pytest.mark.parametrize("impl", ["eager", "sdpa"])
@pytest.mark.parametrize("way", ATTENTIONS)
def test_continuous_batching(kernels, attended, way, impl):
    """Prompts under the decode folds' cap and over it, then one token each, against the model before the fusion."""
    pytest.importorskip("transformers.generation.continuous_batching")
    family, before, fuse = ATTENTIONS[way]
    m = _model(family)
    if before:
        before(m)
    m.set_attn_implementation(impl)
    four, three, eleven, ninety = (_clear_prompts(m, n)[0].tolist() for n in (4, 3, 11, 90))
    try:
        want = _batched(m, [four, three, eleven], impl, attended), _batched(m, [four, ninety], impl, attended)
    except TypeError as e:
        pytest.skip(f"this transformers' generate_batch takes other arguments: {e}")
    fuse(m)
    kernels.update(layer=0, attention=0)
    got = _batched(m, [four, three, eleven], impl, attended), _batched(m, [four, ninety], impl, attended)
    assert got == want and all(len(tokens) == NEW for run in got for tokens in run)
    folded = "rotary" in way
    assert (kernels["layer"] > 0, kernels["attention"] > 0) == (folded, folded)


def test_continuous_batching_in_float32(attended):
    """Prompts as they come, for the clear ones above would hide a small error; float32 leaves rounding no say in a token."""
    pytest.importorskip("transformers.generation.continuous_batching")
    m = _model("qwen3_moe", torch.float32)
    prompts = torch.randint(1, 60, (24, 5), generator=torch.Generator().manual_seed(2)).tolist()
    try:
        want = _batched(m, prompts, "sdpa", attended)
    except TypeError as e:
        pytest.skip(f"this transformers' generate_batch takes other arguments: {e}")
    _fuse_qkv(m)
    assert _batched(m, prompts, "sdpa", attended) == want and all(len(tokens) == NEW for tokens in want)


@pytest.mark.parametrize("way", ATTENTIONS)
def test_a_cache_no_version_knows_raises(kernels, way):
    family, before, fuse = ATTENTIONS[way]
    m = _model(family)
    if before:
        before(m)
    fuse(m)
    attn, x = m.model.layers[0].self_attn, torch.randn(1, 1, m.config.hidden_size, dtype=torch.bfloat16)
    pe = m.model.rotary_emb(x, torch.zeros(1, 1, dtype=torch.long))
    own = takes_cache(type(attn))
    assert own == (tuple(int(v) for v in transformers.__version__.split(".")[:2]) >= (5, 24))
    with torch.no_grad():
        for name in ("past_key_values", "cache")[:1 + own]:
            cache = DynamicCache()
            attn(hidden_states=x, position_embeddings=pe, attention_mask=None, **{name: cache})
            assert cache.get_seq_length(0) == 1, name
        with pytest.raises(TypeError, match="a cache came as kv_store="):
            attn(hidden_states=x, position_embeddings=pe, attention_mask=None, kv_store=DynamicCache())


class _Before:
    """Attention's signature up to 5.23, and its cache's ``update``."""
    layer_idx = 3

    def forward(self, hidden_states, past_key_values=None, **kwargs): ...

    @staticmethod
    def cache(seen, fails=None):
        def update(k, v, layer_idx):
            seen.append((layer_idx, None))
            if fails:
                raise fails
            return k + 1, v + 1
        return types.SimpleNamespace(update=update, get_seq_length=lambda i=0: 0)


class _Since(_Before):
    """The same from 5.24.0 on, under a wrapper that hides the names, as transformers' own deprecation wrappers do."""
    def forward(self, hidden_states, cache=None, **kwargs): ...
    inner = forward

    def forward(*args, **kwargs): ...
    forward.__wrapped__ = inner

    @staticmethod
    def cache(seen, fails=None):
        def update(k, v, layer_idx, kwargs):
            seen.append((layer_idx, kwargs))
            if fails:
                raise fails
            kwargs["k_cache"] = "written by the cache"
            return k + 1, v + 1
        return types.SimpleNamespace(update=update, get_seq_length=lambda i=0: 0)


def test_the_cache_is_updated_as_each_version_does_it():
    assert not takes_cache(_Before) and takes_cache(_Since)
    index = {"read_index": [1], "write_index": [2]}
    for cls, names in ((_Before, ["past_key_values"]), (_Since, ["past_key_values", "cache"])):
        for name in names:
            seen, kwargs = [], dict(index)
            given = {"past_key_values": cls.cache(seen)}
            if name == "cache":
                kwargs["cache"] = given.pop("past_key_values")
            assert update_cache(cls(), given.get("past_key_values"), kwargs, 1, 2) == (2, 3)
            if cls is _Before:                              # the attention function finds the indices where they were
                assert seen == [(3, None)] and kwargs == index
            else:                                           # update got the very keywords the attention function gets after it
                assert len(seen) == 1 and seen[0][0] == 3 and seen[0][1] is kwargs and kwargs == {**index, "k_cache": "written by the cache"}
            seen = []                                       # an update that raises is not tried again in another form
            with pytest.raises(TypeError, match="from inside"):
                update_cache(cls(), cls.cache(seen, TypeError("from inside")), dict(index), 1, 2)
            assert len(seen) == 1
        assert update_cache(cls(), None, dict(index), 1, 2) == (1, 2)
        for name in ("past_key_value", "layer_past"):
            with pytest.raises(TypeError, match=f"a cache came as {name}="):
                update_cache(cls(), None, {name: DynamicCache()}, 1, 2)
    # continuous batching up to 5.23: not attention's to update, so it stays among the keywords for the attention function
    seen = []
    kwargs = {"cache": _Before.cache(seen), **index}
    assert update_cache(_Before(), None, kwargs, 1, 2) == (1, 2) and not seen and set(kwargs) == {"cache", *index}
    with pytest.raises(TypeError, match="one cache as past_key_values= and another as cache="):
        update_cache(_Since(), DynamicCache(), {"cache": DynamicCache()}, 1, 2)


def test_a_call_handed_on():
    a, b = DynamicCache(), DynamicCache()
    for given, kwargs, want in ((None, {"cache": a, "k": 1}, {"cache": a, "k": 1}), (a, {"k": 1}, {"past_key_values": a, "k": 1}),
                                (a, {"cache": None, "k": 1}, {"past_key_values": a, "k": 1}), (a, {"cache": b}, {"past_key_values": a, "cache": b}),
                                (None, {}, {})):
        assert pass_cache(given, kwargs) == want


def _nf4():
    pytest.importorskip("nf4_grouped", reason="needs grouped-nf4-gemm N-series")
    from experts4bit_qlora import NF4KVCache
    return NF4KVCache(quantize_keys=False, quantize_values=False)


def _fp8():
    pytest.importorskip("fp8_kv", reason="needs grouped-nf4-gemm N-series")
    from experts4bit_qlora.engines.fp8_kv_cache import Fp8KVCache
    return Fp8KVCache("off")


def _tiered():
    pytest.importorskip("row_pool", reason="needs grouped-nf4-gemm N-series")
    from experts4bit_qlora.engines.paged_kv import TieredPagedKV
    return TieredPagedKV(2, 2, 16, device="cpu", max_tokens=128)


CACHES = {"NF4KVCache": _nf4, "Fp8KVCache": _fp8, "TieredPagedKV": _tiered}


@pytest.mark.parametrize("fused", [False, True], ids=["stock", "fused"])
@pytest.mark.parametrize("name", CACHES)
def test_the_packages_own_caches(name, fused):
    """Through a real model: from 5.24.0 attention hands ``update`` its keywords as ``kwargs=``, which these did not take. Stored
    unquantized, so the text must be the text read in one pass."""
    m = _model("qwen3_moe")
    assert m.config.num_key_value_heads == 2 and m.config.head_dim == 16
    if fused:
        _fuse_qkv(m)
    _reads_the_same(m, cache=CACHES[name])


@pytest.mark.parametrize("name", CACHES)
def test_the_packages_own_caches_refuse_continuous_batching(name):
    """``update`` ignores attention's ordinary keywords but not the ones that say which rows of a shared store to use."""
    cache, kv = CACHES[name](), torch.zeros(1, 2, 1, 16, dtype=torch.bfloat16)
    cache.update(kv, kv, 0, kwargs={"position_ids": torch.zeros(1, 1), "use_cache": True, "block_table": None})
    for key in ("block_table", "read_index", "write_index"):
        with pytest.raises(NotImplementedError, match=f"{name} does not serve transformers' continuous batching .*{key}"):
            cache.update(kv, kv, 0, kwargs={key: [torch.zeros(1)]})
    assert cache.get_seq_length(0) == 1
    refuse_paged_batch(None, name)
