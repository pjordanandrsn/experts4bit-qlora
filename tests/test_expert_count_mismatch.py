# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""A checkpoint or arena whose expert count is not the model's is refused, with both numbers named (#2325).

Every layout the loader reads and every place that puts stored experts under a model is taken with too many and with too
few. The checkpoints are tiny real ones whose config and router say another number, as when a cut model's config meets the
whole model's weights. The arena readers and the int4 packer are stand-ins, so these run without grouped-nf4-gemm, a card
or a compiler: each stand-in raises ``Reached`` when the check has let the caller through."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
from safetensors.torch import load_file, save_file  # noqa: E402

from experts4bit_qlora import Experts4bit, expert_count, load_moe_4bit_streaming, loader  # noqa: E402
from experts4bit_qlora.expert_count import ExpertCountError, declared_experts, refuse_checkpoint_count  # noqa: E402

import test_epilogue_contract as gptoss  # noqa: E402
import test_loader_architectures as tiny  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "gpu_serve_smoke", Path(__file__).resolve().parents[1] / "bench/smoke/gpu_serve_smoke.py")
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)

MORE, FEWER = "the model has fewer", "the model has more"


class Reached(Exception):
    """The count check let the caller through to the stand-in."""


# ------------------------------------------------------------------------------------------- checkpoints --
def _smoke(family):
    def write(path):
        smoke.write_checkpoint(smoke.random_model(family), path)
    return write


def _tiny(build, per_expert):
    def write(path):
        path.mkdir()
        tiny._write_ckpt(build(), path, per_expert)
    return write


def _phimoe(path):
    path.mkdir()
    tiny._write_block_sparse_ckpt(tiny._phimoe(), path)


def _gpt_oss(path):
    pytest.importorskip("transformers.models.gpt_oss", reason="this transformers has no gpt_oss")
    path.mkdir()
    gptoss._write_gptoss_ckpt(str(path))


def _deepseek_v4(path):
    """The released spelling, experts and embedding only: the counts are compared before any other tensor is needed."""
    mod = pytest.importorskip("transformers.models.deepseek_v4.configuration_deepseek_v4")
    path.mkdir()
    cfg = mod.DeepseekV4Config(vocab_size=64, hidden_size=64, moe_intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=1, n_routed_experts=4, num_experts_per_tok=2,
                               num_nextn_predict_layers=0)
    cfg.save_pretrained(path)
    sd = {"embed.weight": torch.zeros(64, 64)}
    for layer in range(2):
        for e in range(4):
            for w in ("w1", "w2", "w3"):
                sd[f"layers.{layer}.ffn.experts.{e}.{w}.weight"] = torch.zeros(64, 32, dtype=torch.uint8)
                sd[f"layers.{layer}.ffn.experts.{e}.{w}.scale"] = torch.full((64, 2), 120, dtype=torch.uint8)
    save_file(sd, path / "model.safetensors")


LAYOUTS = {
    "qwen3_5_moe: fused, multimodal, with an MTP block": _smoke("qwen3_5_moe"),
    "granitemoe: fused, legacy names": _smoke("granitemoe"),
    "gemma4: fused": _tiny(tiny._gemma4, False),
    "gemma4: one tensor per expert": _tiny(tiny._gemma4, True),
    "qwen3_moe: one tensor per expert": _smoke("qwen3_moe"),
    "olmoe: one tensor per expert": _tiny(tiny._olmoe, True),
    "mixtral: one tensor per expert, other container": _smoke("mixtral"),
    "phimoe: one tensor per expert, other container": _phimoe,
    "gpt_oss: fused MXFP4": _gpt_oss,
    "deepseek_v4: MXFP4 per expert": _deepseek_v4,
}
COUNT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts")


def _redeclare(path, which):
    """Make the checkpoint's config and router say twice or half its experts, leaving the expert tensors as they are.
    Returns ``(stored, declared)``."""
    cfg = json.loads((path / "config.json").read_text())
    text = cfg.get("text_config") or cfg
    stored = next(text[k] for k in COUNT_KEYS if text.get(k))
    said = stored // 2 if which == MORE else stored * 2
    text.update({k: said for k in COUNT_KEYS if text.get(k)})
    (path / "config.json").write_text(json.dumps(cfg))
    file = path / "model.safetensors"
    sd = load_file(file)
    for k, v in sd.items():
        if v.shape[:1] == (stored,) and ".experts." not in k and ("gate" in k or "router" in k):
            sd[k] = v[torch.arange(said) % stored].contiguous().clone()
    save_file(sd, file)
    return stored, said


def _both_named(err, stored, said):
    assert f"has {stored} experts per layer, but the model has {said}" in str(err.value), err.value


def _load(path, **kw):
    return load_moe_4bit_streaming(str(path), "cpu", torch.bfloat16, 2, 4, **kw)[0]


@pytest.mark.parametrize("which", (MORE, FEWER))
@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_layout_is_refused_before_a_weight_is_read(layout, which, tmp_path, monkeypatch):
    path = tmp_path / "ckpt"
    LAYOUTS[layout](path)
    stored, said = _redeclare(path, which)
    real = loader.safe_open

    class HeadersOnly:
        def __init__(self, *a, **k):
            self.file = real(*a, **k)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

        def __getattr__(self, name):
            assert name != "get_tensor", "a weight was read before the counts were compared"
            return getattr(self.file, name)

    monkeypatch.setattr(loader, "safe_open", HeadersOnly)
    with pytest.raises(ExpertCountError) as err:
        _load(path)
    _both_named(err, stored, said)


ROUTES = {"offload": dict(offload=True, pin=False), "attention only": dict(expert_adapters=False),
          "one store per layer": dict(quantize_layers={0: "int8", 1: "nf4"}), "one layer unquantized": dict(quantize_layers={0})}


@pytest.mark.parametrize("which", (MORE, FEWER))
@pytest.mark.parametrize("family", ("qwen3_5_moe", "qwen3_moe"))
@pytest.mark.parametrize("route", ROUTES)
def test_every_way_to_load_is_refused(route, family, which, tmp_path):
    _smoke(family)(tmp_path / "ckpt")
    stored, said = _redeclare(tmp_path / "ckpt", which)
    with pytest.raises(ExpertCountError) as err:
        _load(tmp_path / "ckpt", **ROUTES[route])
    _both_named(err, stored, said)


def test_without_the_check_the_wrong_experts_load_silently(tmp_path, monkeypatch):
    """What #2325 reports, and why the refusals above are this check's: with it switched off the load goes through."""
    from quant_guard import require_quantize
    require_quantize("cpu")
    _smoke("qwen3_5_moe")(tmp_path / "ckpt")
    stored, said = _redeclare(tmp_path / "ckpt", MORE)
    monkeypatch.setattr(expert_count, "refuse_checkpoint_count", lambda *a, **k: None)
    model = _load(tmp_path / "ckpt")
    assert {m.num_experts for m in model.modules() if isinstance(m, Experts4bit)} == {stored}
    assert model.config.num_experts == said != stored


def test_one_bad_layer_is_named(tmp_path):
    _smoke("qwen3_5_moe")(tmp_path / "ckpt")
    file = tmp_path / "ckpt" / "model.safetensors"
    sd = load_file(file)
    sd["model.language_model.layers.1.mlp.experts.down_proj"] = sd["model.language_model.layers.1.mlp.experts.down_proj"][:3].clone()
    save_file(sd, file)
    with pytest.raises(ExpertCountError, match=r"layer 1: the checkpoint \(down_proj\) has 3 experts per layer, but the model has 4"):
        _load(tmp_path / "ckpt")


@pytest.mark.parametrize("said", (2, 8))
def test_a_router_that_does_not_fit_is_named_first_in_the_loaders_own_words(said, tmp_path):
    """Only the config is another model's, so the router is wrong too: its older, exact message, then the count and the fix."""
    path = tmp_path / "ckpt"
    _smoke("qwen3_5_moe")(path)
    cfg = json.loads((path / "config.json").read_text())
    (cfg.get("text_config") or cfg)["num_experts"] = said
    (path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ExpertCountError) as err:
        _load(path)
    router, _, count = str(err.value).partition(" layer 0: the checkpoint (")
    assert router.startswith("model.layers.0.mlp.gate.weight: checkpoint holds (4, "), router
    assert f"but the model declares ({said}, " in router and f" has 4 experts per layer, but the model has {said}" in count


def _without(path, part, index=True):
    """Take every tensor with ``part`` in its name out of the checkpoint, and out of its index."""
    sd = {k: v for k, v in load_file(path / "model.safetensors").items() if part not in k}
    save_file(sd, path / "model.safetensors")
    if index:
        (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(sd, "model.safetensors")}))


def test_a_gap_between_experts_keeps_its_own_message(tmp_path):
    _smoke("qwen3_moe")(tmp_path / "ckpt")
    _without(tmp_path / "ckpt", ".experts.1.")
    with pytest.raises(ValueError, match="missing expert tensors at indices"):
        _load(tmp_path / "ckpt")


def test_a_shard_without_a_listed_stack_still_gets_the_loaders_diagnosis(tmp_path, capsys):
    _smoke("qwen3_5_moe")(tmp_path / "ckpt")
    _without(tmp_path / "ckpt", ".experts.", index=False)
    with pytest.raises(Exception, match="does not contain tensor"):
        _load(tmp_path / "ckpt")
    assert "e4b: while reading" in capsys.readouterr().out


# --------------------------------------------------------------------------------------- every family's tree --
#: The admitted families whose default config builds. On the releases this was written on, six more are admitted and do not
#: build, so nothing here covers them: dots1, glm4v_moe, hunyuan_v1_moe, lfm2_moe, qwen3_omni_moe, qwen3_omni_moe_thinker.
BUILT = set("""afmoe axk2 cohere2_moe deepseek_v2 deepseek_v3 deepseek_v32 deepseek_v4 ernie4_5_moe exaone_moe flex_olmo gemma4
gemma4_text glm4_moe glm4_moe_lite glm_moe_dsa gpt_oss granitemoe granitemoehybrid granitemoeshared jamba kimi_k25 mellum
mimo_v2_flash minimax minimax_m2 mixtral nemotron_h olmoe phimoe qwen2_moe qwen3_5_moe qwen3_5_moe_text qwen3_moe qwen3_next
solar_open""".split())


def _admitted():
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    out = []
    for model_type in sorted(CONFIG_MAPPING_NAMES):
        try:
            if loader.admission_refusal(AutoConfig.for_model(model_type)) is None:
                out.append(model_type)
        except Exception:                       # a config with no usable default is not this test's subject
            continue
    return out


@pytest.mark.parametrize("model_type", _admitted())
def test_every_admitted_family_passes_with_its_own_count_and_only_that(model_type):
    """The count is read off the family's real module tree, built from its default config without weights."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    kw = dict(enable_moe_block=True, num_experts=8, top_k_experts=2, moe_intermediate_size=64)
    cfg = AutoConfig.for_model(model_type, **(kw if model_type == "gemma4_text" else {}))
    if model_type == "gemma4":
        cfg.text_config = AutoConfig.for_model("gemma4_text", **kw)
    text = getattr(cfg, "text_config", None) or cfg
    try:
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(text, dtype=torch.bfloat16)
    except Exception as exc:
        if model_type in BUILT:
            raise
        pytest.skip(f"not covered: its default config does not build ({type(exc).__name__})")
    rel, _gated = loader.expert_layout_for(model_type)
    layers = range(text.num_hidden_layers)
    have = {i: n for i in layers if (n := declared_experts(model, f"model.layers.{i}.{rel}"))}
    assert have, "the built tree has no layer whose experts could be counted"

    def check(extra, fused):
        keys, by_layer = {}, {}
        for i, n in have.items():
            if fused:
                keys[f"model.layers.{i}.{rel}.down_proj"] = n + extra
            else:
                by_layer[i] = {"down": {e: f"elsewhere.{i}.{e}" for e in range(n + extra)}}
        refuse_checkpoint_count(model, rel, len(layers), keys, lambda k: (keys[k], 1, 1), by_layer)

    for fused in (True, False):
        check(0, fused)
        for extra in (1, -1):
            with pytest.raises(ExpertCountError):
                check(extra, fused)


# ------------------------------------------------------------------------------------------------- arenas --
@pytest.fixture
def arena(tmp_path, monkeypatch):
    """``arena(n)``: the index of an arena with ``n`` experts per layer, beside no arena at all: nothing may open one."""
    def opened(*a, **k):
        raise Reached
    stand_ins = {"nvme_arena": dict(load_index=lambda p: json.loads(Path(f"{p}.index.json").read_text())),
                 "nvme_residency": dict(ColdTier=opened), "mxfp4_residency": dict(Mxfp4NvmeResidencyV4=opened),
                 "cpu_grouped": dict(cpu_kernels_available=opened)}
    for name, attrs in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))

    def write(n):
        path = tmp_path / f"{n}.arena"
        Path(f"{path}.index.json").write_text(json.dumps(
            {"n_layers": 1, "n_experts_per_layer": n, "row_stride": 4096, "segments": [], "rows": []}))
        return str(path)
    return write


def _served(n):
    model = torch.nn.Module()
    model.experts = Experts4bit(num_experts=n, hidden_dim=64, intermediate_dim=64, has_gate=True,
                                activation=torch.nn.functional.silu, compute_dtype=torch.bfloat16, quant_type="nf4", device="meta")
    return model


def _nvme(model, path):
    from experts4bit_qlora.engines.nvme_experts import enable_nvme_residency
    enable_nvme_residency(model, path, [[0]], hot_rows=4, device="cpu", pinned=False)


def _mxfp4_nvme(model, path):
    from experts4bit_qlora.engines.nvme_experts import enable_mxfp4_nvme_residency
    enable_mxfp4_nvme_residency(model, path, k_slots=2, hot_rows=4, hot_sets=[[0]], limit=10.0, device="cpu")


def _hybrid(model, path):
    from experts4bit_qlora.engines.hybrid import enable_hybrid_tier
    enable_hybrid_tier(model, path, {"tiers": {"vram": [], "dram": [], "nvme": []}}, hot_rows=4, device="cpu", verbose=False)


@pytest.mark.parametrize("attach", (_nvme, _mxfp4_nvme, _hybrid))
def test_an_attach_refuses_an_arena_of_another_count_before_opening_it(attach, arena):
    for stored in (8, 2):
        with pytest.raises(ExpertCountError) as err:
            attach(_served(4), arena(stored))
        _both_named(err, stored, 4)
        assert "limit_experts" in str(err.value)
    with pytest.raises(Reached):
        attach(_served(4), arena(4))


def test_the_loader_refuses_an_arena_of_another_count(arena, tmp_path, monkeypatch):
    """The checkpoint is right and the arena is another model's: the whole model's, or a partial bake."""
    from experts4bit_qlora.engines import nvme_experts
    _smoke("qwen3_5_moe")(tmp_path / "ckpt")

    def built(*a, **k):
        raise Reached
    monkeypatch.setattr(nvme_experts, "build_meta_experts", built)
    for stored in (8, 2):
        with pytest.raises(ExpertCountError) as err:
            _load(tmp_path / "ckpt", arena=arena(stored))
        _both_named(err, stored, 4)
    with pytest.raises(Reached):
        _load(tmp_path / "ckpt", arena=arena(4))


def test_an_arena_is_compared_when_the_folder_holds_no_expert_tensors(arena, tmp_path):
    """Such a folder cannot load with an arena either: its layers keep no experts, and the loader refuses that."""
    _smoke("qwen3_5_moe")(tmp_path / "ckpt")
    _without(tmp_path / "ckpt", ".experts.")
    with pytest.raises(ExpertCountError) as err:
        _load(tmp_path / "ckpt", arena=arena(8))
    _both_named(err, 8, 4)
    with pytest.raises(RuntimeError, match="no fused expert stacks found"):
        _load(tmp_path / "ckpt", arena=arena(4))


# -------------------------------------------------------------------------------------------- int4 repack --
@pytest.mark.parametrize("family", ("qwen3_5_moe", "qwen3_moe", "gpt_oss"))
def test_the_int4_repack_refuses_a_checkpoint_of_another_count(family, tmp_path, monkeypatch):
    """The packer is a stand-in: a repack from the model's own checkpoint reaches it, one of another count does not."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from experts4bit_qlora.engines import int4_experts
    from test_qwen35_composite_int4 import _cpu_residency_tree

    def packed(*a, **k):
        raise Reached
    monkeypatch.setitem(sys.modules, "int4_b32", types.SimpleNamespace(_plan=packed))
    monkeypatch.setitem(sys.modules, "int4_pack_ref", types.SimpleNamespace(pack_int4_b32=packed))
    monkeypatch.setattr(int4_experts, "_check_gptoss_wrapper", packed)
    path = tmp_path / "ckpt"
    (_gpt_oss if family == "gpt_oss" else _smoke(family))(path)

    def repack(config):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
        int4_experts.enable_serve_experts_int4(_cpu_residency_tree(config)[0], str(path), plan_model=model)
    config = AutoConfig.from_pretrained(path)
    config = getattr(config, "text_config", None) or config
    with pytest.raises(Reached):
        repack(config)
    for which in (MORE, FEWER):
        other = tmp_path / which
        other.mkdir()
        for f in path.iterdir():
            (other / f.name).write_bytes(f.read_bytes())
        stored, said = _redeclare(other, which)
        said_config = AutoConfig.from_pretrained(other)
        with pytest.raises(ExpertCountError) as err:
            repack(getattr(said_config, "text_config", None) or said_config)
        _both_named(err, stored, said)
