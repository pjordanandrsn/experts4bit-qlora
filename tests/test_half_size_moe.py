# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""A mixture-of-experts model cut to fewer experts: its adapters, its price and its log line.

An adapter belongs to a base with as many experts per layer as the one it was trained on. Expert LoRA and a trained router
show that number in their shapes, and their files stay as they always were. Attention LoRA fits any base, so its file
records the number, as an attribute of the saved dict: the names in the file stay the LoRA tensors alone. The models are tiny real ones of 4 and 8 experts, loaded as ``train`` loads them."""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")

from experts4bit_qlora import infer, load_moe_4bit_streaming, serve  # noqa: E402
from experts4bit_qlora.expert_count import BASE_EXPERTS, ExpertCountError, model_experts, refuse_adapter_count  # noqa: E402
from experts4bit_qlora.lora import add_attention_lora, router_param_ids  # noqa: E402
from experts4bit_qlora.trained_extra import EXTRA_KEY, extra_path, read_adapter, save_adapter_files  # noqa: E402

import test_expert_count_mismatch as counts  # noqa: E402
from quant_guard import require_quantize  # noqa: E402

DTYPE, R, ALPHA = torch.bfloat16, 2, 4
KINDS = {"attention": (False, True, False), "experts": (True, False, False), "experts and attention": (True, True, False),
         "router": (False, False, True), "attention and router": (False, True, True)}


@pytest.fixture(scope="module")
def bases(tmp_path_factory):
    """``{4: folder, 8: folder}``: two sizes of one model, each with a config, a router and experts that agree."""
    require_quantize("cpu")
    root, out = tmp_path_factory.mktemp("bases"), {}
    for n in (4, 8):
        out[n] = root / str(n)
        model = counts.smoke.random_model("qwen3_5_moe")
        if n == 8:
            model.config.num_experts = 8
            model = transformers.AutoModelForCausalLM.from_config(model.config, dtype=DTYPE)
        counts.smoke.write_checkpoint(model, out[n])
    return out


def _load(path, experts):
    return load_moe_4bit_streaming(str(path), "cpu", DTYPE, R, ALPHA, expert_adapters=experts)[0]


def _save(path, base, kind):
    """What ``train`` writes for this kind of run: every "lora" tensor, and the router beside it when that was trained."""
    experts, attention, router = KINDS[kind]
    model = _load(base, experts)
    if attention:
        add_attention_lora(model, R, ALPHA, DTYPE)
    routers = router_param_ids(model) if router else set()
    for name, p in model.named_parameters():
        p.requires_grad_("lora" in name or id(p) in routers)
    lora = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora" in k}
    path.parent.mkdir(parents=True, exist_ok=True)
    save_adapter_files(model, lora, path)
    return lora


@pytest.fixture(scope="module")
def adapters(bases, tmp_path_factory):
    root, out = tmp_path_factory.mktemp("adapters"), {}
    for n, base in bases.items():
        for i, kind in enumerate(KINDS):
            out[n, kind] = root / f"{n}-{i}" / "adapter_best.pt"
            _save(out[n, kind], base, kind)
    return out


def _infer(monkeypatch, base, adapter):
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    for name, value in dict(MODEL=str(base), ADAPTER=str(adapter), R=R, ALPHA=ALPHA, DEVICE="cpu", DTYPE=DTYPE,
                            OFFLOAD_EXPERTS=False).items():
        monkeypatch.setattr(infer, name, value)
    return infer.load_for_inference()[1]


def _reached(*a, **k):
    raise counts.Reached


def _serve(monkeypatch, base, adapter, registry=_reached, **more):
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    cfg = serve.ServeConfig(model=str(base), adapters={"mine": str(adapter), **more}, r=R, alpha=ALPHA, device="cpu", offload=False,
                            pin=False)
    monkeypatch.setattr(serve, "build_registry", registry)
    serve.Engine(cfg)._load()


@pytest.mark.parametrize("kind", KINDS)
def test_only_a_file_whose_shapes_do_not_show_the_count_records_it(kind, bases, adapters):
    for n in bases:
        saved = torch.load(adapters[n, kind], weights_only=True)
        assert {k for k in saved if "lora" not in k} == ({EXTRA_KEY} if "router" in kind else set())
        assert getattr(saved, BASE_EXPERTS, None) == (n if kind == "attention" else None)


@pytest.mark.parametrize("kind", ("experts", "experts and attention"))
def test_an_expert_adapter_file_stays_byte_for_byte_the_same(kind, bases, tmp_path):
    lora = _save(tmp_path / "new" / "a.pt", bases[4], kind)
    (tmp_path / "old").mkdir()
    torch.save(lora, tmp_path / "old" / "a.pt")
    assert (tmp_path / "new" / "a.pt").read_bytes() == (tmp_path / "old" / "a.pt").read_bytes()


@pytest.mark.parametrize("kind", KINDS)
def test_inference_takes_an_adapter_on_its_own_base_only(kind, bases, adapters, monkeypatch):
    for n, base in bases.items():
        model = _infer(monkeypatch, base, adapters[n, kind])
        assert model_experts(model) == n
        for name, t in torch.load(adapters[n, kind], weights_only=True).items():
            if "lora" in name:
                assert torch.equal(model.state_dict()[name], t), name
    for made_for, other in ((8, 4), (4, 8)):
        with pytest.raises(ExpertCountError) as err:
            _infer(monkeypatch, bases[other], adapters[made_for, kind])
        counts._both_named(err, made_for, other)
        # The reason is the adapter's own: attention LoRA alone sends no token anywhere.
        assert ("The router would send tokens" in str(err.value)) == (kind != "attention")
        assert ("attention adapters were trained around" in str(err.value)) == (kind == "attention")


def test_a_shared_expert_adapter_counts_the_experts_and_not_the_groups(bases, monkeypatch, tmp_path):
    """Four groups over eight experts: the tensors have four rows, as an adapter of the four-expert model has."""
    monkeypatch.setenv("E4B_EXPERT_ADAPTER", "groups=4")
    lora = _save(tmp_path / "a.pt", bases[8], "experts")
    assert {t.shape[0] for k, t in lora.items() if k.endswith("gate_up_lora_A")} == {4}
    _infer(monkeypatch, bases[8], tmp_path / "a.pt")
    with pytest.raises(ExpertCountError) as err:
        _infer(monkeypatch, bases[4], tmp_path / "a.pt")
    counts._both_named(err, 8, 4)


@pytest.mark.parametrize("kind", ("attention", "experts"))
def test_the_server_takes_an_adapter_on_its_own_base_only(kind, bases, adapters, monkeypatch):
    for made_for, other in ((8, 4), (4, 8)):
        with pytest.raises(ExpertCountError, match="adapter 'mine'") as err:
            _serve(monkeypatch, bases[other], adapters[made_for, kind])
        counts._both_named(err, made_for, other)
    with pytest.raises(counts.Reached):
        _serve(monkeypatch, bases[4], adapters[4, kind])
    with pytest.raises(ExpertCountError, match="adapter 'theirs'"):                 # every adapter is read, not the first alone
        _serve(monkeypatch, bases[4], adapters[4, kind], theirs=str(adapters[8, kind]))


def test_the_server_registers_an_attention_adapter_that_records_its_base(bases, adapters, monkeypatch):
    """The registry takes LoRA tensors only, and the record is not one of the names it reads."""
    seen = {}

    def registry(files, init_state, pin):
        for name, sd in files.items():
            serve.validate_adapter(name, sd, init_state)
        seen.update(files)
        raise counts.Reached
    with pytest.raises(counts.Reached):
        _serve(monkeypatch, bases[4], adapters[4, "attention"], registry)
    assert seen["mine"] and all("lora" in k for k in seen["mine"])


def _older(path, new):
    """The same adapter as an older package wrote it: a plain dict of attention LoRA."""
    torch.save(dict(torch.load(path, weights_only=True)), new)
    return new


def test_an_older_file_loads_with_one_line_that_says_it_cannot_be_checked(bases, adapters, monkeypatch, tmp_path, capsys):
    old = _older(adapters[4, "attention"], tmp_path / "old.pt")
    for base in bases.values():
        capsys.readouterr()
        _infer(monkeypatch, base, old)
        assert capsys.readouterr().out.count("cannot be checked") == 1
    capsys.readouterr()
    _infer(monkeypatch, bases[4], adapters[4, "attention"])
    assert "cannot be checked" not in capsys.readouterr().out


def test_the_count_is_read_from_every_layer(bases, adapters, capsys):
    """Unquantized layers count too, and where layers differ there is no one number: nothing is refused, and a line says so."""
    plain, cut, whole = counts.smoke.random_model("qwen3_5_moe"), _load(bases[4], True), _load(bases[8], True)
    assert [model_experts(m) for m in (plain, cut, whole, torch.nn.Linear(2, 2))] == [4, 4, 8, None]
    for kind in ("attention", "experts"):
        lora = torch.load(adapters[8, kind], weights_only=True)
        for mixed in (torch.nn.ModuleList([cut, whole]), torch.nn.ModuleList([plain, whole])):
            assert model_experts(mixed) is None
            capsys.readouterr()
            refuse_adapter_count(mixed, lora, "adapter 'mine'")
            assert "adapter 'mine' was not checked" in (said := capsys.readouterr().out) and "its layers differ (4, 8)" in said
        capsys.readouterr()
        refuse_adapter_count(torch.nn.Linear(2, 2), lora, "adapter 'mine'")         # a model without experts has nothing to compare
        assert not capsys.readouterr().out


def test_the_record_adds_no_name_to_the_file(bases, adapters, tmp_path):
    """Older packages and strict readers compare the names in the file, so those are what they always were, in order."""
    lora = _save(tmp_path / "a.pt", bases[4], "attention")
    new, (read, extra) = torch.load(tmp_path / "a.pt", weights_only=True), read_adapter(adapters[4, "attention"])
    assert list(new) == list(read) == list(lora) and not extra and all(torch.equal(new[k], lora[k]) for k in lora)
    assert not Path(extra_path(adapters[4, "attention"])).exists()


def test_the_load_log_says_how_many_experts_the_base_has(bases, capsys):
    for n, base in bases.items():
        capsys.readouterr()
        _load(base, True)
        assert f"quantized experts on 2/2 MoE layers ({n} experts each)" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------- the price --
def _priced(tmp_path, experts):
    """The estimate for the published model's shape with this many experts, from a config alone."""
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    from experts4bit_qlora.arch.topology import describe_moe
    from experts4bit_qlora.recipe import QLoRASetup, estimate_qlora_footprint
    cfg = Qwen3_5MoeTextConfig(vocab_size=248320, hidden_size=2048, num_hidden_layers=40, num_attention_heads=16,
                               num_key_value_heads=2, head_dim=128, moe_intermediate_size=512, shared_expert_intermediate_size=512,
                               num_experts=experts, num_experts_per_tok=8, tie_word_embeddings=False)
    cfg.architectures = ["Qwen3_5MoeForCausalLM"]
    cfg.save_pretrained(tmp_path / str(experts))
    topology = describe_moe(str(tmp_path / str(experts)))
    assert topology.n_experts == experts
    return estimate_qlora_footprint(topology, QLoRASetup(r=2), tokens_per_microbatch=512).device_bytes


def test_the_estimate_prices_the_cut_from_its_config(tmp_path, monkeypatch):
    from experts4bit_qlora.engines import fast
    monkeypatch.setattr(fast, "ABSMAX_DQ_DEFAULT", True)        # the shipped default, which conftest.py turns off
    whole, cut = _priced(tmp_path, 256), _priced(tmp_path, 128)
    assert whole / 1e9 == pytest.approx(24.1, abs=0.25) and cut / 1e9 == pytest.approx(15.3, abs=0.25)
    # what is saved is the 128 experts of 40 layers that are gone: 4-bit weights with their scales, and rank-2 adapters
    params = 40 * 128 * 3 * 2048 * 512
    assert 0.5 * params < whole - cut < 0.6 * params
