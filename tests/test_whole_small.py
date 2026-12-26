# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The rehearsal's small model (bench/wholeruns/whole_small.py), and that a score can be asked of it (bench/fullpass/WHOLERUNS-AMENDMENT-5.md)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "wholeruns"))
import whole_score as Z  # noqa: E402
import whole_sides as W  # noqa: E402
import whole_small as S  # noqa: E402


def write(path, tensors, meta=None):
    """A safetensors file from {name: (dtype, shape, bytes)}, as the format says."""
    table, data = {"__metadata__": meta} if meta else {}, b""
    for name, (dtype, shape, raw) in tensors.items():
        table[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    said = json.dumps(table).encode()
    Path(path).write_bytes(len(said).to_bytes(8, "little") + said + data)


def read(path):
    table, start = S.head(path)
    raw = Path(path).read_bytes()[start:]
    return {n: (t["dtype"], t["shape"], raw[slice(*t["data_offsets"])]) for n, t in table.items() if n != "__metadata__"}, table.get("__metadata__"), start


def test_every_tensor_of_two_layers_is_copied_byte_for_byte(tmp_path, monkeypatch):
    """In whatever number format: a quantised checkpoint holds packed 4-bit numbers and scales of 8 and 32 bits."""
    big, small = tmp_path / "big", tmp_path / "small"
    big.mkdir()
    one = {"model.layers.1.mlp.experts.0.up_proj.weight": ("U8", [2, 3], b"abcdef"), "model.layers.10.x": ("U8", [4], b"nope"), "model.embed_tokens.weight": ("BF16", [2], b"1234"),
           "model.layers.1.mlp.experts.0.up_proj.weight_scale": ("F8_E4M3", [2, 1], b"st"), "model.layers.0.w": ("F32", [], b"wxyz")}
    two = {"model.layers.2.w": ("F32", [1], b"zzzz"), "lm_head.weight": ("BF16", [1], b"hh"), "model.norm.weight": ("BF16", [1], b"nn")}
    write(big / "model-00001-of-00003.safetensors", one, {"format": "pt"})
    write(big / "model-00002-of-00003.safetensors", {"model.layers.11.w": ("U8", [1], b"q")})
    write(big / "model-00003-of-00003.safetensors", two)
    names = {**dict.fromkeys(one, "model-00001-of-00003.safetensors"), "model.layers.11.w": "model-00002-of-00003.safetensors", **dict.fromkeys(two, "model-00003-of-00003.safetensors")}
    (big / S.INDEX).write_text(json.dumps({"metadata": {"total_size": 99}, "weight_map": names}), encoding="utf-8")
    (big / "config.json").write_text(json.dumps({"num_hidden_layers": 12, "hidden_size": 2048, "layer_types": ["full"] * 12, "quantization_config": {"quant_algo": "NVFP4"}}), encoding="utf-8")
    (big / "chat_template.jinja").write_text("{{ x }}", encoding="utf-8")
    monkeypatch.setattr(S, "STEP", 4)
    assert S.main([str(big), str(small)]) == 0
    first, meta, start = read(small / "model-00001-of-00003.safetensors")
    assert first == {n: t for n, t in one.items() if "layers.10" not in n} and meta == {"format": "pt"} and start % 8 == 0
    assert read(small / "model-00003-of-00003.safetensors")[0] == {n: t for n, t in two.items() if "layers.2" not in n}
    index = json.loads((small / S.INDEX).read_text(encoding="utf-8"))
    assert sorted(p.name for p in small.iterdir()) == ["chat_template.jinja", "config.json", "model-00001-of-00003.safetensors", "model-00003-of-00003.safetensors", S.INDEX]
    assert index["weight_map"] == {n: f for n, f in names.items() if (small / f).is_file() and n in {**first, **two} and "layers.2" not in n} and index["metadata"]["total_size"] == 6 + 4 + 2 + 4 + 2 + 2
    assert json.loads((small / "config.json").read_text(encoding="utf-8")) == {"num_hidden_layers": 2, "hidden_size": 2048, "layer_types": ["full"] * 2, "quantization_config": {"quant_algo": "NVFP4"}}


def test_a_file_that_ends_too_soon_is_no_small_model(tmp_path):
    write(tmp_path / "a", {"model.norm.weight": ("U8", [8], b"12345678")})
    cut = (tmp_path / "a").read_bytes()[:-3]
    (tmp_path / "a").write_bytes(cut)
    with pytest.raises(ValueError, match="ends inside model.norm.weight"):
        S.copy(tmp_path / "a", tmp_path / "b", ["model.norm.weight"])


def test_only_the_files_with_these_layers_are_fetched(tmp_path, monkeypatch):
    hub, asked = tmp_path / "hub", []
    hub.mkdir()
    for i in (1, 2):
        write(hub / f"model-{i}.safetensors", {f"model.layers.{5 * i - 5}.w": ("U8", [1], b"x")})
    (hub / S.INDEX).write_text(json.dumps({"weight_map": {"model.layers.0.w": "model-1.safetensors", "model.layers.5.w": "model-2.safetensors"}}), encoding="utf-8")
    (hub / "config.json").write_text('{"num_hidden_layers": 6}', encoding="utf-8")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=lambda m, f: (asked.append((m, f)), str(hub / f))[1],
                                                                        snapshot_download=lambda m, ignore_patterns: (asked.append((m, "*.safetensors" in ignore_patterns)), str(hub))[1]))
    S.main(["some/model", str(tmp_path / "small")])
    assert asked == [("some/model", True), ("some/model", "model-1.safetensors")]


def test_transformers_loads_the_cut_as_the_first_two_layers(tmp_path):
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen3MoeConfig(vocab_size=64, hidden_size=16, intermediate_size=16, moe_intermediate_size=8, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2, head_dim=8, num_experts=4,
                                         num_experts_per_tok=2, tie_word_embeddings=False)
    model = transformers.Qwen3MoeForCausalLM(config).eval()
    model.save_pretrained(tmp_path / "big", max_shard_size="8KB")
    assert len(list((tmp_path / "big").glob("*.safetensors"))) > 2
    S.main([str(tmp_path / "big"), str(tmp_path / "small")])
    small, said = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "small", output_loading_info=True)
    assert not said["missing_keys"] and not said["unexpected_keys"] and len(small.model.layers) == 2
    model.model.layers = model.model.layers[:2]
    x = torch.arange(12)[None]
    with torch.no_grad():
        assert torch.equal(small.eval()(x).logits, model(x).logits)


# ---- a score of it ---------------------------------------------------------------------------------------------------------------
def test_axolotl_reads_with_the_config_it_trained_with():
    """The first box's reader had left out the rows, and Axolotl refuses such a config. Now the only keys that go are the adapter's, once it is merged in, and the switch that needs one."""
    small = {**W.START["axolotl"], "model": "data/small"}
    for settings in (small, {**small, "kernel": "scattermoe"}):
        trained = W.axolotl_config(settings, rows="rows-480.jsonl", out="o", seed=1)
        assert trained["base_model"] == "data/small"
        reads = Z.axolotl_scoring(trained, {"settings": settings, "result": W.result("axolotl", settings, "o")})
        gone, changed = set(trained) - set(reads), {k for k in reads if reads[k] != trained.get(k)}
        assert reads["datasets"] == trained["datasets"] and reads["dataset_prepared_path"] == trained["dataset_prepared_path"]
        if W.merges(settings):
            assert gone == {"nvfp4_merge_aware", "adapter", *(k for k in trained if k.startswith("lora_"))} and changed == {"base_model"} and reads["base_model"] == "o/merged"
        else:
            assert not gone and changed == {"lora_model_dir"} and reads["lora_model_dir"] == "o"


@pytest.mark.parametrize("model", [None, "data/small"])
def test_the_common_program_takes_the_small_model_only_when_told(tmp_path, monkeypatch, model):
    import whole_train as T
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda p: "tok")))
    monkeypatch.setitem(sys.modules, "bench.fullpass.fullpass_answer", SimpleNamespace(put=lambda *a: None))
    monkeypatch.setattr(T, "harness", lambda: (SimpleNamespace(T=SimpleNamespace(DEV="cpu")), None))
    seen = []
    monkeypatch.setattr(Z, "common_model", lambda A, doc, out: (seen.append(doc["model"]), ("model", {"bytes": 1, "digest": "d" * 64, "seconds": 0}))[1])
    monkeypatch.setattr(Z, "score", lambda *a, **k: {"loss": {"loss": 9.0}, "right": 0})
    (tmp_path / "items.json").write_text("{}", encoding="utf-8")
    (tmp_path / "run.json").write_text(json.dumps({"side": "unsloth", "facts": {"common": "c"}}), encoding="utf-8")
    args = ["common", "--part", "few", "--items", str(tmp_path / "items.json"), "--tokenizer", "t", "--out", str(tmp_path / "out.json"), "--run", str(tmp_path / "run.json")]
    assert Z.main(args + (["--model", model] if model else [])) == 0
    (got,) = seen
    assert got == {"id": model, "revision": "main"} if model else got["id"] == W.MODEL["e4b"] and len(got["revision"]) == 40
