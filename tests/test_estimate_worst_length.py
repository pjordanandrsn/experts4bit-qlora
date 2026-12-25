"""The stock loop's price is that of the most expensive micro-batch up to the given length (``estimate_qlora_footprint``, ``fixed_length``).

Three size rules make a shorter micro-batch dearer than a longer one: grouped-nf4-gemm pads by buckets from 16,384 routed rows on,
``E4B_CHUNKED_LM_LOSS=auto`` chunks the training loss from 1 GiB of logits on, and a held-out evaluation chunks its own from 1 GiB on whatever the
training switch says. The estimate asks the one length below each rule. Here every length of a grid is priced alone, under every setting of the
switches, and the default has to be the largest of them."""
import itertools
import json
import os

import pytest

from experts4bit_qlora import QLoRASetup, describe_moe, estimate_qlora_footprint

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "topology_controls")
NAME = "a shorter micro-batch, above the longest"
QWEN36 = "qwen3.6-35b-a3b"


@pytest.fixture(autouse=True)
def no_switches(monkeypatch):
    for k in ("E4B_CHUNKED_LM_LOSS", "E4B_CHUNKED_EVAL_LOSS", "E4B_ABSMAX_DQ", "GNF4_TRAIN_GEMM", "GNF4_DECODED_MAX_BYTES", "CUBLAS_WORKSPACE_CONFIG",
              "CUBLASLT_WORKSPACE_SIZE"):
        monkeypatch.delenv(k, raising=False)


def _topo(name):
    return describe_moe(os.path.join(FIXTURES, name))


def _text36(tmp_path, experts=256):
    """Qwen3.6's text model, which the trainer loads: the fixture is the vision wrapper, whose loss is never chunked."""
    config = json.load(open(os.path.join(FIXTURES, QWEN36, "config.json")))["text_config"]
    config.update(num_experts=experts, architectures=["Qwen3_5MoeForCausalLM"])
    (tmp_path / "config.json").write_text(json.dumps(config))
    return describe_moe(str(tmp_path))


def _price(topo, tokens, *, optimizer="adamw", card=None, copy=None, fixed=False, **setup):
    named = {"compute_capability": card, "torch_version": "2.8.0"} if card else {}
    fp = estimate_qlora_footprint(topo, QLoRASetup(**setup), tokens_per_microbatch=tokens, optimizer=optimizer, optimizer_copy_bytes=copy,
                                  fixed_length=fixed, **named)
    assert not fp.refusals and fp.device_bytes > 0                                                     # a refused setup costs 0 at every length
    return fp


def _grid(topo, tokens, parts=16):
    gate, loss = 16_384 // topo.top_k, (1 << 30) // (topo.vocab_size * 4)
    near = {t + d for t in (gate, loss) for d in (-2, -1, 0, 1, 2)}
    return sorted(t for t in near | {*range(tokens // parts, tokens, max(1, tokens // parts)), 1, 2, 3, tokens - 1, tokens} if 0 < t <= tokens)


@pytest.mark.parametrize("model, tokens, how", [
    ("qwen3-30b-a3b", 2048, {}), ("qwen3-30b-a3b", 4096, {"adapter_dtype": "fp32"}), ("qwen3-30b-a3b", 4096, {"card": (12, 0)}),
    ("qwen3-30b-a3b", 2048, {"card": (9, 0), "expert_residency": "host", "optimizer": "adamw_8bit"}), ("qwen3-30b-a3b", 2300, {"keep_moe_layers": 48}),
    ("mixtral-8x7b-instruct-v0.1", 9000, {}), ("olmoe-1b-7b-0924-instruct", 6000, {"adapter_dtype": "fp32"}), (QWEN36, 2048, {"r": 2, "alpha": 4}),
    ("gpt-oss-20b", 5000, {"train_experts": False, "expert_kernel": "reference"}), ("qwen3-30b-a3b", 2048, {"expert_kernel": "reference"}),
    ("qwen3-30b-a3b", 2048, {"r": 64, "alpha": 64, "copy": 0})])                      # an optimizer that needs no copy, at the shorter length too
def test_no_shorter_length_is_priced_above_the_default(model, tokens, how):
    topo = _topo(model)
    alone = {t: _price(topo, t, fixed=True, **how).device_bytes for t in _grid(topo, tokens)}
    assert _price(topo, tokens, **how).device_bytes == max(alone.values())


@pytest.mark.parametrize("training", ["experts", "attention"])
@pytest.mark.parametrize("lm, held_out", itertools.product(["auto", "1", "0"], ["1", "0"]))
@pytest.mark.parametrize("model, tokens", [("qwen3-30b-a3b", 1767), ("qwen3-30b-a3b", 2048), (QWEN36, 1200), (QWEN36, 2100)])
def test_whatever_the_loss_switches_say(monkeypatch, tmp_path, model, tokens, lm, held_out, training):
    monkeypatch.setattr("torch.nn.init.normal_", lambda t, *a, **k: t)               # the adapters are built to be counted: their values cost time
    monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", lm)
    monkeypatch.setenv("E4B_CHUNKED_EVAL_LOSS", held_out)
    topo = _text36(tmp_path) if model == QWEN36 else _topo(model)
    how = {"r": 2, "alpha": 4} | ({"train_experts": False, "train_attention": True} if training == "attention" else {})
    assert _price(topo, tokens, **how).device_bytes == max(_price(topo, t, fixed=True, **how).device_bytes for t in _grid(topo, tokens, 4))


def test_a_held_out_evaluation_has_a_rule_of_its_own(monkeypatch):
    """With the training loss forced into chunks and only attention trained, 1,766 tokens cost 1.4 GB more than 1,767."""
    monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", "1")
    topo, how = _topo("qwen3-30b-a3b"), {"train_experts": False, "train_attention": True, "r": 2, "alpha": 4}
    fp, alone, short = _price(topo, 1767, **how), _price(topo, 1767, fixed=True, **how), _price(topo, 1766, fixed=True, **how)
    (line,) = [i for i in fp.items if i.name == NAME]
    assert fp.device_bytes == short.device_bytes and line.bytes == short.device_bytes - alone.device_bytes > 1.4e9
    assert "at 1,766" in line.detail and "a held-out evaluation leaves its loss whole" in line.detail


@pytest.mark.parametrize("env, at, why", [("auto", 2047, "every expert is padded to the widest one"), ("1", 2047, "every expert is padded to the widest one")])
def test_the_line_names_the_length_and_the_reason(monkeypatch, env, at, why):
    monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", env)
    topo, fp32 = _topo("qwen3-30b-a3b"), {"adapter_dtype": "fp32", "r": 16, "alpha": 16}
    fp, alone, short = _price(topo, 2048, **fp32), _price(topo, 2048, fixed=True, **fp32), _price(topo, at, fixed=True, **fp32)
    (line,) = [i for i in fp.items if i.name == NAME]
    assert line.where == "device" and line.bytes == short.device_bytes - alone.device_bytes > 1e9
    assert f"the most is at {at:,}" in line.detail and why in line.detail and "fixed_length=True" in line.detail
    assert [i for i in fp.items if i.name != NAME] == list(alone.items)                                 # one more line, and nothing else moves
    assert not [u for u in fp.unmodelled if "shorter than" in u] and [u for u in alone.unmodelled if "shorter than" in u]


def test_the_loss_can_be_the_reason():
    """1,766 tokens of Qwen3 keep whole logits, 1,767 do not; the padding's rule sets in later. Training and evaluation share that length."""
    topo = _topo("qwen3-30b-a3b")
    (line,) = [i for i in _price(topo, 1767).items if i.name == NAME]
    assert "the most is at 1,766" in line.detail
    assert "E4B_CHUNKED_LM_LOSS=auto leaves the loss whole and a held-out evaluation leaves its loss whole" in line.detail


def test_below_both_rules_nothing_is_added():
    topo = _topo("qwen3-30b-a3b")
    for t in (1, 128, 1766):
        assert _price(topo, t).items == _price(topo, t, fixed=True).items
    assert _price(topo, 4096, expert_kernel="reference", adapter_dtype="fp32").items == _price(topo, 4096, fixed=True, expert_kernel="reference",
                                                                                              adapter_dtype="fp32").items


def test_a_layer_major_step_keeps_its_own_rule():
    topo, setup = _topo("qwen3-30b-a3b"), QLoRASetup(expert_residency="host", r=16, alpha=16)
    a, b = (estimate_qlora_footprint(topo, setup, tokens_per_microbatch=2048, layer_major_microbatches=[2048, 512], fixed_length=f) for f in (False, True))
    assert a == b and NAME not in {i.name for i in a.items}


@pytest.mark.parametrize("experts, receipt", [(256, "sapi/receipts/sapi-h100-1/train-api.json"), (128, "rct/receipts/rct-h100-1/train-sql.json")])
def test_two_measured_runs(monkeypatch, tmp_path, experts, receipt):
    """Qwen3.6-35B-A3B on an H100, whole and with half its experts: rank 2, micro-batches of up to 2,048 tokens. One length alone was 2.70 and
    1.55 GB short of the allocated peak. The whole model still reads 0.06 GB low, which is not explained."""
    peak = json.load(open(os.path.join(os.path.dirname(FIXTURES), "..", "..", "bench", receipt)))["peak_bytes"]
    monkeypatch.setenv("E4B_ABSMAX_DQ", "1")                                                            # as those runs had it; the tests' own default is off
    topo = _text36(tmp_path, experts)
    alone, default = (_price(topo, 2048, fixed=f, r=2, alpha=4).device_bytes for f in (True, False))
    assert 1.5e9 < peak - alone < 3e9 and -0.5e9 < peak - default < 0.1e9
