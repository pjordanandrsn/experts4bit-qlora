"""Lane XFR's kit (bench/xfr/, XFR-PREREG.md, #2255): the reducer's and the box's self-tests; the reducer's bars and the
fixture against the registration; the manifest template against the registration and the runner; and a CPU rehearsal of
the real box script (both routers) and the real reducer, each as a real process, on a tiny Qwen3-MoE with an offline
character tokenizer (never a reading: the reducer must VOID it, and say why).
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XFR = os.path.join(ROOT, "bench", "xfr")
sys.path.insert(0, XFR)

import xfr_reduce  # noqa: E402
from manifest_guard import holds  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def test_reducer_self_test():
    assert xfr_reduce.self_test() == 0


def test_box_self_test():
    r = subprocess.run([sys.executable, os.path.join(XFR, "xfr_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "self-test OK" in r.stdout, (r.stdout, r.stderr)


def test_the_reducer_holds_the_registered_bars():
    prereg = _read("bench", "xfr", "XFR-PREREG.md")
    r = xfr_reduce
    assert (r.N_LAYERS, r.TOP_K, r.REAL_TOKENS, r.D, r.POSITIONS) == (48, 8, 766, 36_768, [114, 184, 332, 486])
    assert (r.P4_BAR, r.EXACT_BF16_BAR, r.XMB_GAP) == (7.5e-3, 0.01, 0.009420458309198486)
    assert r.GROUP_DISPATCHES == {1: 0, 2: 192, 4: 96} and r.GROUP_MICRO_BATCHES == {1: 0, 2: 384, 4: 384}
    assert r.FRL.P1_FLOOR == 200 and float(r.FRL.P1_BAR) == 0.5          # FRL's rule, imported unchanged
    for text in ("`gap_f,4 <= 7.5e-3`", "**766**", "**36,768**", "below 0.5", "`A_b,4 < 200`", "0.009420458309198486",
                 "192 in G2 and 96 in G4", "fewer than 1%"):
        assert text in prereg, text
    for h in r.XMB_STOCK_HEX + r.XMB_G4_HEX:                              # the registration names the same bytes, short
        assert "`" + h.replace("0000000p", "p") + "`" in prereg, h
    run = _read("bench", "xfr", "xfr_run.sh")
    assert f"GNF4_PIN={r.PINS['gnf4_commit']}" in run and f"QWEN_REV={r.PINS['model_revision']}" in run
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in run
    assert "PREMISE_PASSED=72" in run and "72 passed, none skipped" in prereg


def test_manifest_template():
    m = json.loads(_read("bench", "xfr", "xfr_manifest_template.json"))
    run = _read("bench", "xfr", "xfr_run.sh")
    assert m["preregistration"] == "experts4bit-qlora bench/xfr/XFR-PREREG.md, at the launch commit"
    assert m["work_id"] == "experts4bit-qlora#2255" and m["gpu"] == "RTX 5090"
    assert "heads" not in m and "heads" in m["lane_record"]["filled_at_launch"]
    assert re.fullmatch(r"[0-9a-f]{40}", m["lane_record"]["launcher_head"])
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"] and m["usd_per_hour"] <= 1.0
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert abs(worst - m["lane_record"]["worst_usd"]) < 1e-9 and worst <= 6.0
    assert "**Worst case 2.0 x 1.00 + 65 x 0.02 = 3.30 USD**" in _read("bench", "xfr", "XFR-PREREG.md")
    assert re.search(r"^MIN_DISK_GB=(\d+);", run, re.M).group(1) == str(m["lane_record"]["min_disk_gb"])
    assert [x["machine_id"] for x in m["exclude_vast_machines"]] == ["56838"]
    for g in m["guards"]:
        assert g["repo"] == "e4b" and holds(g["pattern"], _read(g["path"])), g
    staged = re.search(r'TC1_EXTRA_STAGE=\\?"([^"\\]+)', m["command"]).group(1).split()
    for f in staged:
        if not f.startswith("$HOME"):
            assert os.path.exists(os.path.join(ROOT, f)), f
    names = {os.path.basename(f) for f in staged}
    for f in re.search(r"^for f in (.*?); do", run, re.M).group(1).split():
        assert f in names, f                                                 # everything the runner requires is staged
    assert "TC1_RUNNER=xfr_run.sh" in m["command"] and "GNF4_SHA=" + xfr_reduce.PINS["gnf4_commit"] in m["command"]


# ------------------------------------------------------------------------------------------------- the rehearsal --

def _tiny_checkpoint(d):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from safetensors.torch import save_file

    chars = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {"<unk>": 0, "</s>": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Split(pattern="", behavior="isolated")
    tok = tr.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="</s>", unk_token="<unk>")
    tok.save_pretrained(d)
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, num_experts=8, num_experts_per_tok=2, vocab_size=len(vocab),
        decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=4096, tie_word_embeddings=False))
    new = {}
    for k, v in model.state_dict().items():
        if k.endswith("experts.gate_up_proj"):
            base = k[: -len("gate_up_proj")]
            for e in range(v.shape[0]):
                g, u = v[e].chunk(2, dim=0)
                new[f"{base}{e}.gate_proj.weight"] = g
                new[f"{base}{e}.up_proj.weight"] = u
        elif k.endswith("experts.down_proj"):
            base = k[: -len("down_proj")]
            for e in range(v.shape[0]):
                new[f"{base}{e}.down_proj.weight"] = v[e]
        else:
            new[k] = v
    save_file({k: v.to(torch.bfloat16).contiguous().clone() for k, v in new.items()}, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in new}}, f)
    model.config.save_pretrained(d)


def test_cpu_rehearsal_of_the_box_and_the_reducer(tmp_path):
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path) under each router, then the real
    reducer. Both processes run the warm-up, the four passes and the replay; the gate calls split into kept and recomputed
    as registered; the passes repeat where they must; the fp32 switch takes; the reducer VOIDs the rehearsal and names why."""
    pytest.importorskip("bitsandbytes")
    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint(str(model_dir))
    rows = [{"instruction": f"say {i % 7} things" + " more" * (i % 5), "input": "", "output": f"ok {i}"} for i in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "FRL_"))}
    nok = tmp_path / "nokernels"                         # the box installs no kernels package (FRL's switch refuses one):
    nok.mkdir()                                          # a None entry makes ``import kernels`` raise ImportError, as in
    (nok / "sitecustomize.py").write_text('import sys\nsys.modules["kernels"] = None\n')       # tests/test_frl_router.py
    env["PYTHONPATH"] = os.pathsep.join([str(nok), ROOT, env.get("PYTHONPATH", "")])
    env["CUDA_VISIBLE_DEVICES"] = ""
    layers = 3
    for router in ("bf16", "fp32"):
        r = subprocess.run([sys.executable, os.path.join(XFR, "xfr_box.py"), "--smoke", "--router", router, "--model",
                            str(model_dir), "--data", str(tmp_path / "data.json"), "--outdir", str(out), "--revision", "tiny"],
                           capture_output=True, text=True, timeout=1800, env=env)
        assert r.returncode == 0, (router, r.stdout[-3000:], r.stderr[-3000:])
        rec = json.loads((out / f"xfr_{router}.json").read_text())
        assert rec["router"] == router and rec["warmup"]["error"] is None
        assert "error" not in rec, rec.get("error")
        assert [c["moe_group"] for c in rec["warmup"]["calls"]] == [1, 2, 4]
        assert rec["warmup"]["calls"][0]["guard"] is None
        assert [c["guard"]["moe_group"] for c in rec["warmup"]["calls"][1:]] == [2, 4]
        n_rows = sum(rec["fixture"]["positions"])
        for name, g in xfr_reduce.PASSES.items():
            p = rec["passes"][name]
            n = xfr_reduce.calls_per_layer(g)
            assert p["counts"]["kept_calls"] == [n] * layers and p["counts"]["recompute_calls"] == [n] * layers, (name, p)
            assert p["counts"]["rows"] == [n_rows] * layers
            want = {1: 0, 2: 2 * layers * 2, 4: 2 * layers * 1}[g]
            assert p["xmb"] == {"dispatches": want, "micro_batches": 0 if g == 1 else 2 * layers * 4}, (name, p["xmb"])
            assert p["adapter_sha_at_start"] == rec["adapter_sha_snapshot"]
        ps = rec["passes"]
        assert ps["G1a"]["losses_hex"] == rec["warmup"]["calls"][0]["losses_hex"] == ps["G1b"]["losses_hex"]
        assert ps["G2"]["losses_hex"] == rec["warmup"]["calls"][1]["guard"]["grouped_hex"]
        assert ps["G4"]["losses_hex"] == rec["warmup"]["calls"][2]["guard"]["grouped_hex"]
        assert all(not d[k] for d in ps["G1b"]["diff_vs_G1a"] for k in d)
        for name in ("G2", "G4", "G1b"):
            assert ps[name]["diff_vs_G1a"][0]["input"] == []                 # layer 0 reads the same input in every pass
        rp = rec["replay"]
        assert all(not d[k] for d in rp["R1"]["diff_vs_G1a"] for k in d)
        assert rp["R2"]["hashes"][0] == ps["G2"]["hashes"][0] and rp["R4"]["hashes"][0] == ps["G4"]["hashes"][0]
        ev = rec["receipt"]["evidence"]
        assert len(ev) == layers and all(e["rebound"] == (router == "fp32") for e in ev)
        if router == "fp32":
            assert all(e["calls"] > 0 and e["weight_bits_equal"] for e in ev)
    v = subprocess.run([sys.executable, os.path.join(XFR, "xfr_reduce.py"), "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdicts"]["P2"] == "VOID" and verdict["verdicts"]["P5"] == "VOID"
    reasons = verdict["binding"]["fp32"]["void"]
    assert any("smoke" in x for x in reasons) and any("off-pin" in x for x in reasons), reasons
