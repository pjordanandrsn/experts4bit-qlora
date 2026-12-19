"""Lane BPF's kit (bench/bpf/, BPF-PREREG.md, #2273): the reducer's and the box's self-tests; the bars, the order and the
counts against the registration and the runner; the manifest template; and a CPU rehearsal of the real box script and
the real reducer, each as a real process, on a tiny Qwen3-MoE with an offline character tokenizer (RPX's rehearsal by
named substitution; never a reading: the reducer must VOID it, and say why). On a CPU the change itself runs (the
offload tier is the loader's host homes; the prefetch copies inline), so the rehearsal binds its counters too.
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BPF = os.path.join(ROOT, "bench", "bpf")
sys.path.insert(0, BPF)
sys.path.insert(0, os.path.join(ROOT, "bench", "p140"))

import bpf_reduce  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def test_reducer_self_test():
    assert bpf_reduce.self_test() == 0


def test_box_self_test():
    r = subprocess.run([sys.executable, os.path.join(BPF, "bpf_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "self-test OK" in r.stdout, (r.stdout, r.stderr)


def test_the_box_and_the_reducer_agree_on_the_order():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bpf_box", os.path.join(BPF, "bpf_box.py"))
    box = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(box)
    assert box.ARMS == bpf_reduce.ARMS and box.ROWS == bpf_reduce.ROWS and box.PROBE_TAGS == bpf_reduce.PROBE_TAGS
    assert all(box.order(s) == bpf_reduce.order(s) for s in range(34))
    assert box.recipe() == bpf_reduce.RECIPE
    assert box.BPF_COUNTERS == bpf_reduce.BPF_KEYS


def test_the_reducer_holds_the_registered_bars():
    prereg = _read("bench", "bpf", "BPF-PREREG.md")
    r = bpf_reduce
    assert (r.BAR, r.SLOWER, r.SELF_LO, r.SELF_HI) == (1.05, 0.98, 0.98, 1.02)
    assert (r.BAND, r.HIDDEN_BAND) == ((1.10, 1.40), (0.5, 1.0))
    assert r.STAGING_BYTES == 339_738_624 and r.MEM_BAR == 356_515_840 and r.RESERVED_REPORT == 339_738_624 + 64 * 2 ** 20
    assert (r.G_REL_FACTOR, r.G_REL_FLOOR, r.G_COS) == (3.0, 1e-2, 0.999)
    assert (r.N_LAYERS, r.STAGE0, r.STEADY, r.PREFETCHED, r.WARM, r.TIMED, r.STEPS, r.PROBE_STEPS) == (
        48, 96, 95, 47, 2, 32, 34, 3)
    assert r.stagings("off", True) == {"sync": 96} and r.stagings("off", False) == {"sync": 95}
    assert r.stagings("on", True) == {"sync": 49, "prefetch": 47} and r.stagings("on", False) == {"sync": 48, "prefetch": 47}
    assert r.plan_counts(1)["built"] == 192 and r.plan_counts(4)["built"] == 48
    for text in ("**LICENSED** iff `min(S_a, S_b) >= 1.05`", "**SLOWER** iff `max(S_a, S_b) <= 0.98`",
                 "**[0.98, 1.02]**", "**[1.10, 1.40]**", "against **[0.5, 1.0]**", "**356,515,840 B**",
                 "**339,738,624 B**", "`max(3 r, 0.01)`", "at least 0.999", "rows `0 1` and `1 0`", "`r0 r1 r1 r0`",
                 "`floor(s / 2)` is even", "Together **181**", "48, 48 and 48 with one", "192 plans built, recorded and reused",
                 "`linked` 47, `backward_sync` 48", "49 `sync` and 47 `prefetch`", "48 `sync` and 47 `prefetch`",
                 "**Worst case: 3.80 USD.**", "Vast machines 56838 and 34917 are excluded"):
        assert text in prereg, text
    run = _read("bench", "bpf", "bpf_run.sh")
    assert f"GNF4_PIN={r.PINS['gnf4_commit']}" in run and f"QWEN_REV={r.PINS['model_revision']}" in run
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in run
    assert "export CUBLAS_WORKSPACE_CONFIG=:4096:8" in run and r.PINS["cublas_workspace_config"] == ":4096:8"
    assert re.search(r"^PREMISE_PASSED=181 ", run, re.M)
    for f in ("test_route_plan_reuse.py", "test_layer_major.py", "test_offload_hold.py", "test_offload.py",
              "test_layer_major_xmb.py", "test_backward_prefetch.py"):
        assert f"tests/{f}" in run, f
    assert 'offload.BPF_ENV == "E4B_BACKWARD_PREFETCH"' in run


def test_the_premise_count_is_the_collected_one():
    """The runner's 181: RPX's 136 (measured on its box) plus every item the change's test file collects (its CUDA
    variants included, which run on the card)."""
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                        os.path.join(ROOT, "tests", "test_backward_prefetch.py")], capture_output=True, text=True,
                       timeout=300, cwd=ROOT)
    m = re.search(r"(\d+) tests? collected", r.stdout)
    assert m and int(m.group(1)) == 45, r.stdout[-2000:]
    assert int(re.search(r"^PREMISE_PASSED=(\d+) ", _read("bench", "bpf", "bpf_run.sh"), re.M).group(1)) == 136 + 45


def test_the_driver_registers_every_code_the_runner_returns():
    """bpf-5090-1: the runner's premise refusal (25) was not among tc1_drive.sh's registered codes, so the launcher read rc 26
    and recorded HARNESS_ERROR. bpf_drive.sh registers every finish code bpf_run.sh has (the host codes 13, 14, 17 and 18
    pass through drive_tail on their own)."""
    run = _read("bench", "bpf", "bpf_run.sh")
    finish = {int(c) for c in re.findall(r"\bfinish (\d+)", run)} - {0, 13, 14, 17, 18}
    drive = _read("bench", "bpf", "bpf_drive.sh")
    call = re.search(r'^drive_finish "\$RUN_DIR/tc1" "\$NONCE" TC1 "([0-9 ]+)"$', drive, re.M)
    assert call and {int(c) for c in call.group(1).split()} == finish, (call and call.group(1), sorted(finish))


@pytest.mark.parametrize("tc1_rc,box_rc,want", [(26, 25, 25), (26, 22, 22), (26, 12, 26), (25, None, 25), (0, None, 0),
                                                (24, None, 24)])
def test_the_driver_rereads_only_a_26(tmp_path, tc1_rc, box_rc, want):
    """The wrapper on a stand-in tc1_drive.sh: a 26 is read again from the fetched directory under BPF's codes (25 and 22
    pass, a code BPF does not register stays 26); every other exit of tc1_drive.sh passes through unchanged."""
    import shutil
    repo = tmp_path / "repo"
    (repo / "bench" / "bpf").mkdir(parents=True)
    (repo / "bench" / "tc1").mkdir(parents=True)
    (repo / "bench" / "common").mkdir(parents=True)
    shutil.copy(os.path.join(BPF, "bpf_drive.sh"), repo / "bench" / "bpf" / "bpf_drive.sh")
    shutil.copy(os.path.join(ROOT, "bench", "common", "drive_tail.sh"), repo / "bench" / "common" / "drive_tail.sh")
    (repo / "bench" / "tc1" / "tc1_drive.sh").write_text(f"exit {tc1_rc}\n")
    run = tmp_path / "run"
    (run / "tc1").mkdir(parents=True)
    (run / "tc1" / "TC1_RUN_NONCE").write_text("n0nce\n")
    if box_rc is not None:
        (run / "tc1" / "TC1_EXIT_CODE.n0nce").write_text(f"{box_rc}\n")
    r = subprocess.run(["bash", str(repo / "bench" / "bpf" / "bpf_drive.sh")], capture_output=True, text=True, timeout=60,
                       env={"PATH": os.environ.get("PATH", ""), "E4B_RENT_RUN_DIR": str(run)})
    assert r.returncode == want, (r.returncode, r.stderr)


def test_manifest_template():
    m = json.loads(_read("bench", "bpf", "bpf_manifest_template.json"))
    run = _read("bench", "bpf", "bpf_run.sh")
    assert m["preregistration"] == "experts4bit-qlora bench/bpf/BPF-PREREG.md, at the launch commit"
    assert m["work_id"] == "experts4bit-qlora#2273" and m["gpu"] == "RTX 5090" and m["run_id"] == "__BPF_RUN_ID__"
    assert "heads" not in m and "heads" in m["lane_record"]["filled_at_launch"]
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"] and m["usd_per_hour"] <= 1.0
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert abs(worst - m["lane_record"]["worst_usd"]) < 1e-9 and worst <= 6.0
    assert re.search(r"^MIN_DISK_GB=(\d+);", run, re.M).group(1) == str(m["lane_record"]["min_disk_gb"])
    # host choices are private: the template names no provider, pin or exclusion (the launch manifest does)
    assert m["exclude_vast_machines"] == [] and m["provider"].startswith("__FILLED_AT_LAUNCH__")
    for g in m["guards"]:
        assert g["repo"] == "e4b" and g["pattern"] in _read(g["path"]), g
    staged = re.search(r'TC1_EXTRA_STAGE=\\?"([^"\\]+)', m["command"]).group(1).split()
    for f in staged:
        if not f.startswith("$HOME"):
            assert os.path.exists(os.path.join(ROOT, f)), f
    assert "TC1_RUNNER=bpf_run.sh" in m["command"] and "GNF4_SHA=" + bpf_reduce.PINS["gnf4_commit"] in m["command"]
    assert m["command"].endswith("bash bench/bpf/bpf_drive.sh")             # BPF's codes, not tc1_drive.sh's (Amendment 1)


# ------------------------------------------------------------------------------------------------- the rehearsal --

def _tiny_checkpoint(d):
    import tokenizers
    import torch
    import transformers as tr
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
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path), then the real reducer. The warm-up,
    the census, the 34 x 4 interleaved presentations in the registered order and the probe all run. The change runs too:
    the warm-up's on call only learns, every later on presentation and probe step prefetches every layer but its
    backward's first (n - 1 = 2 here) and uses each, off never prefetches, and every step's four presentations share
    their losses' bits. The probe's controls and held-out losses reproduce; the reducer VOIDs the rehearsal and names why."""
    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint(str(model_dir))
    rows = [{"instruction": f"say {i % 7} things", "input": "", "output": f"ok {i}"} for i in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))}
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"          # the runner's; the probe's deterministic mode reads it
    r = subprocess.run([sys.executable, os.path.join(BPF, "bpf_box.py"), "--smoke", "--model", str(model_dir), "--data",
                        str(tmp_path / "data.json"), "--outdir", str(out), "--revision", "tiny"],
                       capture_output=True, text=True, timeout=3000, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    n = 3
    warm = json.loads((out / "warmup.json").read_text())
    assert warm["error"] is None and [c["arm"] for c in warm["calls"]] == list(bpf_reduce.ARMS)
    assert bpf_reduce.bpf_ok("off", warm["calls"][0]["bpf"], n) and bpf_reduce.learning_ok(warm["calls"][1]["bpf"], n)
    census = json.loads((out / "census.json").read_text())
    assert census["error"] is None and set(census["arms"]) == set(bpf_reduce.ARMS)
    assert bpf_reduce.bpf_ok("on", census["arms"]["on"]["bpf"], n)
    speed = json.loads((out / "speed.json").read_text())
    assert speed["error"] is None and len(speed["steps"]) == 34
    assert speed["adapter_sha_at_start"] == speed["adapter_sha_snapshot"]
    for s, st in enumerate(speed["steps"]):
        assert [(p["arm"], p["draw"]) for p in st["presentations"]] == bpf_reduce.order(s)
        assert len({tuple(p["losses_hex"]) for p in st["presentations"]}) == 1, s   # same bits, flag on or off
        for p in st["presentations"]:
            assert bpf_reduce.bpf_ok(p["arm"], p["bpf"], n), (s, p["arm"], p["bpf"])
            assert p["rpr"]["built"] == 0 and p["rpr"]["reused"] == 0          # no fused path on CPU: no plan
    p0 = speed["steps"][0]["presentations"]
    assert p0[0]["arm"] == "off" and p0[0]["draw"] == "a" and p0[0]["grads_vs_ref"]["cosine"] == pytest.approx(1.0)
    assert all(p["grads_vs_ref"]["max_rel"] == 0.0 for p in p0)           # a CPU repeats itself: the same gradients
    probe = json.loads((out / "probe.json").read_text())
    assert probe["error"] is None and set(probe["arms"]) == set(bpf_reduce.PROBE_TAGS)
    assert all(a.get("error") is None and len(a["steps"]) == 3 for a in probe["arms"].values())
    for t, a in probe["arms"].items():
        arm = "on" if "_on_" in t else "off"
        assert all(bpf_reduce.bpf_ok(arm, st["bpf"], n) for st in a["steps"]), (t, [st["bpf"] for st in a["steps"]])
    assert len({probe["arms"][t]["heldout_hex"] for t in bpf_reduce.PROBE_TAGS if t.startswith("P1_")}) == 1
    assert len({probe["arms"][t]["adapter_sha_end"] for t in bpf_reduce.PROBE_TAGS if t.startswith("P1_")}) == 1
    v = subprocess.run([sys.executable, os.path.join(BPF, "bpf_reduce.py"), "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdict"] == "VOID"
    assert any("patched 0, not 48" in x for x in verdict["reasons"]) and any("off-pin" in x for x in verdict["reasons"])
    assert verdict["P1s"]["verdict"] == "HELD"
    # on CPU the probe's binding cannot hold (no plans are built, no copy is counted), so P1 reads UNTESTED and says why
    assert verdict["P1"]["verdict"] == "UNTESTED" and "binding" in json.dumps(verdict["P1"])
