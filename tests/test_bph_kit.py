"""Lane BPH's kit (bench/bph/, BPH-PREREG.md, #2291): the reducer's and the box's self-tests; the bars, the order, the
floor and the counts against the registration and the runner; the driver's codes; the manifest template; and a CPU
rehearsal of the real box script and the real reducer, each as a real process, on a tiny Qwen3-MoE with an offline
character tokenizer (BPF's rehearsal over four arms; never a reading: the reducer must VOID it, and say why). On a CPU
BPF's change runs (the offload tier is the loader's host homes; the prefetch copies inline), so the rehearsal binds its
counters at both moe_group values; the busy shares record "no CUDA".
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BPH = os.path.join(ROOT, "bench", "bph")
sys.path.insert(0, BPH)
sys.path.insert(0, os.path.join(ROOT, "bench", "p140"))

import bph_reduce  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def _box():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bph_box", os.path.join(BPH, "bph_box.py"))
    box = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(box)
    return box


def test_reducer_self_test():
    assert bph_reduce.self_test() == 0


def test_box_self_test():
    r = subprocess.run([sys.executable, os.path.join(BPH, "bph_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "self-test OK" in r.stdout, (r.stdout, r.stderr)


def test_the_box_and_the_reducer_agree_on_the_order():
    box = _box()
    assert box.ARMS == bph_reduce.ARMS and box.BLOCKS == bph_reduce.BLOCKS and box.ROWS == bph_reduce.ROWS
    assert box.PROBE_TAGS == bph_reduce.PROBE_TAGS and box.BPF_COUNTERS == bph_reduce.BPF_KEYS
    assert all(box.order(s) == bph_reduce.order(s) for s in range(34))
    assert box.recipe() == bph_reduce.RECIPE


def test_the_busy_share_union():
    box = _box()
    assert box.union_ns([(0, 10), (5, 12), (20, 25)]) == 17 and box.union_ns([]) == 0


def test_the_reducer_holds_the_registered_bars():
    prereg = _read("bench", "bph", "BPH-PREREG.md")
    r = bph_reduce
    assert (r.BAR, r.SLOWER, r.SELF_LO, r.SELF_HI) == (1.05, 0.98, 0.98, 1.02)
    assert (r.GPU_BOUND, r.HOST_BOUND) == (0.90, 0.70) and r.HIDDEN_BAND == (0.5, 1.0)
    assert r.STAGING_BYTES == 339_738_624 and r.MEM_BAR == 356_515_840
    assert (r.G_REL_FACTOR, r.G_REL_FLOOR, r.G_COS) == (3.0, 1e-2, 0.999)
    assert (r.N_LAYERS, r.STAGE0, r.STEADY, r.PREFETCHED, r.WARM, r.TIMED, r.STEPS, r.PROBE_STEPS) == (
        48, 96, 95, 47, 2, 32, 34, 3)
    for text in ("**LICENSED** iff `min(S_g,a, S_g,b) >= 1.05`", "**SLOWER** iff\n  `max(S_g,a, S_g,b) <= 0.98`",
                 "**[0.98, 1.02]**", "**356,515,840 B**", "339,738,624 B", "`max(3 r, 0.01)`", "at least 0.999",
                 "`r0 r1 r1 r0`", "`floor(s / 2)` is even", "`floor(s / 4)` is even", "**181** items",
                 "**GPU-bound** at 0.90 or more, **host-bound** at\n  0.70 or less", "below **30.00**", "**rc 33**",
                 "At most **2** boxes start", "**Two strikes**", "**3.93 USD**", "**9.66 USD**", "**10 USD**",
                 "at most **1.05 USD/h**", "`bph-5090-1` to `bph-5090-3`", "`bph-5090-r1` to `bph-5090-r8`",
                 "56838, 34917, 140737 and 19317"):
        assert text in prereg, text
    for machine in ("151350", "55756", "147099", "153193", "34707", "59007"):
        assert f"| {machine} |" in prereg, machine
    run = _read("bench", "bph", "bph_run.sh")
    assert f"GNF4_PIN={r.PINS['gnf4_commit']}" in run and f"QWEN_REV={r.PINS['model_revision']}" in run
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in run
    assert "export CUBLAS_WORKSPACE_CONFIG=:4096:8" in run and r.PINS["cublas_workspace_config"] == ":4096:8"
    assert re.search(r"^PREMISE_PASSED=181 ", run, re.M) and re.search(r"^MOPS_FLOOR=26\.00; MOPS_PYTHON=311 ", run, re.M)
    assert re.search(r"^MIN_DISK_GB=120; MIN_RAM_GB=56 ", run, re.M)
    am6 = _read("bench", "bph", "BPH-PREREG-AMENDMENT-6.md")
    for text in ("**The floor is 26.00**", "**three times**", "**The floor is 56 GiB**", "`HF_TOKEN_FILE=/dev/null`",
                 "48 x 339,738,624 B = 16.3 GB", "`bph-5090-r4`"):
        assert text in am6, text
    for f in ("test_route_plan_reuse.py", "test_layer_major.py", "test_offload_hold.py", "test_offload.py",
              "test_layer_major_xmb.py", "test_backward_prefetch.py"):
        assert f"tests/{f}" in run, f


def _floor_code():
    """The runner's floor: the Python it feeds the interpreter (between ``<<'PYC'`` and ``PYC``, the first such block)."""
    run = _read("bench", "bph", "bph_run.sh")
    m = re.search(r"^# ---- the host's single-thread loop.*?<<'PYC'[^\n]*\n(.*?)^PYC$", run, re.M | re.S)
    assert m, "the runner's floor block is gone"
    return m.group(1)


def test_the_floor_runs_before_anything_is_installed():
    run = _read("bench", "bph", "bph_run.sh")
    assert run.index("finish 33") < run.index("pip install") and run.index("finish 33") < run.index("apt-get")
    assert "host_facts.py" in run and "bench/common/host_facts.py" in _read("bench", "bph", "bph_manifest_template.json")


def test_the_floor_loop_runs_in_a_function_as_the_probe_s_does():
    """The launcher's probe times its loop inside ``def cpu_loop_mops()`` (fast locals); a module-level copy of the loop
    reads about half as fast under Python 3.11, which would refuse most fast hosts. The runner's floor must call the
    function, and the function's loop must sit in a FunctionDef."""
    import ast
    tree = ast.parse(_read("bench", "common", "host_facts.py"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cpu_loop_mops")
    assert any(isinstance(n, ast.For) for n in ast.walk(fn))
    floor = ast.parse(_floor_code())
    assert not any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(floor)), "a loop at the floor's module level"
    calls = [n for n in ast.walk(floor) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert any(c.func.attr == "cpu_loop_mops" and getattr(c.func.value, "id", None) == "host_facts" for c in calls)


def test_the_floor_keeps_the_best_of_three_calls(tmp_path):
    """Amendment 6, A6.1: the floor calls the probe's function three times and keeps the largest. Run on a stand-in
    host_facts whose calls read 20, 27.5 and 25 (a single call would have read 20)."""
    (tmp_path / "host_facts.py").write_text("_r = iter([20.0, 27.5, 25.0])\ndef cpu_loop_mops():\n    return next(_r)\n")
    r = subprocess.run([sys.executable, "-c", _floor_code()], capture_output=True, text=True, timeout=60, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    py, mops = r.stdout.split()
    assert py == f"{sys.version_info[0]}{sys.version_info[1]}" and mops == "27.50"


def test_the_floor_reads_what_the_probe_reads():
    """The runner's floor code and ``host_facts.cpu_loop_mops()`` back to back in one process: within [0.85, 1.15]."""
    code = ("import io, contextlib, sys\n"
            "buf = io.StringIO()\n"
            "with contextlib.redirect_stdout(buf):\n"
            f"    exec(compile({_floor_code()!r}, 'floor', 'exec'), {{'__name__': '__main__'}})\n"
            "floor = float(buf.getvalue().split()[-1])\n"
            "import host_facts\n"
            "probe = host_facts.cpu_loop_mops()\n"
            "print(floor / probe)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                       cwd=os.path.join(ROOT, "bench", "common"))
    assert r.returncode == 0, r.stderr
    ratio = float(r.stdout.split()[-1])
    assert 0.85 <= ratio <= 1.15, ratio


def test_device_intervals_and_profiled_on_stand_ins(monkeypatch):
    """The busy share's two pieces on stand-ins: CPU records dropped, user annotations dropped, overlapping streams merged
    by union_ns, a Memset is not a kernel; the fallback path through prof.events(); profiled() with CUDA and the
    profiler patched."""
    torch = pytest.importorskip("torch")
    from torch.autograd import DeviceType
    box = _box()

    class KE:
        def __init__(self, dev, start, dur, name, ann=False):
            self._d, self._s, self._u, self._n, self._a = dev, start, dur, name, ann

        def device_type(self):
            return self._d

        def start_ns(self):
            return self._s

        def duration_ns(self):
            return self._u

        def name(self):
            return self._n

        def is_user_annotation(self):
            return self._a

    class Prof:
        def __init__(self, kineto=None, events=()):
            self.profiler = type("X", (), {"kineto_results": type("K", (), {"events": lambda s: kineto})()})()
            self._events = list(events)

        def events(self):
            return self._events

    cuda, cpu = DeviceType.CUDA, DeviceType.CPU
    kin = [KE(cpu, 0, 1000, "aten::mm"), KE(cuda, 100, 50, "gemm"), KE(cuda, 120, 60, "Memcpy HtoD (Pinned -> Device)"),
           KE(cuda, 300, 10, "Memset (Device)"), KE(cuda, 0, 999, "ProfilerStep#1", ann=True)]
    ivs, src = box.device_intervals(Prof(kineto=kin))
    assert src == "kineto_results" and sorted(ivs) == [(100, 150, True), (120, 180, False), (300, 310, False)]
    assert box.union_ns([(s, e) for s, e, _ in ivs]) == 90 and box.union_ns([(s, e) for s, e, k in ivs if k]) == 50

    class FE:
        def __init__(self, dev, s_us, e_us, name):
            self.device_type, self.name = dev, name
            self.time_range = type("T", (), {"start": s_us, "end": e_us})()

    ivs, src = box.device_intervals(Prof(kineto=[], events=[FE(cpu, 0, 5, "x"), FE(cuda, 1, 3, "k"), FE(cuda, 2, 6, "Memcpy")]))
    assert src == "events" and sorted(ivs) == [(1000, 3000, True), (2000, 6000, False)]

    class Ctx:
        def __init__(self, *a, **kw):
            self.profiler = Prof(kineto=[KE(cuda, 0, 400_000_000, "gemm"), KE(cuda, 200_000_000, 400_000_000, "Memcpy")]
                                 ).profiler

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def events(self):
            return []

    import torch.profiler as tp
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(tp, "profile", Ctx)
    monkeypatch.setattr(box, "present", lambda *a, **k: {"wall_s": 1.0, "by_policy": {"sync": 95}, "bpf": {}})
    rec = box.profiled(None, None, None, "off1", None)
    assert rec["source"] == "kineto_results" and rec["n_device_records"] == 2 and rec["n_kernels"] == 1
    assert rec["busy_share"] == pytest.approx(0.6) and rec["compute_share"] == pytest.approx(0.4)
    assert rec["busy_s"] == pytest.approx(0.6) and rec["span_s"] == pytest.approx(0.6)


def test_the_premise_count_is_the_collected_one():
    """The runner's 181 is BPF's: RPX's 136 plus every item BPF's test file collects (its CUDA variants included)."""
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                        os.path.join(ROOT, "tests", "test_backward_prefetch.py")], capture_output=True, text=True,
                       timeout=300, cwd=ROOT)
    m = re.search(r"(\d+) tests? collected", r.stdout)
    assert m and int(m.group(1)) == 45, r.stdout[-2000:]
    assert int(re.search(r"^PREMISE_PASSED=(\d+) ", _read("bench", "bph", "bph_run.sh"), re.M).group(1)) == 136 + 45


def test_the_driver_registers_every_code_the_runner_returns():
    """bph_drive.sh registers every finish code bph_run.sh has (the host codes 13, 14, 17 and 18 pass through drive_tail
    on their own), the floor's 33 among them."""
    run = _read("bench", "bph", "bph_run.sh")
    finish = {int(c) for c in re.findall(r"\bfinish (\d+)", run)} - {0, 13, 14, 17, 18}
    drive = _read("bench", "bph", "bph_drive.sh")
    call = re.search(r'^drive_finish "\$RUN_DIR/tc1" "\$NONCE" TC1 "([0-9 ]+)"$', drive, re.M)
    assert call and {int(c) for c in call.group(1).split()} == finish and 33 in finish, (call and call.group(1),
                                                                                         sorted(finish))


@pytest.mark.parametrize("tc1_rc,box_rc,want", [(26, 33, 33), (26, 25, 25), (26, 12, 26), (25, None, 25), (0, None, 0),
                                                (24, None, 24)])
def test_the_driver_rereads_only_a_26(tmp_path, tc1_rc, box_rc, want):
    """The wrapper on a stand-in tc1_drive.sh: a 26 is read again under BPH's codes (33 and 25 pass, a code BPH does not
    register stays 26); every other exit of tc1_drive.sh passes through unchanged."""
    import shutil
    repo = tmp_path / "repo"
    (repo / "bench" / "bph").mkdir(parents=True)
    (repo / "bench" / "tc1").mkdir(parents=True)
    (repo / "bench" / "common").mkdir(parents=True)
    shutil.copy(os.path.join(BPH, "bph_drive.sh"), repo / "bench" / "bph" / "bph_drive.sh")
    shutil.copy(os.path.join(ROOT, "bench", "common", "drive_tail.sh"), repo / "bench" / "common" / "drive_tail.sh")
    (repo / "bench" / "tc1" / "tc1_drive.sh").write_text(f"exit {tc1_rc}\n")
    run = tmp_path / "run"
    (run / "tc1").mkdir(parents=True)
    (run / "tc1" / "TC1_RUN_NONCE").write_text("n0nce\n")
    if box_rc is not None:
        (run / "tc1" / "TC1_EXIT_CODE.n0nce").write_text(f"{box_rc}\n")
    r = subprocess.run(["bash", str(repo / "bench" / "bph" / "bph_drive.sh")], capture_output=True, text=True, timeout=60,
                       env={"PATH": os.environ.get("PATH", ""), "E4B_RENT_RUN_DIR": str(run)})
    assert r.returncode == want, (r.returncode, r.stderr)


def test_manifest_template():
    m = json.loads(_read("bench", "bph", "bph_manifest_template.json"))
    run = _read("bench", "bph", "bph_run.sh")
    prereg = _read("bench", "bph", "BPH-PREREG.md")
    assert m["preregistration"] == "experts4bit-qlora bench/bph/BPH-PREREG.md, at the launch commit"
    assert m["work_id"] == "experts4bit-qlora#2291" and m["gpu"] == "RTX 5090" and m["run_id"] == "__BPH_RUN_ID__"
    assert m["vast_pin_machine"] == "__BPH_PIN_MACHINE__" and m["provider"] == "vast:verified-secure"
    assert "heads" not in m and "heads" in m["lane_record"]["filled_at_launch"]
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"] and m["usd_per_hour"] <= 1.05
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert abs(worst - m["lane_record"]["worst_usd"]) < 1e-9 and worst <= 3.93          # the PREREG's 3.93, rounded up
    cap = m["lane_record"]["started_box_cap"]
    assert cap == 2 and cap * 3.93 + 9 * 0.20 <= m["lane_record"]["lane_ceiling_usd"] == 10
    assert re.search(r"^MIN_DISK_GB=(\d+);", run, re.M).group(1) == str(m["lane_record"]["min_disk_gb"])
    assert [x["machine_id"] for x in m["exclude_vast_machines"]] == ["56838", "34917", "140737", "19317"]
    assert m["lane_record"]["pin_order"] == re.findall(r"^\s*\| \d \| (\d+) \|", prereg, re.M)
    for g in m["guards"]:
        assert g["repo"] == "e4b" and g["pattern"] in _read(g["path"]), g
    staged = re.search(r'TC1_EXTRA_STAGE=\\?"([^"\\]+)', m["command"]).group(1).split()
    for f in staged:
        if not f.startswith("$HOME"):
            assert os.path.exists(os.path.join(ROOT, f)), f
    assert "TC1_RUNNER=bph_run.sh" in m["command"] and "GNF4_SHA=" + bph_reduce.PINS["gnf4_commit"] in m["command"]
    assert m["command"].endswith("bash bench/bph/bph_drive.sh")
    # Amendment 6: the host RAM floor in the offer filter and the runner agree; the run stages no credentials
    assert m["ram"] == 56 == int(re.search(r"MIN_RAM_GB=(\d+)", run).group(1))
    assert m["command"].startswith("HF_TOKEN_FILE=/dev/null ")
    drive = _read("bench", "tc1", "tc1_drive.sh")
    assert 'if [ -s "$HF_TOKEN_FILE" ]; then' in drive and 'say "no token file, staging none"' in drive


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
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path), then the real reducer. The warm-up
    (four calls), the census, the 34 x 8 interleaved presentations in the registered order, the busy shares and the probe
    all run. The change runs too, at both moe_group values: the warm-up's on1 call only learns, every later on
    presentation and probe step prefetches every layer but its backward's first (n - 1 = 2 here) and uses each, off never
    prefetches, and each block's presentations share their losses' bits. The reducer VOIDs the rehearsal and names why."""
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
    r = subprocess.run([sys.executable, os.path.join(BPH, "bph_box.py"), "--smoke", "--model", str(model_dir), "--data",
                        str(tmp_path / "data.json"), "--outdir", str(out), "--revision", "tiny"],
                       capture_output=True, text=True, timeout=3000, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    n = 3
    K = bph_reduce.kind
    warm = json.loads((out / "warmup.json").read_text())
    assert warm["error"] is None and [c["arm"] for c in warm["calls"]] == list(bph_reduce.ARMS)
    assert bph_reduce.bpf_ok("off", warm["calls"][0]["bpf"], n) and bph_reduce.learning_ok(warm["calls"][1]["bpf"], n)
    assert bph_reduce.bpf_ok("off", warm["calls"][2]["bpf"], n) and bph_reduce.bpf_ok("on", warm["calls"][3]["bpf"], n)
    census = json.loads((out / "census.json").read_text())
    assert census["error"] is None and set(census["arms"]) == set(bph_reduce.ARMS)
    assert all(bph_reduce.bpf_ok(K(a), census["arms"][a]["bpf"], n) for a in bph_reduce.ARMS)
    speed = json.loads((out / "speed.json").read_text())
    assert speed["error"] is None and len(speed["steps"]) == 34
    assert speed["adapter_sha_at_start"] == speed["adapter_sha_snapshot"]
    assert isinstance(speed["peak_rss_bytes"], int) and speed["peak_rss_bytes"] > 0          # Amendment 6, A6.2
    for s, st in enumerate(speed["steps"]):
        assert [(p["arm"], p["draw"]) for p in st["presentations"]] == bph_reduce.order(s)
        for g, block in bph_reduce.BLOCKS:
            assert len({tuple(p["losses_hex"]) for p in st["presentations"] if p["arm"] in block}) == 1, (s, g)
        for p in st["presentations"]:
            assert p["moe_group"] == bph_reduce.group_of(p["arm"])
            assert bph_reduce.bpf_ok(K(p["arm"]), p["bpf"], n), (s, p["arm"], p["bpf"])
            assert p["rpr"]["built"] == 0 and p["rpr"]["reused"] == 0          # no fused path on CPU: no plan
    p0 = {f"{p['arm']}_{p['draw']}": p for p in speed["steps"][0]["presentations"]}
    assert speed["steps"][0]["presentations"][0]["arm"] == "off1"
    for g in (1, 4):
        assert p0[f"off{g}_a"]["grads_vs_ref"]["cosine"] == pytest.approx(1.0)
        assert all(p0[f"{a}{g}_{d}"]["grads_vs_ref"]["max_rel"] == 0.0 for a in ("off", "on") for d in "ab")
    busy = json.loads((out / "busy.json").read_text())
    assert set(busy["arms"]) == set(bph_reduce.ARMS)
    assert all(b.get("skipped") and b.get("busy_share") is None and b.get("error") is None for b in busy["arms"].values())
    assert busy["error"] is None and busy["warm_profiler"]["skipped"]
    probe = json.loads((out / "probe.json").read_text())
    assert probe["error"] is None and set(probe["arms"]) == set(bph_reduce.PROBE_TAGS)
    assert probe["peak_rss_bytes"] >= speed["peak_rss_bytes"]                                # a peak only grows
    assert all(a.get("error") is None and len(a["steps"]) == 3 for a in probe["arms"].values())
    for t, a in probe["arms"].items():
        arm = "on" if "_on_" in t else "off"
        assert all(bph_reduce.bpf_ok(arm, st["bpf"], n) for st in a["steps"]), (t, [st["bpf"] for st in a["steps"]])
    assert len({probe["arms"][t]["heldout_hex"] for t in bph_reduce.PROBE_TAGS if t.startswith("P1_")}) == 1
    v = subprocess.run([sys.executable, os.path.join(BPH, "bph_reduce.py"), "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdict"] == "VOID"
    assert any("patched 0, not 48" in x for x in verdict["reasons"]) and any("off-pin" in x for x in verdict["reasons"])
    assert verdict["P1s_1"]["verdict"] == "HELD" and verdict["P1s_4"]["verdict"] == "HELD"
    assert verdict["busy"]["class"] is None
    assert verdict["P1"]["verdict"] == "UNTESTED" and "binding" in json.dumps(verdict["P1"])
