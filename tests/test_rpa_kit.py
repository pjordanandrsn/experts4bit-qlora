"""Lane RPA's kit (bench/rpa/, RPA-PREREG.md, #2271).

- the reducer's and the box's self-tests; the bars, the order and the counts against the registration and the runner; the
  manifest template;
- the two variants on e4b's shipped path: a tiny Qwen3-MoE loaded by ``load_moe_4bit_streaming`` (NF4 experts offloaded
  under ``ExpertsLoRA``), ``enable_fast_train(dgrad=True)`` and ``layer_major_step``, on a CPU, with grouped-nf4-gemm
  replaced by ``bench/rpa/rpa_cpu_standin.py`` (the one stand-in: the kernel; the plan, the reuse and the box's wrapper are
  the real code). Every arm's plan and shadow counters are the registration's table at this size, the work each arm runs
  (argsorts, count kernels, reads) is the table's, and every arm's losses and adapter gradients are ``off``'s bytes;
- mutants go red: a variant that drops its discarded work, and one that rebuilds the plan instead of reusing it;
- the source binding: the box refuses a tree whose plan code is not the code the variants wrap and copy;
- a CPU rehearsal of the real box script and the real reducer, each as a real process, on the same tiny model with an
  offline character tokenizer (never a reading: the reducer must VOID it, and say why). Its records carry the table's
  counts per presentation, and its probe reads P1 HELD at this size.
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RPA = os.path.join(ROOT, "bench", "rpa")
sys.path.insert(0, RPA)
sys.path.insert(0, os.path.join(ROOT, "bench", "p140"))

import rpa_box  # noqa: E402
import rpa_cpu_standin  # noqa: E402
import rpa_reduce  # noqa: E402

N_LAYERS, E, TOP_K, M = 3, 8, 2, 3
WIDTHS = (9, 14, 6)


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def test_reducer_self_test():
    assert rpa_reduce.self_test() == 0


def test_box_self_test():
    r = subprocess.run([sys.executable, os.path.join(RPA, "rpa_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "self-test OK" in r.stdout, (r.stdout, r.stderr)


def test_the_box_and_the_reducer_agree():
    assert rpa_box.ARMS == rpa_reduce.ARMS and rpa_box.ROWS == rpa_reduce.ROWS
    assert rpa_box.PROBE_TAGS == rpa_reduce.PROBE_TAGS
    assert all(rpa_box.order(s) == rpa_reduce.order(s) for s in range(34))
    assert rpa_box.recipe() == rpa_reduce.RECIPE
    assert [bool(rpa_box.VARIANT[a]) for a in rpa_box.ARMS] == [rpa_reduce.wrapped(a) for a in rpa_reduce.ARMS]
    assert set(rpa_box.SHADOW) == set(rpa_reduce.shadow_counts("off"))


def test_the_reducer_holds_the_registered_bars():
    prereg = _read("bench", "rpa", "RPA-PREREG.md")
    r = rpa_reduce
    assert (r.SHARE_HI, r.SHARE_LO, r.ADD_LO, r.ADD_HI, r.GATE, r.G_BAR) == (0.50, 0.25, 0.80, 1.20, 1.05, 0.999)
    assert (r.SELF_LO, r.SELF_HI) == (0.98, 1.02)
    assert (r.N_LAYERS, r.STAGE0, r.STEADY, r.WARM, r.TIMED, r.STEPS, r.PROBE_STEPS) == (48, 96, 95, 2, 32, 34, 3)
    assert r.SYNC_ARITH == {"off-on": 191, "build_only-on": 192, "read_only-on": 0} and r.S_BAND == (1.0029, 1.0120)
    for text in ("**HELD** iff `sigma_B,a >= 0.50` and `sigma_B,b >= 0.50`",
                 "**FALSIFIED** iff `sigma_B,a <= 0.25` and `sigma_B,b <= 0.25`",
                 "**HELD** iff `sigma_R,a <= 0.25` and `sigma_R,b <= 0.25`",
                 "**FALSIFIED** iff `sigma_R,a >= 0.50` and `sigma_R,b >= 0.50`",
                 "both lie in **[0.80, 1.20]**", "inside **[0.98, 1.02]**", "at least **1.05**", "at least **0.999**",
                 "rows `0 1 3 2`, `1 2 0 3`, `2 3 1 0`, `3 0 2 1`",
                 "| `off` | 384 | 0 | 0 | 0 | 384 | 384 | 384 |", "| `read_only` | 192 | 192 | 192 | 0 | 193 | 384 | 384 |",
                 "| `build_only` | 192 | 192 | 0 | 192 | 385 | 192 | 384 |", "| `on` | 192 | 192 | 0 | 0 | 193 | 192 | 192 |",
                 "`off - on` 191, `build_only - on`\n192, `read_only - on` 0", "RPR's **92**", "[1.0029, 1.0120]"):
        assert text in prereg, text
    amendment = _read("bench", "rpa", "RPA-PREREG-AMENDMENT-1.md")
    assert "**They are not a pin.**" in amendment and "with current `main` merged in at launch" in amendment
    for arm, built, reused in (("off", 384, 0), ("read_only", 192, 192), ("build_only", 192, 192), ("on", 192, 192)):
        assert (r.plan_counts(arm)["built"], r.plan_counts(arm)["reused"]) == (built, reused)
    run = _read("bench", "rpa", "rpa_run.sh")
    assert f"GNF4_PIN={r.PINS['gnf4_commit']}" in run and f"QWEN_REV={r.PINS['model_revision']}" in run
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in run
    assert "export CUBLAS_WORKSPACE_CONFIG=:4096:8" in run and r.PINS["cublas_workspace_config"] == ":4096:8"
    assert re.search(r"^PREMISE_PASSED=92 ", run, re.M) and "assert rpa_box.check_source() == []" in run
    for f in ("test_route_plan_reuse.py", "test_layer_major.py", "test_offload_hold.py", "test_offload.py"):
        assert f"tests/{f}" in run, f
    assert "test_layer_major_xmb.py" not in run


def test_manifest_template():
    m = json.loads(_read("bench", "rpa", "rpa_manifest_template.json"))
    run = _read("bench", "rpa", "rpa_run.sh")
    assert m["preregistration"] == "experts4bit-qlora bench/rpa/RPA-PREREG.md, at the launch commit"
    assert m["work_id"] == "experts4bit-qlora#2271" and m["gpu"] == "RTX 5090"
    assert "heads" not in m and "heads" in m["lane_record"]["filled_at_launch"]
    assert m["lane_record"]["launcher_head"] == "9c918090918e02c5eb20c43a65efb9006274568a"
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"] and m["usd_per_hour"] <= 1.0 and m["wallclock_h"] <= 2.5
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert abs(worst - m["lane_record"]["worst_usd"]) < 1e-9 and worst <= 6.0
    assert re.search(r"^MIN_DISK_GB=(\d+);", run, re.M).group(1) == str(m["lane_record"]["min_disk_gb"])
    assert [x["machine_id"] for x in m["exclude_vast_machines"]] == ["56838", "34917"]
    for g in m["guards"]:
        assert g["repo"] == "e4b" and g["pattern"] in _read(g["path"]), g
    staged = re.search(r'TC1_EXTRA_STAGE=\\?"([^"\\]+)', m["command"]).group(1).split()
    for f in staged:
        if not f.startswith("$HOME"):
            assert os.path.exists(os.path.join(ROOT, f)), f
    assert "rpa_cpu_standin" not in m["command"]                       # the stand-in never reaches a box
    assert "TC1_RUNNER=rpa_run.sh" in m["command"] and "GNF4_SHA=" + rpa_reduce.PINS["gnf4_commit"] in m["command"]


# ------------------------------------------------------------------------------- the variants on the shipped path --

def _tiny_checkpoint(d, tokenizer=True):
    import torch
    import transformers as tr
    from safetensors.torch import save_file

    chars = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {"<unk>": 0, "</s>": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    if tokenizer:
        import tokenizers
        tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
        tk.pre_tokenizer = tokenizers.pre_tokenizers.Split(pattern="", behavior="isolated")
        tr.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="</s>", unk_token="<unk>").save_pretrained(d)
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=128, num_hidden_layers=N_LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, num_experts=E, num_experts_per_tok=TOP_K,
        vocab_size=len(vocab), decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=4096,
        tie_word_embeddings=False))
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
    return len(vocab)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    d = tmp_path_factory.mktemp("rpa-qwen3moe")
    vocab = _tiny_checkpoint(str(d))
    return str(d), vocab


@pytest.fixture
def standin(monkeypatch):
    """The stand-in kernel in ``sys.modules``, the CPU env, every lever unset, the counters zero; ``fast.dispatch_plan``
    bound back to ``main``'s after."""
    from experts4bit_qlora.engines import fast, route_plan
    from experts4bit_qlora.engines.offload import _ExpertOffload
    monkeypatch.setitem(sys.modules, "nf4_qlora", rpa_cpu_standin.make_module())
    for k, v in rpa_cpu_standin.CPU_ENV.items():
        monkeypatch.setenv(k, v)
    for var in ("E4B_ROUTE_PLAN_REUSE", "E4B_CKPT_OFFLOAD", "E4B_MOE_KEEP_LAYERS", "E4B_GROUPING", "E4B_TRAIN_DET_GATHER",
                "E4B_TRAIN_DETERMINISTIC", "E4B_ABSMAX_DQ", "E4B_DOWN_SKIP"):
        monkeypatch.delenv(var, raising=False)
    route_plan.reset_route_plan_reuse()
    for k in rpa_box.SHADOW:
        rpa_box.SHADOW[k] = 0
    _ExpertOffload._resident = None
    mains = route_plan.dispatch_plan                   # captured: a test may monkeypatch route_plan's name
    yield
    os.environ.pop("E4B_ROUTE_PLAN_REUSE", None)
    fast.dispatch_plan = mains
    rpa_box._MODE["mode"] = None
    route_plan.reset_route_plan_reuse()
    _ExpertOffload._resident = None


def _load(path):
    import torch
    from quant_guard import load_or_skip

    from experts4bit_qlora.engines import ckpt_offload, fast
    torch.manual_seed(0)
    model, _ = load_or_skip(path, "cpu", torch.float32, r=4, alpha=8, offload=True, pin=False, quant_type="nf4")
    for n, p in model.named_parameters():
        if "lora_B" in n:                      # B = 0 at init would leave every A gradient zero
            torch.nn.init.normal_(p, std=0.02)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    assert fast.enable_fast_train(model, dgrad=True) == N_LAYERS
    assert all(lay._gradient_checkpointing_func is ckpt_offload.reentrant_checkpoint for lay in model.model.layers)
    return model


def _batches(vocab, seed=3):
    import torch
    g = torch.Generator().manual_seed(seed)
    out = []
    for w in WIDTHS:
        ids = torch.randint(2, vocab, (2, w), generator=g)
        att = torch.ones(2, w, dtype=torch.long)
        att[1, w - 2:] = 0
        out.append({"input_ids": ids, "labels": ids.masked_fill(att == 0, -100), "attention_mask": att})
    return out


@pytest.fixture
def work(monkeypatch):
    """Counts of the plan's work as it runs: stable argsorts, count kernels (``scatter_add_``), ``_group_by_expert``
    calls, and host reads (``Tensor.tolist``: a read_only that read anything would show here)."""
    import torch

    from experts4bit_qlora.engines import fast
    log = {"argsort": 0, "count": 0, "group": 0, "read": 0}
    real_sort, real_scatter, real_group = torch.argsort, torch.Tensor.scatter_add_, fast._group_by_expert
    real_tolist = torch.Tensor.tolist

    def tolist(self, *a, **kw):
        log["read"] += 1
        return real_tolist(self, *a, **kw)

    def sort(*a, **kw):
        log["argsort"] += 1
        return real_sort(*a, **kw)

    def scatter(self, *a, **kw):
        log["count"] += 1
        return real_scatter(self, *a, **kw)

    def group(flat, n):
        log["group"] += 1
        return real_group(flat, n)

    monkeypatch.setattr(torch, "argsort", sort)
    monkeypatch.setattr(torch.Tensor, "scatter_add_", scatter)
    monkeypatch.setattr(fast, "_group_by_expert", group)
    monkeypatch.setattr(torch.Tensor, "tolist", tolist)
    return log


def _arm_step(model, arm, vocab):
    from experts4bit_qlora.engines import route_plan
    from experts4bit_qlora.engines.layer_major import layer_major_step
    wrapped = rpa_box.set_arm(arm)
    c0, s0 = rpa_box.rpr_counters(), rpa_box.shadow_counters()
    model.zero_grad(set_to_none=True)
    losses = layer_major_step(model, _batches(vocab), [1.0 / M] * M)
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert any("lora" in n for n in grads)
    assert route_plan.live_plan_count() == 0
    return {"wrapped": wrapped, "losses": [x.clone() for x in losses], "grads": grads,
            "rpr": rpa_box.delta(rpa_box.rpr_counters(), c0), "shadow": rpa_box.delta(rpa_box.shadow_counters(), s0)}


def _same_bytes(a, b):
    import torch
    assert len(a["losses"]) == len(b["losses"]) and all(torch.equal(x, y) for x, y in zip(a["losses"], b["losses"]))
    assert a["grads"].keys() == b["grads"].keys()
    for n in a["grads"]:
        assert a["grads"][n].dtype == b["grads"][n].dtype and torch.equal(a["grads"][n], b["grads"][n]), n


#: The registration's table at this size (3 layers, 3 micro-batches: 9 recompute passes): argsorts, count kernels,
#: _group_by_expert calls and host reads per layer-major step.
WORK = {"off": {"argsort": 18, "count": 18, "group": 18, "read": 18},
        "read_only": {"argsort": 18, "count": 18, "group": 9, "read": 9},
        "build_only": {"argsort": 9, "count": 18, "group": 18, "read": 18},
        "on": {"argsort": 9, "count": 9, "group": 9, "read": 9}}


def _run_arms(ckpt, work):
    path, vocab = ckpt
    model = _load(path)
    rpa_box.set_arm("off")
    _arm_step(model, "off", vocab)                 # layer-major's drift guard runs in the first step; not measured
    out = {}
    for arm in rpa_box.ARMS:
        for k in work:
            work[k] = 0
        out[arm] = _arm_step(model, arm, vocab)
        out[arm]["work"] = dict(work)
    return out


def test_every_arm_is_the_registered_work_with_offs_bytes(ckpt, standin, work):
    got = _run_arms(ckpt, work)
    for arm in rpa_box.ARMS:
        g = got[arm]
        assert g["wrapped"] is rpa_reduce.wrapped(arm), arm
        assert g["rpr"] == rpa_reduce.plan_counts(arm, n=N_LAYERS, accum=M), (arm, g["rpr"])
        assert g["shadow"] == rpa_reduce.shadow_counts(arm, n=N_LAYERS, accum=M), (arm, g["shadow"])
        assert g["work"] == WORK[arm], (arm, g["work"])
        _same_bytes(g, got["off"])


def test_mutant_a_variant_without_its_discarded_work_goes_red(ckpt, standin, work, monkeypatch):
    monkeypatch.setattr(rpa_box, "shadow_device_build", lambda top_k_index, E: None)
    got = _run_arms(ckpt, work)
    assert got["read_only"]["work"] != WORK["read_only"]           # the counter still counts: the work test is the check


def test_mutant_a_read_only_that_reads_goes_red(ckpt, standin, work, monkeypatch):
    real = rpa_box.shadow_device_build

    def reads(top_k_index, E):
        out = real(top_k_index, E)
        out[2].tolist()
        return out

    monkeypatch.setattr(rpa_box, "shadow_device_build", reads)
    got = _run_arms(ckpt, work)
    assert got["read_only"]["work"]["read"] == 18 != WORK["read_only"]["read"]


def test_mutant_a_variant_that_rebuilds_the_plan_goes_red(ckpt, standin, work, monkeypatch):
    from experts4bit_qlora.engines import route_plan
    real = route_plan.dispatch_plan

    def rebuilt(top_k_index, experts, build):
        real(top_k_index, experts, build)
        return build()                                             # the same values, so the bytes cannot see it

    monkeypatch.setattr(route_plan, "dispatch_plan", rebuilt)
    got = _run_arms(ckpt, work)
    assert got["build_only"]["work"] != WORK["build_only"] and got["read_only"]["work"] != WORK["read_only"]
    _same_bytes(got["build_only"], got["off"])


def test_a_mismatch_passes_through_the_wrapper(standin):
    import torch

    from experts4bit_qlora.engines import fast, route_plan
    os.environ["E4B_ROUTE_PLAN_REUSE"] = "1"
    for arm in ("read_only", "build_only"):
        route_plan.reset_route_plan_reuse()
        rpa_box.set_arm(arm)
        tops = iter([torch.tensor([[0, 1], [2, 3], [1, 0]]), torch.tensor([[0, 1], [2, 3], [1, 2]])])

        def layer():
            top = next(tops)
            return fast.dispatch_plan(top, 4, lambda: fast._dispatch_plan(top, 2, 4))

        fn = route_plan.scoped(layer)
        fn()
        assert route_plan.STATS["recorded"] == 1
        with pytest.raises(route_plan.RoutePlanMismatchError):
            fn()                                                   # outside a backward: the flag is read at once


def test_the_reused_plan_is_returned_unchanged(standin):
    import torch

    from experts4bit_qlora.engines import fast, route_plan
    os.environ["E4B_ROUTE_PLAN_REUSE"] = "1"
    top = torch.tensor([[3, 1], [1, 0], [2, 3]])
    for arm in ("read_only", "build_only"):
        route_plan.reset_route_plan_reuse()
        rpa_box.set_arm(arm)
        s0 = rpa_box.shadow_counters()
        got = []
        fn = route_plan.scoped(lambda: got.append(fast.dispatch_plan(top, 4, lambda: fast._dispatch_plan(top, 2, 4))))
        fn()
        fn()
        assert got[1] is got[0] and route_plan.STATS["reused"] == 1, arm
        assert rpa_box.delta(rpa_box.shadow_counters(), s0) == rpa_reduce.shadow_counts(arm, n=1, accum=1), arm


def test_bind_restores_mains_function(standin):
    from experts4bit_qlora.engines import fast, route_plan
    assert rpa_box.bind("read_only") and fast.dispatch_plan is rpa_box.variant_dispatch_plan
    assert rpa_box.bind("build_only") and rpa_box._MODE["mode"] == "build_only"
    assert not rpa_box.bind("on") and fast.dispatch_plan is route_plan.dispatch_plan
    assert not rpa_box.bind("off") and fast.dispatch_plan is route_plan.dispatch_plan


def test_the_source_binding(standin, monkeypatch):
    from experts4bit_qlora.engines import fast
    assert rpa_box.check_source() == []

    def _dispatch_plan(top_k_index, k, E):                          # a plan built some other way
        flat = top_k_index.reshape(-1)
        order = flat.argsort()
        return order, order // k, *fast._group_by_expert(flat, E)

    real = fast._dispatch_plan
    monkeypatch.setattr(fast, "_dispatch_plan", _dispatch_plan)
    assert any(x.startswith("_dispatch_plan: missing") for x in rpa_box.check_source())
    monkeypatch.setattr(fast, "_dispatch_plan", real)
    assert rpa_box.check_source() == []
    rpa_box.bind("read_only")
    assert "fast.dispatch_plan is not route_plan.dispatch_plan" in rpa_box.check_source()


def test_the_microbenchmark_on_a_cpu(standin):
    class Cfg:
        num_experts, num_experts_per_tok = 8, 2

    plan = [[[([1] * w, [0]), ([1] * (w - 1), [0])] for w in (5, 9, 7, 6)], [[([1] * 30, [0]), ([1], [0])]] * 4]
    old = (rpa_box.MB_WARM, rpa_box.MB_REPS)
    rpa_box.MB_WARM, rpa_box.MB_REPS = 1, 3
    try:
        out = rpa_box.microbench(plan, Cfg, "cpu")
    finally:
        rpa_box.MB_WARM, rpa_box.MB_REPS = old
    assert out["error"] is None and out["T_step0"] == [10, 18, 14, 12] and out["T_max"] == 60
    assert [c["T"] for c in out["cases"]] == [10, 18, 14, 12, 60]
    for c in out["cases"]:
        for piece in ("argsort", "div", "count", "device_build", "read", "dispatch_plan"):
            assert c[piece]["host_us"] > 0 and c[piece]["device_us"] is None, (c["T"], piece)


def test_the_stand_ins_decode_is_bitsandbytes():
    import bitsandbytes.functional as F
    import torch
    torch.manual_seed(0)
    w = torch.randn(128, 256)
    packed, st = F.quantize_4bit(w, blocksize=64, quant_type="nf4")
    ref = F.dequantize_4bit(packed, quant_state=st).float()
    assert torch.equal(rpa_cpu_standin._decode(packed, st.absmax, 128, 256), ref)


# ------------------------------------------------------------------------------------------------- the rehearsal --

def test_cpu_rehearsal_of_the_box_and_the_reducer(tmp_path):
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, the fused path on the stand-in kernel), then the real
    reducer. The warm-up, the census, the 34 x 8 interleaved presentations in the registered order, the microbenchmark and
    the probe all run; every presentation carries the table's counts at this size and ``off``'s step-0 losses; the probe
    reads P1 HELD at this size; the reducer VOIDs the rehearsal and names why."""
    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint(str(model_dir))
    rows = [{"instruction": f"say {i % 7} things", "input": "", "output": f"ok {i}"} for i in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))}
    env.update(rpa_cpu_standin.CPU_ENV)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"          # the runner's; the probe's deterministic mode reads it
    argv = ["--smoke", "--model", str(model_dir), "--data", str(tmp_path / "data.json"), "--outdir", str(out),
            "--revision", "tiny"]
    code = (f"import sys; sys.path[:0] = [{RPA!r}]; import rpa_cpu_standin; rpa_cpu_standin.install(); "
            f"import rpa_box; sys.exit(rpa_box.main({argv!r}))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=3000, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    warm = json.loads((out / "warmup.json").read_text())
    assert warm["error"] is None and [c["arm"] for c in warm["calls"]] == list(rpa_reduce.ARMS)
    assert warm["n_fast"] == N_LAYERS and warm["n_layers"] == N_LAYERS
    census = json.loads((out / "census.json").read_text())
    assert census["error"] is None and set(census["arms"]) == set(rpa_reduce.ARMS)
    speed = json.loads((out / "speed.json").read_text())
    assert speed["error"] is None and len(speed["steps"]) == 34
    assert speed["adapter_sha_at_start"] == speed["adapter_sha_snapshot"]
    for s, st in enumerate(speed["steps"]):
        assert [(p["arm"], p["draw"]) for p in st["presentations"]] == rpa_reduce.order(s)
        for p in st["presentations"]:
            assert p["rpr"] == rpa_reduce.plan_counts(p["arm"], n=N_LAYERS), (s, p["arm"], p["rpr"])
            assert p["shadow"] == rpa_reduce.shadow_counts(p["arm"], n=N_LAYERS), (s, p["arm"], p["shadow"])
            assert p["wrapped"] is rpa_reduce.wrapped(p["arm"]) and p["xmb"]["dispatches"] == 0
        assert len({tuple(p["losses_hex"]) for p in st["presentations"]}) == 1, s     # every arm: off's losses
    p0 = speed["steps"][0]["presentations"]
    assert p0[0]["arm"] == "off" and p0[0]["draw"] == "a" and p0[0]["grads_vs_ref"]["cosine"] == pytest.approx(1.0)
    assert all(p["grads_vs_ref"]["cosine"] >= rpa_reduce.G_BAR for p in p0)
    micro = json.loads((out / "micro.json").read_text())
    assert micro["error"] is None and micro["k"] == TOP_K and micro["E"] == E and len(micro["cases"]) >= 1
    probe = json.loads((out / "probe.json").read_text())
    assert probe["error"] is None and set(probe["arms"]) == set(rpa_reduce.PROBE_TAGS)
    assert rpa_reduce.p1(probe, n=N_LAYERS) == {"verdict": "HELD"}
    v = subprocess.run([sys.executable, os.path.join(RPA, "rpa_reduce.py"), "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdict"] == "VOID"
    assert any(f"patched {N_LAYERS}, not 48" in x for x in verdict["reasons"]) and any("off-pin" in x for x in verdict["reasons"])
    assert verdict["P5"]["verdict"] == "HELD"
    # at 3 layers the probe's binding cannot match the 48-layer table, so the reducer's P1 reads UNTESTED and says why
    assert verdict["P1"]["verdict"] == "UNTESTED" and "binding" in json.dumps(verdict["P1"])
