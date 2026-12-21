"""Lane MRP's kit (bench/mrp/, MRP-PREREG.md, #2314): the reducer's and the box's self-tests; the reducer's verdicts on
synthetic records for every outcome; the bars, the order, the floors, the pins and the counts against the registration;
every exit code of the box script; the driver's codes; the manifest template; and a CPU rehearsal of the real box script
and the real reducer, end to end, every process a real process.

The rehearsal runs ``bench/mrp/mrp_run.sh`` ITSELF in a sandbox: the files the manifest template stages, copied flat as
``tc1_drive.sh`` copies them, started with the environment ``tc1_drive.sh`` passes and nothing else. Every ``python``
the script runs is a real separate process (this file, as the sandbox's ``python``): the tripwire's own code, the real
``mrp_reduce.py --self-test``, the real premise (``python -m pytest`` on the three registered files, copied into the
checkout the script makes), the real ``nvme_bake_nf4.bake_nf4`` over a tiny checkpoint, the real ``mrp_box.py``, the
real ``host_facts.py`` and the real ``mrp_reduce.py``. The box script runs the shipped ``load_moe_4bit_streaming`` (the
arena path), ``enable_hybrid_tier``, ``prefill_gpu_only``, ``enable_dram_staging`` / ``disable_dram_staging`` /
``dram_staging_stats``, both forward bodies and ``_dram_on_gpu``'s staged and stock routes, on transformers' own
``Qwen3MoeForCausalLM`` (a tiny configuration with the real model's layer, expert and top-k counts: 48, 128, 8), with the
registered placement draw, the registered schedule and the real profiler.

Stood in for, because a CPU has none of them (each stand-in takes its caller's arguments as the real one does):

- grouped-nf4-gemm's ``nf4_grouped.gemm_4bit_grouped`` (it refuses a CPU tensor): per group, the kernel package's own
  ``dequant_ref`` and a matmul, bf16 out; its arguments are bound against the real signature;
- ``torch.Tensor.pin_memory`` (there is no accelerator to pin for): the tensor itself. The tier's ColdTier pins its
  landing buffer; the DRAM stage pins nothing on a CPU (``pin_memory=self.cuda``);
- the bake's quantize device: ``default_quantize_expert("cpu")`` (bitsandbytes' CPU quantizer) instead of its CUDA
  default; the bake itself is the real one;
- on the box's side of the script: ``pip``, ``git`` (a clone is a copy of the premise's three files), the model fetch
  (the tiny checkpoint at the pinned revision's path), ``nvidia-smi``, GNU ``df``, ``lscpu``, ``/proc/meminfo`` and the
  cgroup limit. The CUDA probe and the tripwire run their own code with CUDA, the card, the installed commits and the
  pinned versions answered for (torch, transformers, bitsandbytes and grouped-nf4-gemm in this image are not the pins).
- ``--device cpu --smoke`` are added to the box script's arguments (the rehearsal's device and lengths); the script
  passes neither, and the reducer VOIDs the rehearsal for them and for the off-pin versions, and says so.

Not reached from here: CUDA itself (its streams, events, pinned copies and allocator peaks: every peak is None, so P3
reads UNTESTED on the rehearsal and its verdicts are pinned by the reducer's synthetic records), the real kernels and
their numerics, the 61.1 GB checkpoint, the registered lengths (2,048 to 4,096 tokens: the rehearsal runs 16 to 64), the
profiler's CUDA activity (it runs with CPU activity: no Memcpy records to parse; the parser is tested on a synthetic
trace), ``tc1_drive.sh`` itself, and timing (the walls are a CPU's).

This file is also the sandbox's ``python``: ``python test_mrp_kit.py --box-python <arguments>``.
"""
import copy
import hashlib
import importlib.util
import inspect
import json
import os
import random
import re
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

if __name__ != "__main__":
    import pytest

REPO = Path(__file__).resolve().parents[1]
MRP = REPO / "bench" / "mrp"
BASH = shutil.which("bash") or "/bin/bash"
QWEN = "Qwen/Qwen3-30B-A3B"
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
GNF4_PIN = "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d"
E4B_SHA, RUN_NONCE = "e4b0" * 10, "mrpn0nce" * 4
LAYERS, EXPERTS, TOP_K = 48, 128, 8                     # Qwen3-30B-A3B's counts
HIDDEN, INTER, HEADS = 64, 64, 2                        # the tiny part
PREMISE_FILES = ("test_dram_staging.py", "test_dispatch_diet.py", "test_serve_hybrid_compose.py")
SANDBOX_VERSIONS = {"grouped-nf4-gemm": "0.52.0", "bitsandbytes": "0.50.2", "huggingface_hub": "0.36.0"}


def _read(*p):
    return (REPO.joinpath(*p)).read_text()


def _mod(name):
    spec = importlib.util.spec_from_file_location(f"mrp_kit_{name}", MRP / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# --------------------------------------------------------------------------------------------------------------------
# the stand-ins (used by the sandbox's python and checked against the real signatures below)
# --------------------------------------------------------------------------------------------------------------------

_REAL_GEMM = []


def _cpu_gemm(a_cat, B, absmax, sizes, expert_ids, *args, **kwargs):
    """grouped-nf4-gemm's gemm_4bit_grouped on a CPU: per group, ``a_g @ dequant_ref(B[e], absmax[e], N, K).t()`` (the
    kernel package's documented oracle), bf16 out, in the group order of ``a_cat``."""
    import nf4_grouped
    import torch
    inspect.signature(_REAL_GEMM[0]).bind(a_cat, B, absmax, sizes, expert_ids, *args, **kwargs)
    sizes = [int(s) for s in (sizes.tolist() if torch.is_tensor(sizes) else sizes)]
    eids = [int(e) for e in (expert_ids.tolist() if torch.is_tensor(expert_ids) else expert_ids)]
    assert len(sizes) == len(eids) and min(sizes) >= 1, "one expert id per group, no empty group"
    gd = int(kwargs.get("gather_div", 1))
    if gd != 1:
        a_cat = a_cat.index_select(0, torch.arange(sum(sizes)) // gd)
    assert sum(sizes) == a_cat.shape[0], "the sizes cover every row"
    _, N, Kh = B.shape
    outs, r = [], 0
    for s, e in zip(sizes, eids):
        w = nf4_grouped.dequant_ref(B[e], absmax[e].float(), N, 2 * Kh)
        outs.append((a_cat[r:r + s].float() @ w.float().t()).to(torch.bfloat16))
        r += s
    return torch.cat(outs)


def install_cpu_seams():
    """The box process's two seams on a CPU: the kernel and pinning."""
    import nf4_grouped
    import torch
    if not _REAL_GEMM:
        _REAL_GEMM.append(nf4_grouped.gemm_4bit_grouped)
    nf4_grouped.gemm_4bit_grouped = _cpu_gemm
    torch.Tensor.pin_memory = lambda self, *a, **k: self


def _cuda_answers(torch, cc=(12, 0), count=1, name="NVIDIA GeForce RTX 5090"):
    """torch.cuda as a box with one card would answer, for the probe's and the tripwire's own code."""
    real_zeros = torch.zeros

    def zeros(*a, **k):
        if str(k.get("device", "")).startswith("cuda"):
            k["device"] = "cpu"
        return real_zeros(*a, **k)

    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: count
    torch.cuda.get_device_capability = lambda *a: cc
    torch.cuda.get_device_name = lambda *a: name
    torch.cuda.synchronize = lambda *a: None
    torch.zeros = zeros


def _box_python(argv):
    """One ``python ...`` call of mrp_run.sh. Every call is logged; a call this file has not seen exits 97."""
    with open(os.environ["MRP_SMOKE_LOG"], "a") as f:
        f.write(json.dumps({"argv": argv, "cwd": os.getcwd()}) + "\n")
    fail = os.environ.get("MRP_SMOKE_FAIL", "")
    if argv[:3] == ["-m", "pip", "install"]:
        return 1 if fail == "pip" else 0
    if argv[:2] == ["-m", "pytest"]:                     # the premise, in the checkout the script made
        if fail == "premise_skip":                     # the count is right but an item skipped: still refused
            print("58 passed, 1 skipped in 0.42s")
            return 0
        if fail == "premise_fail":
            print("1 failed, 57 passed in 0.42s")
            return 1
        return subprocess.run([sys.executable, *argv], cwd=os.getcwd()).returncode
    if argv == ["-"]:
        code = sys.stdin.read()
        first = code.lstrip().splitlines()[0] if code.strip() else ""
        g = {"__name__": "__main__"}
        if first == "# mrp: cuda probe":
            if os.environ.get("MRP_SMOKE_TORCH") == "missing":
                sys.modules["torch"] = None
            else:
                import torch
                torch.__version__ = os.environ.get("MRP_SMOKE_TORCH", "2.8.0+cu128")
                cuda = os.environ.get("MRP_SMOKE_CUDA", "ok")
                if cuda != "none":
                    cc = tuple(int(x) for x in os.environ.get("MRP_SMOKE_TORCH_CC", "12.0").split("."))
                    _cuda_answers(torch, cc=cc, count=int(os.environ.get("MRP_SMOKE_TORCH_COUNT", "1")),
                                  name=os.environ.get("MRP_SMOKE_TORCH_NAME", "NVIDIA GeForce RTX 5090"))
                    if cuda == "raise":
                        def boom(*a, **k):
                            raise RuntimeError("CUDA error: no CUDA-capable device is detected")
                        torch.zeros = boom
                else:
                    torch.cuda.is_available = lambda: False
        elif first == "# mrp: torch pin":
            import torch
            torch.__version__ = os.environ.get("MRP_SMOKE_TORCH_AFTER", "2.8.0+cu128")
        elif first == "# mrp: tripwire":
            import importlib.metadata as md

            import torch
            import transformers

            # imported before CUDA is answered for, as on a box: bitsandbytes reads torch.cuda at import
            import experts4bit_qlora.engines.dram_staging  # noqa: F401
            import experts4bit_qlora.engines.hybrid  # noqa: F401
            import nvme_bake_nf4  # noqa: F401
            torch.__version__ = "2.8.0+cu128"
            transformers.__version__ = "5.18.0"
            _cuda_answers(torch)
            pins = {"experts4bit-qlora": os.environ["E4B_SHA"], "grouped-nf4-gemm": os.environ["GNF4_SHA"]}
            versions = dict(SANDBOX_VERSIONS)
            if fail == "tripwire":
                versions["bitsandbytes"] = "0.49.0"
            real_dist, real_version = md.distribution, md.version

            def distribution(name):
                if name not in pins:
                    return real_dist(name)
                return types.SimpleNamespace(version=versions.get(name, "0+sandbox"), read_text=lambda fn: json.dumps(
                    {"vcs_info": {"commit_id": pins[name]}}) if fn == "direct_url.json" else None)

            def version(name):
                return versions[name] if name in versions else real_version(name)

            md.distribution, md.version = distribution, version
        else:
            print(f"smoke: a here-document this file has not seen: {first!r}", file=sys.stderr)
            return 97
        try:
            exec(compile(code, f"<mrp_run.sh {first}>", "exec"), g)
        except SystemExit as e:
            return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        except BaseException:
            import traceback
            traceback.print_exc()
            return 1
        return 0
    if argv[0] == "-c" and "snapshot_download" in argv[1]:
        import huggingface_hub

        def snapshot_download(repo_id, revision=None, **kw):
            assert repo_id == QWEN and revision == QWEN_REV and kw.get("allow_patterns"), (repo_id, revision, kw)
            if fail == "fetch":
                raise RuntimeError("the rehearsal's injected fetch failure")
            if fail == "hang":
                time.sleep(120)
            snap = os.environ["MRP_SMOKE_SNAP"]
            if fail == "revision":                      # a snapshot directory of another revision
                other = Path(snap).parent / ("0" * 40)
                other.mkdir(exist_ok=True)
                return str(other)
            return snap

        huggingface_hub.snapshot_download = snapshot_download
        exec(compile(argv[1], "<mrp_run.sh fetch>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "-c" and "bake_nf4" in argv[1]:
        import nvme_bake_nf4
        real = nvme_bake_nf4.bake_nf4

        def bake_nf4(snapshot, out, **kw):
            if fail == "bake":
                raise RuntimeError("the rehearsal's injected bake failure")
            return real(snapshot, out, quantize_fn=nvme_bake_nf4.default_quantize_expert("cpu"), **kw)

        nvme_bake_nf4.bake_nf4 = bake_nf4
        exec(compile(argv[1], "<mrp_run.sh bake>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] in ("host_facts.py", "mrp_reduce.py", "mrp_box.py"):
        if argv[0] == "mrp_reduce.py" and ((fail == "reduce_selftest" and "--self-test" in argv)
                                           or (fail == "reduce" and "--dir" in argv)):
            print("smoke: the rehearsal's injected reducer failure", file=sys.stderr)
            return 1
        if argv[0] == "mrp_box.py":
            if os.environ.get("MRP_SMOKE_REPLAY"):     # a finished rehearsal's records stand for the box process
                for p in Path(os.environ["MRP_SMOKE_REPLAY"]).glob("*.json"):
                    if p.name in ("setup.json", "validation.json", "timed.json", "profile.json", "host.json",
                                  "versions.json", "placement.json"):
                        shutil.copy(p, p.name)
                return 0
            install_cpu_seams()
            argv = [*argv, "--device", "cpu", "--smoke"]
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as e:
            return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        return 0
    print(f"smoke: mrp_run.sh called python in a way this test has not seen: {argv!r}", file=sys.stderr)
    return 97


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))


# --------------------------------------------------------------------------------------------------------------------
# the sandbox: what tc1_drive.sh stages, where it stages it, started as it starts it
# --------------------------------------------------------------------------------------------------------------------

def _template():
    return json.loads(_read("bench", "mrp", "mrp_manifest_template.json"))


def _command():
    words = shlex.split(_template()["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _text(box, text, nrec):
    rng = __import__("random").Random(410 + text)
    return box.INSTRUCTION + "".join(box.record_line(rng, i) for i in range(nrec))


def _tiny_checkpoint(d):
    """A tiny Qwen3-MoE at the real layer, expert and top-k counts, its experts in the per-expert spelling the bake
    reads, and an offline word tokenizer over the prompt generator's own words (so the rehearsal's short cases already
    differ between texts 0 and 1: the station is the first word the two draw differently)."""
    import tokenizers
    import torch
    import transformers as tr
    from safetensors.torch import save_file
    box = _mod("mrp_box")
    words = sorted({w for t in (0, 1) for w in _text(box, t, 400).split()})
    vocab = {"<unk>": 0, "</s>": 1, **{w: i + 2 for i, w in enumerate(words)}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tr.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="</s>", unk_token="<unk>").save_pretrained(d)
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=HIDDEN, intermediate_size=2 * INTER, moe_intermediate_size=INTER, num_hidden_layers=LAYERS,
        num_attention_heads=HEADS, num_key_value_heads=1, head_dim=32, num_experts=EXPERTS, num_experts_per_tok=TOP_K,
        vocab_size=len(vocab), decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=4096,
        tie_word_embeddings=False))
    new = {}
    for k, v in model.state_dict().items():
        if k.endswith("experts.gate_up_proj"):
            base = k[: -len("gate_up_proj")]
            for e in range(v.shape[0]):
                g, u = v[e].chunk(2, dim=0)
                new[f"{base}{e}.gate_proj.weight"], new[f"{base}{e}.up_proj.weight"] = g, u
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


def _stage(root, snap=None, mem_kb=64 << 20, cgroup="max", **more_env):
    """<root>/tc1 as tc1_drive.sh leaves /root/tc1 before it starts the runner, and the shims on the sandbox's PATH."""
    env, driver = _command()
    assert driver == ["bash", "bench/mrp/mrp_drive.sh"], driver
    w = root / "tc1"
    for d in (w / "logs", w / "data", root / "bin", root / "proc", root / "sys" / "fs" / "cgroup", root / ".cache"):
        d.mkdir(parents=True, exist_ok=True)
    staged = env["TC1_EXTRA_STAGE"].split()
    assert f"bench/mrp/{env['TC1_RUNNER']}" in staged, "tc1_drive refuses a runner that is not a staged file"
    for rel in staged:
        shutil.copy(REPO / rel, w / Path(rel).name)                        # scp $STAGE root@box:$W/ is flat
    runner = w / env["TC1_RUNNER"]
    text = runner.read_text()
    assert text.count("W=/root/tc1;") == 1 and " " not in str(root)
    runner.write_text(text.replace("/root/", f"{root}/").replace("/proc/meminfo", f"{root}/proc/meminfo")
                      .replace("/sys/fs/cgroup/", f"{root}/sys/fs/cgroup/"))
    (root / "proc" / "meminfo").write_text(f"MemTotal:       {mem_kb} kB\nMemAvailable:   {mem_kb // 2} kB\n")
    if cgroup is not None:
        (root / "sys" / "fs" / "cgroup" / "memory.max").write_text(f"{cgroup}\n")
    me = shlex.quote(str(Path(__file__).resolve()))
    premise = " ".join(shlex.quote(str(REPO / "tests" / f)) for f in ("conftest.py", *PREMISE_FILES))
    shims = {
        "python": f'exec {shlex.quote(sys.executable)} {me} --box-python "$@"',
        "pip": 'case "$1" in freeze) exit 0;; *) exit 0;; esac',
        "git": ('echo "git $*" >> "$MRP_SMOKE_LOG.git"\n'
                'case "$1" in clone) [ "$MRP_SMOKE_FAIL" = clone ] && exit 1; for d in "$@"; do :; done; '
                f'mkdir -p "$d/tests" && cp {premise} "$d/tests/";; *) exit 0;; esac'),
        "lscpu": "echo 'Model name: a CPU standing in for the box'; echo 'CPU(s): 8'",
        # MRP_SMOKE_FREE_GB is decimal GB; -B1 answers bytes and -BG answers GiB rounded up, as GNU df does
        "df": ('b=$(( ${MRP_SMOKE_FREE_GB:-500} * 1000000000 ))\n'
               'case "$*" in *-B1*--output=avail*) echo Avail; echo "$b";; '
               '*--output=avail*) echo Avail; echo "$(( (b + 1073741823) / 1073741824 ))G";; '
               '*) echo "sandbox 500G 100G 400G 20% /root";; esac'),
        "nvidia-smi": ('[ -n "$MRP_SMOKE_NO_SMI" ] && exit 9\n'
                       'q=""; for a in "$@"; do case "$a" in --query-gpu=*) q=${a#--query-gpu=};; esac; done\n'
                       'case "$q" in\n'
                       '  name,driver_version) printf "%b" "${MRP_SMOKE_GPUS:-NVIDIA GeForce RTX 5090, 575.57.08\\n}";;\n'
                       '  compute_cap) echo "${MRP_SMOKE_CC:-12.0}";;\n'
                       '  *) echo "NVIDIA GeForce RTX 5090, 32607 MiB, 575.57.08, 5, 5, 16, 16";;\n'
                       'esac'),
    }
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root), "HF_HUB_OFFLINE": "1",
               "TC1_BOX": env["TC1_BOX"], "TC1_RUN_ID": "mrp-smoke", "TC1_RUN_NONCE": RUN_NONCE,
               "TC1_DEADLINE_EPOCH": str(int(time.time()) + 7200), "TC1_INSTANCE_ID": "0",
               "E4B_SHA": E4B_SHA, "GNF4_SHA": env["GNF4_SHA"],                # tc1_drive's $PASS, and no more
               "MRP_SMOKE_LOG": str(root / "python_calls.jsonl"), "MRP_SMOKE_SNAP": str(snap or root / "no-snapshot"),
               **{k: str(v) for k, v in more_env.items()}}
    return w, runner, box_env


def _calls(root):
    log = root / "python_calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _evidence(w):
    logs = "".join(f"\n--- logs/{p.name} (tail)\n" + "\n".join(p.read_text(errors="replace").splitlines()[-15:])
                   for p in sorted((w / "logs").glob("*.log")))
    summary = (w / "summary.txt").read_text() if (w / "summary.txt").exists() else "(no summary.txt)"
    outer = (w / "outer.log").read_text()[-4000:] if (w / "outer.log").exists() else ""
    return f"\n--- summary.txt\n{summary}\n--- outer.log (tail)\n{outer}{logs}"


def _rehearse(root, timeout=2400, unset=(), **kw):
    w, runner, env = _stage(root, **kw)
    for k in unset:
        env.pop(k, None)
    with open(w / "outer.log", "w") as outer:                              # nohup env $PASS bash $RUNNER > outer.log
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=timeout)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


def _exit_files(run, code):
    w = run.w
    assert run.rc == code, f"mrp_run.sh exited {run.rc}, not {code}{_evidence(w)}"
    assert (w / f"TC1_EXIT_CODE.{RUN_NONCE}").read_text().strip() == str(code)
    assert (w / f"TC1_SUCCESS.{RUN_NONCE}").exists() == (code == 0) and (w / f"TP_DONE.{RUN_NONCE}").exists()
    assert (w / "TC1_RUN_NONCE").read_text().strip() == RUN_NONCE
    return (w / "summary.txt").read_text()


def _installed(run):
    return any(c["argv"][:3] == ["-m", "pip", "install"] for c in run.calls)


def _snapshot(root):
    snap = root / "hub" / "models--Qwen--Qwen3-30B-A3B" / "snapshots" / QWEN_REV
    snap.mkdir(parents=True)
    _tiny_checkpoint(str(snap))
    return snap


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """One tiny checkpoint at the pinned revision's path, shared by the rehearsals that fetch."""
    return _snapshot(tmp_path_factory.mktemp("mrp_tiny"))


@pytest.fixture(scope="module")
def box(tmp_path_factory, tiny):
    """One rehearsal of the whole box side, shared by the tests that read what it left."""
    return _rehearse(tmp_path_factory.mktemp("mrp_box"), snap=tiny)


# --------------------------------------------------------------------------------------------------------------------
# the self-tests, the agreement of the box and the reducer, the registration's numbers
# --------------------------------------------------------------------------------------------------------------------

def test_reducer_self_test():
    assert _mod("mrp_reduce").self_test() == 0


def test_box_self_test():
    r = subprocess.run([sys.executable, str(MRP / "mrp_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "mrp_box self-test OK" in r.stdout, (r.stdout, r.stderr)


def test_the_box_and_the_reducer_agree():
    box, red = _mod("mrp_box"), _mod("mrp_reduce")
    for k in ("SEED", "N_LAYERS", "N_EXPERTS", "N_HOT", "N_DRAM", "TOP_K", "ARMS", "STAGED", "BLOCKS", "DIET", "ROWS",
              "ROUNDS", "CASE_ORDER", "CASES", "DECODE_STEPS"):
        assert getattr(box, k) == getattr(red, k), k
    assert box.schedule() == red.schedule()
    assert box.ENV_SET == {k: v for k, v in red.ENV.items() if v is not None}
    assert set(box.ENV_UNSET) == {k for k, v in red.ENV.items() if v is None}
    assert set(box.SMOKE_CASES) == set(box.CASES) and all(
        [box.SMOKE_CASES[c]["text"], len(box.SMOKE_CASES[c]["chunks"])] == [box.CASES[c]["text"], len(box.CASES[c]["chunks"])]
        and sum(box.SMOKE_CASES[c]["chunks"]) == box.SMOKE_CASES[c]["tokens"] for c in box.CASES)


def test_the_kit_holds_the_registered_numbers():
    pre = _read("bench", "mrp", "MRP-PREREG.md")
    box, red = _mod("mrp_box"), _mod("mrp_reduce")
    for text in ("`random.Random(12192026)`", "`hot = set(rng.sample(range(128), 96))`",
                 "hot_rows=64, threads=4, pool=False, dispatch_diet=False, collapse_resident=True)` must return 48",
                 'quant_type="nf4", arena=arena)', "`random.Random(410 + text)`", "160 dated records",
                 "**12 rounds**", "`r + floor(r / 6)` is even", "three greedy decode steps",
                 "| 0 | `stock`, `serial`, `early` |", "| 1 | `stock`, `early`, `serial` |",
                 "| 2 | `serial`, `stock`, `early` |", "| 3 | `serial`, `early`, `stock` |",
                 "| 4 | `early`, `stock`, `serial` |", "| 5 | `early`, `serial`, `stock` |",
                 "| `A` | 2,048 | one | 0 |", "| `B` | 2,048 | one | 1 |", "| `C` | 512 | one | 0 |",
                 "| `D` | 4,096 | one | 0 |", "| `E` | 2,305 | 2,048 then 257 | 0 |", "360 timed requests",
                 "**[0.98, 1.02]**", "`min(g_A, g_B) >= 1.05`", "`max(g_A, g_B) <= 0.98`", "**[0.95, 1.05]**",
                 "`min(s_A, s_B) >= 1.10`", "`max(s_A, s_B) <= 0.98`", "16 MiB (16,777,216 B)", "**58** items",
                 "`copies = 4 x staged`", "`(chunk length, 8,\n   device)`", "under 1 MiB", "**48 GiB**",
                 "**120 GB**", "`FIT = 3,600 s`, 150 %, so `FIT_NEED = 5,400 s`", "the 2 h guard leaves\n1,800 s",
                 "`HF_HUB_DISABLE_XET=1`, `TOKENIZERS_PARALLELISM=false` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`",
                 "`PYTORCH_CUDA_ALLOC_CONF`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` unset",
                 "`5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`", "`ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`",
                 "transformers 5.18.0, bitsandbytes 0.50.2", "At most **2** boxes start", "**3.40 USD**",
                 "**8.60 USD**", "**10 USD**", "`mrp-5090-1` to `mrp-5090-3`", "`mrp-5090-r1` to `mrp-5090-r8`",
                 "**rc 15**", "**rc 18**", "**rc 16**", "**rc 13**", "**rc 41**", "(rc 9 otherwise, rc 28 for torch)",
                 "(rc 25\n   otherwise)", "(rc 10 for the fetch, 12 for the bake)"):
        assert text in pre, text
    assert (box.SEED, box.N_HOT, box.N_EXPERTS, box.N_LAYERS, box.TOP_K, box.PROMPT_BASE, box.RECORDS) == (
        12192026, 96, 128, 48, 8, 410, 160)
    assert box.ENABLE_KW == {"hot_rows": 64, "threads": 4, "pool": False, "dispatch_diet": False,
                             "collapse_resident": True}
    assert box.LOAD_KW == {"r": 8, "alpha": 16, "quant_type": "nf4"} and box.DECODE_STEPS == 3 and box.ROUNDS == 12
    assert {c: (v["tokens"], v["chunks"], v["text"]) for c, v in box.CASES.items()} == {
        "A": (2048, [2048], 0), "B": (2048, [2048], 1), "C": (512, [512], 0), "D": (4096, [4096], 0),
        "E": (2305, [2048, 257], 0)}
    assert box.SMALL_COPY == 1 << 20 and (box.PROFILED_CASE, box.PROFILED_BLOCK) == ("A", "D0")
    assert (red.Q1_BAND, red.Q1_BAR, red.Q2_BAND, red.Q2_BAR, red.SLOWER) == ((0.98, 1.02), 1.05, (0.95, 1.05), 1.10,
                                                                              0.98)
    assert red.MEM_BAR == 16_777_216 and red.SCORED == ("A", "B") and red.PREMISE_PASSED == 58
    assert red.PINS == {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.52.0",
                        "gnf4_commit": GNF4_PIN, "model_revision": QWEN_REV}
    run = _read("bench", "mrp", "mrp_run.sh")
    for line in (f"GNF4_PIN={GNF4_PIN}; GNF4_VERSION=0.52.0", "TORCH_WANT=2.8.0+cu128",
                 f"QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV={QWEN_REV}", "PREMISE_PASSED=58",
                 'PREMISE_TESTS="tests/test_dram_staging.py tests/test_dispatch_diet.py tests/test_serve_hybrid_compose.py"',
                 'CARD="RTX 5090"; CARD_CC=12.0; MIN_DRIVER=570', "MIN_RAM_GB=48; MIN_DISK_GB=120",
                 "export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8",
                 "unset PYTORCH_CUDA_ALLOC_CONF OMP_NUM_THREADS MKL_NUM_THREADS",
                 '"transformers==5.18.0" "bitsandbytes==0.50.2" "huggingface_hub>=0.23,<2" "fastapi>=0.110" pytest '
                 'accelerate safetensors sentencepiece'):
        assert re.search(rf"^{re.escape(line)}", run, re.M) or f" {line}" in run, line
    assert "grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^TRITON_INTERPRET$' | grep -v -x -E 'E4B_SHA|GNF4_SHA'" in run


def test_the_premise_count_is_the_collected_one():
    """The runner's 58 is every item the three registered files collect at this tree (no CUDA variant skips on the
    box: on a CPU they run too)."""
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                        *[str(REPO / "tests" / f) for f in PREMISE_FILES]], capture_output=True, text=True, timeout=600,
                       cwd=REPO)
    m = re.search(r"(\d+) tests? collected", r.stdout)
    assert m, r.stdout[-2000:]
    run = _read("bench", "mrp", "mrp_run.sh")
    assert int(m.group(1)) == int(re.search(r"^PREMISE_PASSED=(\d+) ", run, re.M).group(1)) == 58
    files = re.search(r'^PREMISE_TESTS="([^"]+)"', run, re.M).group(1).split()
    assert files == [f"tests/{f}" for f in PREMISE_FILES]
    pre = _read("bench", "mrp", "MRP-PREREG.md")
    assert all(f"`tests/{f}`" in pre for f in PREMISE_FILES)


# --------------------------------------------------------------------------------------------------------------------
# (4) the schedule, (5) the prompts
# --------------------------------------------------------------------------------------------------------------------

def _schedule_properties(rows):
    """rows: per case [(round, block, position, arm)] in run order."""
    assert len(rows) == 72
    for arm in ("stock", "serial", "early"):
        for block in ("D0", "D1"):
            for pos in range(3):
                n = [r for r, b, p, a in rows if a == arm and b == block and p == pos]
                assert len(n) == 4 and sum(1 for r in n if r < 6) == 2 and sum(1 for r in n if r >= 6) == 2, (arm, pos)
    for row in range(6):
        firsts = []
        for r in (row, row + 6):
            blocks = [b for rr, b, p, a in rows if rr == r]
            firsts.append(blocks[0])
            assert blocks == [blocks[0]] * 3 + [blocks[3]] * 3 and blocks[0] != blocks[3]
            arms = [a for rr, b, p, a in rows if rr == r]
            assert arms[:3] == arms[3:] == list(_mod("mrp_box").ROWS[row])
        assert sorted(firsts) == ["D0", "D1"], (row, firsts)
    # D0 first iff r + floor(r / 6) is even
    for r in range(12):
        assert [b for rr, b, p, a in rows if rr == r][0] == ("D0" if (r + r // 6) % 2 == 0 else "D1")


def test_the_schedule():
    box = _mod("mrp_box")
    _schedule_properties(box.schedule())
    assert len(box.schedule()) * 5 == 360


def test_the_prompt_generator_grows_record_by_record():
    """Section 6's growth rule with a word encoder (160 records are about 3,700 words): records are added one at a
    time, from the same rng, until the text reaches the length, and no more; the cut is a prefix of every longer cut."""
    box = _mod("mrp_box")
    words = lambda s: s.split()  # noqa: E731
    assert len(words(_text(box, 0, box.RECORDS))) < 4096
    for n in (100, 4096, 9000):
        ids, nrec = box.prompt(words, n, 0)
        assert len(ids) == n and ids == words(_text(box, 0, nrec))[:n]
        assert nrec == box.RECORDS or len(words(_text(box, 0, nrec - 1))) < n <= len(words(_text(box, 0, nrec)))
    assert box.prompt(words, 100, 0)[1] == box.RECORDS and box.prompt(words, 4096, 0)[1] > box.RECORDS
    assert box.prompt(words, 9000, 0)[0][:4096] == box.prompt(words, 4096, 0)[0]
    assert box.prompt(words, 64, 1)[0] != box.prompt(words, 64, 0)[0]
    assert box.prompt(words, 64, 1)[0] == words(_text(box, 1, box.RECORDS))[:64]
    line = box.record_line(__import__("random").Random(410), 0)
    assert re.fullmatch(r"On day 1 at [A-Z][a-z]+ the crew [a-z ]+\. The control room recorded \d{3} gallons per minute "
                        r"and a pressure of \d{2} psi\.\n", line), line
    assert box.INSTRUCTION.endswith("\n") and box.INSTRUCTION.count("\n") == 1


def _pinned_tokenizer_dir():
    for base in (os.environ.get("HF_HUB_CACHE"), os.path.join(os.environ.get("HF_HOME", ""), "hub"),
                 os.path.expanduser("~/.cache/huggingface/hub")):
        if base:
            d = Path(base) / "models--Qwen--Qwen3-30B-A3B" / "snapshots" / QWEN_REV
            if (d / "tokenizer.json").exists():
                return d
    return None


def test_the_prompts_reach_their_lengths_with_the_pinned_tokenizer():
    """Text 0 reaches 4,096 tokens (and text 1 2,048) with Qwen3-30B-A3B's own tokenizer at the pinned revision, read
    offline from the Hugging Face cache; skipped, visibly, where the cache does not hold it."""
    d = _pinned_tokenizer_dir()
    if d is None:
        pytest.skip(f"the pinned tokenizer ({QWEN}@{QWEN_REV}) is not in the local Hugging Face cache")
    from transformers import AutoTokenizer
    box = _mod("mrp_box")
    tok = AutoTokenizer.from_pretrained(str(d), local_files_only=True)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    for c, spec in box.CASES.items():
        ids, nrec = box.prompt(enc, spec["tokens"], spec["text"])
        assert len(ids) == spec["tokens"] and nrec >= box.RECORDS, (c, len(ids), nrec)
    ids, _ = box.prompt(enc, 4096, 0)
    assert box.prompt(enc, 2048, 0)[0] == ids[:2048] and box.prompt(enc, 2305, 0)[0] == ids[:2305]


# --------------------------------------------------------------------------------------------------------------------
# (2) the reducer on synthetic records: every outcome
# --------------------------------------------------------------------------------------------------------------------

def _outcome(mutate):
    red = _mod("mrp_reduce")
    recs = red._fake()
    mutate(red, recs)
    return red.reduce(copy.deepcopy(recs))


def _walls(red, recs, arm, f, case=None, block="D0", late=False):
    for q in recs["timed"]["requests"]:
        if q["arm"] == arm and q["block"] == block and (case is None or q["case"] == case) and (not late or q["round"] >= 6):
            q["wall_ms"] *= f


OUTCOMES = {
    "VALID, LICENSED, HELD": (lambda red, r: None, "VALID", {"Q1": "LICENSED", "Q2": "LICENSED", "Q1d": "LICENSED",
                                                             "Q2d": "LICENSED", "P1": "HELD", "P3": "HELD"}),
    "Q1 NO_GAIN": (lambda red, r: _walls(red, r, "early", 1.06), "VALID", {"Q1": "NO_GAIN", "Q2": "LICENSED"}),
    "Q1 SLOWER": (lambda red, r: _walls(red, r, "early", 1.13), "VALID", {"Q1": "SLOWER"}),
    "Q1 UNTESTED (self-pairs)": (lambda red, r: _walls(red, r, "early", 1.03, "B", late=True), "VALID",
                                 {"Q1": "UNTESTED", "Q2": "LICENSED"}),
    "Q2 NO_GAIN": (lambda red, r: _walls(red, r, "stock", 1.08 * 110 / 130), "VALID", {"Q2": "NO_GAIN"}),
    "Q2 SLOWER": (lambda red, r: _walls(red, r, "stock", 100 / 130), "VALID", {"Q2": "SLOWER"}),
    "Q2 UNTESTED (self-pairs)": (lambda red, r: _walls(red, r, "stock", 1.06, "A", late=True), "VALID",
                                 {"Q2": "UNTESTED", "Q1": "LICENSED"}),
    "Q1d NO_GAIN only": (lambda red, r: _walls(red, r, "early", 1.06, block="D1"), "VALID",
                         {"Q1": "LICENSED", "Q1d": "NO_GAIN"}),
    "Q2d UNTESTED only": (lambda red, r: _walls(red, r, "serial", 1.06, "A", block="D1", late=True), "VALID",
                          {"Q2": "LICENSED", "Q2d": "UNTESTED", "Q1d": "UNTESTED"}),
    "P1 UNTESTED (stock not reproducible)": (
        lambda red, r: red._q(r, "timed", "A", "D0", "stock", 5).update(logits_sha256="other"), "VALID",
        {"P1": "UNTESTED"}),
    "P1 FALSIFIED": (lambda red, r: red._q(r, "timed", "E", "D1", "early", 10).update(first_token=0), "VALID",
                     {"P1": "FALSIFIED"}),
    "P3 FALSIFIED": (lambda red, r: red._q(r, "timed", "C", "D1", "serial", 3).update(
        peak_allocated=red.STOCK_PEAK + red.DEV_BYTES + red.MEM_BAR + 1), "VALID", {"P3": "FALSIFIED"}),
    "REFUSED_MEMORY": (lambda red, r: r["timed"].update(error={
        "phase": "timed", "case": "A", "block": "D1", "arm": "serial", "round": 0, "at": "enable",
        "type": "OutOfMemoryError", "message": "CUDA out of memory", "oom": "device"}), "REFUSED_MEMORY", {}),
    "VOID (a stock request out of memory)": (lambda red, r: r["timed"].update(error={
        "phase": "timed", "case": "A", "block": "D1", "arm": "stock", "round": 0, "at": "request",
        "type": "OutOfMemoryError", "message": "CUDA out of memory", "oom": "device"}), "VOID", {}),
    "VOID (a counter)": (lambda red, r: red._q(r, "timed", "D", "D0", "serial", 8)["staging"].update(gathered=1),
                         "VOID", {}),
    "VOID (a binding check)": (lambda red, r: red._q(r, "timed", "D", "D1", "serial", 8)["after"].update(held=0),
                               "VOID", {}),
    "VOID (11 rounds)": (lambda red, r: r["timed"].update(requests=[q for q in r["timed"]["requests"]
                                                                    if (q["case"], q["round"]) != ("E", 0)]), "VOID",
                         {}),
}


@pytest.mark.parametrize("name", list(OUTCOMES))
def test_the_reducer_reads_every_outcome(name):
    mutate, verdict, gates = OUTCOMES[name]
    got = _outcome(mutate)
    assert got["verdict"] == verdict, (name, got["verdict"], got.get("reasons"))
    for g, want in gates.items():
        assert got[g]["verdict"] == want, (name, g, got[g])
    if verdict != "VALID":
        assert not any(k in got for k in ("Q1", "Q2", "P1", "P3")) and got["reasons"]


def test_the_reducer_writes_a_verdict_from_a_directory(tmp_path):
    red = _mod("mrp_reduce")
    for k, v in red._fake().items():
        (tmp_path / f"{k}.json").write_text(json.dumps(v))
    r = subprocess.run([sys.executable, str(MRP / "mrp_reduce.py"), "--dir", str(tmp_path), "--out",
                        str(tmp_path / "verdict.json")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.startswith("MRP_VERDICT "), r.stderr
    v = json.loads((tmp_path / "verdict.json").read_text())
    assert v["verdict"] == "VALID" and v["Q1"]["verdict"] == "LICENSED" and v["P3"]["verdict"] == "HELD"
    (tmp_path / "premise.json").unlink()
    subprocess.run([sys.executable, str(MRP / "mrp_reduce.py"), "--dir", str(tmp_path), "--out",
                    str(tmp_path / "verdict.json")], check=True, capture_output=True, timeout=120)
    v = json.loads((tmp_path / "verdict.json").read_text())
    assert v["verdict"] == "VOID" and "premise.json is missing" in v["reasons"]


# --------------------------------------------------------------------------------------------------------------------
# (6) the manifest template, the guard fit, the driver
# --------------------------------------------------------------------------------------------------------------------

def _fit_values():
    run = _read("bench", "mrp", "mrp_run.sh")
    v = {k: int(re.search(rf"^{k}=(\d+)", run, re.M).group(1))
         for k in ("INSTALL_TO_GATE_S", "NEED_BOX", "RESERVE", "FIT_HEADROOM_PCT")}
    fit = v["INSTALL_TO_GATE_S"] + v["NEED_BOX"] + v["RESERVE"]
    return fit, fit * v["FIT_HEADROOM_PCT"] // 100, v


def test_manifest_template():
    m = _template()
    run = _read("bench", "mrp", "mrp_run.sh")
    lr = m["lane_record"]
    assert m["preregistration"] == "experts4bit-qlora bench/mrp/MRP-PREREG.md, at the launch commit"
    assert (m["run_id"], m["work_id"], m["gpu"], m["image"]) == (
        "__MRP_RUN_ID__", "experts4bit-qlora#2314", "RTX 5090", "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel")
    assert m["provider"] == "__FILLED_AT_LAUNCH__" and lr["status"] == "TEMPLATE_NO_PAID_GO"
    assert not any(k.startswith(("vast_", "exclude_")) for k in m) and "heads" in lr["filled_at_launch"]
    assert (m["usd_per_hour"], m["wallclock_h"], m["download_gb"], m["max_download_usd_per_gb"]) == (1.05, 2, 65, 0.02)
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert abs(worst - 3.40) < 1e-9 and lr["worst_usd"] == 3.40 and m["est_usd"] <= worst
    assert lr["started_box_cap"] == 2 and lr["strikes_to_stop"] == 2 and lr["lane_ceiling_usd"] == 10
    assert abs(2 * 3.40 + 9 * lr["not_started_worst_usd"] - lr["lane_worst_usd"]) < 1e-9 and lr["lane_worst_usd"] <= 10
    assert lr["run_ids"] == ["mrp-5090-1", "mrp-5090-2", "mrp-5090-3"] and "mrp-5090-r1 to -r8" in lr["retry_ids"]
    assert lr["owner_line"].startswith("experts4bit-qlora#2314: none recorded yet")
    assert (lr["min_disk_gb"], lr["min_ram_gib"]) == (120, 48)
    assert re.search(r"^MIN_RAM_GB=(\d+); MIN_DISK_GB=(\d+)\s", run, re.M).groups() == ("48", "120")
    assert m["ram"] * 10 ** 9 >= 48 * 2 ** 30 and m["storage"] >= 120
    assert m["ram"] * 10 ** 9 * 0.92 >= 48 * 2 ** 30      # room for MemTotal reading up to 8 % under the order
    for g in m["guards"]:
        assert g["repo"] == "e4b" and g["pattern"] in _read(g["path"]), g
    paths = {g["path"] for g in m["guards"]}
    assert {"bench/mrp/mrp_run.sh", "bench/mrp/mrp_drive.sh", "bench/mrp/mrp_box.py", "bench/mrp/mrp_reduce.py",
            "experts4bit_qlora/engines/dram_staging.py", "experts4bit_qlora/engines/hybrid.py",
            "experts4bit_qlora/engines/hot_residency.py", "bench/tc1/tc1_drive.sh"} <= paths
    env, driver = _command()
    assert driver == ["bash", "bench/mrp/mrp_drive.sh"] and env["TC1_RUNNER"] == "mrp_run.sh" and env["TC1_BOX"] == "A"
    assert env["HF_TOKEN_FILE"] == "/dev/null" and m["command"].startswith("HF_TOKEN_FILE=/dev/null ")
    assert env["GNF4_SHA"] == GNF4_PIN == re.search(r"^GNF4_PIN=(\w+);", run, re.M).group(1)
    staged = env["TC1_EXTRA_STAGE"].split()
    assert staged == ["bench/mrp/mrp_run.sh", "bench/mrp/mrp_box.py", "bench/mrp/mrp_reduce.py",
                      "bench/common/host_facts.py", "bench/common/phases.sh"]
    assert all((REPO / f).exists() for f in staged)
    for f in ("mrp_box.py", "mrp_reduce.py", "host_facts.py", "phases.sh"):
        assert f in re.search(r"^for f in ([^;]+); do", run, re.M).group(1), f
    # (6) the guard fit: the registration's FIT and FIT_NEED, and the boot slack
    fit, need, v = _fit_values()
    guard = int(m["wallclock_h"] * 3600)
    assert (fit, v["FIT_HEADROOM_PCT"], need) == (3600, 150, 5400) == (lr["fit"]["fit_s"], lr["fit"]["headroom_pct"],
                                                                      lr["fit"]["fit_need_s"])
    assert guard - need >= 540 and guard - need == lr["fit"]["boot_slack_s"] == 1800 and guard == lr["fit"]["guard_s"]


def test_the_fit_check_is_the_canonical_one():
    spec = importlib.util.spec_from_file_location("mrp_kit_guard_fit", REPO / "tests" / "test_lane_guard_fit.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    run = _read("bench", "mrp", "mrp_run.sh")
    assert g.fit_problems(run) == []
    for mutant in (run.replace("FIT_HEADROOM_PCT=150", "FIT_HEADROOM_PCT=100"),
                   run.replace('[ "$LEFT" -ge "$FIT_NEED" ]', '# [ "$LEFT" -ge "$FIT_NEED" ]')):
        assert g.fit_problems(mutant)


def test_the_floors_run_in_the_registered_order_before_anything_is_installed():
    run = _read("bench", "mrp", "mrp_run.sh")
    first = [re.search(rf"\bfinish {c}\b", run).start() for c in (15, 18, 16, 13, 41)]
    assert first == sorted(first), first
    install = min(run.index("pip install"), run.index("apt-get"))
    assert max(first) < install and re.search(r"\bfinish 28\b", run).start() < install and run.index(". ./phases.sh") > max(first)
    assert run.index("ENV REFUSED") < min(first) and run.index("PIN REFUSED") < min(first)


def test_the_driver_registers_every_code_the_runner_returns():
    run = _read("bench", "mrp", "mrp_run.sh")
    finish = {int(c) for c in re.findall(r"\bfinish (\d+)", run)} - {0, 13, 14, 17, 18}
    drive = _read("bench", "mrp", "mrp_drive.sh")
    call = re.search(r'^drive_finish "\$RUN_DIR/tc1" "\$NONCE" TC1 "([0-9 ]+)"$', drive, re.M)
    assert call and {int(c) for c in call.group(1).split()} == finish == {9, 10, 12, 15, 16, 22, 25, 28, 41, 130}
    header = run[:run.index("set -uo pipefail")]
    for c in (15, 18, 16, 13, 41, 28, 9, 22, 25, 10, 12, 130):
        assert re.search(rf"^#\s+{c}\s", header, re.M), f"rc {c} is not documented in the runner's header"


@pytest.mark.parametrize("tc1_rc,box_rc,want", [(26, 41, 41), (26, 16, 16), (26, 28, 28), (26, 22, 22), (26, 25, 25),
                                                (26, 10, 10), (26, 33, 26), (26, 19, 26), (25, None, 25), (0, None, 0),
                                                (24, None, 24), (9, None, 9), (13, None, 13)])
def test_the_driver_rereads_only_a_26(tmp_path, tc1_rc, box_rc, want):
    repo = tmp_path / "repo"
    for d in ("mrp", "tc1", "common"):
        (repo / "bench" / d).mkdir(parents=True)
    shutil.copy(MRP / "mrp_drive.sh", repo / "bench" / "mrp" / "mrp_drive.sh")
    shutil.copy(REPO / "bench" / "common" / "drive_tail.sh", repo / "bench" / "common" / "drive_tail.sh")
    (repo / "bench" / "tc1" / "tc1_drive.sh").write_text(f"exit {tc1_rc}\n")
    run = tmp_path / "run"
    (run / "tc1").mkdir(parents=True)
    (run / "tc1" / "TC1_RUN_NONCE").write_text("n0nce\n")
    if box_rc is not None:
        (run / "tc1" / "TC1_EXIT_CODE.n0nce").write_text(f"{box_rc}\n")
    r = subprocess.run([BASH, str(repo / "bench" / "mrp" / "mrp_drive.sh")], capture_output=True, text=True, timeout=60,
                       env={"PATH": os.environ.get("PATH", ""), "E4B_RENT_RUN_DIR": str(run), "HF_TOKEN_FILE": "/dev/null"})
    assert r.returncode == want, (r.returncode, r.stderr)


@pytest.mark.parametrize("token_file", [None, "", "/root/.config/hf/token"])
def test_the_driver_refuses_unless_no_token_is_staged(tmp_path, token_file):
    repo = tmp_path / "repo"
    for d in ("mrp", "tc1", "common"):
        (repo / "bench" / d).mkdir(parents=True)
    shutil.copy(MRP / "mrp_drive.sh", repo / "bench" / "mrp" / "mrp_drive.sh")
    (repo / "bench" / "tc1" / "tc1_drive.sh").write_text('touch "$0.ran"; exit 0\n')
    env = {"PATH": os.environ.get("PATH", ""), "E4B_RENT_RUN_DIR": str(tmp_path)}
    if token_file is not None:
        env["HF_TOKEN_FILE"] = token_file
    r = subprocess.run([BASH, str(repo / "bench" / "mrp" / "mrp_drive.sh")], capture_output=True, text=True, timeout=60,
                       env=env)
    assert r.returncode == 78 and "HF_TOKEN_FILE" in r.stderr and not (repo / "bench" / "tc1" / "tc1_drive.sh.ran").exists()


def _ram_fn():
    m = re.search(r"^host_ram_gib\(\)\{.*?^\}$", _read("bench", "mrp", "mrp_run.sh"), re.M | re.S)
    assert m, "the runner's host_ram_gib is gone"
    return m.group(0)


@pytest.mark.parametrize("memtotal_kb,v2,v1,want", [
    (64 << 20, None, None, 64), (64 << 20, "max", None, 64), (64 << 20, str(40 << 30), None, 40),
    (64 << 20, None, "9223372036854771712", 64), (64 << 20, None, str(47 << 30), 47), (50_000_000, None, None, 47),
    (None, None, None, 0)])
def test_the_ram_floor_reads_the_smaller_of_memtotal_and_the_cgroup_limit(tmp_path, memtotal_kb, v2, v1, want):
    mi, f2, f1 = tmp_path / "meminfo", tmp_path / "memory.max", tmp_path / "limit_in_bytes"
    mi.write_text(f"MemFree: 1 kB\nMemTotal: {memtotal_kb} kB\n" if memtotal_kb else "MemFree: 1 kB\n")
    for f, v in ((f2, v2), (f1, v1)):
        if v is not None:
            f.write_text(v + "\n")
    r = subprocess.run([BASH, "-c", _ram_fn() + f'\nhost_ram_gib "{mi}" "{f2}" "{f1}"'], capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == 0 and r.stdout.strip() == str(want), (r.stdout, r.stderr)


def test_the_kit_names_no_home_path_address_or_exploratory_run():
    for f in ("mrp_run.sh", "mrp_box.py", "mrp_reduce.py", "mrp_drive.sh", "mrp_manifest_template.json"):
        text = (MRP / f).read_text()
        assert not re.search(r"/Users/|/home/\w|\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|scratchpad|claude-\d", text), f


def test_the_stand_in_kernel_takes_the_shipped_kernels_arguments():
    import nf4_grouped
    import torch
    real = nf4_grouped.gemm_4bit_grouped
    _REAL_GEMM[:] = [real]
    sig = inspect.signature(real)
    assert list(sig.parameters)[:5] == ["a_cat", "B", "absmax", "sizes", "expert_ids"] and "gather_div" in sig.parameters
    g = torch.Generator().manual_seed(0)
    E, N, K = 3, 64, 128
    B = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, generator=g)
    am = torch.rand(E, N, K // 64, generator=g) + 0.5
    x = torch.randn(5, K, generator=g).to(torch.bfloat16)
    y = _cpu_gemm(x, B, am, [2, 3], [2, 0])
    ref = torch.cat([x[:2].float() @ nf4_grouped.dequant_ref(B[2], am[2], N, K).float().t(),
                     x[2:].float() @ nf4_grouped.dequant_ref(B[0], am[0], N, K).float().t()]).to(torch.bfloat16)
    assert y.shape == (5, N) and torch.equal(y, ref)
    try:
        _cpu_gemm(x, B, am, [2, 3], [2, 0], no_such_argument=1)
        raise AssertionError("the stand-in took an argument the shipped kernel does not")
    except TypeError:
        pass


# --------------------------------------------------------------------------------------------------------------------
# (3) every exit code of mrp_run.sh, rehearsed
# --------------------------------------------------------------------------------------------------------------------

FLOORS = {
    # name: (code, the sandbox's knobs, a phrase of the summary)
    "two cards": (15, {"MRP_SMOKE_GPUS": r"NVIDIA GeForce RTX 5090, 575.57.08\nNVIDIA GeForce RTX 5090, 575.57.08\n"},
                  "refused: card"),
    "an RTX 4090": (15, {"MRP_SMOKE_GPUS": r"NVIDIA GeForce RTX 4090, 575.57.08\n"}, "refused: card"),
    "compute capability 8.9": (15, {"MRP_SMOKE_CC": "8.9"}, "refused: card"),
    "no nvidia-smi answer": (15, {"MRP_SMOKE_NO_SMI": "1"}, "refused: card"),
    "CUDA sees two cards": (15, {"MRP_SMOKE_TORCH_COUNT": "2"}, "card as CUDA sees it"),
    "driver 565": (18, {"MRP_SMOKE_GPUS": r"NVIDIA GeForce RTX 5090, 565.57.01\n"}, "driver 565.57.01 < 570"),
    "CUDA unavailable": (18, {"MRP_SMOKE_CUDA": "none"}, "BOX_REFUSED cuda=unusable"),
    "CUDA fails to initialise": (18, {"MRP_SMOKE_CUDA": "raise"}, "BOX_REFUSED cuda=unusable"),
    "47 GiB of RAM": (16, {"mem_kb": 47 << 20}, "47 GiB host RAM < 48 GiB"),
    "a 40 GiB cgroup on a 64 GiB host": (16, {"cgroup": 40 << 30}, "40 GiB host RAM < 48 GiB"),
    "119 GB of disk": (13, {"MRP_SMOKE_FREE_GB": "119"}, "119 GB free on /root < 120 GB"),
    # 121 GB is 112.7 GiB: the registered floor is GB, so it passes the disk floor and stops at the guard fit
    "121 GB of disk, no time": (41, {"MRP_SMOKE_FREE_GB": "121", "deadline_in": 60}, "REFUSED: needs"),
    "an RTX 5090 D": (15, {"MRP_SMOKE_GPUS": r"NVIDIA GeForce RTX 5090 D, 575.57.08\n"}, "refused: card"),
    "CUDA names an RTX 5090 D": (15, {"MRP_SMOKE_TORCH_NAME": "NVIDIA GeForce RTX 5090 D"}, "card as CUDA sees it"),
    "5,399 s left": (41, {"deadline_in": 5399}, "needs 5400s (fit 3600s x 150%)"),
    "torch 2.9.0": (28, {"MRP_SMOKE_TORCH": "2.9.0+cu128"}, "refused: torch"),
    "no torch": (28, {"MRP_SMOKE_TORCH": "missing"}, "torch does not import"),
    # the order: the first refusal in the registration's order wins
    "a 4090 under the RAM floor": (15, {"MRP_SMOKE_GPUS": r"NVIDIA GeForce RTX 4090, 575.57.08\n", "mem_kb": 8 << 20},
                                   "refused: card"),
    "driver 565 under the RAM floor": (18, {"MRP_SMOKE_GPUS": r"NVIDIA GeForce RTX 5090, 565.57.01\n",
                                            "mem_kb": 8 << 20}, "driver"),
    "RAM and disk short": (16, {"mem_kb": 8 << 20, "MRP_SMOKE_FREE_GB": "10"}, "host RAM"),
    "disk short, no time": (13, {"MRP_SMOKE_FREE_GB": "10", "deadline_in": 60}, "free on /root"),
    "no time, torch off": (41, {"deadline_in": 60, "MRP_SMOKE_TORCH": "2.9.0+cu128"}, "REFUSED: needs"),
}


def _run_with(tmp_path, knobs, snap=None):
    knobs = dict(knobs)
    kw = {k: knobs.pop(k) for k in ("mem_kb", "cgroup") if k in knobs}
    deadline_in = knobs.pop("deadline_in", None)
    unset = knobs.pop("unset", ())
    w, runner, env = _stage(tmp_path, snap=snap, **kw, **knobs)
    if deadline_in is not None:
        env["TC1_DEADLINE_EPOCH"] = str(int(time.time()) + deadline_in)
    for k in unset:
        env.pop(k, None)
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=1200)
    return types.SimpleNamespace(root=tmp_path, w=w, rc=done.returncode, calls=_calls(tmp_path), env=env)


@pytest.mark.parametrize("name", list(FLOORS))
def test_a_host_refusal_comes_before_anything_is_installed(tmp_path, name):
    code, knobs, phrase = FLOORS[name]
    run = _run_with(tmp_path, knobs)
    summary = _exit_files(run, code)
    assert phrase in summary, summary
    assert not _installed(run) and not (run.w / "verdict.json").exists() and (run.w / "REFUSAL").exists()


REFUSALS_9 = {
    "GNF4_SHA is not the pin": {"GNF4_SHA": "0" * 40},
    "E4B_SHA is not a commit": {"E4B_SHA": "main"},
    "an E4B lever": {"E4B_DRAM_STAGING": "1"},
    "a GNF4 lever": {"GNF4_GEMV_BW": "1"},
    "an NF4_QLORA lever": {"NF4_QLORA_DEBUG": "1"},
    "TRITON_INTERPRET": {"TRITON_INTERPRET": "1"},
}


@pytest.mark.parametrize("name", list(REFUSALS_9))
def test_a_pin_or_a_lever_refuses_with_9_before_anything_runs(tmp_path, name):
    run = _run_with(tmp_path, REFUSALS_9[name])
    summary = _exit_files(run, 9)
    assert ("PIN REFUSED" in summary or "ENV REFUSED" in summary) and not run.calls, summary


def test_a_missing_staged_file_refuses_with_9(tmp_path):
    w, runner, env = _stage(tmp_path)
    (w / "host_facts.py").unlink()
    with open(w / "outer.log", "w") as outer:
        rc = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                            stderr=subprocess.STDOUT, timeout=120).returncode
    run = types.SimpleNamespace(root=tmp_path, w=w, rc=rc, calls=_calls(tmp_path), env=env)
    assert "STAGE MISSING: host_facts.py" in _exit_files(run, 9) and not run.calls


AFTER_THE_INSTALL = {
    # name: (code, knobs, phrase)
    "the install fails": (9, {"MRP_SMOKE_FAIL": "pip"}, "PIP FAIL"),
    "torch moved in the install": (28, {"MRP_SMOKE_TORCH_AFTER": "2.9.0+cu128"}, "TORCH PIN FAIL after the install"),
    "the tripwire (bitsandbytes 0.49.0)": (9, {"MRP_SMOKE_FAIL": "tripwire"}, "TRIPWIRE FAIL"),
    "the reducer's self-test": (22, {"MRP_SMOKE_FAIL": "reduce_selftest"}, "REDUCER SELF-TEST FAILED"),
    "the premise's checkout": (9, {"MRP_SMOKE_FAIL": "clone"}, "CLONE FAIL"),
    "the premise skips one": (25, {"MRP_SMOKE_FAIL": "premise_skip"}, "premise failed"),
    "the premise fails one": (25, {"MRP_SMOKE_FAIL": "premise_fail"}, "premise failed rc=1"),
    "the fetch": (10, {"MRP_SMOKE_FAIL": "fetch"}, "FETCH FAILED"),
    "the fetch's revision": (10, {"MRP_SMOKE_FAIL": "revision"}, "is not revision"),
}


@pytest.mark.parametrize("name", list(AFTER_THE_INSTALL))
def test_an_exit_after_the_install(tmp_path, tiny, name):
    code, knobs, phrase = AFTER_THE_INSTALL[name]
    run = _run_with(tmp_path, knobs, snap=tiny)
    summary = _exit_files(run, code)
    assert phrase in summary, summary
    assert _installed(run) and not (run.w / "verdict.json").exists()
    assert not (tmp_path / "mrp-e4bsrc").exists() and not (tmp_path / "mrp-arena").exists()


def test_the_bake_failing_is_12_and_leaves_no_arena(tmp_path, tiny):
    run = _run_with(tmp_path, {"MRP_SMOKE_FAIL": "bake"}, snap=tiny)
    assert "BAKE FAIL" in _exit_files(run, 12) and not (tmp_path / "mrp-arena").exists()
    assert "premise ok (58 passed, none skipped)" in (run.w / "summary.txt").read_text()
    assert json.loads((run.w / "premise.json").read_text()) == {"passed": 58, "skipped": 0, "rc": 0, "required": 58,
                                                                 "tests": " ".join(f"tests/{f}" for f in PREMISE_FILES)}


def test_the_reducer_failing_on_the_records_is_22(tmp_path, tiny, box):
    run = _run_with(tmp_path, {"MRP_SMOKE_FAIL": "reduce", "MRP_SMOKE_REPLAY": str(box.w)}, snap=tiny)
    assert "REDUCER FAILED" in _exit_files(run, 22) and (run.w / "timed.json").exists()


def test_an_interrupted_box_finishes_130(tmp_path, tiny):
    w, runner, env = _stage(tmp_path, snap=tiny, MRP_SMOKE_FAIL="hang")
    with open(w / "outer.log", "w") as outer:
        p = subprocess.Popen([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                             stderr=subprocess.STDOUT, start_new_session=True)
        try:
            end = time.time() + 900
            while time.time() < end and not any("snapshot_download" in " ".join(c["argv"]) for c in _calls(tmp_path)):
                assert p.poll() is None, _evidence(w)
                time.sleep(0.5)
            time.sleep(2)
            os.killpg(p.pid, signal.SIGTERM)
            rc = p.wait(timeout=120)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
    run = types.SimpleNamespace(root=tmp_path, w=w, rc=rc, calls=_calls(tmp_path), env=env)
    _exit_files(run, 130)


# --------------------------------------------------------------------------------------------------------------------
# (1) the CPU rehearsal: the real box script and the real reducer, end to end
# --------------------------------------------------------------------------------------------------------------------

def _json(box, name):
    return json.loads((box.w / name).read_text())


def test_the_rehearsal_finishes_as_a_finished_box_does(box):
    summary = _exit_files(box, 0)
    for line in ("CARD visible=1 name=NVIDIA GeForce RTX 5090 cc=12.0 driver=575.57.08", "GUARD_FIT fit=3600s need=5400s",
                 "mrp tripwire OK", "mrp_reduce self-test OK", "premise ok (58 passed, none skipped)",
                 f"FETCH {QWEN}@{QWEN_REV}", "bake rc=0", "box rc=0", "MRP_DONE", "MRP_VERDICT "):
        assert line in summary, (line, summary)
    for f in ("versions.json", "setup.json", "placement.json", "validation.json", "timed.json", "profile.json",
              "host.json", "premise.json", "verdict.json", "phases.jsonl", "forensics.txt", "host_facts.json"):
        assert (box.w / f).exists(), f
    # every large file outside the run directory, and gone at the end
    assert not list(box.w.rglob("*.safetensors")) and not list(box.w.rglob("*.nf4")) and not list(box.w.rglob("mrp_trace_*"))
    assert not (box.root / "mrp-arena").exists() and not (box.root / "mrp-e4bsrc").exists()
    phases = [json.loads(line) for line in (box.w / "phases.jsonl").read_text().splitlines()]
    assert [p["phase"] for p in phases if p["event"] == "start"] == ["install", "premise", "fetch", "bake", "box",
                                                                    "reduce"]


def test_the_rehearsal_ran_every_python_the_script_names(box):
    kinds = []
    for c in box.calls:
        a = c["argv"]
        kinds.append(a[0] if a[0].endswith(".py") else " ".join(a[:3]) if a[0] == "-m" else
                     ("fetch" if "snapshot_download" in a[1] else "bake") if a[0] == "-c" else "heredoc")
    assert kinds == ["heredoc", "host_facts.py", "-m pip install", "heredoc", "heredoc", "mrp_reduce.py",
                     "-m pytest tests/test_dram_staging.py", "fetch", "bake", "mrp_box.py", "host_facts.py",
                     "mrp_reduce.py"], kinds
    box_call = next(c for c in box.calls if c["argv"][0] == "mrp_box.py")
    assert box_call["argv"] == ["mrp_box.py", "--model", str(box.env["MRP_SMOKE_SNAP"]), "--arena",
                                f"{box.root}/mrp-arena/qwen3.nf4", "--revision", QWEN_REV, "--outdir", str(box.w)]
    assert not any(a in ("--device", "--smoke") for c in box.calls for a in c["argv"]), "the script passes a rehearsal flag"


def test_the_rehearsal_is_never_a_reading(box):
    v = _json(box, "verdict.json")
    assert v["verdict"] == "VOID"
    why = " | ".join(v["reasons"])
    assert "h_gu_p is not on the card" in why and "smoke True" in why and "off-pin: torch" in why, why


def test_the_rehearsal_placement_is_the_registered_draw(box):
    setup, box_mod = _json(box, "setup.json"), _mod("mrp_box")
    pl = setup["placement"]
    assert pl["enabled"] == pl["targets"] == LAYERS and len(pl["tiers"]) == LAYERS and setup["binding4_box"] is True
    assert all(t["hot"] == 96 and t["dram"] == 32 and t["cover"] and t["hot_is_draw"] and t["d_gu_p"] == "cpu"
               and not t["gptoss"] and not t["amort"] and not t["prefetch"] and t["nvme"] == 0 and t["gpu_only"]
               and t["layer"] == i for i, t in enumerate(pl["tiers"]))
    assert pl["manifest_sha256"] == hashlib.sha256((box.w / "placement.json").read_bytes()).hexdigest()
    hot, manifest = box_mod.draw_placement()
    assert json.loads((box.w / "placement.json").read_text()) == manifest
    # every layer against the registration's draw, re-derived here from its own words (section 4), not the box's code
    rng = random.Random(12192026)
    want = [set(rng.sample(range(128), 96)) for _ in range(48)]
    assert [set(h) for h in hot] == want
    assert sorted(map(tuple, manifest["tiers"]["vram"])) == sorted((ly, e) for ly, h in enumerate(want) for e in h)
    assert setup["load"]["arena_index_sha256"] and setup["load"]["top_k"] == TOP_K
    assert {c: p["tokens"] for c, p in setup["prompts"].items()} == {c: v["tokens"] for c, v in box_mod.SMOKE_CASES.items()}
    assert setup["prompts"]["A"]["ids_sha256"] != setup["prompts"]["B"]["ids_sha256"]
    assert setup["env"] == {"HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false",
                            "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTORCH_CUDA_ALLOC_CONF": None,
                            "OMP_NUM_THREADS": None, "MKL_NUM_THREADS": None}


def test_the_rehearsal_passes_every_binding_and_counter_term(box):
    """The reducer's own terms on what the real box script wrote: section 4 fails only for the rehearsal's device,
    lengths and pins; every request's section-5 binding checks and staging counters hold."""
    red = _mod("mrp_reduce")
    recs = red._load(str(box.w))
    b4 = red.binding4_reasons(recs["setup"])
    assert b4 and all(("h_gu_p" in r or "smoke" in r or "cases" in r or "prompt has" in r) for r in b4), b4
    assert red.validation_reasons(recs["validation"]) == []
    assert red.timed_reasons(recs["timed"], red.val_index(recs["validation"])) == ([], [])
    assert all(red.binding5(q) == [] for q in recs["profile"]["requests"])
    assert recs["validation"]["error"] is None and recs["timed"]["error"] is None and recs["profile"]["error"] is None


def test_the_rehearsal_ran_the_registered_order(box):
    red = _mod("mrp_reduce")
    val, tim = _json(box, "validation.json"), _json(box, "timed.json")
    assert [(q["case"], q["block"], q["arm"]) for q in val["requests"]] == red.VAL_ORDER
    assert len(tim["requests"]) == 360
    for c in red.CASE_ORDER:
        rows = [(q["round"], q["block"], q["position"], q["arm"]) for q in tim["requests"] if q["case"] == c]
        assert rows == red.schedule(), c
        _schedule_properties(rows)
    assert [q["case"] for q in tim["requests"]] == [c for c in red.CASE_ORDER for _ in range(72)]
    assert all(q["d0_first"] == (red.block_order(q["round"])[0] == "D0") for q in tim["requests"])


def test_the_rehearsal_staged_what_the_routing_says(box):
    """Per request the staging counters equal the calls its arm's own validation routing implies; stock never stages;
    every staged request ran with a stage that was allocated at its enable."""
    red = _mod("mrp_reduce")
    val, tim = _json(box, "validation.json"), _json(box, "timed.json")
    V = red.val_index(val)
    box_mod = _mod("mrp_box")
    for q in val["requests"]:
        calls, vcalls = red.calls_of(q, box_mod.SMOKE_CASES[q["case"]]["chunks"])
        s = q["staging"]
        n_chunks = len(box_mod.SMOKE_CASES[q["case"]]["chunks"])
        assert len(q["routing"]["forwards"]) == n_chunks + 3 and len(q["routing"]["both_tiers"]) == n_chunks
        pre = [f for f in q["routing"]["forwards"] if f["phase"] == "prefill"]
        assert q["routing"]["both_tiers"] == [all(0 < d < r for r, d in zip(f["rows"], f["dram"])) for f in pre]
        assert calls == sum(1 for f in pre for d in f["dram"] if d)    # a call routed only to VRAM stages nothing
        assert q["before"]["hooks"] == LAYERS                          # the routing pre-hooks, one per expert module
        if q["arm"] == "stock":
            assert s["stages"] == 0 and s["staged"] == s["gathered"] == 0
        else:
            assert s["staged"] == s["gathered"] == vcalls > calls > 0 and s["copies"] == 4 * vcalls
            assert s["early"] == (vcalls if q["arm"] == "early" else 0) and sum(s["skipped"].values()) == 0
            assert q["switch"]["enable"]["device_bytes"] == q["switch"]["enable"]["host_bytes"] > 0
    assert all(q["before"]["hooks"] == 0 for q in tim["requests"])  # the pre-hooks came off before the timed rounds
    for q in tim["requests"]:
        if q["arm"] == "stock":
            continue
        calls, _ = red.calls_of(V[(q["case"], q["block"], q["arm"])], box_mod.SMOKE_CASES[q["case"]]["chunks"])
        assert q["staging"]["staged"] == q["staging"]["gathered"] == calls and q["before"]["allocated"] == 1


def test_the_rehearsal_gives_the_stock_routes_bits_in_every_arm(box):
    """P1 read on the rehearsal's own records: the staged routes' validations and timed requests are the stock route's
    bits (the stand-in kernel reads every byte it is handed), and the dispatch diet's are too (P1d)."""
    red = _mod("mrp_reduce")
    val, tim = _json(box, "validation.json"), _json(box, "timed.json")
    V = red.val_index(val)
    assert red.p1(V, tim)["verdict"] == "HELD"
    assert red.p1d(V)["identical"] is True
    assert len({V[(c, b, a)]["routing"]["sha256"] for c in ("A",) for b in red.BLOCKS for a in red.ARMS}) == 1
    assert V[("A", "D0", "stock")]["routing"]["sha256"] != V[("B", "D0", "stock")]["routing"]["sha256"]
    tampered = copy.deepcopy(tim)
    next(q for q in tampered["requests"] if q["arm"] == "early")["logits_sha256"] = "0" * 64
    assert red.p1(V, tampered)["verdict"] == "FALSIFIED"


def test_the_rehearsal_reads_its_questions(box):
    """The gates run on the rehearsal's walls (a CPU's: their verdicts mean nothing); P3 reads UNTESTED, a CPU has no
    allocator peaks."""
    red = _mod("mrp_reduce")
    tim = _json(box, "timed.json")
    W = red.walls(tim)
    assert all(red._walls_ok(W[(c, b, a)]) for c in red.CASE_ORDER for b in red.BLOCKS for a in red.ARMS)
    for block, num, den, band, bar in (("D0", "serial", "early", red.Q1_BAND, red.Q1_BAR),
                                       ("D1", "stock", "serial", red.Q2_BAND, red.Q2_BAR)):
        g = red.q_gate(W, block, num, den, band, bar)
        assert g["verdict"] in ("LICENSED", "NO_GAIN", "SLOWER", "UNTESTED") and all(v > 0 for v in g["R"].values())
    assert red.p3(tim)["verdict"] == "UNTESTED" and all(q["peak_allocated"] is None for q in tim["requests"])
    rep = _json(box, "verdict.json")["reporting"]
    assert set(rep["walls"]) == {f"{c}/{b}" for c in red.CASE_ORDER for b in red.BLOCKS}
    V = red.val_index(_json(box, "validation.json"))
    assert 0.15 < rep["routing"]["A/D0"]["dram_share"] < 0.4
    for c in red.CASE_ORDER:
        for b in red.BLOCKS:
            assert rep["routing"][f"{c}/{b}"]["both_tiers_every_chunk"] == all(
                all(V[(c, b, a)]["routing"]["both_tiers"]) for a in red.ARMS)


def test_the_rehearsal_profiled_pass(box):
    prof = _json(box, "profile.json")
    tim = _json(box, "timed.json")
    assert prof["activity"] == "cpu" and prof["error"] is None and [q["arm"] for q in prof["requests"]] == list(
        ("stock", "serial", "early"))
    a_calls = next(q for q in tim["requests"] if q["case"] == "A" and q["block"] == "D0" and q["arm"] == "serial")
    for q in prof["requests"]:
        assert q["error"] is None and q["case"] == "A" and q["block"] == "D0" and isinstance(q["trace"], dict)
        assert "error" not in q["trace"] and q["trace"]["h2d"] == []           # a CPU's trace holds no Memcpy
        want = 0 if q["arm"] == "stock" else a_calls["staging"]["gathered"]
        assert len(q["gather_ns"]) == want and all(x > 0 for x in q["gather_ns"])
        assert q["staging"]["gathered"] == want and q["before"]["hooks"] == 0


def test_the_rehearsal_host_record(box):
    host = _json(box, "host.json")
    assert isinstance(host["torch_threads"], int) and host["os_cpu_count"] and host["nvidia_smi"]["rc"] == 0
    assert host["cpu_loop_mops"] is None or host["cpu_loop_mops"] > 0
    if os.path.exists("/proc/self/status"):
        assert all(isinstance(host[k]["RssAnon"], int) and host[k]["RssAnon"] > 0 for k in ("status_after_load",
                                                                                           "status_end"))
        assert host["memory"]["mem_total"] > 0
