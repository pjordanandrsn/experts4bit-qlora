# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RLG's box kit, rehearsed on a CPU before its one paid run (bench/rlg/, RLG-PREREG.md, #2211).

The rehearsal runs ``bench/rlg/rlg_run.sh`` ITSELF in a sandbox: the files the manifest template stages plus the driver's own
``tp4_alpaca.py``, copied flat as ``tc1_drive.sh`` copies them, started with the environment ``tc1_drive.sh`` passes and nothing
else. The script's ``python rlg_measure.py ...`` processes are real separate processes running the real ``main()``: its parser,
``build_fixture``, ``_environment`` (which turns on ``E4B_TRAIN_DETERMINISTIC=1`` as the box does), ``_load``, ``prepare``, the
``Instrument`` (the lock on every ``mlp.gate``, the binding counters), the training step, the local replay, the swaps and the
receipts; then the real ``rlg_reduce.py``, twice, as the script calls it. Under them run the SHIPPED ``ExpertsLoRA.forward``,
the vendored ``Experts4bit``, ``enable_fast_train`` and fast.py's ``fused_experts_train_forward``, gradient checkpointing (Hugging
Face's, and e4b's reentrant one under the fused path), inside transformers' own ``Qwen3MoeForCausalLM`` (a tiny configuration
with the real model's layer, expert and top-k counts: 48, 128, 8), so the router, the MoE block and the decoder stack are the
code the hooks are written against.

One full rehearsal of the correct kit: the gate holds and no swap runs. A failing rehearsal replays its receipts with arm F's
two draws beyond the bar at one layer: the reducer sends the box to the swaps, whose receipts are made from the finished
rehearsal's (96 real swap steps of the 48-layer model take over ten minutes on a CPU), and the localisation names that layer.
``stage_swaps`` itself runs for real in this process on a four-layer model, correct and with the LoRA scaling applied twice at
one layer of the fused path, which only that site's own statistics flag. Short rehearsals walk the script's other exits: a box
under the disk floor, a grouped-nf4-gemm pin that is not the registered one, a tripwire refusal, the fetch, the dataset (its
builder failing, and its hash not the registered one), R0 failing, R1 failing, and a later process failing (the finished
rehearsal's receipts replayed for the processes that live). Amendment 1's download (HTG Amendment 13's, #2191) is walked too:
the decoder check passing and, on the image's old Brotli, failing; a fetch that fails once and is retried; three failed
attempts; and the script unchanged outside the download.

Stood in for, because a CPU has none of them (each stand-in checks its caller against the real signature it replaces):

- ``load_moe_4bit_streaming``: builds that tiny model and puts each layer's experts in an ``Experts4bit.from_float`` NF4 base
  under an ``ExpertsLoRA`` with adapters in the load dtype, as ``loader.py`` lines 1878-1882 do on a resident load. Its routers
  score every fifth expert (the others' rows are zero), as tests/test_htg_measure_smoke.py's do, so a layer routes to about 26
  experts and the per-expert reference loop runs in seconds; the unrouted experts exercise the zero-gradient check.
- grouped-nf4-gemm's ``nf4_qlora.fused_grouped_lora``: tests/test_rlg_stage0.py's stand-in (bitsandbytes' NF4 dequantize to fp32,
  an fp32 GEMM, grouped-nf4-gemm's own ``_lora_delta_grouped_loop``).
- ``AutoTokenizer.from_pretrained``: a word-hashing tokenizer with an eos id.
- ``tp4_alpaca.py``'s download: a stand-in ``ds_alpaca.json`` of Alpaca-shaped rows. The registered sha256 of the real file is
  replaced by the stand-in's in the staged copies of the box script and the reducer (one occurrence each, asserted), and
  nowhere else.
- ``.to("cuda")``, ``torch.cuda.*``; on the box's side of the script: ``pip``, the model fetch, ``nvidia-smi``, ``lscpu``, GNU
  ``df``. The tripwire's own Python runs, with CUDA, the installed commits and the box's pinned versions answered for. The
  fetch's own retry loop runs, around the ``snapshot_download`` stand-in, with ``time.sleep`` recorded instead of slept.
- for Amendment 1's decoder check: ``brotli`` and ``httpx2``, ported from HTG Amendment 13's rehearsal (#2191). The ``httpx2``
  stand-in decodes ``br`` with the call httpx2 2.18.1's ``BrotliDecoder.decode`` makes (``process(data,
  output_buffer_limit=...)``); the ``brotli`` stand-in takes that argument as brotli 1.2 does, or refuses it as the image's older
  Brotli does (``RLG_SMOKE_FAIL=brotli``). Against the real libraries the check is HTG's, proven there (#2191).

Amendment 4's families (OLMoE, Mixtral, Qwen3.6) are rehearsed the same way from a staged ``rlg_family.env``: the fetch
stand-in writes the family's pinned ``config.json`` (tests/fixtures/topology_controls/) into the snapshot, and the loader
stand-in builds transformers' own class for it (``OlmoeForCausalLM``, ``MixtralForCausalLM``, Qwen3.6's text tower
``Qwen3_5MoeForCausalLM`` with its 30 Gated DeltaNet layers and its shared experts) with the real layer, expert and top-k
counts at tiny widths, every expert routable, and returns the checkpoint's own config beside it, as the loader does.

Not reached from here: the real loader, checkpoint and kernel, CUDA and its run-to-run behaviour (a CPU repeats itself, so P2
holds here by construction), the 40-minute bound on a process, ``tc1_drive.sh`` itself. The rehearsal needs bitsandbytes 0.50.2
and a transformers whose Qwen3-MoE router and block hold the lines the tripwire reads (the box pins 5.18.0).

This file is also the sandbox's ``python``: ``python test_rlg_measure_smoke.py --box-python <arguments>``.
"""
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import time
import types
import zlib
from pathlib import Path

import pytest
import rlg_registered as reg

if __name__ == "__main__":
    torch = None                               # the sandbox's python imports it for the calls that need it
else:
    torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
RLG = REPO / "bench" / "rlg"
if __name__ == "__main__":                     # the sandbox's python starts in the run directory, not in the checkout
    sys.path.insert(0, str(REPO))
    if os.environ.get("RLG_SMOKE_PKG"):        # the box's package, with the registered fused forward, ahead of the repo
        sys.path.insert(0, os.environ["RLG_SMOKE_PKG"])

LAYERS, EXPERTS, TOP_K = 48, 128, 8            # Qwen3-30B-A3B's counts, which the reducer requires
HIDDEN, INTER, HEADS, KV_HEADS, VOCAB = 64, 64, 2, 1, 512   # tiny; NF4's blocksize of 64 divides both widths
ROUTED_EVERY = 5                               # the snapshot's routers score every fifth expert
SNAPSHOT_SEED = int(os.environ.get("RLG_SMOKE_SNAPSHOT_SEED", "20261216"))   # the stand-in's weights; another seed
# re-draws them (Amendment 4's envelope census on tiny OLMoE used five)
MUTANT_LAYER = 7                               # the failing rehearsal's layer
BOX_PINS = {"transformers": "5.18.0", "bitsandbytes": "0.50.2"}
E4B_SHA, RUN_NONCE = "e4b0" * 10, "5m0ke" * 8
REGISTERED_DS = "5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb"
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
GNF4_PIN = "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"
BASH = shutil.which("bash") or "/bin/bash"
MAIN_TAGS = ["capture_R0", "step_R_A_1", "step_C_A_1", "step_F_A_1", "step_R_A_2", "step_C_A_2", "step_F_A_2", "step_R_B_1",
             "step_C_B_1", "step_F_B_1", "step_FS_A_1"]


# --------------------------------------------------------------------------- #
# the stand-in dataset and tokenizer
# --------------------------------------------------------------------------- #

def _stand_in_ds() -> bytes:
    """Alpaca-shaped rows, deterministic: what the smoke test's tp4_alpaca.py writes in place of the real build."""
    words = ("route", "expert", "token", "lock", "layer", "gate", "sum", "grad", "set", "score", "the", "a", "of")
    rows = []
    for i in range(120):
        pick = [words[(i * 7 + j * 3) % len(words)] for j in range(12 + i % 9)]
        rows.append({"instruction": f"Explain item {i}: " + " ".join(pick[:6]),
                     "input": "" if i % 3 else " ".join(pick[3:9]), "output": " ".join(pick) + f" ({i})"})
    ds = {"source": {"repo_id": "a stand-in"}, "seed": 3407, "n_train": len(rows), "n_eval": 0, "train": rows, "eval": []}
    return json.dumps(ds, sort_keys=True, separators=(",", ":")).encode()


STAND_IN_DS_SHA = hashlib.sha256(_stand_in_ds()).hexdigest()


class _Tokenizer:
    """``AutoTokenizer``'s call as build_fixture uses it: ``tok(text, add_special_tokens=False).input_ids``, ``eos_token_id``."""
    eos_token_id = 2

    def __init__(self, path):
        self.name_or_path = str(path)

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False, "the fixture tokenizes with no special tokens added"
        ids = [3 + int(hashlib.sha256(w.encode()).hexdigest()[:6], 16) % (VOCAB - 3) for w in text.split()]
        return types.SimpleNamespace(input_ids=ids)


# --------------------------------------------------------------------------- #
# the loader and the kernel
# --------------------------------------------------------------------------- #

_REAL = {}


def _real(module_name, attr):
    """The shipped object a stand-in replaces, read before anything is patched."""
    return getattr(importlib.import_module(module_name), attr)


def _stage0():
    spec = importlib.util.spec_from_file_location("rlg_stage0_for_smoke", REPO / "tests" / "test_rlg_stage0.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_load_moe_4bit_streaming(*args, **kwargs):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from experts4bit_qlora import Experts4bit
    from experts4bit_qlora.lora import ExpertsLoRA
    bound = inspect.signature(_REAL["load_moe_4bit_streaming"]).bind(*args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    assert Path(a["model_id"]).is_dir(), f"no snapshot at {a['model_id']!r}"
    assert a["device"] == "cuda" and a["quant_type"] == "nf4" and a["dtype"] == torch.bfloat16
    assert (a["r"], a["alpha"]) == (8, 16)
    assert not a["offload"] and a["arena"] is None and not a["arena_train"], "RLG's load is the resident one"
    rng = torch.get_rng_state()                # the snapshot's bytes are not a draw from the caller's generator
    torch.manual_seed(SNAPSHOT_SEED)
    family = (Path(a["model_id"]) / "config.json").is_file()   # Amendment 4: a family's snapshot holds its pinned config
    if family:
        cfg, model, returned = _tiny_family_model(Path(a["model_id"]), a["dtype"])
    else:
        cfg = Qwen3MoeConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER, moe_intermediate_size=INTER,
                             num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS,
                             max_position_embeddings=512, num_experts=EXPERTS, num_experts_per_tok=TOP_K,
                             decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True, output_router_logits=False)
        model = Qwen3MoeForCausalLM(cfg).to(a["dtype"])
        returned = cfg
    torch.set_rng_state(rng)
    quiet = torch.ones(model.model.layers[0].mlp.gate.num_experts, dtype=torch.bool)
    quiet[::1 if family else ROUTED_EVERY] = False         # a family's routers score every expert
    for la, layer in enumerate(model.model.layers):
        with torch.no_grad():
            layer.mlp.gate.weight[quiet] = 0
        dense = layer.mlp.experts
        base = Experts4bit.from_float(dense.gate_up_proj.detach(), dense.down_proj.detach(), has_gate=True,
                                      activation=torch.nn.functional.silu, quant_type=a["quant_type"],
                                      compute_dtype=a["dtype"], blocksize=a["blocksize"])          # loader.py 1878-1881
        layer.mlp.experts = ExpertsLoRA(base, r=a["r"], alpha=a["alpha"], dtype=a["dtype"])          # loader.py 1882
        layer.mlp.experts._rlg_smoke_layer = la
    return model, returned


# Amendment 4's families: the box fetches the pinned revision, whose config.json is byte-identical to the fixture's
FAMILY_FIXTURES = {"allenai/OLMoE-1B-7B-0924-Instruct": "olmoe-1b-7b-0924-instruct",
                   "mistralai/Mixtral-8x7B-Instruct-v0.1": "mixtral-8x7b-instruct-v0.1",
                   "Qwen/Qwen3.6-35B-A3B": "qwen3.6-35b-a3b"}
TOPOLOGY = REPO / "tests" / "fixtures" / "topology_controls"


def _tiny_family_model(snapshot, dtype):
    """transformers' own class for the snapshot's pinned config (OLMoE, Mixtral, Qwen3.6's text tower: the class the
    loader builds from ``text_config``), with the real layer, expert and top-k counts and the tiny widths above (RFM
    Amendment 4's rehearsal, tests/test_rfm_measure_smoke.py). Returns the tiny config, the model and the checkpoint's own
    config, which is what the loader returns beside the model."""
    from transformers import AutoConfig, AutoModelForCausalLM
    full = AutoConfig.from_pretrained(str(snapshot))           # returned untouched, as the loader returns it
    fresh = AutoConfig.from_pretrained(str(snapshot))          # a second copy, shrunk below
    cfg = getattr(fresh, "text_config", None) or fresh
    small = {"vocab_size": VOCAB, "hidden_size": HIDDEN, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
             "intermediate_size": INTER, "moe_intermediate_size": INTER, "shared_expert_intermediate_size": INTER,
             "max_position_embeddings": 512, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
             "linear_num_key_heads": 2, "linear_num_value_heads": 2}
    for key, value in small.items():
        if getattr(cfg, key, None) is not None:
            setattr(cfg, key, value)
    return cfg, AutoModelForCausalLM.from_config(cfg).to(dtype), full


def expand_keys(entry):
    """A checkpoint's tensor names from tests/fixtures/rlg_checkpoint_keys.json's patterns, sorted."""
    import itertools
    out = []
    for pattern, positions in entry["patterns"]:
        values = [range(*p["range"]) if "range" in p else p["values"] for p in positions]
        out += [pattern.format(*combo) for combo in itertools.product(*values)]
    return sorted(out)


def _preflight_src(family, root):
    """What build_tiny.py fetches at the pin, from the repository: the pinned config.json and an index whose names are the
    real checkpoint's (the key fixture)."""
    repo = {"olmoe": "allenai/OLMoE-1B-7B-0924-Instruct", "mixtral": "mistralai/Mixtral-8x7B-Instruct-v0.1",
            "qwen36": "Qwen/Qwen3.6-35B-A3B"}[family]
    src = root / f"preflight-src-{family}"
    if not src.is_dir():
        src.mkdir(parents=True)
        shutil.copy(TOPOLOGY / FAMILY_FIXTURES[repo] / "config.json", src / "config.json")
        keys = expand_keys(json.loads((REPO / "tests" / "fixtures" / "rlg_checkpoint_keys.json").read_text())[family])
        (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "x.safetensors" for k in keys}}))
    return src


def _cpu_for_cuda(x):
    return "cpu" if isinstance(x, str) and x.startswith("cuda") else x


def install_fakes(mp, *, tripwire=False, mutant=False):
    """Everything this file stands in for, installed through one ``pytest.MonkeyPatch``."""
    import nf4_qlora
    import transformers

    import experts4bit_qlora
    from experts4bit_qlora.engines import fast
    if not _REAL:
        _REAL.update(load_moe_4bit_streaming=_real("experts4bit_qlora.loader", "load_moe_4bit_streaming"),
                     version=importlib.metadata.version, distribution=importlib.metadata.distribution, to=torch.Tensor.to,
                     fwd=fast.fused_experts_train_forward)
    mp.setattr(experts4bit_qlora, "load_moe_4bit_streaming", _fake_load_moe_4bit_streaming, raising=False)
    mp.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path, *a, **k: _Tokenizer(path))
    mp.setattr(torch.cuda, "synchronize", lambda *a: None)
    mp.setattr(torch.cuda, "get_device_name", lambda *a: "a CPU standing in for cuda:0")
    mp.setattr(nf4_qlora, "fused_grouped_lora", _stage0().stand_in_fused_grouped_lora)

    def to(self, *args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = _cpu_for_cuda(kwargs["device"])
        return _REAL["to"](self, *[_cpu_for_cuda(x) for x in args], **kwargs)

    mp.setattr(torch.Tensor, "to", to)
    if mutant:                                 # the failing rehearsal: the LoRA scaling applied twice at one fused layer
        def fwd(module, hs, idx, w):
            if getattr(module, "_rlg_smoke_layer", None) != globals()["MUTANT_LAYER"]:
                return _REAL["fwd"](module, hs, idx, w)
            s = module.scaling
            module.scaling = s * s
            try:
                return _REAL["fwd"](module, hs, idx, w)
            finally:
                module.scaling = s
        mp.setattr(fast, "fused_experts_train_forward", fwd)
    if tripwire:                               # what only the box can answer: CUDA, the installed commits, the pinned versions
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
        installed = {"experts4bit-qlora": os.environ.get("RLG_SMOKE_INSTALLED_E4B", os.environ["E4B_SHA"]),
                     "grouped-nf4-gemm": os.environ["GNF4_SHA"]}

        def distribution(name):
            if name not in installed:
                return _REAL["distribution"](name)
            return types.SimpleNamespace(version="0+not.installed.here", read_text=lambda fn: json.dumps(
                {"vcs_info": {"commit_id": installed[name]}}) if fn == "direct_url.json" else None)

        def version(name):
            if name in installed:
                return "0+not.installed.here"
            return BOX_PINS.get(name) or _REAL["version"](name)

        mp.setattr(importlib.metadata, "distribution", distribution)
        mp.setattr(importlib.metadata, "version", version)


# --------------------------------------------------------------------------- #
# the failing rehearsal's receipts
# --------------------------------------------------------------------------- #

def _doctored(box_dir, stem):
    """The failing rehearsal's receipts, made from the finished rehearsal's: arm F's two draws with every statistic of
    MUTANT_LAYER ten times its distance (clauses a and b), and the swaps a box would then run, one site per layer, each site's
    evidence the reference's (R1's) with the swapped layer's from C1 or F1, each site's statistics C1's or F1's, F's at
    MUTANT_LAYER ten times. The real ``stage_swaps`` is run by test_the_swaps_stage_runs_and_names_the_mutated_layer."""
    def read(tag):
        return json.loads((box_dir / "receipts" / f"{tag}.json").read_text())

    def scaled(row):
        for k in ("d_R", "d_C"):
            if isinstance(row.get(k), (int, float)):
                row[k] *= 10
        return row

    if stem.startswith("step_F"):
        rec = read(stem)
        for s in rec["stats"]["layers"][MUTANT_LAYER].values():
            scaled(s)
        for s in rec["replay"]["stats"][MUTANT_LAYER].values():
            scaled(s)
        return rec
    arm = stem[-1]
    r1, x1 = read("step_R_A_1"), read(f"step_{arm}_A_1")
    rec = {k: v for k, v in r1.items() if k not in ("stats", "replay", "saved", "hashes", "evidence", "loss")}
    rec.update(stage="swaps", arm=arm, variant="A", draw=None, knob_off=None, env=(x1 if arm == "F" else r1)["env"],
               additivity={"loss": {"residual": 0.5}, "emb_grad": {"residual": 2.0}}, sites=[])
    for la in range(LAYERS):
        ev = json.loads(json.dumps(r1["evidence"]))
        ev["layers"][la] = x1["evidence"]["layers"][la]
        stats = json.loads(json.dumps(x1["stats"]))
        if arm == "F" and la == MUTANT_LAYER:
            for s in stats["layers"][la].values():
                scaled(s)
        rec["sites"].append({"layer": la, "switched_on": 1, "switched_off": 1, "evidence": ev, "stats": stats, "loss": 0.0})
    return rec


# --------------------------------------------------------------------------- #
# Amendment 1: ``brotli`` and ``httpx2`` for the download's decoder check (HTG Amendment 13's stand-ins)
# --------------------------------------------------------------------------- #

BROTLI_NEW, BROTLI_OLD = "1.2.1", "1.1.0"      # what brotli>=1.2.0 installs today; the image's build is older than 1.2
HTTPX2_VERSION = "2.18.1"                      # the image's
DECODE_CHUNK = 2**20                           # httpx2 2.18.1's MAX_DECODE_CHUNK_SIZE (_decoders.py:53)


def _decoder_modules(old):
    """A ``brotli`` (1.2's ``process`` signature, or the older one that takes no keyword arguments) and an ``httpx2``
    whose ``Response.read()`` decodes ``br`` as httpx2 2.18.1's ``BrotliDecoder.decode`` does (_decoders.py:185-197).
    The compressed form is zlib behind a marker: what these stand for is the call, not the codec."""
    brotli = types.ModuleType("brotli")
    brotli.error = type("error", (Exception,), {})
    brotli.compress = lambda data, **kw: b"BR\0" + zlib.compress(bytes(data))

    class Decompressor:
        def __init__(self):
            self._z, self._out, self._seen = zlib.decompressobj(), b"", False

        def _feed(self, data):
            if data:
                if not self._seen:
                    if not data.startswith(b"BR\0"):
                        raise brotli.error("not a br stream")
                    data, self._seen = data[3:], True
                self._out += self._z.decompress(data)

        def process(self, *args, **kwargs):
            if old:                                # Brotli before 1.2: positional only, as its C method is
                if kwargs:
                    raise TypeError("process() takes no keyword arguments")
                self._feed(*args)
                out, self._out = self._out, b""
                return out
            (data,) = args                         # 1.2: process(data, output_buffer_limit=...)
            limit = kwargs.pop("output_buffer_limit", None)
            assert not kwargs, kwargs
            self._feed(data)
            n = len(self._out) if limit is None else limit
            out, self._out = self._out[:n], self._out[n:]
            return out

    brotli.Decompressor = Decompressor
    httpx2 = types.ModuleType("httpx2")

    class Response:
        def __init__(self, status_code, *, headers=None, content=b""):
            self.status_code, self.headers, self._raw = status_code, dict(headers or {}), bytes(content)

        def read(self):
            if self.headers.get("Content-Encoding") != "br":
                return self._raw
            d, limit, pieces = brotli.Decompressor(), DECODE_CHUNK // 2, []
            piece = d.process(self._raw, output_buffer_limit=limit)            # _decoders.py:192
            while piece:
                pieces.append(piece)
                piece = d.process(b"", output_buffer_limit=limit)              # _decoders.py:195
            return b"".join(pieces)

    httpx2.Response = Response
    return brotli, httpx2


def _fetch_events(run):
    """What the fetch's own Python did, in order: each ``snapshot_download`` attempt and each ``time.sleep``."""
    path = run.root / "fetch_events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# --------------------------------------------------------------------------- #
# the sandbox's ``python``
# --------------------------------------------------------------------------- #

def _box_python(argv):
    """One ``python ...`` call of rlg_run.sh. Every call is logged; a call this file has not seen exits 97."""
    env_seen = {k: os.environ.get(k, "<unset>") for k in ("E4B_TRAIN_DETERMINISTIC", "CUBLAS_WORKSPACE_CONFIG", "E4B_ABSMAX_DQ",
                                                         "E4B_FUSED_ROPE", "E4B_FUSED_RMSNORM", "E4B_TRAIN_FUSE_QKV",
                                                         "E4B_CHUNKED_LM_LOSS", "E4B_REFERENCE_EXPERT_ORDER")}
    with open(os.environ["RLG_SMOKE_LOG"], "a") as f:
        f.write(json.dumps({"argv": argv, "cwd": os.getcwd(), "seen_e4b_sha": os.environ.get("E4B_SHA"), "env": env_seen})
                + "\n")
    mp = pytest.MonkeyPatch()
    if argv[:3] == ["-m", "pip", "install"]:
        return 0
    fail = os.environ.get("RLG_SMOKE_FAIL")
    if argv[0] == "rlg_measure.py" and os.environ.get("RLG_SMOKE_REPLAY"):
        # a failure rehearsal: a finished rehearsal's receipts stand for the processes, but for the one that dies
        out = argv[argv.index("--out") + 1]
        if Path(out).stem == fail:
            print("RuntimeError: the smoke test's injected failure", file=sys.stderr)
            return 1
        src = Path(os.environ["RLG_SMOKE_REPLAY"]) / out
        if os.environ.get("RLG_SMOKE_DOCTOR") and Path(out).stem in ("step_F_A_1", "step_F_A_2", "swaps_C", "swaps_F"):
            Path(out).write_text(json.dumps(_doctored(Path(os.environ["RLG_SMOKE_REPLAY"]), Path(out).stem)))
            print("RLG_RECEIPT doctored " + out)
            return 0
        if not src.exists():
            print(f"RuntimeError: nothing to replay for {out}", file=sys.stderr)
            return 1
        shutil.copy(src, out)
        print("RLG_RECEIPT replayed " + out)
        return 0
    if argv == ["-"] or argv[0] in ("rlg_measure.py", "rlg_reduce.py"):
        globals()["torch"] = importlib.import_module("torch")
    if argv == ["-"]:                          # the tripwire, from the script's here-document
        install_fakes(mp, tripwire=True)
        exec(compile(sys.stdin.read(), "<rlg_run.sh tripwire>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "-c" and "httpx2" in argv[1]:   # Amendment 1's decoder check, between the tripwire and the fetch
        old = fail == "brotli"
        brotli, httpx2 = _decoder_modules(old)
        mp.setitem(sys.modules, "brotli", brotli)
        mp.setitem(sys.modules, "httpx2", httpx2)
        stand = {"brotli": BROTLI_OLD if old else BROTLI_NEW, "httpx2": HTTPX2_VERSION}
        real_version = importlib.metadata.version

        def version(name):
            if name.lower() in stand:
                return stand[name.lower()]
            try:
                return real_version(name)
            except importlib.metadata.PackageNotFoundError:
                return "0+not.installed.here"

        mp.setattr(importlib.metadata, "version", version)
        exec(compile(argv[1], "<rlg_run.sh decoder check>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "-c" and "snapshot_download" in argv[1]:
        real = _real("huggingface_hub", "snapshot_download")
        attempts = []

        def note(**event):                     # the fetch's own retry loop runs: its attempts and pauses are recorded
            with open(Path(os.environ["RLG_SMOKE_LOG"]).with_name("fetch_events.jsonl"), "a") as f:
                f.write(json.dumps({"pid": os.getpid(), **event}) + "\n")

        def snapshot_download(*a, **k):
            inspect.signature(real).bind(*a, **k)
            attempts.append(len(attempts) + 1)
            note(attempt=attempts[-1])
            fails = int(os.environ.get("RLG_SMOKE_FETCH_FAILS", 0))          # the first `fails` attempts fail
            if fail == "fetch" or attempts[-1] <= fails:
                raise RuntimeError("the smoke test's injected failure")
            pin = QWEN_REV
            if a[0] in FAMILY_FIXTURES:            # Amendment 4: the revision the fixture's config was read at
                pin = json.loads((TOPOLOGY / "SOURCES.json").read_text())[FAMILY_FIXTURES[a[0]]]["revision"]
            assert k.get("revision") == pin and k.get("allow_patterns"), "the fetch is pinned and filtered"
            snap = Path(os.environ["RLG_SMOKE_SNAP"]) / a[0].replace("/", "--") / "snapshots" / k["revision"]
            snap.mkdir(parents=True)
            if a[0] in FAMILY_FIXTURES:
                shutil.copy(TOPOLOGY / FAMILY_FIXTURES[a[0]] / "config.json", snap / "config.json")
            return str(snap)

        mp.setattr(sys.modules["huggingface_hub"], "snapshot_download", snapshot_download)
        mp.setattr(time, "sleep", lambda seconds: note(sleep=seconds))
        exec(compile(argv[1], "<rlg_run.sh fetch>", "exec"), {"__name__": "__main__"})
        return 0
    if Path(argv[0]).name == "tp4_alpaca.py":
        assert argv[1:2] == ["--out"] and len(argv) == 3, argv
        assert Path(argv[0]).is_file(), "the driver stages tp4_alpaca.py beside the runner"
        if fail == "dataset":
            print("SOURCE MISMATCH: the smoke test's injected failure")
            return 13
        body = _stand_in_ds() + (b" " if fail == "dataset-sha" else b"")
        Path(argv[2]).write_bytes(body)
        print(f"DS alpaca (stand-in) sha256={hashlib.sha256(body).hexdigest()} -> {argv[2]}")
        return 0
    if argv[0] == "-c" and "cuda probe" in argv[1]:   # the pre-flight's CUDA probe and its installed-versions check
        print("cuda probe (a CPU standing in for cuda:0)")
        return 0
    if argv[0] == "-c" and "direct_url.json" in argv[1] and "print('versions'" in argv[1]:
        print("versions (the sandbox's)")
        return 0
    if argv[0] == "-c" and "['snapshot']" in argv[1]:  # the pre-flight reads build_tiny.py's last line
        sys.argv = ["-c", *argv[2:]]
        exec(compile(argv[1], "<run_box.sh snapshot>", "exec"), {"__name__": "__main__"})
        return 0
    if Path(argv[0]).name == "build_tiny.py":         # the pre-flight's stand-in, from the fixtures instead of the Hub
        sys.argv = [argv[0], *argv[1:], "--src", str(_preflight_src(argv[1], Path(os.environ["RLG_SMOKE_SNAP"])))]
        runpy.run_path(argv[0], run_name="__main__")
        return 0
    if Path(argv[0]).name in ("rlg_family.py", "check_family.py"):   # Amendment 4's reader and checker: run as they are
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else 1
        return 0
    if argv[0] in ("rlg_measure.py", "rlg_reduce.py"):
        if argv[0] == "rlg_measure.py":
            arm_f = "--arm" in argv and argv[argv.index("--arm") + 1] == "F"
            install_fakes(mp, mutant=bool(os.environ.get("RLG_SMOKE_MUTANT")) and arm_f)
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")           # as `python rlg_measure.py ...` runs it
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        return 0
    print(f"smoke: rlg_run.sh called python in a way this test has not seen: {argv!r}", file=sys.stderr)
    return 97


# --------------------------------------------------------------------------- #
# the sandbox: what tc1_drive.sh stages, where it stages it, started as it starts it
# --------------------------------------------------------------------------- #

def _template(template=None):
    return json.loads(Path(template or RLG / "rlg_manifest_template.json").read_text())


def _template_command(template=None):
    """The launch command of bench/rlg/rlg_manifest_template.json (or a family's template) as {NAME: value} plus the driver
    it runs."""
    words = shlex.split(_template(template)["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _driver_stage():
    """The pieces tc1_drive.sh stages for every lane, before TC1_EXTRA_STAGE (its STAGE= line)."""
    line = re.search(r'^STAGE="(\$HERE/tc1_run\.sh [^"]+)"$', (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text(), re.M)
    return [w.replace("$HERE", "bench/tc1").replace("$REPO/", "") for w in line.group(1).split()]


def _stage(root, template=None, **more_env):
    """<root>/tc1 as tc1_drive.sh leaves /root/tc1 before it starts the runner, and the shims on the sandbox's PATH."""
    env, driver = _template_command(template)
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"], driver
    w = root / "tc1"
    for d in (w / "logs", w / "data", root / "bin", root / "hub"):         # tc1_drive: mkdir -p $W/logs $W/data
        d.mkdir(parents=True)
    staged = env["TC1_EXTRA_STAGE"].split()
    assert f"bench/rlg/{env['TC1_RUNNER']}" in staged, "tc1_drive refuses a runner that is not a staged file"
    for rel in staged + ["bench/tp4/tp4_alpaca.py"]:
        shutil.copy(REPO / rel, w / Path(rel).name)                        # scp $STAGE root@box:$W/ is flat
    runner, reducer = w / env["TC1_RUNNER"], w / "rlg_reduce.py"
    text = runner.read_text()
    assert text.count("W=/root/tc1;") == 1, "the script works in tc1_drive's /root/tc1"
    assert " " not in str(root)
    for f in (runner, reducer):                # the stand-in dataset's hash where the registered one stands, once in each
        assert f.read_text().count(REGISTERED_DS) == 1, f.name
        f.write_text(f.read_text().replace(REGISTERED_DS, STAND_IN_DS_SHA))
    runner.write_text(runner.read_text().replace("/root/", f"{root}/"))  # the box's /root is the sandbox
    me = shlex.quote(str(Path(__file__).resolve()))
    shims = {"python": f'exec {shlex.quote(sys.executable)} {me} --box-python "$@"',
             "perl": f'printf "%s\\n" "$*" >> {shlex.quote(str(root / "perl_calls.txt"))}; exec /usr/bin/perl "$@"',
             "pip": "exit 0", "git": "exit 0", "lscpu": "echo 'Model name: a CPU'",
             "df": 'case "$*" in *--output=avail*) echo Avail; echo "${RLG_SMOKE_FREE_GB:-500}G";; '
                   '*) echo "sandbox 500G 100G 400G 20% /root";; esac',
             "nvidia-smi": "echo 'a CPU standing in for cuda:0, 0 MiB, 0, 0, 0'",
             "sha256sum": 'for x in /usr/bin/sha256sum /bin/sha256sum /sbin/sha256sum; do [ -x "$x" ] && exec "$x" "$@"; done; '
                          'exec shasum -a 256 "$@"'}
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    # The box installs its pinned commit, whose fast.py is the registration's (blob 2aed6612; the shipped file moved in
    # #2248), outside /root: the copy sits beside the sandbox (tests/rlg_registered.py).
    pkg = reg.package_copy(root.parent / f"{root.name}.pkg")
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root), "RLG_SMOKE_PKG": str(pkg),
               "TC1_BOX": env["TC1_BOX"], "TC1_RUN_ID": "rlg-smoke", "TC1_RUN_NONCE": RUN_NONCE,
               "TC1_DEADLINE_EPOCH": "0", "TC1_INSTANCE_ID": "0",
               "E4B_SHA": E4B_SHA, "GNF4_SHA": env["GNF4_SHA"],                   # tc1_drive's $PASS, and no more
               "RLG_SMOKE_LOG": str(root / "python_calls.jsonl"), "RLG_SMOKE_SNAP": str(root / "hub"), **more_env}
    return w, runner, box_env


def _large_files(root):
    return [str(p.relative_to(root)) for p in root.rglob("*") if p.suffix == ".pt" or p.name == "rlg-work"]


def _calls(root):
    log = root / "python_calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _measured(run):
    """The tags of the rlg_measure.py processes a rehearsal started, in order."""
    return [Path(c["argv"][c["argv"].index("--out") + 1]).stem for c in run.calls if c["argv"][0] == "rlg_measure.py"]


def _evidence(w):
    logs = "".join(f"\n--- logs/{p.name} (tail)\n" + "\n".join(p.read_text(errors="replace").splitlines()[-15:])
                   for p in sorted((w / "logs").glob("*.log")))
    summary = (w / "summary.txt").read_text() if (w / "summary.txt").exists() else "(no summary.txt)"
    outer = (w / "outer.log").read_text()[-3000:] if (w / "outer.log").exists() else ""
    return f"\n--- summary.txt\n{summary}\n--- outer.log (tail)\n{outer}{logs}"


def _exit_files(run, code):
    w = run.w
    assert run.rc == code, f"rlg_run.sh exited {run.rc}, not {code}{_evidence(w)}"
    assert (w / f"TC1_EXIT_CODE.{RUN_NONCE}").read_text().strip() == str(code)
    assert (w / f"TC1_SUCCESS.{RUN_NONCE}").exists() == (code == 0) and (w / f"TP_DONE.{RUN_NONCE}").exists()
    assert (w / "TC1_RUN_NONCE").read_text().strip() == RUN_NONCE
    return (w / "summary.txt").read_text()


def _rehearse(root, template=None, **more_env):
    w, runner, env = _stage(root, template, **more_env)
    with open(w / "outer.log", "w") as outer:                              # nohup env $PASS bash $RUNNER > outer.log
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=3000)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


def _need_box_versions():
    """bitsandbytes at the box's pin, and a transformers whose Qwen3-MoE router and block hold the lines the tripwire reads."""
    tr = pytest.importorskip("transformers")
    bnb = pytest.importorskip("bitsandbytes")
    pytest.importorskip("nf4_qlora")
    if bnb.__version__ != BOX_PINS["bitsandbytes"]:
        pytest.skip(f"the box installs bitsandbytes {BOX_PINS['bitsandbytes']}; this is {bnb.__version__}")
    from transformers.models.qwen3_moe import modeling_qwen3_moe as q
    script = _without_family_blocks((RLG / "rlg_run.sh").read_text())    # the family's lines are the table's, below
    router, block = inspect.getsource(q.Qwen3MoeTopKRouter.forward), inspect.getsource(q.Qwen3MoeSparseMoeBlock.forward)
    for line in re.findall(r'"((?:router_|self\.gate|self\.experts)[^"]*)"', script):
        if line not in router and line not in block:
            pytest.skip(f"transformers {tr.__version__}'s Qwen3-MoE lacks {line!r}, which the box's 5.18.0 holds")
    for name, row in _module("rlg_family").FAMILIES.items():     # Amendment 4: each family's router and block lines
        for key, lines in (("router", row["router_lines"]), ("block", row["block_lines"])):
            mod, cls = row[key].split(":")
            try:
                src = inspect.getsource(getattr(importlib.import_module(mod), cls).forward)
            except (ImportError, AttributeError):
                pytest.skip(f"transformers {tr.__version__} has no {row[key]}, which the box's 5.18.0 holds")
            missing = [ln for ln in lines if ln not in src]
            if missing:
                pytest.skip(f"transformers {tr.__version__}'s {row[key]} lacks {missing[0]!r}, which the box's 5.18.0 holds")


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """One rehearsal of the whole box side with the correct kit, shared by the tests that read what it left."""
    _need_box_versions()
    return _rehearse(tmp_path_factory.mktemp("rlg_box"))


@pytest.fixture(scope="module")
def failed_box(box, tmp_path_factory):
    """The finished rehearsal's receipts replayed, arm F's two draws beyond the bar at MUTANT_LAYER: the gate fails, the
    script runs the swaps (their receipts made from the finished rehearsal's, see ``_doctored``), the reducer reads them."""
    assert box.rc == 0, "needs the finished rehearsal's receipts"
    return _rehearse(tmp_path_factory.mktemp("rlg_failed_box"), RLG_SMOKE_REPLAY=str(box.w), RLG_SMOKE_DOCTOR="1")


def _module(name, where=RLG):
    spec = importlib.util.spec_from_file_location(name, where / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _staged_reducer(run):
    """The reducer as the box ran it: the staged copy, whose registered dataset hash is the stand-in's."""
    hr = _module("rlg_reduce", run.w)
    assert hr.DS_SHA256 == STAND_IN_DS_SHA and _module("rlg_reduce").DS_SHA256 == REGISTERED_DS
    return hr


def _receipt(run, tag):
    path = run.w / "receipts" / f"{tag}.json"
    assert path.exists(), f"no {path.name}{_evidence(run.w)}"
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# the script
# --------------------------------------------------------------------------- #

def test_the_box_script_is_valid_bash():
    done = subprocess.run([BASH, "-n", str(RLG / "rlg_run.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_rehearsal_finishes_as_a_finished_box_does(box):
    w = box.w
    summary = _exit_files(box, 0)
    assert "rlg tripwire OK" in summary and "RLG done: 11 of 11 receipts" in summary, summary
    assert f"dataset alpaca sha256={STAND_IN_DS_SHA}" in summary and "next: RLG_NEXT swaps=0" in summary, summary
    for line in summary.splitlines():
        if re.match(r"^(capture|step|swaps)_\S+ rc=", line) or line.startswith("reduce rc="):
            assert " rc=0 " in line + " ", line
    assert not _large_files(box.root), f"left for tc1_drive's final copy, or on the box: {_large_files(box.root)}"
    for log in sorted((w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{_evidence(w)}"
    assert _measured(box)[:11] == MAIN_TAGS and not [t for t in _measured(box) if t.startswith("swaps")]
    unseen = [c["argv"] for c in box.calls
              if c["argv"][0] not in ("-m", "-", "-c", "rlg_measure.py", "rlg_reduce.py")
              and Path(c["argv"][0]).name != "tp4_alpaca.py"]
    assert not unseen, unseen


def test_every_measure_call_parses_and_runs_in_its_arm_s_environment(box):
    """Each `proc ...` line of rlg_run.sh, as bash expanded it, through rlg_measure's own argument parser."""
    hm = _module("rlg_measure")
    for c in [c for c in box.calls if c["argv"][0] == "rlg_measure.py"]:
        args = hm._parser().parse_args(c["argv"][1:])                      # argparse exits on what it cannot read
        env = c["env"]
        assert (env["E4B_TRAIN_DETERMINISTIC"], env["CUBLAS_WORKSPACE_CONFIG"], env["E4B_ABSMAX_DQ"]) == ("1", ":4096:8", "0")
        assert env["E4B_REFERENCE_EXPERT_ORDER"] == "<unset>"
        knobs = [env[k] for k in hm.KNOBS.values()]
        if args.arm == "F":
            assert knobs == ["0"] * 4, (c["argv"], env)
        elif args.arm == "FS" and args.knob_off:
            assert knobs == ["0" if s == args.knob_off else "<unset>" for s in hm.KNOBS], (c["argv"], env)
        else:
            assert knobs == ["<unset>"] * 4, (c["argv"], env)
        assert Path(c["cwd"]).resolve() == box.w.resolve() and Path(args.snap).name == QWEN_REV
        assert args.ds == "data/ds_alpaca.json" and args.r0 == "receipts/capture_R0.json"
        work = Path(args.work).resolve()
        assert box.w.resolve() not in work.parents and work != box.w.resolve(), "the work files sit inside the driver's copy"
    pip = next(c["argv"] for c in box.calls if c["argv"][:3] == ["-m", "pip", "install"])
    assert f"git+https://github.com/pjordanandrsn/experts4bit-qlora.git@{E4B_SHA}" in pip
    assert f"git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@{GNF4_PIN}" in pip
    assert "transformers==5.18.0" in pip and "bitsandbytes==0.50.2" in pip


# --------------------------------------------------------------------------- #
# the receipts and the reducer
# --------------------------------------------------------------------------- #

def test_every_receipt_binds_and_says_what_ran(box):
    hr = _staged_reducer(box)
    r0 = _receipt(box, "capture_R0")
    assert hr.binding(r0, r0) == [], hr.binding(r0, r0)
    for tag in MAIN_TAGS[1:]:
        rec = _receipt(box, tag)
        assert hr.binding(rec, r0) == [], (tag, hr.binding(rec, r0))
        assert rec["prep"]["adapters_sha256"] == r0["prep"]["adapters_sha256"] and rec["versions"]["e4b_sha"] == E4B_SHA
        assert rec["env"]["E4B_TRAIN_DET_GATHER_after"] == "1" and rec["fixture"]["ds_sha256"] == STAND_IN_DS_SHA
        ev = rec["evidence"]["layers"]
        assert sum(e["unrouted"] for e in ev) > 0, "the snapshot's routers leave experts unrouted: the zero check reads"
        if rec["arm"] in ("F", "FS"):
            assert rec["prep"]["fast_train_stats"]["patched"] == LAYERS and rec["ckpt_offload"]["layers"] == LAYERS
            assert all(e["kernel_calls"] == 2 * e["experts_done"] for e in ev)
    for tag in ("step_R_A_1", "step_C_A_1", "step_F_A_1", "step_R_A_2", "step_C_A_2", "step_F_A_2"):
        assert len(_receipt(box, tag)["replay"]["evidence"]) == LAYERS
    assert _receipt(box, "step_R_A_1")["replay"]["equals_step"] == []


def test_the_reducer_reads_the_receipts_and_the_gate_holds_on_correct_code(box):
    hr = _staged_reducer(box)
    procs = hr.load_run(box.w)
    doc = hr.reduce_run(procs)
    assert json.loads((box.w / "rlg_verdict.json").read_text()) == json.loads(json.dumps(doc)), "the box's reducer call"
    assert doc["run_void"] == [], doc["run_void"]
    assert doc["verdicts"]["P1"] == "HELD" and doc["verdicts"]["P2"] == "HELD", doc["numbers"].get("P1")
    assert doc["verdicts"]["P3"] == doc["verdicts"]["P4"] == doc["verdicts"]["P6"] == "REPORTED"
    assert doc["verdicts"]["P5"] == "UNTESTED", "no swap runs after a gate that holds"
    p1 = doc["numbers"]["P1"]
    for d in p1["draws"].values():
        assert d["n_a"] == 1 + 7 * LAYERS and d["n_b"] == 7 * LAYERS and d["replay_read"] and not d["a_void"]
    assert p1["localisation"]["replay_layers"] == [] and p1["refused"] == []
    print("\nrlg smoke (tiny model):", json.dumps({"verdicts": doc["verdicts"],
                                                    "worst": {k: (v["worst_a"], v["worst_b"]) for k, v in p1["draws"].items()}}))


def test_a_gate_failure_sends_the_box_to_the_swaps_and_they_name_the_layer(failed_box):
    summary = _exit_files(failed_box, 0)
    assert "next: RLG_NEXT swaps=1" in summary and "RLG done: 11 of 11 receipts" in summary, summary
    assert _measured(failed_box)[:11] == MAIN_TAGS and _measured(failed_box)[11:13] == ["swaps_C", "swaps_F"]
    assert not _large_files(failed_box.root)
    doc = json.loads((failed_box.w / "rlg_verdict.json").read_text())
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["verdicts"]["P2"] == "HELD" and doc["verdicts"]["P5"] == "REPORTED"
    loc = doc["numbers"]["P1"]["localisation"]
    assert loc["replay_layers"] == [MUTANT_LAYER] and loc["swap_sites"] == [MUTANT_LAYER], loc
    assert loc["refused_layers"] == [] and loc["unrouted_layers"] == [] and MUTANT_LAYER in loc["e2e_layers"]
    hr = _staged_reducer(failed_box)
    r0 = _receipt(failed_box, "capture_R0")
    for arm in ("C", "F"):
        assert hr.binding(_receipt(failed_box, f"swaps_{arm}"), r0) == []
    assert any(x.startswith("the fused path is further from the reference") for x in doc["licence"])
    assert doc["numbers"]["P5"]["F"]["emb_grad"]["residual"] == 2.0


def test_a_failed_c2_does_not_stop_the_box_and_voids_the_gate(box, tmp_path):
    assert box.rc == 0, "needs the finished rehearsal's receipts"
    bad = _rehearse(tmp_path, RLG_SMOKE_REPLAY=str(box.w), RLG_SMOKE_FAIL="step_C_A_2")
    summary = _exit_files(bad, 11)
    assert "step_C_A_2 rc=1 " in summary and "RLG done: 10 of 11 receipts" in summary, summary
    assert _measured(bad) == MAIN_TAGS
    doc = json.loads((bad.w / "rlg_verdict.json").read_text())
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P2"] == "HELD" and doc["verdicts"]["P3"] == "REPORTED"
    assert "step_C_A_2: the receipt is missing" in doc["run_void"]
    assert not _large_files(bad.root)


@pytest.mark.parametrize("dies", ["capture_R0", "step_R_A_1"])
def test_a_failed_r0_or_r1_stops_the_box(box, tmp_path, dies):
    assert box.rc == 0, "needs the finished rehearsal's receipts"
    bad = _rehearse(tmp_path, RLG_SMOKE_REPLAY=str(box.w), RLG_SMOKE_FAIL=dies)
    summary = _exit_files(bad, 32)
    assert f"{dies} rc=1 " in summary and ("R0 FAILED" if dies == "capture_R0" else "R1 FAILED") in summary, summary
    assert _measured(bad) == MAIN_TAGS[:MAIN_TAGS.index(dies) + 1] and not (bad.w / "rlg_verdict.json").exists()
    assert not any(c["argv"][0] == "rlg_reduce.py" for c in bad.calls) and not _large_files(bad.root)


@pytest.mark.parametrize("fail", ["dataset", "dataset-sha"])
def test_a_dataset_that_fails_or_is_not_the_registered_text_is_30(tmp_path, fail):
    """30: not a host code, and not TC1's registered 29."""
    _need_box_versions()
    bad = _rehearse(tmp_path, RLG_SMOKE_FAIL=fail)
    summary = _exit_files(bad, 30)
    assert ("DATASET FAIL" if fail == "dataset" else "DATASET MISMATCH") in summary, summary
    assert _measured(bad) == [] and not _large_files(bad.root)


def test_a_failed_fetch_is_10_and_leaves_nothing_behind(tmp_path):
    """Every attempt fails: three attempts, 30 s apart, in one process (so under one 3,600 s alarm), then 10."""
    _need_box_versions()
    bad = _rehearse(tmp_path, RLG_SMOKE_FAIL="fetch")
    summary = _exit_files(bad, 10)
    assert "qwen3: FETCH FAILED" in summary and _measured(bad) == [] and not _large_files(bad.root), summary
    assert "qwen3: fetched" not in summary and "fetch decoder OK: " in summary, summary
    events = _fetch_events(bad)
    assert [e.get("attempt", ("sleep", e.get("sleep"))) for e in events] == [1, ("sleep", 30), 2, ("sleep", 30), 3]
    assert len({e["pid"] for e in events}) == 1, "one process, so one 3,600 s alarm"
    log = (bad.w / "logs" / "fetch_qwen3.log").read_text()
    assert [n for n in (1, 2, 3) if f"rlg fetch: attempt {n} of 3 failed: RuntimeError" in log] == [1, 2, 3], log
    assert log.rstrip().endswith("RuntimeError: the smoke test's injected failure"), "the last attempt's error"
    assert [_kind(c["argv"]) for c in bad.calls] == ["install", "tripwire", "brotli install", "decoder check", "fetch"]


# --------------------------------------------------------------------------- #
# Amendment 1: the download's decoder, its check, and the fetch's retry (HTG Amendment 13's, #2191)
# --------------------------------------------------------------------------- #

DOWNLOAD_START = "# ---- the model download (RLG Amendment 1, #2211)"
DOWNLOAD_END = "# ---- end of the model download ----\n"
# sha256 of the registered kit's rlg_run.sh (303be915, unchanged through 9f039f4c) without its lines 86-93, the download
REGISTERED_OUTSIDE_THE_DOWNLOAD = "d9c2a30ff70fda695913c8e967f7ba5afd64b5f8e4da27347992b0ce06cab0f0"
BROTLI_INSTALL = ["-m", "pip", "install", "-q", "--no-input", "--prefer-binary", "brotli>=1.2.0"]
FETCH_CALL = ("snapshot_download('$QWEN', revision='$QWEN_REV', "     # the registered kit's call; bash fills the two names
              "allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','*.jinja'])")


def _kind(argv):
    """A name for each ``python ...`` call of rlg_run.sh."""
    if argv[:3] == ["-m", "pip", "install"]:
        return "brotli install" if argv == BROTLI_INSTALL else "install"
    if argv == ["-"]:
        return "tripwire"
    if argv[0] == "-c":
        for token, kind in (("httpx2", "decoder check"), ("snapshot_download", "fetch")):
            if token in argv[1]:
                return kind
    if Path(argv[0]).name == "tp4_alpaca.py":
        return "dataset"
    return {"rlg_measure.py": "measure", "rlg_reduce.py": "reduce"}.get(argv[0], repr(argv))


# Amendment 4's marked blocks (the family's variables before the disk check; the family's router in the tripwire), and the
# one substitution outside them: the per-process bound read from a variable the family block sets (2,400 without a family).
FAMILY_BLOCKS = (("# ---- the family (RLG Amendment 4, #2211)", "# ---- end of the family ----\n"),
                 ("# ---- the family (RLG Amendment 4): the staged family's router", "# ---- end of the family ----\n"))
BOUND_NOW = """perl -e 'alarm shift; exec @ARGV' "$PROC_ALARM_S" python rlg_measure.py"""
BOUND_REGISTERED = """perl -e 'alarm 2400; exec @ARGV' python rlg_measure.py"""
# sha256 of Amendment 1's download block (ad9b44b5), between its markers; Amendment 4 moves only the tag in it
AMENDMENT_1_DOWNLOAD = "0dee5aa72fc32f2291ea50b6d5fc35371bc2d7d79a1c163baa379559dc0de17f"


def _without_family_blocks(text):
    for start, end in FAMILY_BLOCKS:
        assert text.count(start) == 1, start
        a = text.index(start)
        b = text.index(end, a) + len(end)
        text = text[:a] + text[b:]
    return text


def test_amendment_1_changes_the_script_only_between_its_markers():
    """Outside the marked download (and Amendment 4's marked family blocks and its one substitution), rlg_run.sh is the
    registered kit byte for byte; inside, nothing is measured."""
    text = (RLG / "rlg_run.sh").read_text()
    assert text.count(DOWNLOAD_START) == 1 and text.count(DOWNLOAD_END) == 1
    head, rest = text.split(DOWNLOAD_START, 1)
    region, tail = rest.split(DOWNLOAD_END, 1)
    outside = _without_family_blocks(head + tail)
    assert outside.count(BOUND_NOW) == 1 and BOUND_REGISTERED not in outside
    outside = outside.replace(BOUND_NOW, BOUND_REGISTERED)
    assert hashlib.sha256(outside.encode()).hexdigest() == REGISTERED_OUTSIDE_THE_DOWNLOAD
    assert " ".join(f'"{a}"' if ">" in a else a for a in BROTLI_INSTALL) in region
    assert region.index('"brotli>=1.2.0"') < region.index("pip freeze > versions.txt") < region.index("snapshot_download(")
    assert "for attempt in (1, 2, 3):" in region and "time.sleep(30)" in region and "alarm 3600" in region
    assert FETCH_CALL in region and "HTG Amendment 13" in region
    for word in ("rlg_measure", "rlg_reduce", "tp4_alpaca", "E4B_", "CUBLAS", "proc "):
        assert word not in region, word


def test_amendment_4_moves_only_the_tag_in_the_download_and_the_registration_s_tag_is_qwen3():
    text = (RLG / "rlg_run.sh").read_text()
    region = text.split(DOWNLOAD_START, 1)[1].split(DOWNLOAD_END, 1)[0]
    back = region.replace('"logs/fetch_$TAG.log"', "logs/fetch_qwen3.log").replace("$TAG:", "qwen3:")
    assert hashlib.sha256(back.encode()).hexdigest() == AMENDMENT_1_DOWNLOAD
    family = text.split(FAMILY_BLOCKS[0][0], 1)[1].split(FAMILY_BLOCKS[0][1], 1)[0]
    assert "TAG=qwen3; PROC_ALARM_S=2400\n" in family and "if [ -f rlg_family.env ]; then" in family


def test_the_default_box_installs_the_fix_and_checks_it_before_the_fetch_and_fetches_once(box):
    """The registered kit's calls, plus the brotli install and the decoder check after the tripwire and before the fetch;
    the fetch is the registered one and takes one attempt; the summary names the versions before the fetched line."""
    argv = [c["argv"] for c in box.calls]
    kinds = [_kind(a) for a in argv]
    assert kinds[:6] == ["install", "tripwire", "brotli install", "decoder check", "fetch", "dataset"], kinds
    assert [kinds.count(k) for k in ("install", "tripwire", "brotli install", "decoder check", "fetch", "dataset")] == [1] * 6
    assert argv[2] == BROTLI_INSTALL
    assert FETCH_CALL.replace("$QWEN_REV", QWEN_REV).replace("$QWEN", "Qwen/Qwen3-30B-A3B") in argv[4][1]
    lines = (box.w / "summary.txt").read_text().splitlines()
    check = [i for i, line in enumerate(lines) if line.startswith("fetch decoder OK: ")]
    fetched = [i for i, line in enumerate(lines) if re.fullmatch(r"qwen3: fetched .+ on attempt 1 of 3", line)]
    assert len(check) == 1 and len(fetched) == 1 and check[0] < fetched[0], lines
    assert lines[check[0]].startswith(f"fetch decoder OK: brotli {BROTLI_NEW} httpx2 {HTTPX2_VERSION} huggingface_hub ")
    assert [e.get("attempt") for e in _fetch_events(box)] == [1], "one attempt, no pause"
    assert "rlg fetch: attempt" not in (box.w / "logs" / "fetch_qwen3.log").read_text()


def test_a_fetch_that_fails_once_is_retried_in_the_same_process_and_the_box_goes_on(tmp_path):
    """The first attempt fails; the second, 30 s later in the same process under the same alarm, fetches, and the box
    goes on to the dataset (made to fail here, 30, so the rehearsal stops before the processes)."""
    _need_box_versions()
    run = _rehearse(tmp_path, RLG_SMOKE_FETCH_FAILS="1", RLG_SMOKE_FAIL="dataset")
    summary = _exit_files(run, 30)
    assert re.search(r"^qwen3: fetched .+ on attempt 2 of 3$", summary, re.M) and "DATASET FAIL" in summary, summary
    log = (run.w / "logs" / "fetch_qwen3.log").read_text()
    assert log.count("rlg fetch: attempt 1 of 3 failed: RuntimeError: the smoke test's injected failure\n") == 1, log
    assert "attempt 2 of 3 failed" not in log and "Traceback" not in log, log
    events = _fetch_events(run)
    assert [e.get("attempt", ("sleep", e.get("sleep"))) for e in events] == [1, ("sleep", 30), 2]
    assert len({e["pid"] for e in events}) == 1, "one process, so one 3,600 s alarm"
    assert [_kind(c["argv"]) for c in run.calls] == ["install", "tripwire", "brotli install", "decoder check", "fetch",
                                                     "dataset"]
    assert _measured(run) == [] and not _large_files(run.root)


def test_the_images_old_brotli_stops_the_box_at_the_decoder_check_before_the_fetch(tmp_path):
    """A decoder that refuses ``output_buffer_limit`` (what the image's Brotli did on two of HTG's boxes) fails the check:
    the box ends 10 with FETCH DEPS FAILED, before anything is fetched or measured."""
    _need_box_versions()
    bad = _rehearse(tmp_path, RLG_SMOKE_FAIL="brotli")
    summary = _exit_files(bad, 10)
    assert "qwen3: FETCH DEPS FAILED" in summary and "fetch decoder OK" not in summary, summary
    assert "TypeError: process() takes no keyword arguments" in (bad.w / "logs" / "fetch_deps.log").read_text()
    assert [_kind(c["argv"]) for c in bad.calls] == ["install", "tripwire", "brotli install", "decoder check"]
    assert _fetch_events(bad) == [] and _measured(bad) == [] and not _large_files(bad.root)
    assert not (bad.w / "versions.txt").exists(), "stopped before pip freeze"


def test_the_decoder_stand_ins_take_and_refuse_the_argument_as_the_libraries_do():
    body = bytes(range(256)) * 8192                                     # the check's body: 2 MiB
    brotli, httpx2 = _decoder_modules(old=False)
    d = brotli.Decompressor()
    pieces = [d.process(brotli.compress(body), output_buffer_limit=DECODE_CHUNK // 2)]
    while pieces[-1]:
        pieces.append(d.process(b"", output_buffer_limit=DECODE_CHUNK // 2))
    assert b"".join(pieces) == body and len(pieces) == 5 and max(map(len, pieces)) == DECODE_CHUNK // 2
    assert httpx2.Response(200, headers={"Content-Encoding": "br"}, content=brotli.compress(body)).read() == body
    old_brotli, old_httpx2 = _decoder_modules(old=True)
    assert old_brotli.Decompressor().process(old_brotli.compress(body)) == body      # positional: both versions
    with pytest.raises(TypeError, match=r"^process\(\) takes no keyword arguments$"):
        old_httpx2.Response(200, headers={"Content-Encoding": "br"}, content=old_brotli.compress(body)).read()


def test_an_e4b_commit_other_than_the_launch_commit_is_refused_by_the_tripwire(tmp_path):
    _need_box_versions()
    bad = _rehearse(tmp_path, RLG_SMOKE_INSTALLED_E4B="f" * 40)
    summary = _exit_files(bad, 9)
    assert "TRIPWIRE FAIL" in summary and _measured(bad) == [], summary
    assert "installed " + "f" * 40 in (bad.w / "logs" / "tripwire.log").read_text()
    assert not any("snapshot_download" in " ".join(c["argv"]) for c in bad.calls), "refused before the model is fetched"


def test_a_grouped_nf4_gemm_commit_other_than_the_pin_is_refused_before_the_install(tmp_path):
    bad = _rehearse(tmp_path, GNF4_SHA="846b512b905468c08f5748943d08769b572affa2")
    summary = _exit_files(bad, 9)
    assert f"PIN REFUSED: GNF4_SHA=846b512b905468c08f5748943d08769b572affa2 is not the registered {GNF4_PIN}" in summary
    assert bad.calls == [] and not _large_files(bad.root)


def test_a_box_under_the_disk_floor_is_refused_before_anything_is_installed(tmp_path):
    floor = int(re.search(r"^MIN_DISK_GB=(\d+)$", (RLG / "rlg_run.sh").read_text(), re.M).group(1))
    assert _template()["lane_record"]["min_disk_gb"] == floor
    bad = _rehearse(tmp_path, RLG_SMOKE_FREE_GB=str(floor - 1))
    summary = _exit_files(bad, 13)
    assert f"BOX REFUSED: {floor - 1} GB free" in summary and bad.calls == [], summary
    assert not _large_files(bad.root)


def test_the_box_codes_are_the_registered_ones_and_borrow_no_host_code():
    """13 only for the disk floor; 9 for refusals (TC1's tripwire code); 10, 11, 30, 32 pass to the launcher as 26."""
    script = (RLG / "rlg_run.sh").read_text()
    codes = sorted({int(c) for c in re.findall(r"finish (\d+)", script)})
    assert codes == [0, 9, 10, 11, 13, 30, 32], codes
    assert script.count("finish 13") == 1 and "BOX REFUSED" in script.split("finish 13")[0].splitlines()[-1]
    tc1_codes = re.search(r'drive_finish "\$RUN_DIR/tc1" "\$NONCE" TC1 "([0-9 ]+)"',
                          (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text()).group(1).split()
    assert not {"10", "11", "30", "32"} & set(tc1_codes) and "9" in tc1_codes
    assert not {"14", "17", "18"} & {str(c) for c in codes}


# --------------------------------------------------------------------------- #
# the swaps stage, for real, in this process
# --------------------------------------------------------------------------- #

def test_the_swaps_stage_runs_and_names_the_mutated_layer(monkeypatch, tmp_path):
    """``stage_swaps`` through ``main()``, on the stand-in loader at four layers: R0, R1, C1 and F1, then the swaps of arms C
    and F; correct, then with the LoRA scaling applied twice at layer 2 of the fused path. Each site is judged as the reducer
    judges it (its own layer's seven statistics against arm C's site), and only the mutated site fails."""
    _need_box_versions()
    import torch.utils.deterministic as tud

    from experts4bit_qlora.engines import train_determinism as td
    me = sys.modules[__name__]
    monkeypatch.setattr(me, "LAYERS", 4)
    monkeypatch.setattr(me, "MUTANT_LAYER", 2)
    monkeypatch.setitem(td.STATE, "enabled", td.STATE["enabled"])
    monkeypatch.setattr(tud, "fill_uninitialized_memory", tud.fill_uninitialized_memory)
    monkeypatch.chdir(tmp_path)
    for d in ("snap", "work", "receipts"):
        (tmp_path / d).mkdir()
    (tmp_path / "ds.json").write_bytes(_stand_in_ds())
    hm, hr = _module("rlg_measure"), _module("rlg_reduce")
    monkeypatch.setattr(hm, "N_LAYERS", 4)                 # the harness refuses a model that is not 48 layers deep

    def run(tag, *argv, mutant=False):
        mp = pytest.MonkeyPatch()
        try:
            install_fakes(mp, mutant=mutant)
            arm = argv[argv.index("--arm") + 1] if "--arm" in argv else "R"
            for k in list(hm.KNOBS.values()) + list(hr.UNSET_ENV):
                mp.delenv(k, raising=False)
            env = dict(hm.FIXED_ENV, CUBLAS_WORKSPACE_CONFIG=":4096:8", E4B_TRAIN_DET_GATHER="1")
            env.update({k: "0" for k in hm.KNOBS.values()} if arm == "F" else {})
            for k, v in env.items():
                mp.setenv(k, v)
            mp.setattr(sys, "argv", ["rlg_measure.py", *argv, "--snap", "snap", "--ds", "ds.json", "--work", "work",
                                     "--r0", "receipts/capture_R0.json", "--out", f"receipts/{tag}.json"])
            hm.main()
        finally:
            mp.undo()
        return json.loads((tmp_path / "receipts" / f"{tag}.json").read_text())

    run("capture_R0", "capture")
    for arm in "RCF":
        run(f"step_{arm}_A_1", "step", "--arm", arm)
    sc = run("swaps_C", "swaps", "--arm", "C")
    for mutant, want in ((False, []), (True, [2])):
        sf = run("swaps_F", "swaps", "--arm", "F", mutant=mutant)
        failing = []
        for a, b in zip(sc["sites"], sf["sites"]):
            la = a["layer"]
            assert (a["switched_on"], a["switched_off"], b["switched_on"], b["switched_off"]) == (1, 1, 1, 1)
            assert hr.evidence_problems(a["evidence"], "C", n_layers=4, site=la) == ([], []), la
            assert hr.evidence_problems(b["evidence"], "F", n_layers=4, site=la) == ([], []), la
            if hr._fails(hr.gate_site(b["stats"], a["stats"], la)):
                failing.append(la)
        assert [s["layer"] for s in sf["sites"]] == [0, 1, 2, 3] and failing == want, (mutant, failing)
        for x in (sc, sf):
            assert all(isinstance(x["additivity"][k]["residual"], float) for k in ("loss", "emb_grad")), x["additivity"]
        print(f"\nswaps, mutant={mutant}: additivity C {sc['additivity']}, F {sf['additivity']}")


# --------------------------------------------------------------------------- #
# refusals, in this process
# --------------------------------------------------------------------------- #

@pytest.fixture
def here(monkeypatch, tmp_path):
    _need_box_versions()
    install_fakes(monkeypatch)
    monkeypatch.chdir(tmp_path)
    for d in ("snap", "work", "receipts"):
        (tmp_path / d).mkdir()
    (tmp_path / "ds.json").write_bytes(_stand_in_ds())
    hm = _module("rlg_measure")

    def run(env, *argv):
        for k in ("E4B_TRAIN_DETERMINISTIC", "CUBLAS_WORKSPACE_CONFIG", "E4B_ABSMAX_DQ", *hm.KNOBS.values()):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr(sys, "argv", ["rlg_measure.py", *argv, "--snap", "snap", "--ds", "ds.json", "--work", "work",
                                          "--r0", "receipts/capture_R0.json", "--out", "out.json"])
        hm.main()

    return run


FIXED = {"E4B_TRAIN_DETERMINISTIC": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "E4B_ABSMAX_DQ": "0"}


@pytest.mark.parametrize("env,argv,match", [
    ({}, ("capture",), "E4B_TRAIN_DETERMINISTIC=1"),
    (dict(FIXED, E4B_ABSMAX_DQ="1"), ("capture",), "E4B_ABSMAX_DQ=0"),
    (dict(FIXED, CUBLAS_WORKSPACE_CONFIG=":0:0"), ("capture",), "CUBLAS_WORKSPACE_CONFIG"),
    (FIXED, ("step", "--arm", "F"), "E4B_FUSED_ROPE=0"),
    (dict(FIXED, E4B_FUSED_ROPE="0"), ("step", "--arm", "FS"), "E4B_FUSED_ROPE=<unset>"),
    (dict(FIXED, E4B_REFERENCE_EXPERT_ORDER="descending"), ("capture",), "E4B_REFERENCE_EXPERT_ORDER unset")])
def test_an_environment_that_is_not_the_registration_s_refuses_before_the_model_loads(here, env, argv, match):
    with pytest.raises(SystemExit, match=match):
        here(env, *argv)
    assert not Path("out.json").exists()


def test_a_process_refuses_a_lock_that_is_not_the_one_r0_recorded(here):
    Path("receipts/capture_R0.json").write_text(json.dumps({"lock_file": {"lock_R0.pt": "0" * 64}}))
    torch.save({"idx": [], "w": [], "h_in": []}, "work/lock_R0.pt")
    with pytest.raises(SystemExit, match="R0's lock file hashes to"):
        here(FIXED, "step", "--arm", "C")
    assert not Path("out.json").exists()


def test_the_parser_refuses_what_the_script_must_not_pass():
    hm = _module("rlg_measure")
    parser = hm._parser()
    need = ["--snap", "s", "--ds", "d", "--work", "w", "--r0", "r", "--out", "o"]
    assert parser.parse_args(["step", "--arm", "FS", "--knob-off", "QKV", *need]).knob_off == "QKV"
    for argv in (["step", "--arm", "T", *need], ["step", "--variant", "C", *need], ["step", "--draw", "3", *need],
                 ["step", "--knob-off", "ATTN", *need], ["route", *need], ["step", "--arm", "R"]):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)
    for argv, match in ((["capture", "--arm", "C", *need], "capture is arm R's"), (["swaps", "--arm", "R", *need], "swaps run"),
                        (["step", "--arm", "F", "--knob-off", "QKV", *need], "--knob-off is arm FS's only"),
                        (["step", "--arm", "FS", "--variant", "B", *need], "arm FS runs under Variant A only")):
        old = sys.argv
        sys.argv = ["rlg_measure.py", *argv]
        try:
            with pytest.raises(SystemExit, match=match):
                hm.main()
        finally:
            sys.argv = old


def test_the_fixture_is_the_first_512_ids_of_rfm_s_rendered_rows(tmp_path):
    hm, rfm = _module("rlg_measure"), _module("rfm_measure", REPO / "bench" / "rfm")
    assert hm.ALPACA_PROMPT == rfm.ALPACA_PROMPT and (hm.BATCH * hm.SEQ, hm.SEQ) == (512, rfm.SEQ)
    tok = _Tokenizer("x")
    long = json.loads(_stand_in_ds())
    long["train"] = long["train"] * 8                      # enough rows for RFM's 2,048
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps(long))
    ids, rec = hm.build_fixture(tok, ds)
    r_ids, _r = rfm.build_fixture(tok, ds)
    assert ids == r_ids[:512] and (rec["batch"], rec["seq"]) == (2, 256)
    assert rec["token_ids_sha256"] == hashlib.sha256(b"".join(i.to_bytes(8, "little", signed=True) for i in ids)).hexdigest()


# --------------------------------------------------------------------------- #
# the stand-ins and the hooks against the source they stand in for
# --------------------------------------------------------------------------- #

def test_the_loader_stand_in_builds_the_experts_as_the_resident_load_does():
    from rlg_registered import training_source
    loader = training_source("loader.py")
    assert "base = base_cls.from_float(" in loader[1877] and "compute_dtype=dtype, blocksize=layer_blocksize," in loader[1879]
    assert "experts = ExpertsLoRA(base, r=r, alpha=alpha, dtype=dtype).to(device)" in loader[1881]


def test_the_fused_path_and_the_reference_are_the_lines_the_registration_cites():
    """fast.py at the pinned commit: the forward groups from the indices it is handed and weights with the weights it is
    handed; enable_fast_train rebinds the experts' forward only; lora.py's B starts at zero."""
    # The registration cites fast.py at its pinned commit (blob 2aed6612). Later changes to the shipped file (#2247's
    # route-plan reuse) move its lines, so the citations are read from the registered blob, kept byte for byte.
    kept = REPO / "tests" / "fixtures" / "rlg" / "fast.py.2aed6612"
    raw = kept.read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == "2aed6612216214d18c3a8259f354477fcbadb786"
    fast = raw.decode().splitlines()
    assert fast[725].startswith("def fused_experts_train_forward(lora_mod, hidden_states, top_k_index, top_k_weights):")
    assert "flat = top_k_index.reshape(-1)" in fast[759] and "sizes, expert_ids = _group_by_expert(flat, E)" in fast[762]
    assert "w = _PermGather.apply(top_k_weights, order).to(torch.float32)" in fast[833]
    assert "return _ScatterCombine.apply(down, w, order, tokens, k, input_dtype)" in fast[835]
    assert "mod.forward = types.MethodType(" in fast[958] and fast[154].startswith("FAST_TRAIN_STATS = ")
    assert "Needs a CUDA device with Triton on sm_80+" in fast[869]
    from rlg_registered import training_source
    lora = training_source("lora.py")
    assert "self.gate_up_lora_B = nn.Parameter(torch.zeros(" in lora[514] and "self.down_lora_B = nn.Parameter(torch.zeros(" in lora[516]
    prereg = (RLG / "RLG-PREREG.md").read_text()
    for cite in ("726", "760-763", "834-836", "957-961", "155-156", "515", "517", "1878-1882"):
        assert cite in prereg, cite


def test_the_tripwire_reads_the_lines_the_harness_needs():
    script = (RLG / "rlg_run.sh").read_text()
    for line in ("router_top_value /= router_top_value.sum(dim=-1, keepdim=True)", "self.gate(hidden_states_reshaped)",
                 "w = _PermGather.apply(top_k_weights, order).to(torch.float32)",
                 "compute_dtype = base.compute_dtype if base.compute_dtype is not None"):
        assert line in script, line


def test_the_driver_stages_the_dataset_builder_the_script_runs():
    assert "bench/tp4/tp4_alpaca.py" in _driver_stage()
    assert '"$W/tp4_alpaca.py"' in (RLG / "rlg_run.sh").read_text()


def test_the_manifest_template_launches_the_kit_and_its_guards_hold_on_this_tree():
    """The launcher refuses a tree in which a guard's pattern is missing. The command carries no E4B_SHA: the driver derives
    it from the launch tree. It carries the grouped-nf4-gemm pin the script refuses without."""
    t = _template()
    env, driver = _template_command()
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"] and "E4B_SHA" not in env and env["TC1_BOX"] == "A"
    assert env["GNF4_SHA"] == GNF4_PIN and f"GNF4_PIN={GNF4_PIN}" in (RLG / "rlg_run.sh").read_text()
    assert env["TC1_EXTRA_STAGE"].split() == ["bench/rlg/rlg_run.sh", "bench/rlg/rlg_measure.py", "bench/rlg/rlg_reduce.py"]
    assert t["work_id"] == "experts4bit-qlora#2211" and t["gpu"] == "RTX 5090" and t["lane_record"]["worst_usd"] == 3.6
    assert t["lane_record"]["worst_usd"] == pytest.approx(t["wallclock_h"] * t["usd_per_hour"]
                                                         + t["download_gb"] * t["max_download_usd_per_gb"])
    assert t["lane_record"]["status"] == "TEMPLATE_NO_PAID_GO"
    assert t["lane_record"]["owner_line"] == ("experts4bit-qlora#2211: none recorded yet; a run needs an owner line there naming "
                                             "the box class and a spend ceiling")
    assert {g["path"] for g in t["guards"]} >= {"bench/rlg/rlg_run.sh", "bench/rlg/rlg_reduce.py", "bench/tc1/tc1_drive.sh"}
    for g in t["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"


# --------------------------------------------------------------------------- #
# Amendment 4: the same kit on OLMoE, Mixtral and Qwen3.6, from a staged rlg_family.env
# --------------------------------------------------------------------------- #

FAMILY_NAMES = ("olmoe", "mixtral", "qwen36")
AMENDMENT_4 = (RLG / "RLG-PREREG-AMENDMENT-4.md").read_text()


def _family_table():
    return _module("rlg_family")


def _family_template(name):
    return RLG / f"family-{name}" / "rlg_manifest.json"


def _perl_bounds(run):
    """The bound each rlg_measure.py process ran under: perl's first argument after `alarm shift; exec @ARGV`."""
    path = run.root / "perl_calls.txt"
    lines = path.read_text().splitlines() if path.exists() else []
    head = "-e alarm shift; exec @ARGV "
    return [ln[len(head):].split()[0] for ln in lines if ln.startswith(head) and " rlg_measure.py " in ln]


def _staged_family_reducer(run):
    hr = _module("rlg_reduce", run.w)
    assert hr.DS_SHA256 == STAND_IN_DS_SHA
    return hr


@pytest.fixture(scope="module", params=FAMILY_NAMES)
def family_box(request, tmp_path_factory):
    """One rehearsal of the whole box side per family, from the family's own manifest template."""
    _need_box_versions()
    run = _rehearse(tmp_path_factory.mktemp(f"rlg_{request.param}_box"), _family_template(request.param))
    run.family = request.param
    return run


def test_a_family_box_finishes_and_every_receipt_binds_to_the_table(family_box):
    run, name = family_box, family_box.family
    fam = _family_table()
    row = fam.FAMILIES[name]
    summary = _exit_files(run, 0)
    for want in (f"family: {name} ({row['model']} @{row['revision']}, {row['layers']} layers), disk floor "
                 f"{row['min_disk_gb']} GB, process bound {row['proc_alarm_s']} s", "rlg tripwire OK", f"rlg family {name} ",
                 "fetch decoder OK: ", f"{name}: fetched ", "next: RLG_NEXT swaps=0", "RLG done: 11 of 11 receipts"):
        assert want in summary, (want, summary)
    assert "qwen3: " not in summary and _measured(run) == MAIN_TAGS and not _large_files(run.root)
    for log in sorted((run.w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{_evidence(run.w)}"
    assert _perl_bounds(run) == [str(row["proc_alarm_s"])] * len(MAIN_TAGS)
    hr = _staged_family_reducer(run)
    spec = hr.Spec(name)
    r0 = _receipt(run, "capture_R0")
    assert r0["family"] == fam.expected_block(name) and r0["lock_weights_dtypes"] == [row["weights_dtype"]] * row["layers"]
    for tag in MAIN_TAGS:
        rec = _receipt(run, tag)
        assert hr.binding(rec, r0, spec) == [], (tag, hr.binding(rec, r0, spec))
        assert rec["family"]["outputs"] == ["logits", "weights", "indices"] and rec["model"]["id"] == row["model"]
        assert all(e["weights_dtypes"] == [row["weights_dtype"]] for e in rec["evidence"]["layers"]), tag
        assert "max_reserved_bytes" in rec["memory"]
    r1 = _receipt(run, "step_R_A_1")
    assert r1["replay"]["equals_step"] == [] and len(r1["replay"]["evidence"]) == row["layers"]
    doc = json.loads((run.w / "rlg_verdict.json").read_text())
    assert doc["family"] == name and doc["run_void"] == [] and doc["verdicts"]["P1"] == doc["verdicts"]["P2"] == "HELD"
    a, b = fam.gated_counts(row["layers"])
    for d in doc["numbers"]["P1"]["draws"].values():
        assert (d["n_a"], d["n_b"]) == (a, b) and not d["a_void"] and not d["b_void"]
    assert set(doc["numbers"]["P6"]["fusions"]) == {"rope", "rmsnorm", "qkv", "chunked_loss", "experts"}
    assert "ROPE_TRAIN_STATS" in _receipt(run, "step_FS_A_1")["kernel_stats"]


def test_mixtral_s_leaf_and_gradient_are_fp32_and_the_others_bf16(family_box):
    """Variant A's leaf in the stock router's own dtype: R0's capture, read off the router by the probe."""
    run, name = family_box, family_box.family
    want = _family_table().FAMILIES[name]["weights_dtype"]
    assert want == ("torch.float32" if name == "mixtral" else "torch.bfloat16")
    assert _receipt(run, "capture_R0")["lock_weights_dtypes"] == [want] * _family_table().FAMILIES[name]["layers"]
    assert _receipt(run, "step_F_A_1")["family"]["weights_dtype"] == want, "the probe of the stock routers"
    rb = _receipt(run, "step_R_B_1")
    assert all(e["weights_dtypes"] == [want] for e in rb["evidence"]["layers"]), "Variant B's weights, the router's arithmetic"


def test_qwen36_s_replay_is_read_at_the_routed_experts_boundary(family_box):
    run, name = family_box, family_box.family
    r1 = _receipt(run, "step_R_A_1")
    extra = {"experts_out", "experts_in_grad", "experts_out_grad"}
    if name != "qwen36":
        assert not extra & set(r1["hashes"]["layers"][0]) and "xin" not in r1["evidence"]["layers"][0]["fires"]
        return
    assert all(extra <= set(h) and all(h[k] for k in extra) for h in r1["hashes"]["layers"])
    for tag in ("step_R_A_1", "step_C_A_1", "step_F_A_1"):
        for e in _receipt(run, tag)["evidence"]["layers"]:
            assert (e["fires"]["xin"], e["fires"]["xout"]) == (1, 1), tag
    assert all(e["experts_out_recompute_equal"] for e in r1["evidence"]["layers"])
    assert r1["family"]["shared_expert"] is True and r1["replay"]["equals_step"] == []
    fts = _receipt(run, "step_F_A_1")["kernel_stats"]["FAST_TRAIN_STATS"]
    assert any("gated_delta_rule" in f for f in fts["recurrent_fallbacks"]), "the DeltaNet layers on the torch path"


@pytest.fixture(scope="module", params=("olmoe", "mixtral"))
def mutant_family_box(request, tmp_path_factory):
    """A family box with the LoRA scaling applied twice at MUTANT_LAYER of the fused path (arm F and its swaps)."""
    _need_box_versions()
    run = _rehearse(tmp_path_factory.mktemp(f"rlg_{request.param}_mutant"), _family_template(request.param),
                    RLG_SMOKE_MUTANT="1")
    run.family = request.param
    return run


def test_a_family_mutant_fails_the_gate_runs_the_real_swaps_and_is_localised(mutant_family_box):
    run = mutant_family_box
    summary = _exit_files(run, 0)
    assert "next: RLG_NEXT swaps=1" in summary and "RLG done: 11 of 11 receipts" in summary, summary
    assert _measured(run)[:11] == MAIN_TAGS and _measured(run)[11:13] == ["swaps_C", "swaps_F"]
    doc = json.loads((run.w / "rlg_verdict.json").read_text())
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["verdicts"]["P2"] == "HELD" and doc["verdicts"]["P5"] == "REPORTED"
    loc = doc["numbers"]["P1"]["localisation"]
    assert loc["replay_layers"] == [MUTANT_LAYER] and loc["swap_sites"] == [MUTANT_LAYER] and loc["refused_layers"] == []
    n = _family_table().FAMILIES[run.family]["layers"]
    for arm in ("C", "F"):
        assert [s["layer"] for s in _receipt(run, f"swaps_{arm}")["sites"]] == list(range(n))
    assert not _large_files(run.root)


def _stage_family_file(text):
    def edit(w):
        (w / "rlg_family.env").write_bytes(text)
    return edit


def _rehearse_edited(root, template, edit, **more_env):
    """A rehearsal whose staged files are edited after staging (a bad family file, a table that cites a missing line)."""
    w, runner, env = _stage(root, template, **more_env)
    edit(w)
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=3000)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


@pytest.mark.parametrize("text", [b"RLG_FAMILY=gptoss\n", b"RLG_FAMILY=olmoe\r\n", b"RLG_FAMILY=olmoe\nRLG_FAMILY=qwen36\n",
                                  b"RLG_FAMILY=olm\xffoe\n"])
def test_a_family_file_the_table_refuses_stops_the_box_before_the_install(tmp_path, text):
    bad = _rehearse_edited(tmp_path, _family_template("olmoe"), _stage_family_file(text))
    summary = _exit_files(bad, 9)
    assert "FAMILY REFUSED: rlg_family: " in summary, summary
    assert [Path(c["argv"][0]).name for c in bad.calls] == ["rlg_family.py"] and not _large_files(bad.root)


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_a_family_box_under_its_own_disk_floor_is_refused_before_the_install(tmp_path, name):
    floor = _family_table().FAMILIES[name]["min_disk_gb"]
    bad = _rehearse(tmp_path, _family_template(name), RLG_SMOKE_FREE_GB=str(floor - 1))
    summary = _exit_files(bad, 13)
    assert f"BOX REFUSED: {floor - 1} GB free on " in summary and f"< {floor} GB" in summary
    assert [Path(c["argv"][0]).name for c in bad.calls] == ["rlg_family.py"]


@pytest.mark.parametrize("name,line", [("mixtral", "router_scores = router_top_value"),
                                       ("qwen36", "expert_output = expert_output + shared_expert_output"),
                                       ("olmoe", "return router_logits, router_scores, router_indices")])
def test_the_tripwire_refuses_a_family_whose_router_or_block_does_not_hold_the_table_s_lines(tmp_path, name, line):
    """The staged table cites a line the installed transformers does not hold (each family's router or block, its return
    order included): the tripwire stops the box (9) before the model is fetched."""
    def edit(w):
        t = (w / "rlg_family.py").read_text()
        assert line in t
        (w / "rlg_family.py").write_text(t.replace(line, line + "  # not in transformers", 1))
    _need_box_versions()
    bad = _rehearse_edited(tmp_path, _family_template(name), edit)
    summary = _exit_files(bad, 9)
    assert "TRIPWIRE FAIL" in summary and "is not the family's" in (bad.w / "logs" / "tripwire.log").read_text()
    assert not any("snapshot_download" in " ".join(c["argv"]) for c in bad.calls)


def test_rlg_measure_refuses_a_family_file_the_table_refuses_before_the_model_loads(here, monkeypatch):
    def reached(*a, **k):
        raise AssertionError("the model loaded")
    import experts4bit_qlora
    monkeypatch.setattr(experts4bit_qlora, "load_moe_4bit_streaming", reached)
    Path("rlg_family.env").write_text("RLG_FAMILY=granite\n")
    with pytest.raises(SystemExit, match="rlg_family.env: 'granite' is not a registered family"):
        here(FIXED, "capture")
    assert not Path("out.json").exists()


def test_the_probe_reads_the_loaded_router_not_the_table(here, monkeypatch):
    """A Mixtral router whose weights came back bf16 (not the stock fp32) is recorded as what it is, and the reducer
    refuses the receipt: the dtype is read off the router, not assumed from the table."""
    from transformers.models.mixtral import modeling_mixtral as mx
    stock = mx.MixtralTopKRouter.forward

    def cast(self, hidden_states):
        logits, scores, idx = stock(self, hidden_states)
        return logits, scores.to(logits.dtype), idx
    monkeypatch.setattr(mx.MixtralTopKRouter, "forward", cast)
    shutil.copy(TOPOLOGY / FAMILY_FIXTURES["mistralai/Mixtral-8x7B-Instruct-v0.1"] / "config.json", "snap/config.json")
    Path("rlg_family.env").write_text("RLG_FAMILY=mixtral\n")
    here(FIXED, "capture")
    rec = json.loads(Path("out.json").read_text())
    assert rec["family"]["weights_dtype"] == "torch.bfloat16" and rec["lock_weights_dtypes"][0] == "torch.bfloat16"
    hr = _module("rlg_reduce")
    why = hr.binding(rec, rec, hr.Spec("mixtral"))
    assert any("family block is not the staged family's (mixtral): " in w and "weights_dtype" in w for w in why), why


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_each_family_template_stages_its_files_and_declares_its_box(name):
    t = _template(_family_template(name))
    env, driver = _template_command(_family_template(name))
    fam = _family_table()
    row = fam.FAMILIES[name]
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"] and "E4B_SHA" not in env and env["TC1_BOX"] == "A"
    assert env["GNF4_SHA"] == GNF4_PIN and env["TC1_RUNNER"] == "rlg_run.sh"
    assert env["TC1_EXTRA_STAGE"].split() == ["bench/rlg/rlg_run.sh", "bench/rlg/rlg_measure.py", "bench/rlg/rlg_reduce.py",
                                              "bench/rlg/rlg_family.py", f"bench/rlg/family-{name}/rlg_family.env"]
    assert fam.parse((RLG / f"family-{name}" / "rlg_family.env").read_text()) == name
    box = {"olmoe": ("rlg-olmoe-5090-1", "RTX 5090", 2.0), "mixtral": ("rlg-mixtral-l40s-1", "L40S", 2.0),
           "qwen36": ("rlg-qwen36-l40s-1", "L40S", 3.0)}[name]
    assert (t["run_id"], t["gpu"], t["wallclock_h"], t["usd_per_hour"]) == (*box, 1.0)
    assert t["lane_record"]["min_disk_gb"] == row["min_disk_gb"] and t["vast_disk_gb"] >= row["min_disk_gb"] + 20
    assert t["lane_record"]["worst_usd"] == pytest.approx(t["wallclock_h"] * t["usd_per_hour"]
                                                         + t["download_gb"] * t["max_download_usd_per_gb"])
    assert t["lane_record"]["status"] == "TEMPLATE_NO_PAID_GO" and t["work_id"] == "experts4bit-qlora#2211"
    row_line = [ln for ln in AMENDMENT_4.splitlines() if ln.startswith(f"| `{box[0]}` ")]
    assert len(row_line) == 1 and f"**{t['lane_record']['worst_usd']:.2f} USD**" in row_line[0], row_line
    assert f"{row['min_disk_gb']} GB" in row_line[0] and box[1] in row_line[0]
    for g in t["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"
    assert {g["path"] for g in t["guards"]} >= {"bench/rlg/RLG-PREREG-AMENDMENT-4.md", "bench/rlg/rlg_family.py",
                                                f"bench/rlg/family-{name}/rlg_family.env", "bench/rlg/rlg_run.sh"}


def test_the_family_downloads_cover_their_checkpoints_and_the_costs_add_up():
    fetched = {"olmoe": 13.84, "mixtral": 93.41, "qwen36": 71.93}           # RFM Amendment 4's sums, GB
    total = 0.0
    for name, gb in fetched.items():
        t = _template(_family_template(name))
        assert t["download_gb"] >= gb and f"{gb:.2f} GB" in AMENDMENT_4
        total += t["lane_record"]["worst_usd"]
    assert round(total, 2) == 12.20 and "**12.20 USD**" in AMENDMENT_4


def test_without_a_family_file_the_receipts_carry_the_registration_s_fields_in_their_order(box):
    """The receipts' top-level fields, the model block's and the env block's, in order, as ad9b44b5's rehearsal wrote them
    (Amendment 4 adds fields only for a family)."""
    want_top = ["schema", "stage", "arm", "variant", "draw", "knob_off", "env", "reference_order_calls", "model", "prep",
                "adapters_sha256_now", "ckpt_offload", "fixture", "versions", "gpu", "timings", "lock_file", "evidence", "hashes",
                "loss"]
    want_model = ["id", "snapshot", "n_layers", "n_experts", "top_k", "norm_topk_prob", "output_router_logits",
                  "router_weight_dtype", "training", "gradient_checkpointing", "trainable", "attn_implementation"]
    r0 = _receipt(box, "capture_R0")
    assert list(r0) == want_top + ["lock_sets_sha256", "peak_bytes"] and list(r0["model"]) == want_model
    f1 = _receipt(box, "step_F_A_1")
    assert list(f1) == want_top[:-4] + ["kernel_stats", "lock_file", "evidence", "hashes", "loss", "stats", "replay", "saved",
                                        "peak_bytes"]
    assert set(f1["kernel_stats"]) == {"DGRAD_STATS", "LORA_PATH_STATS", "RMSNORM_TRAIN_STATS", "TRAIN_QKV_STATS",
                                       "CHUNKED_LM_LOSS_STATS", "FAST_TRAIN_STATS", "COMBINE_STATS"}
    for tag in MAIN_TAGS:
        rec = _receipt(box, tag)
        assert "family" not in rec and "memory" not in rec and "lock_weights_dtypes" not in rec
        assert all("weights_dtypes" not in e for e in rec["evidence"]["layers"])
        assert all(set(h) == set(_module("rlg_reduce").HASHED) for h in rec["hashes"]["layers"])
    assert _perl_bounds(box) == ["2400"] * len(MAIN_TAGS)


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))
