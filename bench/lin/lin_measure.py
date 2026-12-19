# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN (bench/lin/LIN-PREREG.md and its Amendments 1 to 3, #2242): ONE arm per call -- the package trainer, run
unchanged, with recorders, on the fused expert path (Amendment 3: ``FAST_TRAIN=1``).

    python lin_measure.py --draw normal --rank 2 --seed 0 --model <snapshot dir> --revision <sha> \
        --adapters <scratch dir> --out receipts/lin_s0_r2_normal.json
    python lin_measure.py --preflight --draw normal --rank 16 --seed 0 ... --out receipts/lin_pre_s0_r16_normal.json

The process sets the trainer's environment to the registration's (``MODEL`` = the pinned snapshot's directory, whose
name is its revision; ``E4B_LORA_INIT``, ``R``, ``ALPHA`` = 2 R, ``SEED``; ``LR`` 2e-4, ``STEPS`` 200, ``GRAD_ACCUM`` 4,
``SEQ`` 192, ``N_TRAIN`` 2000, ``EVAL_EVERY`` 50; ``FAST_TRAIN`` 1, Amendment 3's path; ``OUT``, where the trainer saves
its adapters, is a scratch directory outside the run's), refuses any other variable the trainer reads (a ``FAST_TRAIN``
other than 1 among them), imports ``experts4bit_qlora.train``, refuses if the trainer would not take the fused expert
path (``FAST_TRAIN`` read off, ``LAYER_MAJOR`` or ``OFFLOAD_EXPERTS`` on), and runs its ``main()`` in this process, as
``python -m experts4bit_qlora.train`` would. Before ``main()`` starts it installs these
recorders; none changes a value the trainer computes:

* ``torch.nn.utils.clip_grad_norm_`` is wrapped: the call is the same, and the global norm it returns (taken before it
  clips) is kept with the max norm it was given;
* an optimizer step pre-hook and post-hook (``torch.optim.optimizer.register_optimizer_step_pre_hook`` / ``_post_hook``),
  for the trainer's one optimizer. Per step: the learning rate the step used, the training loss (the trainer's own sum
  ``loss / GRAD_ACCUM`` over the step's micro-batches, from the losses the model returned), the pre-clip norm, whether it
  clipped (norm > max norm), and the step's wall time (the first training forward of the step to the end of
  ``opt.step()``, CUDA-synchronized at the end). At steps 1 and 2 also the clip factor ``a = min(1, max_norm / norm)``
  (Amendment 1, section 3), and ``k = a_1 / a_2``. Before step 1, every ``ExpertsLoRA`` ``A`` is copied to host memory
  (``A_0``). Before the FIRST step whose learning rate is above zero, every ``ExpertsLoRA`` ``B`` is copied to host
  memory; after that step the RMS of ``B``'s update and ``||dW||_F`` per module, ``dW = (alpha / r) B A`` with ``trace((B^T
  B)(A A^T))`` on the r x r products, are pooled over layers and experts, separately for gate/up and down. After the last
  step: ``||A_T - A_0||_F / ||A_0||_F`` pooled the same way;
* a forward pre-hook and hook on the model (training forwards only: training mode and grad enabled) for the step's start
  and each micro-batch's loss; at the first training forward, and again at the first ``B`` gradient of the first
  backward, whether 0.60.0's two defaults read as on (Amendment 3, section 5: ``offload.backward_prefetch_requested()``,
  and whether the backward index cache holds grouped-nf4-gemm's memo);
* ``register_post_accumulate_grad_hook`` on every ``ExpertsLoRA`` ``B``: at the first backward, the norm of each ``B``
  gradient (pooled to an RMS over layers and experts, gate/up and down apart); removed before step 1;
* the trainer's module-level ``load_moe_4bit_streaming`` (to reach the model it returns), ``eval_loss`` (its return value,
  the optimizer step it was taken at and its wall time), ``encode_alpaca`` (a sha256 of the encoded rows) and ``log`` (the OOM back-off
  lines and the peak allocated memory read when the trainer logs "training done", the figure it prints) are wrapped.

One JSON receipt (``lin-receipt/3``): the arm, the environment, the installed package (its VCS commit, the package tree
id the box's tripwire derived, a sha256 over the installed ``.py`` files), the model's revision and topology, the
training path the trainer took (its ``path`` block, Amendment 3, section 7: ``fast_train``; the fused engagement --
``FAST_TRAIN_STATS``' patched, skipped and recurrent fallbacks, the modules rebound and their dgrad backward; each 0.60.0
default's environment value, state, reading at the first forward and backward, counters and whether it engaged), the
kernels' counters beside it (``kernels``: grouped-nf4-gemm's route and LoRA-delta counters and the fused rotary,
RMSNorm, q/k/v and chunked-loss counters, which depend on the routing), every number above, the peak memory, and the
process's time split: ``load_s`` is all of
it that is neither an optimizer step nor an evaluation (start-up, the model load, the generations, the adapter saves),
with the mean step and evaluation times, and ``box_setup_s``, the box's time before this process (``LIN_BOX_STARTED``,
set by lin_run.sh). Floats that are not finite are written as the strings ``"nan"``, ``"inf"`` and ``"-inf"``.

Pre-flight (``--preflight``; Amendment 1, section 5, and Amendment 3, section 8): the arm r = 16, ``normal``, ``SEED`` 0
with ``STEPS`` 20 and ``EVAL_EVERY`` 10, everything else registered. Its receipt (``lin-preflight/2``, named ``lin_pre_s0_r16_normal.json``)
feeds lin_plan.py's box plan and nothing else: lin_reduce.py never reads it.

Rehearsal (never a reading): ``LIN_REHEARSAL=1`` lets ``LIN_REHEARSAL_STEPS``, ``LIN_REHEARSAL_EVAL_EVERY``,
``LIN_REHEARSAL_N_TRAIN`` and ``LIN_REHEARSAL_TOKEN_BUDGET`` replace the registered values (the last the trainer's
default) and lets the revision be any; the receipt says so and the
reducer voids it unless it runs with ``--rehearsal``. A CPU rehearsal supplies its own stand-ins for CUDA and for
grouped-nf4-gemm's frozen grouped GEMM (tests/test_lin_measure_smoke.py); this file has none.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

DRAWS = ("normal", "fanin_uniform", "fanin_normal")
RANKS = (2, 4, 8, 16)
SEEDS = (0, 1, 2)
MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
REVISION = "995ad96eacd98c81ed38be0c5b274b04031597b0"
REGISTERED = {"LR": "2e-4", "STEPS": "200", "GRAD_ACCUM": "4", "SEQ": "192", "N_TRAIN": "2000", "EVAL_EVERY": "50"}
PATH_ENV = {"FAST_TRAIN": "1"}                       # Amendment 3, section 2: every arm on the fused expert path
PROJ = ("gate_up", "down")
SCHEMA = "lin-receipt/3"
PREFLIGHT_SCHEMA = "lin-preflight/2"
PREFLIGHT_ENV = {"STEPS": "20", "EVAL_EVERY": "10"}  # Amendment 1, section 5
PREFLIGHT_ARM = {"rank": 16, "draw": "normal", "seed": 0}
CLIP_STEPS = (1, 2)                                  # Amendment 1, section 3: the clip factors at AdamW's two steps
# Every variable experts4bit_qlora/train.py reads, and the prefixes of the package's and the kernel package's levers. The
# process sets the registration's; any other that is set when it starts is refused (the box script refuses them first).
TRAINER_VARS = ("MODEL", "SEQ", "STEPS", "GRAD_ACCUM", "TOKEN_BUDGET", "LR", "R", "ALPHA", "N_TRAIN", "EVAL_EVERY",
                "TRAIN_EXPERTS", "TRAIN_ATTENTION", "TRAIN_ATTN_4BIT", "TRAIN_ROUTER", "DO_GEN", "OFFLOAD_EXPERTS",
                "OFFLOAD_PIN", "LAYER_MAJOR", "FAST_TRAIN", "QUANT_TYPE", "OUT", "SEED", "TRAIN_ARENA", "TRAIN_VRAM_FRAC",
                "TR1_PROFILE_OUT", "TR1_CENSUS_OUT", "TRITON_INTERPRET")
LEVER_PREFIXES = ("E4B_", "GNF4_", "NF4_QLORA_")
PASSED_THROUGH = ("E4B_SHA", "GNF4_SHA")            # the launcher's two pins: names, not levers
REHEARSAL_KNOBS = {"LIN_REHEARSAL_STEPS": "STEPS", "LIN_REHEARSAL_EVAL_EVERY": "EVAL_EVERY",
                   "LIN_REHEARSAL_N_TRAIN": "N_TRAIN", "LIN_REHEARSAL_TOKEN_BUDGET": "TOKEN_BUDGET"}


def tag(seed, rank, draw, preflight=False):
    return f"lin_{'pre_' if preflight else ''}s{seed}_r{rank}_{draw}"


def rehearsal():
    """The rehearsal's overrides, or None on a reading."""
    if os.environ.get("LIN_REHEARSAL") != "1":
        return None
    return {k: os.environ[k] for k in REHEARSAL_KNOBS if os.environ.get(k)}


def trainer_env(draw, rank, seed, model, adapters, preflight=False):
    """The trainer's environment for one arm: the registration's (the pre-flight's 20 steps), and only it."""
    env = {**REGISTERED, **PATH_ENV}
    if preflight:
        env.update(PREFLIGHT_ENV)
    for knob, value in (rehearsal() or {}).items():
        env[REHEARSAL_KNOBS[knob]] = str(int(value))
    env.update(MODEL=str(model), E4B_LORA_INIT=draw, R=str(rank), ALPHA=str(2 * rank), SEED=str(seed), OUT=str(adapters))
    return env


def foreign_env(want, environ=None):
    """Trainer variables and levers set to anything but what ``want`` sets them to (sorted names)."""
    environ = os.environ if environ is None else environ
    out = []
    for k, v in environ.items():
        if k in PASSED_THROUGH:
            continue
        if (k in TRAINER_VARS or k.startswith(LEVER_PREFIXES)) and want.get(k) != v:
            out.append(k)
    return sorted(out)


def files_digest(root):
    """sha256 over ``<relative path> <sha256>`` lines of every ``.py`` file under ``root`` (no ``__pycache__``), sorted:
    the installed package and the lane head's tree compare equal exactly when their Python files are the same bytes."""
    root = Path(root)
    lines = []
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        lines.append(f"{p.relative_to(root).as_posix()} {hashlib.sha256(p.read_bytes()).hexdigest()}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest(), len(lines)


def package_identity():
    import importlib.metadata as md

    import experts4bit_qlora
    digest, n = files_digest(Path(experts4bit_qlora.__file__).resolve().parent)
    commit = None
    try:
        direct = json.loads(md.distribution("experts4bit-qlora").read_text("direct_url.json") or "{}")
        commit = direct.get("vcs_info", {}).get("commit_id")
    except Exception:                                   # noqa: BLE001  (an editable or source tree has none)
        commit = None
    try:
        version = md.version("experts4bit-qlora")
    except Exception:                                   # noqa: BLE001
        version = getattr(experts4bit_qlora, "__version__", None)
    return {"e4b_commit": commit, "package_tree": os.environ.get("LIN_PACKAGE_TREE"), "package_files_sha256": digest,
            "package_py_files": n, "version": version}


def finite(x):
    """A JSON-safe number: non-finite floats as strings."""
    if isinstance(x, float) and not math.isfinite(x):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    return x


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return finite(obj)


def clip_factor(norm, max_norm):
    """Amendment 1's clip factor ``min(1, max_norm / norm)``: the factor clipping scales the step's gradient by (1 when it
    does not clip; None when the step recorded no norm)."""
    if norm is None or max_norm is None:
        return None
    if not math.isfinite(norm):
        return float("nan")
    return 1.0 if norm <= max_norm else max_norm / norm


def clip_record(clip):
    """The steps-1-and-2 block: each step's norm and factor, and ``k = a_1 / a_2``."""
    a1, a2 = (clip.get(str(s), {}).get("a") for s in CLIP_STEPS)
    k = a1 / a2 if isinstance(a1, float) and isinstance(a2, float) and a2 and math.isfinite(a2) else None
    return {**{str(s): clip.get(str(s)) for s in CLIP_STEPS}, "k": k}


def defaults_060():
    """Whether 0.60.0's two defaults read as on right now: backward prefetch (``offload.backward_prefetch_requested()``)
    and the backward index cache (its grouped-nf4-gemm memo held). Absent modules read False: they cannot engage."""
    out = {"backward_prefetch": False, "backward_index_cache": False}
    try:
        from experts4bit_qlora.engines import offload
        out["backward_prefetch"] = bool(offload.backward_prefetch_requested())
        from experts4bit_qlora.engines import index_cache
        out["backward_index_cache"] = index_cache.HELD.get("ng") is not None
    except ImportError:
        pass
    return out


def kernel_counters():
    """The kernels' counters after the run, read only (Amendment 3, section 7: beside the path block, since they depend on
    the routing): grouped-nf4-gemm's training-GEMM route and LoRA-delta path, and the fusions that ride the fused path."""
    import importlib
    out = {}
    for key, module, attr in (("route", "nf4_route", "ROUTE_STATS"), ("dgrad", "nf4_qlora", "DGRAD_STATS"),
                              ("lora_path", "nf4_qlora", "LORA_PATH_STATS"),
                              ("rmsnorm", "experts4bit_qlora.engines.rmsnorm_train", "RMSNORM_TRAIN_STATS"),
                              ("rope", "experts4bit_qlora.engines.rope_train", "ROPE_TRAIN_STATS"),
                              ("qkv", "experts4bit_qlora.engines.train_qkv_fuse", "TRAIN_QKV_STATS"),
                              ("chunked_lm_loss", "experts4bit_qlora.engines.chunked_lm_loss", "CHUNKED_LM_LOSS_STATS")):
        try:
            value = getattr(importlib.import_module(module), attr)
            out[key] = json.loads(json.dumps(value, default=str, sort_keys=True))
        except Exception as exc:                        # noqa: BLE001  (a counter the installed packages lack)
            out[key] = f"unread: {type(exc).__name__}"
    return out


def _rows_sha256(ds):
    h, n = hashlib.sha256(), 0
    for ex in ds:
        h.update(json.dumps([list(ex["input_ids"]), list(ex["labels"])], separators=(",", ":")).encode())
        h.update(b"\n")
        n += 1
    return h.hexdigest(), n


class Recorder:
    """The recorders. ``install(train)`` wraps the trainer's module-level names and torch's clip function and registers
    the optimizer hooks; ``uninstall()`` undoes all of it."""

    def __init__(self, torch, train):
        self.torch, self.train = torch, train
        self.grad_accum, self.total_steps = int(train.GRAD_ACCUM), int(train.STEPS)
        self.model = self.cfg = self.optimizer = None
        self.experts = []
        self.calls, self.steps, self.pending, self.pending_norm, self.step_start = 0, [], [], None, None
        self.fb_norms = {p: [] for p in PROJ}
        self.fb_n = {p: 0 for p in PROJ}
        self.fb_seen, self.fb_handles, self.fb_params = set(), [], 0
        self.a0 = self.b_before = self.first_nonzero = self.a_drift = None
        self.b_before_step = None
        self.evals, self.ooms, self.data, self.peak_training_done = [], [], {}, None
        self.eval_walls, self.clip = [], {}
        self.flags_at = {"forward": None, "backward": None}   # Amendment 3, section 5: the 0.60.0 defaults as they read
        self._undo, self._hooks = [], []

    # -- the wrappers ---------------------------------------------------------------------------------------------- #
    def _patch(self, obj, name, new):
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, new)

    def install(self):
        torch, train, rec = self.torch, self.train, self
        real_clip, real_load = torch.nn.utils.clip_grad_norm_, train.load_moe_4bit_streaming
        real_eval, real_encode, real_log = train.eval_loss, train.encode_alpaca, train.log

        def clip_grad_norm_(parameters, max_norm, *a, **k):
            total = real_clip(parameters, max_norm, *a, **k)
            rec.pending_norm = (total.detach().clone() if torch.is_tensor(total) else float(total), float(max_norm))
            return total

        def load_moe_4bit_streaming(*a, **k):
            model, cfg = real_load(*a, **k)
            rec.attach(model, cfg)
            return model, cfg

        def eval_loss(model, eval_data):
            t0 = time.perf_counter()
            value = real_eval(model, eval_data)
            rec.eval_walls.append(time.perf_counter() - t0)
            rec.evals.append([rec.calls, float(value)])
            return value

        def encode_alpaca(tokenizer, split):
            ds = real_encode(tokenizer, split)
            digest, n = _rows_sha256(ds)
            rec.data[split] = {"rows": n, "sha256": digest}
            return ds

        def log(msg, *a, **k):
            text = str(msg)
            if text.lstrip().startswith("[oom]"):
                rec.ooms.append({"after_step": rec.calls, "line": text.strip()})
            if text.startswith("training done"):
                rec.peak_training_done = int(torch.cuda.max_memory_allocated())
            return real_log(msg, *a, **k)

        self._patch(torch.nn.utils, "clip_grad_norm_", clip_grad_norm_)
        for name, fn in (("load_moe_4bit_streaming", load_moe_4bit_streaming), ("eval_loss", eval_loss),
                         ("encode_alpaca", encode_alpaca), ("log", log)):
            self._patch(train, name, fn)
        import torch.optim.optimizer as opt_mod
        self._hooks.append(opt_mod.register_optimizer_step_pre_hook(self._pre))
        self._hooks.append(opt_mod.register_optimizer_step_post_hook(self._post))
        return self

    def uninstall(self):
        for h in self._hooks + self.fb_handles:
            h.remove()
        self._hooks, self.fb_handles = [], []
        for obj, name, old in reversed(self._undo):
            setattr(obj, name, old)
        self._undo = []

    # -- the model ------------------------------------------------------------------------------------------------- #
    def attach(self, model, cfg):
        from experts4bit_qlora.lora import ExpertsLoRA
        torch, rec = self.torch, self
        self.model, self.cfg = model, cfg
        self.experts = [(n, m) for n, m in model.named_modules() if isinstance(m, ExpertsLoRA)]

        def pre(module, args):
            if module.training and torch.is_grad_enabled() and rec.step_start is None:
                if rec.flags_at["forward"] is None:
                    rec.flags_at["forward"] = defaults_060()
                torch.cuda.synchronize()
                rec.step_start = time.perf_counter()

        def post(module, args, output):
            if module.training and torch.is_grad_enabled():
                loss = getattr(output, "loss", None)
                if loss is not None:
                    rec.pending.append(loss.detach())

        self._hooks.append(model.register_forward_pre_hook(pre))
        self._hooks.append(model.register_forward_hook(post))
        for _, m in self.experts:
            for proj in PROJ:
                p = getattr(m, f"{proj}_lora_B")
                self.fb_handles.append(p.register_post_accumulate_grad_hook(self._first_backward(proj)))
                self.fb_params += 1

    def _first_backward(self, proj):
        torch = self.torch

        def hook(p):
            if id(p) in self.fb_seen or p.grad is None:
                return
            if self.flags_at["backward"] is None:
                self.flags_at["backward"] = defaults_060()
            self.fb_seen.add(id(p))
            self.fb_norms[proj].append(torch.linalg.vector_norm(p.grad.detach(), dtype=torch.float32))
            self.fb_n[proj] += p.grad.numel()
        return hook

    def _host(self, which):
        return {proj: [getattr(m, f"{proj}_lora_{which}").detach().to("cpu", copy=True) for _, m in self.experts]
                for proj in PROJ}

    # -- the optimizer hooks --------------------------------------------------------------------------------------- #
    def _pre(self, optimizer, args, kwargs):
        if self.optimizer is None:
            self.optimizer = optimizer
        if optimizer is not self.optimizer:
            return
        k = self.calls + 1
        if k == 1:
            for h in self.fb_handles:
                h.remove()
            self.fb_handles = []
            self.a0 = self._host("A")
        if self.b_before_step is None and float(optimizer.param_groups[0]["lr"]) > 0:
            self.b_before_step = k
            self.b_before = self._host("B")

    def _post(self, optimizer, args, kwargs):
        if optimizer is not self.optimizer:
            return
        torch = self.torch
        self.calls += 1
        k = self.calls
        torch.cuda.synchronize()
        now = time.perf_counter()
        wall = None if self.step_start is None else now - self.step_start
        self.step_start = None
        micro = [float(x) for x in self.pending]
        self.pending = []
        use = micro[-self.grad_accum:]
        loss = 0.0
        for v in use:                                   # the trainer's own sum: loss_acc += out.loss.item() / GRAD_ACCUM
            loss += v / self.grad_accum
        norm, max_norm = (None, None) if self.pending_norm is None else self.pending_norm
        self.pending_norm = None
        norm = None if norm is None else float(norm)
        if k in CLIP_STEPS:
            self.clip[str(k)] = {"norm": norm, "max_norm": max_norm, "a": clip_factor(norm, max_norm)}
        self.steps.append({"step": k, "lr": float(optimizer.param_groups[0]["lr"]), "loss": loss, "micro_losses": use,
                           "micro_count": len(micro), "grad_norm": norm, "max_norm": max_norm,
                           "clipped": None if norm is None else bool(norm > max_norm), "wall_s": wall})
        if k == self.b_before_step:
            self.first_nonzero = self._update(k, float(optimizer.param_groups[0]["lr"]))
        if k == self.total_steps:
            self.a_drift = self._drift()

    def _update(self, k, lr):
        torch = self.torch
        out = {"step": k, "lr": lr, "b_update": {}, "delta_w": {}}
        for proj in PROJ:
            ss, n, per_layer = [], 0, []
            for (_, m), b0 in zip(self.experts, self.b_before[proj]):
                B = getattr(m, f"{proj}_lora_B").detach()
                A = getattr(m, f"{proj}_lora_A").detach()
                d = B.double() - b0.to(B.device).double()
                ss.append(float(d.square().sum()))
                n += d.numel()
                Bd, Ad = B.double(), A.double()
                btb = torch.bmm(Bd.transpose(1, 2), Bd)            # [E, r, r]
                aat = torch.bmm(Ad, Ad.transpose(1, 2))            # [E, r, r]
                per_layer.append(float(m.scaling) ** 2 * float((btb * aat).sum()))   # sum_e trace((B^T B)(A A^T))
            s = math.fsum(ss)
            out["b_update"][proj] = {"sum_sq": s, "n": n, "rms": math.sqrt(s / n) if n else None}
            t = math.fsum(per_layer)
            out["delta_w"][proj] = {"sum_sq": t, "fro": math.sqrt(t), "per_layer_sq": per_layer}
        self.b_before = None
        return out

    def _drift(self):
        out = {}
        for proj in PROJ:
            diff, base = [], []
            for (_, m), a0 in zip(self.experts, self.a0[proj]):
                a = getattr(m, f"{proj}_lora_A").detach().double()
                a0d = a0.to(a.device).double()
                diff.append(float((a - a0d).square().sum()))
                base.append(float(a0d.square().sum()))
            d, b = math.fsum(diff), math.fsum(base)
            out[proj] = {"diff_sq": d, "a0_sq": b, "rel": math.sqrt(d / b) if b else None}
        return out

    # -- the receipt ----------------------------------------------------------------------------------------------- #
    def first_backward(self):
        out = {}
        for proj in PROJ:
            s = math.fsum(float(x) ** 2 for x in self.fb_norms[proj])
            n = self.fb_n[proj]
            out[proj] = {"sum_sq": s, "n": n, "params": len(self.fb_norms[proj]), "rms": math.sqrt(s / n) if n else None}
        out["hooked_params"] = self.fb_params
        return out

    def draw_check(self):
        from experts4bit_qlora.lora import LoRALinear
        attn = [m for m in self.model.modules() if isinstance(m, LoRALinear)] if self.model is not None else []
        out = {"lora_init": sorted({m.lora_init for _, m in self.experts}), "d_in": {}, "a0_rms": {}, "rank": None,
               "scaling": sorted({float(m.scaling) for _, m in self.experts}),
               "attention_lora_init": sorted({getattr(m, "lora_init", None) or "?" for m in attn})}
        for proj in PROJ:
            if not self.experts:
                break
            a = getattr(self.experts[0][1], f"{proj}_lora_A")
            out["d_in"][proj] = int(a.shape[-1])
            out["rank"] = int(a.shape[-2])
            if self.a0 is not None:
                s = math.fsum(float(t.double().square().sum()) for t in self.a0[proj])
                n = sum(t.numel() for t in self.a0[proj])
                out["a0_rms"][proj] = math.sqrt(s / n) if n else None
        return out

    def path(self):
        """The training path the trainer took (the same in every arm; the reducer reports whether it is)."""
        from experts4bit_qlora.lora import LoRALinear
        t, model, opt = self.train, self.model, self.optimizer
        attn = [m for m in model.modules() if isinstance(m, LoRALinear)] if model is not None else []
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) if model is not None else None
        chunked = None
        try:
            from experts4bit_qlora.engines.chunked_lm_loss import _target
            chunked = _target(model).__dict__.get("_e4b_chunked_lm_loss") is not None
        except Exception:                               # noqa: BLE001
            chunked = None
        groups = opt.param_groups if opt is not None else []
        return {
            "fast_train": bool(t.FAST_TRAIN), "layer_major": bool(t.LAYER_MAJOR), "offload_experts": bool(t.OFFLOAD_EXPERTS),
            "absmax_dq": bool(t.ABSMAX_DQ), "train_attention": bool(t.TRAIN_ATTENTION), "train_experts": bool(t.TRAIN_EXPERTS),
            "train_router": bool(t.TRAIN_ROUTER), "train_attn_4bit": bool(t.TRAIN_ATTN_4BIT), "do_gen": bool(t.DO_GEN),
            "quant_type": t.QUANT_TYPE, "token_budget": int(t.TOKEN_BUDGET), "dtype": str(t.DTYPE),
            "expert_modules": len(self.experts), "attention_adapters": len(attn), "trainable_params": trainable,
            "adapter_dtype": str(getattr(self.experts[0][1], "gate_up_lora_A").dtype) if self.experts else None,
            "chunked_lm_loss": chunked, "optimizer": type(opt).__name__ if opt is not None else None,
            "param_groups": len(groups),
            "betas": list(groups[0].get("betas", ())) if groups else None,
            "eps": groups[0].get("eps") if groups else None, "weight_decay": groups[0].get("weight_decay") if groups else None,
            "oom_backoffs": len(self.ooms),
            "fast_train_env": os.environ.get("FAST_TRAIN"),
            "fused": self.fused(),
            **self.defaults_record(),
        }

    def fused(self):
        """What ``enable_fast_train`` did (Amendment 3, section 7): its counters, and the modules it rebound."""
        try:
            from experts4bit_qlora.engines.fast import FAST_TRAIN_STATS as st
        except Exception:                               # noqa: BLE001  (a package without the fused path: nothing engaged)
            st = {}
        return {"patched": int(st.get("patched", 0)), "skipped": {str(k): int(v) for k, v in (st.get("skipped") or {}).items()},
                "recurrent_fallbacks": [str(x) for x in st.get("recurrent_fallbacks") or []],
                "rebound": sum(1 for _, m in self.experts if hasattr(m, "_e4b_train_ref")),
                "dgrad": sorted({bool(getattr(m, "_e4b_dgrad", False)) for _, m in self.experts})}

    def defaults_record(self):
        """0.60.0's backward prefetch and backward index cache as they were in this process (Amendment 3, section 5): the
        environment's value, the flag's state, its reading at the first training forward and at the first backward, its
        counters at the end, and whether any of those shows it engaged."""
        out = {}
        f, b = self.flags_at["forward"] or {}, self.flags_at["backward"] or {}
        for name in ("backward_prefetch", "backward_index_cache"):
            blk = {"env": None, "state": None, "on_at_first_forward": f.get(name), "on_at_first_backward": b.get(name),
                   "stats": {}}
            try:
                from experts4bit_qlora.engines import offload
                if name == "backward_prefetch":
                    blk.update(env=os.environ.get(offload.BPF_ENV), state=offload.flag_state(offload.BPF_ENV),
                               stats={k: int(v) for k, v in offload.BPF_STATS.items()})
                else:
                    from experts4bit_qlora.engines import index_cache
                    blk.update(env=os.environ.get(index_cache.ENV), state=index_cache.mode(),
                               stats={k: int(v) for k, v in index_cache.STATS.items()})
            except ImportError:                         # a package before 0.60.0: the default does not exist
                blk["state"] = "absent"
            except Exception as exc:                    # noqa: BLE001  (unread is not "off": the path rule refuses it)
                blk["state"] = f"unread: {type(exc).__name__}"
                blk["engaged"] = None
                out[name] = blk
                continue
            blk["engaged"] = bool(blk["on_at_first_forward"] or blk["on_at_first_backward"] or any(blk["stats"].values()))
            out[name] = blk
        return out


def _model_block(model_dir, revision, cfg):
    text = getattr(cfg, "text_config", None) or cfg
    get = lambda *names: next((getattr(text, n) for n in names if getattr(text, n, None) is not None), None)  # noqa: E731
    return {"id": MODEL_ID, "path": str(model_dir), "snapshot": Path(model_dir).name, "revision": revision,
            "commit_hash": getattr(cfg, "_commit_hash", None), "model_type": getattr(cfg, "model_type", None),
            "layers": get("num_hidden_layers"), "experts": get("num_experts", "num_local_experts"),
            "top_k": get("num_experts_per_tok"), "hidden": get("hidden_size"),
            "intermediate": get("moe_intermediate_size", "intermediate_size")}


def _parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--draw", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", required=True, help="the pinned snapshot's directory (its name is the revision)")
    ap.add_argument("--revision", required=True)
    ap.add_argument("--adapters", required=True, help="the trainer's OUT: a scratch directory outside the run's")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preflight", action="store_true", help="Amendment 1's pre-flight: r 16, normal, seed 0, 20 steps")
    return ap


def check_args(args):
    """Why these arguments are not one of the registration's arms (empty: they are)."""
    why = []
    if args.draw not in DRAWS:
        why.append(f"draw {args.draw!r} is not one of {DRAWS}")
    if args.rank not in RANKS:
        why.append(f"rank {args.rank} is not one of {RANKS}")
    if args.seed not in SEEDS:
        why.append(f"seed {args.seed} is not one of {SEEDS}")
    if rehearsal() is None and args.revision != REVISION:
        why.append(f"revision {args.revision} is not the registered {REVISION}")
    if Path(args.model).name != args.revision:
        why.append(f"the model directory {args.model} is not the snapshot of {args.revision}")
    if args.preflight and {"rank": args.rank, "draw": args.draw, "seed": args.seed} != PREFLIGHT_ARM:
        why.append(f"the pre-flight is the arm {PREFLIGHT_ARM}")
    name = f"{tag(args.seed, args.rank, args.draw, args.preflight)}.json"
    if Path(args.out).name != name:
        why.append(f"the receipt must be named {name}")
    return why


def main(argv=None):
    args = _parser().parse_args(argv)
    why = check_args(args)
    if why:
        raise SystemExit("LIN REFUSED: " + "; ".join(why))
    started = time.time()
    want = trainer_env(args.draw, args.rank, args.seed, args.model, args.adapters, args.preflight)
    bad = foreign_env(want)
    if bad:
        raise SystemExit(f"LIN REFUSED: trainer variables or levers set from outside: {', '.join(bad)}")
    os.environ.update(want)
    ident = package_identity()
    pin = os.environ.get("LIN_PACKAGE_FILES_SHA256")
    if rehearsal() is None and not (pin and ident["package_tree"]):
        raise SystemExit("LIN REFUSED: LIN_PACKAGE_TREE and LIN_PACKAGE_FILES_SHA256 come from the box's tripwire")
    if pin and pin != ident["package_files_sha256"]:
        raise SystemExit(f"LIN REFUSED: the installed package's files are {ident['package_files_sha256']}, the tripwire "
                         f"read {pin}")
    import torch

    import experts4bit_qlora.lora as lora
    import experts4bit_qlora.train as train
    if lora.LORA_INITS != DRAWS or lora.lora_init_name() != args.draw:
        raise SystemExit(f"LIN REFUSED: the package's draws are {lora.LORA_INITS}, E4B_LORA_INIT reads "
                         f"{lora.lora_init_name()!r}")
    got = {k: str(getattr(train, k)) for k in ("SEQ", "STEPS", "GRAD_ACCUM", "N_TRAIN", "EVAL_EVERY", "R", "ALPHA")}
    for k, v in got.items():
        if int(v) != int(want[k]):
            raise SystemExit(f"LIN REFUSED: the trainer read {k}={v}, the arm sets {want[k]}")
    if float(train.LR) != float(want["LR"]) or train.MODEL != want["MODEL"] or train.OUT != want["OUT"]:
        raise SystemExit("LIN REFUSED: the trainer did not read the arm's LR, MODEL or OUT")
    if not (train.FAST_TRAIN is True and train.LAYER_MAJOR is False and train.OFFLOAD_EXPERTS is False):
        raise SystemExit(f"LIN REFUSED: the trainer would not take the fused expert path (FAST_TRAIN={train.FAST_TRAIN}, "
                         f"LAYER_MAJOR={train.LAYER_MAJOR}, OFFLOAD_EXPERTS={train.OFFLOAD_EXPERTS}; Amendment 3)")
    rec = Recorder(torch, train).install()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    argv0, sys.argv = sys.argv, [train.__file__]
    error = None
    try:
        train.main()
    except BaseException as exc:                        # noqa: BLE001  (the partial receipt says what was reached)
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        sys.argv = argv0
        wall = time.time() - t0
        rec.uninstall()
        try:
            doc = receipt(args, want, ident, rec, wall, error, torch, process_s=time.time() - started, started=started)
            target = out if error is None else out.with_name(out.stem + ".partial.json")
            target.write_text(json.dumps(clean(doc), indent=1, sort_keys=True, allow_nan=False) + "\n")
        except Exception as exc:                        # noqa: BLE001  (never mask the trainer's own error)
            print(f"LIN: no receipt written: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            if error is None:
                raise
    s = doc["summary"]
    print("LIN_RECEIPT " + json.dumps(clean({"tag": out.stem, **s}), sort_keys=True), flush=True)
    return 0


def split_evals(evals, finished):
    """The trainer's evaluations by the optimizer step they followed: the first is step 0's (before training), the ones
    inside the loop are keyed by their step, and the last, after the loop, is ``after`` (only when ``main()`` returned)."""
    calls = list(evals)
    after = calls.pop()[1] if finished and len(calls) >= 2 else None
    return {str(step): value for step, value in calls}, after


def timing(rec, process_s, started):
    """The process's time split (Amendment 1, section 5's terms): steps, evaluations, and the rest (``load_s``)."""
    walls = [s["wall_s"] for s in rec.steps if s["wall_s"] is not None]
    steps_s, evals_s = math.fsum(walls), math.fsum(rec.eval_walls)
    box = os.environ.get("LIN_BOX_STARTED")
    return {"process_s": process_s, "steps_s": steps_s, "step_mean_s": steps_s / len(walls) if walls else None,
            "evals": len(rec.eval_walls), "evals_s": evals_s,
            "eval_mean_s": evals_s / len(rec.eval_walls) if rec.eval_walls else None, "eval_walls_s": rec.eval_walls,
            "load_s": process_s - steps_s - evals_s,
            "box_setup_s": started - int(box) if box and box.isdigit() else None}


def receipt(args, want, ident, rec, wall, error, torch, process_s=None, started=None):
    evals = rec.evals
    at, after = split_evals(evals, error is None)
    steps = rec.steps
    walls = sorted(s["wall_s"] for s in steps if s["wall_s"] is not None)
    clipped = [s["clipped"] for s in steps if s["clipped"] is not None]
    nz = next((s["step"] for s in steps if s["lr"] > 0), None)
    try:
        device = {"name": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
                  "torch": torch.__version__}
    except Exception:                                   # noqa: BLE001  (a CPU rehearsal without a stand-in)
        device = {"name": None, "capability": None, "torch": torch.__version__}
    try:
        peak_end = int(torch.cuda.max_memory_allocated())
        reserved = int(torch.cuda.max_memory_reserved())
    except Exception:                                   # noqa: BLE001
        peak_end = reserved = None
    median = None
    if walls:
        h = len(walls) // 2
        median = walls[h] if len(walls) % 2 else (walls[h - 1] + walls[h]) / 2
    return {
        "schema": PREFLIGHT_SCHEMA if args.preflight else SCHEMA,
        "preflight": bool(args.preflight),
        "arm": {"draw": args.draw, "rank": args.rank, "seed": args.seed, "alpha": 2 * args.rank, "tag": Path(args.out).stem},
        "env": {k: v for k, v in sorted(want.items()) if k != "OUT"},
        "rehearsal": rehearsal(),
        "package": ident,
        "model": _model_block(args.model, args.revision, rec.cfg) if rec.cfg is not None else {"revision": args.revision,
                                                                                            "path": args.model},
        "path": rec.path(),
        "kernels": kernel_counters(),
        "draw_check": rec.draw_check(),
        "steps": steps,
        "first_backward": rec.first_backward(),
        "clip": clip_record(rec.clip),
        "timing": timing(rec, wall if process_s is None else process_s, started or 0.0),
        "first_nonzero_lr": rec.first_nonzero,
        "a_drift": rec.a_drift,
        "eval": {"calls": evals, "at": at, "after": after},
        "memory": {"peak_alloc_bytes": rec.peak_training_done, "peak_alloc_bytes_end": peak_end,
                   "peak_reserved_bytes_end": reserved},
        "oom_backoffs": rec.ooms,
        "data": rec.data,
        "device": device,
        "wall_s": wall,
        "error": error,
        "summary": {"steps": len(steps), "first_nonzero_lr_step": nz,
                    "clip_share": (sum(clipped) / len(clipped)) if clipped else None, "median_step_s": median,
                    "eval_final": at.get(str(rec.total_steps)),
                    "diverged": any(isinstance(s["loss"], float) and math.isnan(s["loss"]) for s in steps),
                    "clip_k": clip_record(rec.clip)["k"], "fast_train": bool(rec.train.FAST_TRAIN)},
    }


if __name__ == "__main__":
    sys.exit(main())
