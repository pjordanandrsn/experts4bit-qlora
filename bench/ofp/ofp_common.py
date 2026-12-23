"""ofp_common.py -- what lane OFP's four measurement scripts share (bench/ofp/OFP-PREREG.md).

P140's fixture (bench/p140/p140_box.py) and BIX's device readers (bench/bix/bix_box.py) are imported unchanged. An arm is
a training loop plus the one flag that makes it that arm; every other lever stays at the shipped default, and
``refuse_levers`` stops a run that inherits one from its shell.
"""
import contextlib
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (HERE, os.path.join(HERE, "..", "p140"), os.path.join(HERE, "..", "bix")):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)
import bix_box as B  # noqa: E402
import p140_box as P  # noqa: E402

EXACT = "E4B_TRAIN_EXACT_ROWS"          # PR 2319's flag: on when unset
#: arm -> (loop, moe_group, environment). A value of None means "unset": the shipped default.
ARMS = {"stock_full": ("stock", 1, {EXACT: "0"}), "stock_exact": ("stock", 1, {EXACT: None}),
        "lm1": ("layer_major", 1, {EXACT: None}), "lm4": ("layer_major", 4, {EXACT: None})}
#: names a run may carry without being a lever: E4B_OFFLOAD_STATS is the instrument, the two commits are records
ALLOWED = {"E4B_OFFLOAD_STATS", "E4B_SHA", "GNF4_SHA"}


def refuse_levers(environ=None):
    """The levers set in the environment, sorted; the caller refuses when there are any (the defaults are what is measured)."""
    env = os.environ if environ is None else environ
    return sorted(k for k in env if k.startswith(("E4B_", "GNF4_", "NF4_QLORA_")) and k not in ALLOWED)


def exact_available():
    """Whether the installed package has PR 2319's exact-row staging. Read from its source: the flag is not a public name."""
    from experts4bit_qlora.engines import offload
    return EXACT in inspect.getsource(offload)


def release_priced():
    """Whether the estimator prices the gradient grouped-nf4-gemm 0.52.0 releases earlier (PR 2319, with that kernel installed). It
    lowers the estimate at 4,096 tokens a micro-batch, so the registered estimates hold only where this is True."""
    from experts4bit_qlora import recipe
    return getattr(recipe, "_compact_grad_released", bool)() is True


def arms_here(names):
    """``(runnable, unavailable)``: an arm whose feature is not installed is named as such, never run as another arm."""
    have = exact_available()
    return [a for a in names if a != "stock_exact" or have], [a for a in names if a == "stock_exact" and not have]


@contextlib.contextmanager
def arm_env(arm):
    old = {k: os.environ.get(k) for k in ARMS[arm][2]}
    try:
        for k, v in ARMS[arm][2].items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def load_offloaded(model_dir, smoke):
    """P140's load, with nothing else set: bf16, r 16, experts offloaded and pinned, ``enable_fast_train(dgrad=True)``.
    ``smoke`` is the CPU rehearsal (fp32, unpinned, no fused path) and never a reading."""
    import torch
    from transformers import AutoTokenizer

    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.loader import load_moe_4bit_streaming
    if not smoke:
        os.environ["E4B_OFFLOAD_STATS"] = "1"
    torch.manual_seed(P.SEED)
    tok = AutoTokenizer.from_pretrained(model_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, _ = load_moe_4bit_streaming(model_dir, "cpu" if smoke else "cuda", torch.float32 if smoke else torch.bfloat16,
                                       r=P.R, alpha=P.ALPHA, offload=True, pin=not smoke, quant_type="nf4")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    if smoke:
        from experts4bit_qlora.engines.ckpt_offload import enable_checkpoint_offload
        enable_checkpoint_offload(model, explicit=False, mode="reentrant")
    else:
        from experts4bit_qlora.engines.fast import enable_fast_train
        n = enable_fast_train(model, dgrad=True)
        if n != len(off.offload_handles(model)):
            raise SystemExit(f"OFP REFUSED: enable_fast_train patched {n} of {len(off.offload_handles(model))} offloaded layers")
    return tok, pad_id, model, off.offload_handles(model)


def optimizer(params, smoke):
    import torch
    if smoke:
        return torch.optim.AdamW(params, lr=P.LR)
    import bitsandbytes as bnb
    return bnb.optim.AdamW8bit(params, lr=P.LR)


def read_rows(path, want_sha=None):
    raw = open(path, "rb").read()
    got = hashlib.sha256(raw).hexdigest()
    if want_sha and got != want_sha:
        raise SystemExit(f"OFP REFUSED: data slice sha256 {got}, registered {want_sha}")
    return json.loads(raw), got


def packed(encoded, row_tokens, n_batches, mb_rows=P.MB_ROWS):
    """``n_batches`` micro-batches of ``mb_rows`` rows of exactly ``row_tokens`` tokens: the encoded rows laid end to end
    (their labels with them), repeated when the slice is shorter. No padding, so tokens per micro-batch is exact. A micro-batch
    without a supervised token would have a NaN loss, so it is refused."""
    ids = [t for r in encoded for t in r[0]]
    lbl = [t for r in encoded for t in r[1]]
    need = row_tokens * mb_rows * n_batches
    k = -(-need // len(ids))
    ids, lbl = (ids * k)[:need], (lbl * k)[:need]
    rows = [(ids[i:i + row_tokens], lbl[i:i + row_tokens]) for i in range(0, need, row_tokens)]
    out = [rows[i:i + mb_rows] for i in range(0, len(rows), mb_rows)]
    if not all(any(t != -100 for _, labels in mb for t in labels[1:]) for mb in out):
        raise SystemExit(f"OFP REFUSED: a packed micro-batch of {row_tokens}-token rows has no supervised token")
    return out


def tokens_of(mbs):
    """Padded tokens of each micro-batch: rows times the longest row."""
    return [len(mb) * max(len(ids) for ids, _ in mb) for mb in mbs]


def memory():
    import torch
    if not torch.cuda.is_available():
        return {"peak_alloc": 0, "peak_requested": 0, "peak_reserved": 0, "allocated_after": 0}
    s = torch.cuda.memory_stats()
    return {"peak_alloc": torch.cuda.max_memory_allocated(), "peak_requested": s.get("requested_bytes.all.peak"),
            "peak_reserved": torch.cuda.max_memory_reserved(), "allocated_after": torch.cuda.memory_allocated()}


def step(model, batches, arm, handles, opt, update=True):
    """One accumulation step of ``arm``, CUDA-synchronised at both ends; the copy records are read after the wall."""
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.layer_major import layer_major_step
    loop, group, _ = ARMS[arm]
    w = P.weights_of(batches)
    off.reset_offload_stats()
    off.reset_backward_prefetch_stats()
    B._reset_peak()
    with arm_env(arm):
        B._sync()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        if loop == "stock":
            losses = []
            for b, wk in zip(batches, w):
                out = model(**b)
                (out.loss * wk).backward()
                losses.append(out.loss.detach())
        else:
            losses = layer_major_step(model, batches, w, handles=handles, moe_group=min(group, len(batches)))
        if update:
            opt.step()
        B._sync()
        wall = time.perf_counter() - t0
    st = off._STATS
    rec = {"arm": arm, "wall_s": wall, "loss": sum(float(x) * wk for x, wk in zip(losses, w)), **memory(),
           "staged_bytes": sum(c[2] for c in st.copies) if st is not None else 0, "layers": len(handles),
           "micro_batches": len(batches), "bpf": dict(off.BPF_STATS)}
    rec.update(B.staging_record())
    return rec


def binding_error(rec, on_cuda):
    """Why a step was not the arm it is named for, or None. For an arm's second and later steps: the first one also runs the
    one-time guards and learns the prefetch links. With L layers and M micro-batches (exact-row copies are recorded as ``routed``):

    - ``lm1``/``lm4``: L-1 prefetch copies, L or L+1 blocking ones (one more when no layer was resident at the start), no other;
    - ``stock_full``: blocking copies only, from 2L-1 to 2L a micro-batch;
    - ``stock_exact``: routed copies only, at least L a micro-batch.
    A CPU step records no copies; there only the prefetch counter is checked."""
    arm, n, m, by = rec["arm"], rec["layers"], rec["micro_batches"], rec["by_policy"] or {}
    major = ARMS[arm][0] == "layer_major"
    if rec["bpf"]["consumed"] != (n - 1 if major else 0):
        return f"{arm}: {rec['bpf']['consumed']} prefetched layers used, of {n} layers"
    if not on_cuda:
        return None
    if major:
        ok = set(by) == {"sync", "prefetch"} and by["prefetch"] == n - 1 and by["sync"] in (n, n + 1)
    elif arm == "stock_full":
        ok = set(by) == {"sync"} and (2 * n - 1) * m <= by["sync"] <= 2 * n * m
    else:
        ok = set(by) == {"routed"} and by["routed"] >= n * m
    return None if ok else f"{arm}: copies by policy {by} over {n} layers and {m} micro-batches"


def gpu_health():
    """Clock, temperature, power and throttle reasons from nvidia-smi, or None. Read between steps, never inside a wall."""
    q = "clocks.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active"
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=10)
        v = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
        return {"sm_mhz": float(v[0]), "temp_c": float(v[1]), "power_w": float(v[2]), "throttle": v[3]}
    except Exception:
        return None


def versions(revision=None):
    import importlib.metadata as md

    import torch
    import transformers
    import experts4bit_qlora
    out = {"e4b_file": experts4bit_qlora.__file__, "torch": torch.__version__, "transformers": transformers.__version__,
           "e4b_sha": os.environ.get("E4B_SHA"), "gnf4_sha": os.environ.get("GNF4_SHA"),
           "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
           "model_revision": revision, "exact_rows": exact_available(), "release_priced": release_priced(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "cc": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None}
    for k in ("experts4bit-qlora", "grouped-nf4-gemm", "bitsandbytes", "triton", "flash-linear-attention", "causal-conv1d"):
        try:
            out[k] = md.version(k)
        except md.PackageNotFoundError:
            out[k] = None
    return out


def dump(outdir, name, obj):
    os.makedirs(outdir, exist_ok=True)
    tmp = os.path.join(outdir, name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, os.path.join(outdir, name))
