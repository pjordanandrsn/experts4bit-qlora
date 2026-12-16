"""SB: do trained per-expert LoRA factors share a low-dimensional subspace across experts?

The registration is `bench/shared-basis/SHARED-BASIS-PREREG.md`; every constant below is registered there. CPU only:
torch, no GPU, no network, no kernel package. It reads `ExpertsLoRA` tensors (`gate_up_lora_{A,B}`, `down_lora_{A,B}`)
from a `.safetensors` file (read by the small reader below, no `safetensors` package needed) or a torch `.pt` state dict.

    python bench/shared-basis/sb_analyze.py run --fixture S3N=/path/adapter.safetensors --init S3N=42 ... --out DIR

writes `DIR/<fixture>.json` (every cell's numbers) and `DIR/verdicts.json` (P1 to P6 and the outcome per hidden side).
`run` refuses a fixture name or a sha256 the registration does not list, and a non-empty `DIR`; `--synthetic` lifts both
for tests, and its output says it is not a reading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import struct
import sys
import time
from pathlib import Path

import torch

# ---- registered constants (SHARED-BASIS-PREREG.md, "The statistics", "Predictions", "Outcomes") ----
SIDES = ("gu_in", "gu_out", "dn_in", "dn_out")
DELTA_SIDES = ("gu_in_delta", "dn_in_delta")
SIDE_INDEX = {s: i for i, s in enumerate(SIDES + DELTA_SIDES)}
KS = (1, 2, 4, 8)  # k = m * r
DECISION_M = 2  # labels read F(2r)
Q = 0.99
MARGIN = 0.05
USABLE_FLOOR = 0.50
UNTESTABLE_Q = 0.95
MIN_EXPERTS = 16
N_NULL = 200
N_NULL_PAIR = 50
N_POWER = 20
POWER_F0 = 0.25
NULL_SEED = 20261216
SEED_UNWEIGHTED = 50  # (b') null: NULL_SEED + 50 + n, drawn once per (rank profile, n)
SEED_PAIR = 75
SEED_POWER = 25
SHARE = 0.75
MIN_TESTABLE = 12
AGREE_NUM, AGREE_DEN = 9, 10
MIN_AGREE_CELLS = 24
INIT_ACCEPT = 0.5
RANK_TOL = 1e-6
INIT_MODES = ("C1", "C2")
P5_SIDES = ("gu_out", "dn_out")

DETECTED, NOT_DETECTED, UNTESTED, VOID = "DETECTED", "NOT_DETECTED", "UNTESTED", "VOID"
HELD, FALSIFIED = "HELD", "FALSIFIED"
PILOT, SHARED_ONLY, NULL_RESULT, WITHHELD, NONE = "PILOT", "SHARED_NOT_LICENSED", "NULL_RESULT", "WITHHELD", "NONE"

# Amendment 1: the sha256 of the sb_analyze.py that may produce a reading's per-adapter outputs (530edd47's file). A
# later change to the evaluation code adds its hash here only by amendment, with its own Level 1 pass.
RUN_MODULES = frozenset({"db4ab753478e3b2dd20c38db04c84e581723c845bcbce02b60cfffa27f4f9ece"})

# Amendment 2: the Qwen3-30B-A3B box. Two training runs that save their own init: Q1 (read at steps 100, 300 and 1,000)
# and Q2 (another seed and other text, read at step 1,000). The read covers every third MoE layer, 16 of 48.
QWEN_NAMES = ("Q1_early", "Q1_mid", "Q1", "Q2")
QWEN_PRIMARY, QWEN_INDEPENDENT = ("Q1",), "Q2"
QWEN_TRAJECTORY = ("Q1_early", "Q1_mid", "Q1")
QWEN_LAYERS = tuple(range(0, 48, 3))
QWEN_TRAJECTORY_SIDES = ("dn_out", "gu_in_delta", "dn_in_delta")
QWEN_SIDES = {"Q1_early": QWEN_TRAJECTORY_SIDES, "Q1_mid": QWEN_TRAJECTORY_SIDES,
              "Q1": SIDES + DELTA_SIDES, "Q2": SIDES + DELTA_SIDES}
QWEN_STEPS = {"Q1_early": 100, "Q1_mid": 300, "Q1": 1000, "Q2": 1000}

PRIMARY = ("S3N", "S3D")
REPLICATION = (("S3N", "S4N"), ("S3D", "S4D"))
INDEPENDENT = "QA"
REGISTERED = {
    "S3N": "af236d7f908bb31883e3b49199083d25e12bda1837ecbb1a803b07d39f65fe8a",
    "S3D": "89851c3c44401a47942fdbbcd35faf76072a4b1e08cc98c858d199339e99876b",
    "S4N": "f69c5befe6e0ecedfdfdbcbcf1275169a0b88a24457f5e5681ea7f7bc2727974",
    "S4D": "3a7d68fd58b213e8965a1f4adf7c97c302e0e845b5c0027c46de20a72b04dc50",
    "QA": "80cb05096c994a8909e92e8a30bf972288cb56c22ee4ab33df8642e5bda7444b",
}

# ---- reading ----
_ST_DTYPE = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}
_KEY = re.compile(r"^(?P<prefix>.*?layers\.(?P<layer>\d+)\..*?)(?P<proj>gate_up|down)_lora_(?P<ab>[AB])$")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors(path, keep=None) -> dict:
    """The safetensors layout: an 8-byte little-endian header length, a JSON header, then the raw tensor bytes.
    ``keep(name)`` (Amendment 2) reads only the tensors it accepts, by seeking to their bytes."""
    out = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        base = 8 + n
        for name, spec in header.items():
            if name == "__metadata__" or (keep is not None and not keep(name)):
                continue
            lo, hi = spec["data_offsets"]
            dtype = _ST_DTYPE[spec["dtype"]]
            f.seek(base + lo)
            buf = bytearray(f.read(hi - lo))
            if len(buf) != hi - lo:
                raise ValueError(f"{name}: the file ends inside the tensor")
            t = torch.frombuffer(buf, dtype=dtype) if hi > lo else torch.empty(0, dtype=dtype)
            out[name] = t.reshape(spec["shape"])
    return out


def layer_of(key: str):
    m = _KEY.match(key)
    return int(m["layer"]) if m else None


def read_state(path, layers=None) -> dict:
    keep = None if layers is None else (lambda k, _s=frozenset(layers): layer_of(k) in _s)
    if str(path).endswith(".safetensors"):
        return read_safetensors(path, keep)
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state if keep is None else {k: v for k, v in state.items() if keep(k)}


def expert_layers(state: dict) -> dict:
    """{layer index: {"gate_up_A", "gate_up_B", "down_A", "down_B"}} for every layer that has all four, shape-checked."""
    layers: dict = {}
    for key, t in state.items():
        m = _KEY.match(key)
        if m:
            slot = f"{m['proj']}_{m['ab']}"
            d = layers.setdefault(int(m["layer"]), {})
            if slot in d:
                raise ValueError(f"layer {m['layer']}: two tensors for {slot}")
            d[slot] = t
    for li, d in layers.items():
        missing = {"gate_up_A", "gate_up_B", "down_A", "down_B"} - set(d)
        if missing:
            raise ValueError(f"layer {li}: missing {sorted(missing)}")
        e, r, hidden = d["gate_up_A"].shape
        e2, g, r2 = d["gate_up_B"].shape
        e3, r3, inter = d["down_A"].shape
        e4, h2, r4 = d["down_B"].shape
        if len({e, e2, e3, e4}) != 1 or len({r, r2, r3, r4}) != 1 or h2 != hidden or g not in (inter, 2 * inter):
            raise ValueError(f"layer {li}: inconsistent ExpertsLoRA shapes")
    return dict(sorted(layers.items()))


# ---- the factors ----
def side_factor(t: dict, side: str) -> torch.Tensor:
    """[E, r, n] float64: the r vectors of each expert that span the side's subspace in R^n.

    Input sides take the rows of A (the row space of B A); output sides take the columns of B (its column space)."""
    if side in ("gu_in", "gu_in_delta"):
        x = t["gate_up_A"]
    elif side == "gu_out":
        x = t["gate_up_B"].transpose(1, 2)
    elif side in ("dn_in", "dn_in_delta"):
        x = t["down_A"]
    elif side == "dn_out":
        x = t["down_B"].transpose(1, 2)
    else:
        raise ValueError(side)
    return x.to(torch.float64)


def eligible_experts(t: dict) -> torch.Tensor:
    """An expert counts in a layer iff its gate_up B and its down B each have a non-zero element."""
    e = t["gate_up_B"].shape[0]
    gb = (t["gate_up_B"].reshape(e, -1) != 0).any(1)
    db = (t["down_B"].reshape(e, -1) != 0).any(1)
    return gb & db


def init_for_layer(init: list, i: int):
    return init[i]


def delta_layer(t: dict, gu0: torch.Tensor, dn0: torch.Tensor) -> dict:
    """The layer with each A replaced by A - A0 (float64, exact for bf16 inputs)."""
    td = dict(t)
    td["gate_up_A"] = t["gate_up_A"].to(torch.float64) - gu0.to(torch.float64)
    td["down_A"] = t["down_A"].to(torch.float64) - dn0.to(torch.float64)
    return td


def factor_svd(x: torch.Tensor):
    """x [E, r, n] -> (S [E, r], V [E, r, n]) with orthonormal rows V spanning each expert's subspace."""
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    return s, vh


def rank_mask(s: torch.Tensor) -> torch.Tensor:
    top = s.max(dim=-1, keepdim=True).values
    return (s > RANK_TOL * top).to(torch.float64)


def stacked_spectrum(w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Eigenvalues (descending) of sum_e V_e^T diag(w_e^2) V_e: the squared singular values of the stacked [w_e V_e]."""
    e, r, n = v.shape
    m = (w.unsqueeze(-1) * v).reshape(e * r, n)
    g = m @ m.T if e * r <= n else m.T @ m
    return torch.linalg.eigvalsh(g).flip(0).clamp_min(0.0)


def top_basis(w: torch.Tensor, v: torch.Tensor, k: int) -> torch.Tensor:
    """[n, k]: the top-k eigenvectors of sum_e V_e^T diag(w_e^2) V_e."""
    e, r, n = v.shape
    m = (w.unsqueeze(-1) * v).reshape(e * r, n)
    _, _, vh = torch.linalg.svd(m, full_matrices=False)
    return vh[:k].T


def energy_fraction(ev: torch.Tensor, k: int) -> float:
    tot = float(ev.sum())
    return float(ev[:k].sum()) / tot if tot > 0 else float("nan")


def haar_frames(gen: torch.Generator, e: int, r: int, n: int) -> torch.Tensor:
    """e independent uniformly random orthonormal r-frames in R^n, [e, r, n]."""
    z = torch.randn(e, n, r, generator=gen, dtype=torch.float64)
    q, rr = torch.linalg.qr(z)
    d = torch.sign(torch.diagonal(rr, dim1=-2, dim2=-1))
    d[d == 0] = 1.0
    return (q * d.unsqueeze(-2)).transpose(1, 2).contiguous()


def null_frames(gen: torch.Generator, v: torch.Tensor) -> torch.Tensor:
    """The null keeps each expert's weights and draws its subspace afresh, independently of every other expert."""
    e, r, n = v.shape
    return haar_frames(gen, e, r, n)


def null_fractions(w: torch.Tensor, v: torch.Tensor, draws: int, seed: int) -> torch.Tensor:
    """[draws, len(KS)]: F(m r) under the null, for each m in KS."""
    gen = torch.Generator().manual_seed(seed)
    r = w.shape[1]
    out = torch.empty(draws, len(KS), dtype=torch.float64)
    for d in range(draws):
        ev = stacked_spectrum(w, null_frames(gen, v))
        out[d] = torch.tensor([energy_fraction(ev, m * r) for m in KS], dtype=torch.float64)
    return out


_UNWEIGHTED_CACHE: dict = {}


def unweighted_null(wu: torch.Tensor, v: torch.Tensor, draws: int) -> torch.Tensor:
    """(b')'s null depends only on the experts' ranks and n, so it is drawn once per (rank profile, n, draws)."""
    n = v.shape[2]
    key = (tuple(int(x) for x in wu.sum(1).tolist()), n, draws)
    if key not in _UNWEIGHTED_CACHE:
        _UNWEIGHTED_CACHE[key] = null_fractions(wu, v, draws, NULL_SEED + SEED_UNWEIGHTED + n)
    return _UNWEIGHTED_CACHE[key]


def planted_frames(gen: torch.Generator, e: int, r: int, n: int, f0: float) -> torch.Tensor:
    """Frames whose every direction keeps about f0 of its energy in one 2r-dim subspace shared by all experts."""
    k = DECISION_M * r
    h = haar_frames(gen, e, r, n)
    s = haar_frames(gen, 1, k, n)[0]
    m = haar_frames(gen, e, r, k)
    p = math.sqrt(1.0 - f0) * h + math.sqrt(f0) * (m @ s)
    q, _ = torch.linalg.qr(p.transpose(1, 2))
    return q.transpose(1, 2).contiguous()


def pairwise_cos2(v: torch.Tensor):
    """Over pairs e < f: the mean squared cosine of the r principal angles, and the largest squared cosine."""
    e, r, _ = v.shape
    iu = torch.triu_indices(e, e, 1)
    g = torch.einsum("ern,fsn->efrs", v, v)[iu[0], iu[1]]
    mean = (g**2).sum((-1, -2)) / r
    top = torch.linalg.svdvals(g)[:, 0] ** 2
    return mean, top


def _q(x: torch.Tensor, q: float) -> float:
    return float(torch.quantile(x, q))


def stat_label(f_obs: float, null_col: torch.Tensor) -> str:
    """One statistic against its null: DETECTED, NOT_DETECTED, or UNTESTED when the null leaves no room."""
    q99 = _q(null_col, Q)
    if not math.isfinite(f_obs):
        return VOID
    if q99 > UNTESTABLE_Q:
        return UNTESTED
    return DETECTED if f_obs >= q99 + MARGIN else NOT_DETECTED


def combine(weighted: str, unweighted: str, powered: bool) -> str:
    """The cell's label: DETECTED by either statistic; NOT_DETECTED if neither detects, at least one could have
    (it is NOT_DETECTED, not UNTESTED), and the power check passed; otherwise UNTESTED."""
    if VOID in (weighted, unweighted):
        return VOID
    if DETECTED in (weighted, unweighted):
        return DETECTED
    if NOT_DETECTED in (weighted, unweighted) and powered:
        return NOT_DETECTED
    return UNTESTED


def power_check(s, wu, v, q99_w: float, q99_u: float, seed: int, draws: int = N_POWER) -> dict:
    """Plant POWER_F0 of shared energy in a 2r subspace under the cell's own weights; powered if most draws detect it."""
    e, r, n = v.shape
    gen = torch.Generator().manual_seed(seed)
    k = DECISION_M * r
    hits, fw, fu = 0, [], []
    for _ in range(draws):
        p = planted_frames(gen, e, r, n, POWER_F0)
        a = energy_fraction(stacked_spectrum(s, p), k)
        b = energy_fraction(stacked_spectrum(wu, p), k)
        fw.append(a)
        fu.append(b)
        hits += (a >= q99_w + MARGIN) or (b >= q99_u + MARGIN)
    return {"powered": 2 * hits > draws, "planted_detected": hits, "draws": draws,
            "planted_F_weighted_median": float(torch.tensor(fw).median()),
            "planted_F_unweighted_median": float(torch.tensor(fu).median())}


def evaluate_cell(x: torch.Tensor, eligible: torch.Tensor, layer: int, side: str, draws: int = N_NULL,
                  pair_draws: int = N_NULL_PAIR, power_draws: int = N_POWER) -> dict:
    """One (fixture, layer, side) cell: (b) and (b') with their nulls, the power check, then the descriptive ones."""
    if not torch.isfinite(x).all():
        return {"label": VOID, "why": "non-finite values"}
    xe = x[eligible]
    nz = xe.flatten(1).abs().sum(1) > 0
    xe = xe[nz]
    n_exp = int(xe.shape[0])
    if n_exp < MIN_EXPERTS:
        return {"label": VOID, "why": f"{n_exp} experts with a non-zero factor (< {MIN_EXPERTS})", "experts": n_exp}
    _, r, n = xe.shape
    k = DECISION_M * r
    j = KS.index(DECISION_M)
    s, v = factor_svd(xe)
    seed = NULL_SEED + 100 * layer + SIDE_INDEX[side]
    # (b) weighted
    ev = stacked_spectrum(s, v)
    f_obs = {m: energy_fraction(ev, m * r) for m in KS}
    null = null_fractions(s, v, draws, seed)
    lab_w = stat_label(f_obs[DECISION_M], null[:, j])
    # (b') unweighted
    wu = rank_mask(s)
    evu = stacked_spectrum(wu, v)
    fu_obs = {m: energy_fraction(evu, m * r) for m in KS}
    nullu = unweighted_null(wu, v, draws)
    lab_u = stat_label(fu_obs[DECISION_M], nullu[:, j])
    q99_w, q99_u = _q(null[:, j], Q), _q(nullu[:, j], Q)
    power = power_check(s, wu, v, q99_w, q99_u, seed + SEED_POWER, power_draws)
    label = combine(lab_w, lab_u, power["powered"])
    # per-expert capture of the weighted top-2r basis
    u = top_basis(s, v, k)
    cap = ((xe @ u) ** 2).sum((-1, -2)) / (xe**2).sum((-1, -2))
    out = {
        "experts": n_exp,
        "r": r,
        "n": n,
        "label": label,
        "label_weighted": lab_w,
        "label_unweighted": lab_u,
        "power": power,
        "F": {str(m): f_obs[m] for m in KS},
        "null_q50": {str(m): _q(null[:, i], 0.5) for i, m in enumerate(KS)},
        "null_q99": {str(m): _q(null[:, i], Q) for i, m in enumerate(KS)},
        "excess_2r": f_obs[DECISION_M] - q99_w,
        "p_2r": (1 + int((null[:, j] >= f_obs[DECISION_M]).sum())) / (1 + draws),
        "unweighted": {
            "F": {str(m): fu_obs[m] for m in KS},
            "null_q50": {str(m): _q(nullu[:, i], 0.5) for i, m in enumerate(KS)},
            "null_q99": {str(m): _q(nullu[:, i], Q) for i, m in enumerate(KS)},
            "excess_2r": fu_obs[DECISION_M] - q99_u,
            "rank_deficient_experts": int((wu.sum(1) < r).sum()),
        },
        "capture_2r": {"median": float(cap.median()), "q25": _q(cap, 0.25), "min": float(cap.min())},
        "usable": bool(label == DETECTED and f_obs[DECISION_M] >= USABLE_FLOOR and float(cap.median()) >= USABLE_FLOOR),
        "energy": float(ev.sum()),
        "top_singular_values": [float(z) for z in ev[: 8 * r].sqrt()],
    }
    # descriptive: the pairwise principal angles over full-rank experts
    full = wu.sum(1) == r
    if int(full.sum()) >= 2:
        qs = (0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
        mean, top = pairwise_cos2(v[full])
        gen = torch.Generator().manual_seed(seed + SEED_PAIR)
        nm, nt = [], []
        for _ in range(pair_draws):
            m_, t_ = pairwise_cos2(null_frames(gen, v[full]))
            nm.append(float(m_.median()))
            nt.append(_q(t_, 0.95))
        nm, nt = torch.tensor(nm), torch.tensor(nt)
        out["pairwise"] = {
            "experts": int(full.sum()),
            "quantiles": list(qs),
            "mean_cos2_quantiles": [_q(mean, q) for q in qs],
            "top_cos2_quantiles": [_q(top, q) for q in qs],
            "median_mean_cos2": float(mean.median()),
            "p95_top_cos2": _q(top, 0.95),
            "analytic_mean_cos2": r / n,
            "null_median_mean_cos2": {"q01": _q(nm, 0.01), "q50": _q(nm, 0.5), "q99": _q(nm, Q)},
            "null_p95_top_cos2": {"q01": _q(nt, 0.01), "q50": _q(nt, 0.5), "q99": _q(nt, Q)},
        }
    return out


# ---- the init reconstruction (ExpertsLoRA.__init__: A ~ normal(0, std 1/r), layer by layer, gate_up then down) ----
def reconstruct_init(shapes, seed: int, mode: str):
    """shapes: [(E, r, H, I)] in layer order. Returns [(gate_up_A0, down_A0)] in bf16, as each candidate draws them."""
    out = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for e, r, hidden, inter in shapes:
            pair = []
            for dim in (hidden, inter):
                if mode == "C1":
                    a = torch.empty(e, r, dim, dtype=torch.bfloat16)
                    torch.nn.init.normal_(a, std=1.0 / r)
                elif mode == "C2":
                    a = torch.empty(e, r, dim, dtype=torch.float32)
                    torch.nn.init.normal_(a, std=1.0 / r)
                    a = a.to(torch.bfloat16)
                else:
                    raise ValueError(mode)
                pair.append(a)
            out.append(tuple(pair))
    return out


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.to(torch.float64).flatten()
    b = b.to(torch.float64).flatten()
    a = a - a.mean()
    b = b - b.mean()
    den = float(a.norm() * b.norm())
    return float(a @ b) / den if den > 0 else 0.0


def worst_corr(cors) -> float:
    """The smallest correlation; any non-finite one makes the whole candidate fail."""
    flat = [c for pair in cors for c in pair]
    return min(flat) if all(math.isfinite(c) for c in flat) else float("nan")


def match_init(layers: dict, seed: int) -> dict:
    """Try each registered candidate; accept the first whose every A tensor correlates >= INIT_ACCEPT with its draw."""
    shapes = [
        (d["gate_up_A"].shape[0], d["gate_up_A"].shape[1], d["gate_up_A"].shape[2], d["down_A"].shape[2])
        for d in layers.values()
    ]
    tried = {}
    for mode in INIT_MODES:
        recon = reconstruct_init(shapes, seed, mode)
        cors = [(pearson(d["gate_up_A"], gu0), pearson(d["down_A"], dn0))
                for (gu0, dn0), d in zip(recon, layers.values())]
        lo = worst_corr(cors)
        tried[mode] = lo
        if math.isfinite(lo) and lo >= INIT_ACCEPT:
            return {"accepted": mode, "seed": seed, "min_corr": tried, "init": recon}
    return {"accepted": None, "seed": seed, "min_corr": tried, "init": None}


# ---- one fixture ----
def environment() -> dict:
    return {
        "torch": torch.__version__,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "python": platform.python_version(),
        "module_sha256": sha256_file(__file__),
    }


def init_from_file(layers: dict, path) -> dict:
    """Amendment 2: the init is the run's own step-0 snapshot. It is accepted only if it holds every layer read, each
    tensor the shape of the trained one, every B zero and every A finite."""
    digest = sha256_file(path)
    try:
        got = expert_layers(read_state(path, layers=list(layers)))
    except (ValueError, KeyError, OSError) as exc:
        return {"accepted": None, "file_sha256": digest, "why": f"unreadable as an init: {exc}", "init": None}
    why = None
    if sorted(got) != sorted(layers):
        why = "the init file lacks a layer of the read"
    else:
        for li, d in layers.items():
            i = got[li]
            if any(tuple(i[k].shape) != tuple(d[k].shape) for k in d):
                why = f"layer {li}: the init's shapes differ from the trained adapter's"
            elif bool((i["gate_up_B"] != 0).any()) or bool((i["down_B"] != 0).any()):
                why = f"layer {li}: the init's B is not zero"
            elif not all(bool(torch.isfinite(i[k].to(torch.float64)).all()) for k in ("gate_up_A", "down_A")):
                why = f"layer {li}: the init's A is not finite"
            if why:
                break
    if why:
        return {"accepted": None, "file_sha256": digest, "why": why, "init": None}
    return {"accepted": "file", "file_sha256": digest,
            "init": [(got[li]["gate_up_A"], got[li]["down_A"]) for li in layers]}


def analyze_fixture(name: str, path, init_seed=None, draws: int = N_NULL, pair_draws: int = N_NULL_PAIR,
                    power_draws: int = N_POWER, expect_sha=None, log=print, layers_wanted=None, sides_wanted=None,
                    init_path=None, expect_init_sha=None) -> dict:
    t0 = time.time()
    digest = sha256_file(path)
    res = {"fixture": name, "path_name": Path(path).name, "sha256": digest, "draws": draws,
           "pair_draws": pair_draws, "power_draws": power_draws, "environment": environment()}
    if layers_wanted is not None:
        res["layers_requested"] = sorted(int(x) for x in layers_wanted)
    if sides_wanted is not None:
        res["sides_requested"] = list(sides_wanted)
    if expect_sha is not None and digest != expect_sha:
        res["void"] = f"sha256 {digest} is not the registered {expect_sha}"
        return res
    layers = expert_layers(read_state(path, layers=layers_wanted))
    if not layers:
        res["void"] = "no ExpertsLoRA tensors"
        return res
    if layers_wanted is not None and sorted(layers) != sorted(int(x) for x in layers_wanted):
        res["void"] = f"the adapter holds layers {sorted(layers)}, not the requested {sorted(layers_wanted)}"
        return res
    res["layers"] = {}
    if init_path is not None:
        init = init_from_file(layers, init_path)
        if expect_init_sha is not None and init["file_sha256"] != expect_init_sha:
            init = {"accepted": None, "file_sha256": init["file_sha256"], "init": None,
                    "why": f"the init file's sha256 is not the expected {expect_init_sha}"}
    elif init_seed is not None:
        init = match_init(layers, init_seed)
    else:
        init = {"accepted": None, "seed": None, "init": None}
    res["init"] = {k: v for k, v in init.items() if k != "init"}
    for i, (li, t) in enumerate(layers.items()):
        elig = eligible_experts(t)
        cells = {"eligible_experts": int(elig.sum()), "experts": int(elig.numel())}
        b_norm = torch.stack([t["gate_up_B"].to(torch.float64).flatten(1).norm(dim=1),
                              t["down_B"].to(torch.float64).flatten(1).norm(dim=1)])
        finite = all(bool(torch.isfinite(x.to(torch.float64)).all()) for x in t.values())
        if finite:
            cells["b_norm_quantiles"] = {
                "gate_up": [_q(b_norm[0], q) for q in (0.0, 0.5, 1.0)],
                "down": [_q(b_norm[1], q) for q in (0.0, 0.5, 1.0)],
            }
        sides = SIDES + (DELTA_SIDES if init["init"] is not None else ())
        sides = tuple(s for s in sides if sides_wanted is None or s in sides_wanted)
        if not finite:
            for side in sides:
                cells[side] = {"label": VOID, "why": "non-finite values in the layer"}
        else:
            for side in SIDES:
                if side in sides:
                    cells[side] = evaluate_cell(side_factor(t, side), elig, li, side, draws, pair_draws, power_draws)
            if init["init"] is not None:
                gu0, dn0 = init_for_layer(init["init"], i)
                td = delta_layer(t, gu0, dn0)
                for side, a, a0 in (("gu_in_delta", t["gate_up_A"], gu0), ("dn_in_delta", t["down_A"], dn0)):
                    if side not in sides:
                        continue
                    cells[side] = evaluate_cell(side_factor(td, side), elig, li, side, draws, pair_draws,
                                                power_draws)
                    cells[side]["unchanged_fraction"] = float((a == a0).to(torch.float64).mean())
                    cells[side]["rel_motion"] = float(
                        (a.to(torch.float64) - a0.to(torch.float64)).norm() / a0.to(torch.float64).norm())
        res["layers"][str(li)] = cells
        log(f"[{name}] layer {li}: " + " ".join(f"{s}={cells[s]['label']}" for s in sides if s in cells))
    res["seconds"] = time.time() - t0
    return res


# ---- verdicts ----
def side_labels(fx, side: str) -> list:
    if not fx or "layers" not in fx:
        return []
    return [c[side]["label"] if side in c else UNTESTED for c in fx["layers"].values()]


def side_verdict(labels: list, want: str) -> str:
    if not labels or all(lab == VOID for lab in labels):
        return VOID
    testable = [lab for lab in labels if lab in (DETECTED, NOT_DETECTED)]
    if len(testable) < MIN_TESTABLE:
        return UNTESTED
    hits = sum(1 for lab in testable if lab == want)
    return HELD if hits >= math.ceil(SHARE * len(testable)) else FALSIFIED


def usable_verdict(fx, side: str) -> str:
    if not fx or "layers" not in fx:
        return VOID
    cells = [c.get(side, {"label": UNTESTED}) for c in fx["layers"].values()]
    if all(c["label"] == VOID for c in cells):
        return VOID
    testable = [c for c in cells if c["label"] in (DETECTED, NOT_DETECTED)]
    if len(testable) < MIN_TESTABLE:
        return UNTESTED
    hits = sum(1 for c in testable if c.get("usable"))
    return HELD if hits >= math.ceil(SHARE * len(testable)) else FALSIFIED


def worst(verdicts) -> str:
    v = list(verdicts)
    for x in (FALSIFIED, VOID, UNTESTED):
        if x in v:
            return x
    return HELD


def init_ok(fx) -> bool:
    return bool(fx and (fx.get("init") or {}).get("accepted"))


def agreement(fa, fb, sides) -> tuple:
    """(same, total) over the (layer, side) cells that are testable in both adapters."""
    same = total = 0
    for li, ca in fa["layers"].items():
        cb = fb["layers"].get(li, {})
        for s in sides:
            la, lb = ca.get(s, {}).get("label"), cb.get(s, {}).get("label")
            if la in (DETECTED, NOT_DETECTED) and lb in (DETECTED, NOT_DETECTED):
                total += 1
                same += la == lb
    return same, total


def p5_pair(fa, fb) -> dict:
    if not fa or not fb or "layers" not in fa or "layers" not in fb:
        return {"verdict": VOID, "same": 0, "total": 0}
    sides = list(P5_SIDES) + (list(DELTA_SIDES) if init_ok(fa) and init_ok(fb) else [])
    same, total = agreement(fa, fb, sides)
    if total < MIN_AGREE_CELLS:
        return {"verdict": UNTESTED, "same": same, "total": total, "sides": sides}
    ok = AGREE_DEN * same >= AGREE_NUM * total
    return {"verdict": HELD if ok else FALSIFIED, "same": same, "total": total, "sides": sides}


def outcome(side: str, per: dict, fixtures: dict, primary=PRIMARY, independent=INDEPENDENT, absent_in=None) -> dict:
    """The registered outcome rules for one hidden side, applied in order; the first that applies is the outcome.
    Amendment 2 reuses them with Qwen's roles: one primary run, the second run as the independent one, and the null
    result read on both runs (``absent_in``)."""
    g = fixtures.get
    pred = "P1" if side == "dn_out" else "P3"
    withhold = [p for p in ("P4", "P5") + (("P2",) if side == "gu_in_delta" else ()) if per[p][0] == FALSIFIED]
    prim = {n: usable_verdict(g(n), side) for n in primary}
    if side == "gu_in_delta" and not init_ok(g(independent)):
        indep = UNTESTED if g(independent) and "layers" in g(independent) else VOID
    else:
        indep = side_verdict(side_labels(g(independent), side), DETECTED)
    absent = {n: side_verdict(side_labels(g(n), side), NOT_DETECTED) for n in (absent_in or primary)}
    if side == "gu_in_delta":
        absent = {n: (v if init_ok(g(n)) else UNTESTED) for n, v in absent.items()}
    controls = {p: per[p][0] for p in ("P4", "P5")}
    info = {"primary_usable": prim, "independent_detected": indep, "primary_not_detected": absent,
            "withheld_by": withhold, "controls": controls}
    if withhold:
        row = WITHHELD
    elif all(v == HELD for v in prim.values()) and indep == HELD and all(v == HELD for v in controls.values()):
        row = PILOT
    elif per[pred][0] == HELD:
        row = SHARED_ONLY
    elif all(v == HELD for v in absent.values()):
        row = NULL_RESULT
    else:
        row = NONE
    return {"outcome": row, "licence_granted": row == PILOT, **info}


def is_reading(fixtures: dict) -> bool:
    """Amendment 1: the five registered adapters, each run by a registered run module at the registered draws, all
    under one torch version and one CPU capability."""
    if set(fixtures) != set(REGISTERED):
        return False
    envs = set()
    for fx in fixtures.values():
        if not fx:
            return False
        env = fx.get("environment") or {}
        if not (fx.get("registered") is True and fx.get("draws") == N_NULL and fx.get("pair_draws") == N_NULL_PAIR
                and fx.get("power_draws") == N_POWER and env.get("module_sha256") in RUN_MODULES):
            return False
        envs.add((env.get("torch"), env.get("cpu_capability"), env.get("module_sha256")))
    return len(envs) == 1


def reduce(fixtures: dict) -> dict:
    """P1 to P6 and the outcome per hidden side from the per-fixture results, by the registered rules."""
    g = fixtures.get
    per = {}

    def pv(side, want, names):
        cells = {n: side_verdict(side_labels(g(n), side), want) for n in names}
        return worst(cells.values()), cells

    per["P1"] = pv("dn_out", DETECTED, PRIMARY)
    per["P2"] = pv("gu_in", NOT_DETECTED, PRIMARY)
    p3 = {}
    for n in PRIMARY:
        fx = g(n)
        if not fx or "layers" not in fx:
            p3[n] = VOID
        elif not init_ok(fx):
            p3[n] = UNTESTED
        else:
            p3[n] = side_verdict(side_labels(fx, "gu_in_delta"), DETECTED)
    per["P3"] = (worst(p3.values()), p3)
    p4 = {f"{n}:{s}": side_verdict(side_labels(g(n), s), NOT_DETECTED) for n in PRIMARY for s in ("gu_out", "dn_in")}
    per["P4"] = (worst(p4.values()), p4)
    p5 = {f"{a}~{b}": p5_pair(g(a), g(b)) for a, b in REPLICATION}
    per["P5"] = (worst(v["verdict"] for v in p5.values()), p5)
    per["P6"] = pv("dn_out", DETECTED, (INDEPENDENT,))
    return {
        "reading": is_reading(fixtures),
        "predictions": {k: {"verdict": v[0], "cells": v[1]} for k, v in per.items()},
        "outcomes": {side: outcome(side, per, fixtures) for side in ("dn_out", "gu_in_delta")},
    }


# ---- Amendment 2: per-chunk fragments, merged; the Qwen reading ----
MERGE_SAME = ("fixture", "sha256", "path_name", "draws", "pair_draws", "power_draws", "environment", "init",
              "registered", "lane", "expected_sha256", "sides_requested", "step")


def _same(k, v):
    """What must agree between fragments: an init refusal's message names a layer, so it is left out."""
    return {x: y for x, y in v.items() if x != "why"} if k == "init" and isinstance(v, dict) else v


def merge_fragments(frags: list) -> dict:
    """One fixture's output from the outputs of processes that each read some of its layers. Every field that says what
    was read, and how, must agree; the layer sets must not overlap."""
    if not frags:
        raise ValueError("nothing to merge")
    first = frags[0]
    for f in frags:
        if "void" in f or "layers" not in f:
            raise ValueError(f"fragment of {f.get('fixture')} is VOID: {f.get('void')}")
        for k in MERGE_SAME:
            if _same(k, f.get(k)) != _same(k, first.get(k)):
                raise ValueError(f"fragments of {first.get('fixture')} disagree on {k}")
    out = {k: first[k] for k in MERGE_SAME if k in first}
    whys = sorted({f["init"]["why"] for f in frags if isinstance(f.get("init"), dict) and "why" in f["init"]})
    if whys:
        out["init"] = {**out["init"], "why": "; ".join(whys)}
    layers, requested = {}, []
    for f in frags:
        overlap = set(layers) & set(f["layers"])
        if overlap:
            raise ValueError(f"fragments of {first['fixture']} both hold layers {sorted(overlap)}")
        layers.update(f["layers"])
        requested += f.get("layers_requested", [int(x) for x in f["layers"]])
    out["layers"] = {k: layers[k] for k in sorted(layers, key=int)}
    out["layers_requested"] = sorted(requested)
    out["fragments"] = [{"layers": sorted(int(x) for x in f["layers"]), "seconds": f.get("seconds")} for f in frags]
    out["argv"] = [f.get("argv") for f in frags]
    return out


def is_reading_qwen(fixtures: dict, own_sha: str) -> bool:
    """Amendment 2: the four registered outputs, each of the registered layers and sides, bound to the snapshot and the
    init its run recorded, at the registered draws, and written under one environment by this very file."""
    if set(fixtures) != set(QWEN_NAMES):
        return False
    envs = set()
    for name, fx in fixtures.items():
        if not fx or "layers" not in fx:
            return False
        env = fx.get("environment") or {}
        if not (fx.get("registered") is True and fx.get("lane") == "qwen" and fx.get("draws") == N_NULL
                and fx.get("pair_draws") == N_NULL_PAIR and fx.get("power_draws") == N_POWER
                and env.get("module_sha256") == own_sha and fx.get("sha256") == fx.get("expected_sha256")
                and fx.get("step") == QWEN_STEPS[name]
                and (fx.get("init") or {}).get("accepted") == "file"
                and sorted(int(x) for x in fx["layers"]) == list(QWEN_LAYERS)
                and all(set(QWEN_SIDES[name]) <= set(c) for c in fx["layers"].values())):
            return False
        envs.add((env.get("torch"), env.get("cpu_capability"), env.get("module_sha256")))
    inits = {n: (fixtures[n].get("init") or {}).get("file_sha256") for n in QWEN_NAMES}
    one_run = inits["Q1_early"] == inits["Q1_mid"] == inits["Q1"] and inits["Q1"] != inits["Q2"]
    return len(envs) == 1 and one_run          # Q1's three readings share Q1's init; Q2's is its own


def trajectory(fixtures: dict) -> dict:
    """Amendment 2, descriptive with no bar: how the hidden sides move over Q1's steps."""
    out = {}
    for name in QWEN_TRAJECTORY:
        fx = fixtures.get(name)
        if not fx or "layers" not in fx:
            out[name] = None
            continue
        row = {"step": fx.get("step")}
        for side in QWEN_TRAJECTORY_SIDES:
            cells = [c[side] for c in fx["layers"].values() if side in c and "F" in c[side]]
            labels = [c[side]["label"] for c in fx["layers"].values() if side in c]
            if not cells:
                row[side] = {"labels": {lab: labels.count(lab) for lab in sorted(set(labels))}}
                continue

            def med(f, _cells=cells):                 # the 0.5 quantile, interpolated (16 layers: the two middle ones)
                return _q(torch.tensor([f(c) for c in _cells], dtype=torch.float64), 0.5)

            row[side] = {
                "labels": {lab: labels.count(lab) for lab in sorted(set(labels))},
                "median_F_2r": med(lambda c: c["F"][str(DECISION_M)]),
                "median_excess_weighted": med(lambda c: c["excess_2r"]),
                "median_excess_unweighted": med(lambda c: c["unweighted"]["excess_2r"]),
                "median_capture_2r": med(lambda c: c["capture_2r"]["median"]),
            }
            if side.endswith("_delta"):
                row[side]["median_rel_motion"] = med(lambda c: c["rel_motion"])
                row[side]["median_unchanged_fraction"] = med(lambda c: c["unchanged_fraction"])
        out[name] = row
    return out


def reduce_qwen(fixtures: dict, own_sha: str) -> dict:
    """Amendment 2's P1 to P6 on the Qwen box, the trajectory (no bar), and the outcome per hidden side."""
    g = fixtures.get
    q1, q2 = QWEN_PRIMARY[0], QWEN_INDEPENDENT
    per = {}

    def pv(side, want, name):
        cells = {name: side_verdict(side_labels(g(name), side), want)}
        return worst(cells.values()), cells

    per["P1"] = pv("dn_out", DETECTED, q1)
    per["P2"] = pv("gu_in", NOT_DETECTED, q1)
    fx = g(q1)
    if not fx or "layers" not in fx:
        p3 = VOID
    elif not init_ok(fx):
        p3 = UNTESTED
    else:
        p3 = side_verdict(side_labels(fx, "gu_in_delta"), DETECTED)
    per["P3"] = (p3, {q1: p3})
    p4 = {f"{q1}:{s}": side_verdict(side_labels(g(q1), s), NOT_DETECTED) for s in ("gu_out", "dn_in")}
    per["P4"] = (worst(p4.values()), p4)
    p5 = {f"{q1}~{q2}": p5_pair(g(q1), g(q2))}
    per["P5"] = (worst(v["verdict"] for v in p5.values()), p5)
    per["P6"] = pv("dn_out", DETECTED, q2)
    outcomes = {side: outcome(side, per, fixtures, primary=QWEN_PRIMARY, independent=q2, absent_in=(q1, q2))
                for side in ("dn_out", "gu_in_delta")}
    return {
        "lane": "qwen",
        "reading": is_reading_qwen(fixtures, own_sha),
        "predictions": {k: {"verdict": v[0], "cells": v[1]} for k, v in per.items()},
        "trajectory": trajectory(fixtures),
        "outcomes": outcomes,
    }


# ---- CLI ----
def _pairs(items, cast=str):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k] = cast(v)
    return out


def _run_qwen(a, argv) -> int:
    """Amendment 2: one fragment per fixture, for the layers and sides asked, bound to the snapshot's and the init's
    sha256 as the training run recorded them."""
    fixtures, expect = _pairs(a.fixture), _pairs(a.expect)
    init_from, expect_init, steps = _pairs(a.init_from), _pairs(a.expect_init), _pairs(a.step, int)
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(QWEN_LAYERS)
    why = []
    if sorted(set(fixtures) - set(QWEN_NAMES)):
        why.append(f"fixture names {sorted(set(fixtures) - set(QWEN_NAMES))} are not Amendment 2's {list(QWEN_NAMES)}")
    for name in fixtures:
        for what, d in (("--expect", expect), ("--init-from", init_from), ("--expect-init", expect_init),
                        ("--step", steps)):
            if name not in d:
                why.append(f"{name} has no {what}")
    if not set(layers) <= set(QWEN_LAYERS) or len(set(layers)) != len(layers):
        why.append(f"--layers {layers} is not a subset of Amendment 2's {list(QWEN_LAYERS)}")
    sides = tuple(a.sides.split(",")) if a.sides else None
    for name in fixtures:
        if sides is not None and not set(sides) <= set(QWEN_SIDES.get(name, ())):
            why.append(f"--sides {sides} reads sides {name} does not register")
    if why:
        print("refused: " + "; ".join(why), file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, path in fixtures.items():
        res = analyze_fixture(name, path, None, draws=a.draws, expect_sha=expect[name], layers_wanted=layers,
                              sides_wanted=sides or QWEN_SIDES[name], init_path=init_from[name],
                              expect_init_sha=expect_init[name])
        res.update({"registered": not a.synthetic, "lane": "qwen", "expected_sha256": expect[name],
                    "step": steps[name], "argv": list(sys.argv if argv is None else argv)})
        (out / f"{name}.json").write_text(json.dumps(res, indent=1, sort_keys=True))
        print(f"SB_FRAGMENT {name} layers={layers} void={res.get('void')} init={res.get('init', {}).get('accepted')}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--fixture", action="append", required=True, help="NAME=PATH")
    run.add_argument("--init", action="append", help="NAME=SEED (the seed the run drew its A with)")
    run.add_argument("--out", required=True)
    run.add_argument("--draws", type=int, default=N_NULL)
    run.add_argument("--synthetic", action="store_true", help="tests only: any name, any sha256; not a reading")
    run.add_argument("--lane", choices=("olmoe", "qwen"), default="olmoe")
    run.add_argument("--expect", action="append", help="qwen: NAME=SHA256 of the snapshot, as its run recorded it")
    run.add_argument("--init-from", action="append", help="qwen: NAME=PATH of the run's step-0 snapshot")
    run.add_argument("--expect-init", action="append", help="qwen: NAME=SHA256 of that step-0 snapshot")
    run.add_argument("--step", action="append", help="qwen: NAME=STEP the snapshot was taken after")
    run.add_argument("--layers", help="qwen: a comma list of Amendment 2's layers (all of them when absent)")
    run.add_argument("--sides", help="qwen: a comma list of the fixture's registered sides (all of them when absent)")
    mrg = sub.add_parser("merge")
    mrg.add_argument("--out", required=True)
    mrg.add_argument("fragments", nargs="+")
    red = sub.add_parser("reduce")
    red.add_argument("--out", required=True)
    red.add_argument("--lane", choices=("olmoe", "qwen"), default="olmoe")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "reduce" and not out.is_dir():
        print(f"refused: {out} is not a directory of run outputs", file=sys.stderr)
        return 2
    if a.cmd == "run" and a.lane == "qwen":
        return _run_qwen(a, argv)
    if a.cmd == "merge":
        try:
            merged = merge_fragments([json.loads(Path(p).read_text()) for p in a.fragments])
        except ValueError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 2
        target = out / f"{merged['fixture']}.json"
        if target.exists():
            print(f"refused: {target} exists", file=sys.stderr)
            return 2
        out.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(merged, indent=1, sort_keys=True))
        print(f"SB_MERGED {merged['fixture']} layers={sorted(int(x) for x in merged['layers'])}")
        return 0
    if a.cmd == "reduce" and a.lane == "qwen":
        fixtures = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("*.json")) if p.stem != "verdicts"}
        verdicts = reduce_qwen(fixtures, sha256_file(__file__))
        (out / "verdicts.json").write_text(json.dumps(verdicts, indent=1, sort_keys=True))
        print("SB_VERDICT " + json.dumps({"reading": verdicts["reading"],
                                          "predictions": {k: v["verdict"] for k, v in verdicts["predictions"].items()},
                                          "outcomes": {k: v["outcome"] for k, v in verdicts["outcomes"].items()}}))
        return 0
    if a.cmd == "run":
        fixtures = _pairs(a.fixture)
        names = [it.partition("=")[0] for it in a.fixture]
        if len(names) != len(set(names)):
            print(f"refused: a fixture name is given twice ({names})", file=sys.stderr)
            return 2
        if not set(_pairs(a.init)) <= set(fixtures):
            print(f"refused: --init names {sorted(set(_pairs(a.init)) - set(fixtures))} are not fixtures",
                  file=sys.stderr)
            return 2
        unknown = sorted(set(fixtures) - set(REGISTERED))
        if unknown and not a.synthetic:
            print(f"refused: fixture names {unknown} are not registered ({sorted(REGISTERED)})", file=sys.stderr)
            return 2
        if out.exists() and any(out.iterdir()):
            print(f"refused: {out} is not empty", file=sys.stderr)
            return 2
        out.mkdir(parents=True, exist_ok=True)
        seeds = _pairs(a.init, int)
        for name, path in fixtures.items():
            res = analyze_fixture(name, path, seeds.get(name), draws=a.draws,
                                  expect_sha=None if a.synthetic else REGISTERED[name])
            res["registered"] = not a.synthetic
            res["argv"] = list(sys.argv if argv is None else argv)
            (out / f"{name}.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    fixtures = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("*.json")) if p.stem != "verdicts"}
    verdicts = reduce(fixtures)
    (out / "verdicts.json").write_text(json.dumps(verdicts, indent=1, sort_keys=True))
    print("reading" if verdicts["reading"] else "NOT a reading (synthetic, partial or unregistered settings)")
    for k, v in verdicts["predictions"].items():
        print(k, v["verdict"])
    for k, v in verdicts["outcomes"].items():
        print("outcome", k, v["outcome"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
