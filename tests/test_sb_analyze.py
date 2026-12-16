"""Level 1 of lane SB (bench/shared-basis/SHARED-BASIS-PREREG.md): the shipped analysis on CPU.

Every test runs the code in bench/shared-basis/sb_analyze.py (and, for the init, the shipped ExpertsLoRA). Planted
structure must be detected, random factors must not be, and each registered mutant, applied to a fresh copy of the
shipped module, must turn at least one listed check red. No skip path: the imports are plain, so a missing piece fails
collection.
"""

import importlib.util
import json
import math
import struct
import types
from pathlib import Path

import pytest
import torch

SB_PATH = Path(__file__).resolve().parents[1] / "bench" / "shared-basis" / "sb_analyze.py"


def _load():
    spec = importlib.util.spec_from_file_location("sb_analyze", SB_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def sb():
    return _load()


E, R, N, DRAWS, PDRAWS = 20, 4, 256, 60, 10


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def _unit(x):
    return x / x.flatten(1).norm(dim=1).view(-1, 1, 1)


def _random_factor(seed, e=E, r=R, n=N, spread=1.0):
    g = _gen(seed)
    scale = torch.exp(spread * torch.randn(e, 1, 1, generator=g, dtype=torch.float64))
    return torch.randn(e, r, n, generator=g, dtype=torch.float64) * scale


def _steep_factor(seed, e=E, r=R, n=N):
    """Independent random subspaces whose own spectra are steep: one strong direction per expert."""
    g = _gen(seed)
    frames = torch.linalg.qr(torch.randn(e, n, r, generator=g, dtype=torch.float64))[0].transpose(1, 2)
    sig = torch.tensor([1.0] + [0.05] * (r - 1), dtype=torch.float64)
    scale = torch.exp(torch.randn(e, 1, 1, generator=g, dtype=torch.float64))
    return sig.view(1, r, 1) * frames * scale


def _planted_factor(seed, e=E, r=R, n=N, s=R, shared=0.6):
    """Each expert's r vectors: a random part plus a part inside one s-dim subspace common to all experts."""
    g = _gen(seed)
    basis = torch.linalg.qr(torch.randn(n, s, generator=g, dtype=torch.float64))[0].T  # [s, n]
    rand = _unit(torch.randn(e, r, n, generator=g, dtype=torch.float64))
    common = _unit(torch.randn(e, r, s, generator=g, dtype=torch.float64) @ basis)
    return math.sqrt(1 - shared) * rand + math.sqrt(shared) * common


def _cell(sb, x, side="dn_out", layer=0):
    return sb.evaluate_cell(x, torch.ones(x.shape[0], dtype=torch.bool), layer, side, draws=DRAWS, pair_draws=5,
                            power_draws=PDRAWS)


def _layer(a_gu, b_gu, a_dn, b_dn):
    return {"gate_up_A": a_gu, "gate_up_B": b_gu, "down_A": a_dn, "down_B": b_dn}


def _random_layer(seed, hidden=N, inter=128):
    g = _gen(seed)
    return _layer(
        torch.randn(E, R, hidden, generator=g, dtype=torch.float64),
        torch.randn(E, 2 * inter, R, generator=g, dtype=torch.float64),
        torch.randn(E, R, inter, generator=g, dtype=torch.float64),
        torch.randn(E, hidden, R, generator=g, dtype=torch.float64),
    )


# ---- the checks, each a function so a mutant can be run through it ----
def check_planted_detected(sb):
    """L1-a: a shared 4-dim subspace holding 60 % of each expert's energy is DETECTED and USABLE; planted in down's B
    columns it shows on dn_out and not on gu_in of the same layer."""
    for seed in (1, 2, 3):
        c = _cell(sb, _planted_factor(seed))
        if c["label"] != sb.DETECTED or c["label_weighted"] != sb.DETECTED or not c["usable"]:
            return False
    t = _random_layer(7)
    t["down_B"] = _planted_factor(8).transpose(1, 2).contiguous()
    elig = torch.ones(E, dtype=torch.bool)
    out = sb.evaluate_cell(sb.side_factor(t, "dn_out"), elig, 0, "dn_out", DRAWS, 5, PDRAWS)
    inp = sb.evaluate_cell(sb.side_factor(t, "gu_in"), elig, 0, "gu_in", DRAWS, 5, PDRAWS)
    return out["label"] == sb.DETECTED and inp["label"] == sb.NOT_DETECTED


def check_hidden_by_heavy_experts(sb):
    """L1-a: 16 experts share a 4-dim subspace fully while 4 heavy random experts hold most of the energy. (b) misses it,
    (b') must not."""
    x = _planted_factor(4, shared=1.0)
    x[:4] = _random_factor(5, e=4) * 40.0
    c = _cell(sb, x)
    return c["label_unweighted"] == sb.DETECTED and c["label"] == sb.DETECTED


def check_random_not_detected(sb):
    """L1-b: independent random subspaces, with very unequal norms or steep own spectra, are never DETECTED; with the
    registered power they are NOT_DETECTED, not UNTESTED."""
    for seed in range(100, 110):
        c = _cell(sb, _random_factor(seed, spread=1.0), layer=seed % 16)
        if c["label"] != sb.NOT_DETECTED:
            return False
    for seed in range(200, 205):
        if _cell(sb, _steep_factor(seed), layer=seed % 16)["label"] != sb.NOT_DETECTED:
            return False
    return True


def check_exact_spectra(sb):
    """L1-d: closed forms. One shared subspace: F(r) = 1. Disjoint coordinate blocks with expert weights w_e: F(r) is
    max(w)^2 / sum(w^2) and F(2r) adds the second largest."""
    g = _gen(5)
    basis = torch.linalg.qr(torch.randn(N, R, generator=g, dtype=torch.float64))[0].T
    same = torch.randn(E, R, R, generator=g, dtype=torch.float64) @ basis
    s, v = sb.factor_svd(same)
    if abs(sb.energy_fraction(sb.stacked_spectrum(s, v), R) - 1.0) > 1e-9:
        return False
    e = 24
    w = torch.arange(1, e + 1, dtype=torch.float64)
    x = torch.zeros(e, R, N, dtype=torch.float64)
    for i in range(e):
        x[i, :, i * R : (i + 1) * R] = w[i] * torch.eye(R, dtype=torch.float64)
    s, v = sb.factor_svd(x)
    ev = sb.stacked_spectrum(s, v)
    want1 = float(w[-1] ** 2 / (w**2).sum())
    want2 = float((w[-1] ** 2 + w[-2] ** 2) / (w**2).sum())
    return abs(sb.energy_fraction(ev, R) - want1) < 1e-9 and abs(sb.energy_fraction(ev, 2 * R) - want2) < 1e-9


def check_gauge(sb):
    """L1-e: X_e -> G_e X_e (invertible G_e) moves no subspace, so (b') and the angles stay put."""
    x = _planted_factor(11)
    g = _gen(12)
    gm = torch.randn(E, R, R, generator=g, dtype=torch.float64) + 3 * torch.eye(R, dtype=torch.float64)
    a = _cell(sb, x)
    b = _cell(sb, gm @ x)
    ok = all(abs(a["unweighted"]["F"][k] - b["unweighted"]["F"][k]) < 1e-9 for k in a["unweighted"]["F"])
    ok &= abs(a["pairwise"]["median_mean_cos2"] - b["pairwise"]["median_mean_cos2"]) < 1e-9
    ok &= abs(a["pairwise"]["p95_top_cos2"] - b["pairwise"]["p95_top_cos2"]) < 1e-9
    return ok


def check_eligibility(sb):
    """L1-f: a zero-B expert is not counted; fewer than 16 counted experts VOID the cell; a NaN VOIDs it."""
    t = _random_layer(21)
    t["gate_up_B"][:5] = 0
    elig = sb.eligible_experts(t)
    if int(elig.sum()) != 15:
        return False
    if sb.evaluate_cell(sb.side_factor(t, "dn_out"), elig, 0, "dn_out", DRAWS, 5, PDRAWS)["label"] != sb.VOID:
        return False
    t = _random_layer(22)
    t["down_B"][3] = 0
    if int(sb.eligible_experts(t).sum()) != E - 1:
        return False
    x = _random_factor(23)
    x[0, 0, 0] = float("nan")
    return _cell(sb, x)["label"] == sb.VOID


def check_threshold(sb):
    """L1-f: a statistic reads the null's 99th percentile plus 0.05; a null above 0.95 is UNTESTED; the cell is
    DETECTED by either statistic and NOT_DETECTED only when both miss and the cell has power."""
    null = torch.linspace(0.10, 0.30, 201, dtype=torch.float64)
    if sb.stat_label(0.30, null) != sb.NOT_DETECTED or sb.stat_label(0.35, null) != sb.DETECTED:
        return False
    if sb.stat_label(0.999, torch.linspace(0.94, 0.97, 201, dtype=torch.float64)) != sb.UNTESTED:
        return False
    D, Nd, U = sb.DETECTED, sb.NOT_DETECTED, sb.UNTESTED
    return (sb.combine(Nd, D, False) == D and sb.combine(D, Nd, True) == D and sb.combine(Nd, Nd, True) == Nd
            and sb.combine(Nd, Nd, False) == U and sb.combine(U, Nd, True) == Nd and sb.combine(U, U, True) == U
            and sb.combine(U, Nd, False) == U and sb.combine(sb.VOID, D, True) == sb.VOID)


def check_power(sb):
    """L1-f: the power check plants POWER_F0 under the cell's own weights. With 64 factor rows in R^40 a planted 25 %
    cannot clear the null by 0.05, so a miss there is UNTESTED, not NOT_DETECTED; with 80 rows in R^256 it is
    powered and a miss is NOT_DETECTED."""
    c = _cell(sb, _random_factor(51, e=16, n=40, spread=0.0))
    if c["power"]["powered"] or c["label"] != sb.UNTESTED:
        return False
    c = _cell(sb, _random_factor(52))
    return c["power"]["powered"] and c["label"] == sb.NOT_DETECTED


def _real_init(seed, n_layers, e=4, r=4, hidden=128, inter=64):
    """The A tensors the shipped ExpertsLoRA draws, layer by layer as the loader builds them (base, then wrapper),
    over tiny CPU-quantized NF4 stacks, after torch.manual_seed(seed). The weights come from a private generator so
    they draw nothing from the global one."""
    from experts4bit_qlora._vendor.experts import Experts4bit
    from experts4bit_qlora.lora import ExpertsLoRA

    g = _gen(999)
    weights = [(torch.randn(e, 2 * inter, hidden, generator=g), torch.randn(e, hidden, inter, generator=g))
               for _ in range(n_layers)]
    out = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for gu, dn in weights:
            base = Experts4bit.from_float(gu, dn, quant_type="nf4", blocksize=64)
            lora = ExpertsLoRA(base, r=r, alpha=2 * r, dtype=torch.bfloat16)
            out.append((lora.gate_up_lora_A.detach().clone(), lora.down_lora_A.detach().clone()))
    return out, [(e, r, hidden, inter)] * n_layers


def check_init(sb):
    """L1-g: C1 reproduces what the shipped ExpertsLoRA draws; a trained copy (draw + small motion) is accepted; a
    wrong seed is not; one wrong tensor among right ones fails the candidate."""
    truth, shapes = _real_init(42, 3)
    recon = sb.reconstruct_init(shapes, 42, "C1")
    if not all(torch.equal(x, y) for p, q in zip(truth, recon) for x, y in zip(p, q)):
        return False
    shapes = [(E, R, N, 128), (E, R, N, 128)]
    a0 = sb.reconstruct_init(shapes, 42, "C1")
    g = _gen(3)
    layers = {}
    for i, (gu0, dn0) in enumerate(a0):
        layers[i] = _layer(
            (gu0.double() + 0.02 * torch.randn(gu0.shape, generator=g, dtype=torch.float64)).to(torch.bfloat16),
            torch.ones(E, 256, R),
            (dn0.double() + 0.02 * torch.randn(dn0.shape, generator=g, dtype=torch.float64)).to(torch.bfloat16),
            torch.ones(E, N, R),
        )
    good = sb.match_init(layers, 42)
    bad = sb.match_init(layers, 43)
    if good["accepted"] != "C1" or bad["accepted"] is not None or max(bad["min_corr"].values()) >= 0.1:
        return False
    layers[1]["down_A"] = torch.randn(E, R, 128, generator=g).to(torch.bfloat16)
    return sb.match_init(layers, 42)["accepted"] is None


def _fx(sb, dn_out, gu_in, other, delta=None, usable=True, accepted="C1"):
    layers = {}
    for i in range(16):
        c = {s: {"label": other} for s in sb.SIDES}
        c["dn_out"] = {"label": dn_out, "usable": usable}
        c["gu_in"] = {"label": gu_in}
        if delta is not None:
            c["gu_in_delta"] = {"label": delta, "usable": usable}
            c["dn_in_delta"] = {"label": sb.NOT_DETECTED}
        layers[str(i)] = c
    return {"layers": layers, "init": {"accepted": accepted}}


def _all(fx, **over):
    d = {"S3N": fx, "S3D": fx, "S4N": fx, "S4D": fx, "QA": fx}
    d.update(over)
    return d


def check_reducer(sb):
    """L1-h: the 12-layer floor, the 75 % share over testable layers only, worst-of, the outcome rules in order."""
    D, Nd, U, V = sb.DETECTED, sb.NOT_DETECTED, sb.UNTESTED, sb.VOID
    if sb.side_verdict([D] * 10 + [Nd] * 2 + [U] * 4, D) != sb.HELD:
        return False
    if sb.side_verdict([D] * 8 + [Nd] * 4 + [U] * 4, D) != sb.FALSIFIED:
        return False
    if sb.side_verdict([D] * 11 + [U] * 5, D) != sb.UNTESTED or sb.side_verdict([V] * 16, D) != sb.VOID:
        return False
    if sb.worst([sb.HELD, sb.UNTESTED, sb.VOID]) != sb.VOID or sb.worst([sb.VOID, sb.FALSIFIED]) != sb.FALSIFIED:
        return False
    good = _fx(sb, D, Nd, Nd, delta=D)
    out = sb.reduce(_all(good))
    p = {k: v["verdict"] for k, v in out["predictions"].items()}
    if p != {"P1": "HELD", "P2": "HELD", "P3": "HELD", "P4": "HELD", "P5": "HELD", "P6": "HELD"}:
        return False
    if {k: v["outcome"] for k, v in out["outcomes"].items()} != {"dn_out": sb.PILOT, "gu_in_delta": sb.PILOT}:
        return False
    # detected but not usable: shared, not licensed
    out = sb.reduce(_all(_fx(sb, D, Nd, Nd, delta=D, usable=False)))
    if out["outcomes"]["dn_out"]["outcome"] != sb.SHARED_ONLY:
        return False
    # no init anywhere: P3 UNTESTED, the input side's outcome NONE
    out = sb.reduce(_all(_fx(sb, D, Nd, Nd, accepted=None)))
    if out["predictions"]["P3"]["verdict"] != U or out["outcomes"]["gu_in_delta"]["outcome"] != sb.NONE:
        return False
    # nothing detected anywhere: the null result on both sides
    out = sb.reduce(_all(_fx(sb, Nd, Nd, Nd, delta=Nd)))
    return {k: v["outcome"] for k, v in out["outcomes"].items()} == {"dn_out": sb.NULL_RESULT,
                                                                       "gu_in_delta": sb.NULL_RESULT}


def check_withholding(sb):
    """L1-h: P4 or P5 FALSIFIED withholds both sides; P2 FALSIFIED withholds only the input side; the independent run
    must detect for a pilot."""
    D, Nd = sb.DETECTED, sb.NOT_DETECTED
    good = _fx(sb, D, Nd, Nd, delta=D)
    out = sb.reduce(_all(_fx(sb, D, Nd, D, delta=D)))  # expert-coordinate sides detected
    if out["predictions"]["P4"]["verdict"] != sb.FALSIFIED or out["outcomes"]["dn_out"]["outcome"] != sb.WITHHELD:
        return False
    raw = _fx(sb, D, D, Nd, delta=D)  # raw gu_in detected
    out = sb.reduce(_all(raw))
    if out["outcomes"]["gu_in_delta"]["outcome"] != sb.WITHHELD or out["outcomes"]["dn_out"]["outcome"] != sb.PILOT:
        return False
    out = sb.reduce(_all(good, QA=_fx(sb, Nd, Nd, Nd, delta=D)))
    if out["predictions"]["P6"]["verdict"] != sb.FALSIFIED or out["outcomes"]["dn_out"]["outcome"] == sb.PILOT:
        return False
    flip = _fx(sb, Nd, D, D, delta=Nd)
    out = sb.reduce(_all(good, S4N=flip, S4D=flip))
    return out["predictions"]["P5"]["verdict"] == sb.FALSIFIED and out["outcomes"]["dn_out"]["outcome"] == sb.WITHHELD


def check_agreement(sb):
    """L1-h: P5 counts only cells testable in both adapters, needs 24 of them, and is scored on gu_out and dn_out
    (plus the ΔA sides where both inits are reconstructed), not on the raw A sides that share an init."""
    D, Nd, U = sb.DETECTED, sb.NOT_DETECTED, sb.UNTESTED
    a = _fx(sb, D, Nd, Nd, delta=D)
    b = _fx(sb, D, Nd, Nd, delta=D)
    for i in range(16):
        b["layers"][str(i)]["gu_out"] = {"label": U}
        b["layers"][str(i)]["gu_in"] = {"label": D}  # a raw-A disagreement must not count
    same, total = sb.agreement(a, b, ["gu_out", "dn_out"])
    if (same, total) != (16, 16):
        return False
    a2, b2 = dict(a), dict(b)
    a2["init"] = b2["init"] = {"accepted": None}
    r = sb.p5_pair(a2, b2)
    if r["verdict"] != U or r["total"] != 16:
        return False
    return sb.p5_pair(a, b)["verdict"] == sb.HELD


def check_pilot_needs_controls(sb):
    """Amendment 1: a pilot needs P5 and P4 HELD; without the reproducibility control (S4x absent: P5 VOID) or with
    P4 UNTESTED, no side is PILOT. A missing primary makes P3 VOID."""
    D, Nd, U = sb.DETECTED, sb.NOT_DETECTED, sb.UNTESTED
    good = _fx(sb, D, Nd, Nd, delta=D)
    out = sb.reduce({"S3N": good, "S3D": good, "QA": good})
    if out["predictions"]["P5"]["verdict"] != sb.VOID:
        return False
    if any(v["outcome"] == sb.PILOT for v in out["outcomes"].values()):
        return False
    shaky = _fx(sb, D, Nd, Nd, delta=D)
    for i in range(6):
        shaky["layers"][str(i)]["gu_out"] = {"label": U}
        shaky["layers"][str(i)]["dn_in"] = {"label": U}
    out = sb.reduce(_all(good, S3N=shaky, S3D=shaky))
    if out["predictions"]["P4"]["verdict"] != U or out["outcomes"]["dn_out"]["outcome"] == sb.PILOT:
        return False
    out = sb.reduce(_all(good, S3D=None))
    return out["predictions"]["P3"]["cells"]["S3D"] == sb.VOID


def check_both_primaries(sb):
    """Amendment 1: PILOT needs BOTH primaries USABLE, and NULL_RESULT needs BOTH primaries NOT_DETECTED."""
    D, Nd = sb.DETECTED, sb.NOT_DETECTED
    good = _fx(sb, D, Nd, Nd, delta=D)
    weak = _fx(sb, D, Nd, Nd, delta=D, usable=False)
    out = sb.reduce(_all(good, S3D=weak))
    if out["outcomes"]["dn_out"]["outcome"] != sb.SHARED_ONLY:
        return False
    none = _fx(sb, Nd, Nd, Nd, delta=Nd)
    mixed = _fx(sb, Nd, Nd, Nd, delta=Nd)
    for i in range(8):
        mixed["layers"][str(i)]["dn_out"] = {"label": D, "usable": False}
    out = sb.reduce(_all(none, S3D=mixed, S4D=mixed))
    return out["outcomes"]["dn_out"]["outcome"] == sb.NONE


def check_usable_needs_capture(sb):
    """S5 fix: a few heavy experts sharing a subspace beside many light random ones pool most of the energy into 2r
    directions (DETECTED, F(2r) >= 0.5) while the typical expert keeps little there: not USABLE."""
    x = _random_factor(61, spread=0.0)
    x[:4] = _planted_factor(62, e=4, shared=1.0) * 300.0
    c = _cell(sb, x)
    return (c["label"] == sb.DETECTED and c["F"]["2"] >= 0.5 and c["capture_2r"]["median"] < 0.5
            and not c["usable"])


def check_reading(sb):
    """Amendment 1: a reading is the five registered adapters, each from a registered run module at the registered
    draws, under one torch and one CPU capability."""
    env = {"torch": "2.14.1", "cpu_capability": "DEFAULT", "module_sha256": next(iter(sb.RUN_MODULES))}

    def fx(**over):
        d = {"registered": True, "draws": sb.N_NULL, "pair_draws": sb.N_NULL_PAIR, "power_draws": sb.N_POWER,
             "environment": dict(env)}
        d.update(over)
        return d

    five = {n: fx() for n in sb.REGISTERED}
    if not sb.is_reading(five):
        return False
    bad = [
        {**five, "QA": fx(environment={**env, "module_sha256": "0" * 64})},
        {n: fx(environment={**env, "module_sha256": "0" * 64}) for n in sb.REGISTERED},
        {**five, "QA": fx(environment={**env, "torch": "2.13.0"})},
        {**five, "QA": fx(draws=60)},
        {n: v for n, v in five.items() if n != "S4D"},
    ]
    return not any(sb.is_reading(b) for b in bad)


def check_nonfinite_layer(sb, tmp):
    """A non-finite B in one layer VOIDs every side of that layer, the ΔA sides included, and no other layer."""
    path = Path(tmp) / "nan.safetensors"
    _synthetic_adapter(sb, path)
    state = sb.read_safetensors(path)
    state["model.layers.0.mlp.experts.down_lora_B"][0, 0, 0] = float("nan")
    _write_safetensors(path, state)
    fx = sb.analyze_fixture("S3N", path, 7, draws=DRAWS, pair_draws=5, power_draws=PDRAWS, log=lambda *_: None)
    if fx["init"]["accepted"] != "C1":
        return False
    l0 = {s: fx["layers"]["0"].get(s, {}).get("label") for s in sb.SIDES + sb.DELTA_SIDES}
    return set(l0.values()) == {sb.VOID} and fx["layers"]["2"]["dn_out"]["label"] == sb.DETECTED


def _write_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for k, t in tensors.items():
        raw = bytes(t.contiguous().view(torch.uint8).flatten().tolist())
        header[k] = {"dtype": {torch.bfloat16: "BF16", torch.float32: "F32"}[t.dtype], "shape": list(t.shape),
                     "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    header["__metadata__"] = {"format": "test"}
    h = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def check_reader(sb, tmp):
    """L1-i: one adapter as .safetensors and as .pt reads to the same tensors; attention LoRA is ignored; a duplicate
    slot is refused."""
    g = _gen(31)
    state = {}
    for li in range(2):
        p = f"model.layers.{li}.mlp.experts."
        state[p + "gate_up_lora_A"] = torch.randn(E, R, N, generator=g).to(torch.bfloat16)
        state[p + "gate_up_lora_B"] = torch.randn(E, 256, R, generator=g).to(torch.bfloat16)
        state[p + "down_lora_A"] = torch.randn(E, R, 128, generator=g).to(torch.bfloat16)
        state[p + "down_lora_B"] = torch.randn(E, N, R, generator=g).to(torch.bfloat16)
        state[f"model.layers.{li}.self_attn.q_proj.lora_A"] = torch.randn(R, N, generator=g).to(torch.bfloat16)
    st, pt = Path(tmp) / "a.safetensors", Path(tmp) / "a.pt"
    _write_safetensors(st, state)
    torch.save(state, pt)
    a = sb.expert_layers(sb.read_state(st))
    b = sb.expert_layers(sb.read_state(pt))
    if sorted(a) != [0, 1] or sorted(b) != [0, 1]:
        return False
    for li in a:
        for k in a[li]:
            key = f"model.layers.{li}.mlp.experts.{k.rsplit('_', 1)[0]}_lora_{k[-1]}"
            if not (torch.equal(a[li][k], b[li][k]) and torch.equal(a[li][k], state[key])):
                return False
    dup = dict(state)
    dup["base_model.model.layers.0.mlp.experts.down_lora_B"] = state["model.layers.0.mlp.experts.down_lora_B"]
    try:
        sb.expert_layers(dup)
        return False
    except ValueError:
        pass
    return tuple(sb.side_factor(a[0], "gu_out").shape) == (E, R, 256) and tuple(
        sb.side_factor(a[0], "dn_out").shape) == (E, R, N)


def _synthetic_adapter(sb, path, seed=7, layers=3, hidden=N, inter=128):
    """C1 init plus motion: layer 0 random motion, layer 1 a shared ΔA on gate_up, layer 2 a shared down B."""
    a0 = sb.reconstruct_init([(E, R, hidden, inter)] * layers, seed, "C1")
    g = _gen(77)
    state = {}
    for li, (gu0, dn0) in enumerate(a0):
        p = f"model.layers.{li}.mlp.experts."
        d_gu = 0.1 * gu0.double().norm() / math.sqrt(E) * _unit(torch.randn(E, R, hidden, generator=g,
                                                                               dtype=torch.float64))
        if li == 1:
            d_gu = 0.1 * gu0.double().norm() / math.sqrt(E) * _unit(_planted_factor(78, n=hidden, shared=0.8))
        d_dn = 0.1 * dn0.double().norm() / math.sqrt(E) * _unit(torch.randn(E, R, inter, generator=g,
                                                                              dtype=torch.float64))
        b_dn = torch.randn(E, hidden, R, generator=g, dtype=torch.float64) * 0.01
        if li == 2:
            b_dn = 0.01 * _planted_factor(79, n=hidden).transpose(1, 2)
        state[p + "gate_up_lora_A"] = (gu0.double() + d_gu).to(torch.bfloat16)
        state[p + "gate_up_lora_B"] = (torch.randn(E, 2 * inter, R, generator=g) * 0.01).to(torch.bfloat16)
        state[p + "down_lora_A"] = (dn0.double() + d_dn).to(torch.bfloat16)
        state[p + "down_lora_B"] = b_dn.to(torch.bfloat16)
        state[f"model.layers.{li}.self_attn.o_proj.lora_B"] = torch.zeros(hidden, R, dtype=torch.bfloat16)
    _write_safetensors(path, state)


def check_end_to_end(sb, tmp):
    """L1-k: `main run` on a written adapter: the init is found, ΔA is computed per layer against that layer's init,
    and each planted structure shows where it was planted and nowhere else."""
    path = Path(tmp) / "syn.safetensors"
    _synthetic_adapter(sb, path)
    out = Path(tmp) / "out"
    rc = sb.main(["run", "--synthetic", "--fixture", f"S3N={path}", "--init", "S3N=7", "--out", str(out),
                  "--draws", str(DRAWS)])
    if rc != 0:
        return False
    fx = json.loads((out / "S3N.json").read_text())
    v = json.loads((out / "verdicts.json").read_text())
    if fx["init"]["accepted"] != "C1" or fx["registered"] or v["reading"]:
        return False
    lab = {li: {s: c[s]["label"] for s in sb.SIDES + sb.DELTA_SIDES} for li, c in fx["layers"].items()}
    want_detected = {("1", "gu_in_delta"), ("2", "dn_out")}
    for li, sides in lab.items():
        for s, label in sides.items():
            if (li, s) in want_detected and label != sb.DETECTED:
                return False
            if (li, s) not in want_detected and label == sb.DETECTED:
                return False
    motion = fx["layers"]["0"]["gu_in_delta"]["rel_motion"]
    return 0.05 < motion < 0.2


# ---- Amendment 2: the Qwen box's read ----
QE, QR, QH, QI, QLAYERS = 20, 4, 96, 48, 48     # experts, rank, hidden, intermediate, layers (Qwen's 48)


def _qwen_pair(sb, tmp, tag, delta_layers=(), dn_out_layers=(), seed=5):
    """A step-0 snapshot (A normal(0, 1/r), every B zero) and a trained one, fp32 as the box writes them. A shared ΔA is
    planted in gate_up's A on `delta_layers`, a shared B in down's columns on `dn_out_layers`."""
    g = _gen(seed)
    init, trained = {}, {}
    for li in range(QLAYERS):
        p = f"model.layers.{li}.mlp.experts."
        gu0 = torch.randn(QE, QR, QH, generator=g) / QR
        dn0 = torch.randn(QE, QR, QI, generator=g) / QR
        init.update({p + "gate_up_lora_A": gu0, p + "gate_up_lora_B": torch.zeros(QE, 2 * QI, QR),
                     p + "down_lora_A": dn0, p + "down_lora_B": torch.zeros(QE, QH, QR)})
        motion = 0.05 * gu0.norm() / math.sqrt(QE)
        d_gu = (_planted_factor(seed + li, e=QE, r=QR, n=QH, shared=0.8) if li in delta_layers
                else torch.randn(QE, QR, QH, generator=g, dtype=torch.float64))
        b_dn = (_planted_factor(seed + 100 + li, e=QE, r=QR, n=QH).transpose(1, 2) if li in dn_out_layers
                else torch.randn(QE, QH, QR, generator=g, dtype=torch.float64))
        trained.update({
            p + "gate_up_lora_A": (gu0.double() + motion * _unit(d_gu)).float(),
            p + "gate_up_lora_B": 0.01 * torch.randn(QE, 2 * QI, QR, generator=g),
            p + "down_lora_A": (dn0.double() + 0.05 * dn0.norm() / math.sqrt(QE)
                                * _unit(torch.randn(QE, QR, QI, generator=g, dtype=torch.float64))).float(),
            p + "down_lora_B": (0.01 * b_dn).float().contiguous(),
        })
    pi, pt = Path(tmp) / f"{tag}_s0000.safetensors", Path(tmp) / f"{tag}_s1000.safetensors"
    _write_safetensors(pi, init)
    _write_safetensors(pt, trained)
    return pi, pt, init, trained


def check_lazy_reader(sb, tmp):
    """Amendment 2: reading only some tensors gives exactly those tensors; read_state's layer filter keeps only them."""
    _pi, pt, _init, trained = _qwen_pair(sb, tmp, "lazy")
    full = sb.read_safetensors(pt)
    part = sb.read_safetensors(pt, keep=lambda k: k.startswith("model.layers.3."))
    if sorted(part) != sorted(k for k in full if k.startswith("model.layers.3.")) or len(part) != 4:
        return False
    if not all(torch.equal(part[k], full[k]) and torch.equal(full[k], trained[k]) for k in part):
        return False
    st = sb.read_state(pt, layers=[0, 45])
    if sorted({sb.layer_of(k) for k in st}) != [0, 45]:
        return False
    torch.save({k: v for k, v in trained.items() if ".layers.3." in k or ".layers.6." in k}, Path(tmp) / "lazy.pt")
    return sorted({sb.layer_of(k) for k in sb.read_state(Path(tmp) / "lazy.pt", layers=[6])}) == [6]


def check_init_from_file(sb, tmp):
    """Amendment 2: the step-0 snapshot is the init only if it holds the layers read, in the trained shapes, every B
    zero and every A finite."""
    pi, pt, init, _trained = _qwen_pair(sb, tmp, "init")
    layers = sb.expert_layers(sb.read_state(pt, layers=[0, 3]))
    ok = sb.init_from_file(layers, pi)
    if ok["accepted"] != "file" or len(ok["init"]) != 2:
        return False
    if not torch.equal(ok["init"][1][0], init["model.layers.3.mlp.experts.gate_up_lora_A"]):
        return False
    bad = dict(init)
    bad["model.layers.3.mlp.experts.down_lora_B"] = bad["model.layers.3.mlp.experts.down_lora_B"] + 1e-3
    _write_safetensors(Path(tmp) / "bad_b.safetensors", bad)
    if sb.init_from_file(layers, Path(tmp) / "bad_b.safetensors")["accepted"] is not None:
        return False
    short = {k: v for k, v in init.items() if ".layers.3." not in k}
    _write_safetensors(Path(tmp) / "short.safetensors", short)
    if sb.init_from_file(layers, Path(tmp) / "short.safetensors")["accepted"] is not None:
        return False
    odd = dict(init)
    odd["model.layers.0.mlp.experts.gate_up_lora_A"] = torch.zeros(QE, QR + 1, QH)
    _write_safetensors(Path(tmp) / "odd.safetensors", odd)
    return sb.init_from_file(layers, Path(tmp) / "odd.safetensors")["accepted"] is None


def _qrun(sb, name, pt, pi, out, layers, step=1000, expect=None, expect_init=None, sides=None):
    argv = ["run", "--lane", "qwen", "--fixture", f"{name}={pt}", "--expect", f"{name}={expect or sb.sha256_file(pt)}",
            "--init-from", f"{name}={pi}", "--expect-init", f"{name}={expect_init or sb.sha256_file(pi)}",
            "--step", f"{name}={step}", "--layers", ",".join(map(str, layers)), "--out", str(out),
            "--draws", str(DRAWS)]
    return sb.main(argv + (["--sides", ",".join(sides)] if sides else []))


def check_qwen_end_to_end(sb, tmp):
    """Amendment 2: two chunk processes, merged, find the init in the step-0 file and label DETECTED exactly the planted
    cells; a wrong snapshot sha VOIDs its fragment; merge refuses overlap, disagreement and a VOID fragment."""
    tmp = Path(tmp)
    pi, pt, _i, _t = _qwen_pair(sb, tmp, "Q1", delta_layers=(3,), dn_out_layers=(6,))
    if _qrun(sb, "Q1", pt, pi, tmp / "f0", [0, 3]) or _qrun(sb, "Q1", pt, pi, tmp / "f1", [6]):
        return False
    f0, f1 = json.loads((tmp / "f0" / "Q1.json").read_text()), json.loads((tmp / "f1" / "Q1.json").read_text())
    if sb.main(["merge", "--out", str(tmp / "m"), str(tmp / "f0" / "Q1.json"), str(tmp / "f1" / "Q1.json")]):
        return False
    m = json.loads((tmp / "m" / "Q1.json").read_text())
    if sorted(int(x) for x in m["layers"]) != [0, 3, 6] or m["init"]["accepted"] != "file" or m["step"] != 1000:
        return False
    if m["sha256"] != m["expected_sha256"] or m["lane"] != "qwen" or m["registered"] is not True:
        return False
    for li, c in m["layers"].items():
        for s in sb.SIDES + sb.DELTA_SIDES:
            planted = (li, s) in {("3", "gu_in_delta"), ("6", "dn_out")}
            if (c[s]["label"] == sb.DETECTED) != planted:
                return False
    if not 0.03 < m["layers"]["0"]["gu_in_delta"]["rel_motion"] < 0.08:
        return False
    # the refusals
    for frags in ([f0, f0], [f0, {**f1, "sha256": "0" * 64}]):
        try:
            sb.merge_fragments(frags)
            return False
        except ValueError:
            pass
    if _qrun(sb, "Q1", pt, pi, tmp / "f2", [9], expect="0" * 64):
        return False
    f2 = json.loads((tmp / "f2" / "Q1.json").read_text())
    if "void" not in f2 or "layers" in f2:
        return False
    try:
        sb.merge_fragments([f0, f2])
        return False
    except ValueError:
        pass
    a = {**f0, "init": {"accepted": None, "file_sha256": "x", "why": "layer 0: the init's B is not zero"}}
    b = {**f1, "init": {"accepted": None, "file_sha256": "x", "why": "layer 6: the init's B is not zero"}}
    if "layer 0" not in sb.merge_fragments([a, b])["init"]["why"]:    # an init refusal names a layer: still one reading
        return False
    refused = [_qrun(sb, "Q9", pt, pi, tmp / "r1", [0]), _qrun(sb, "Q1", pt, pi, tmp / "r2", [1]),
               _qrun(sb, "Q1_early", pt, pi, tmp / "r3", [0], sides=["gu_in"])]
    refused.append(sb.main(["run", "--lane", "qwen", "--fixture", f"Q1={pt}", "--out", str(tmp / "r4")]))
    return refused == [2, 2, 2, 2]


OWN = "a" * 64


def _qfx(sb, name, dn_out, gu_in, other, delta, usable=True, accepted="file", step=1000):
    layers = {}
    for li in sb.QWEN_LAYERS:
        c = {}
        for s in sb.QWEN_SIDES[name]:
            lab = {"dn_out": dn_out, "gu_in": gu_in, "gu_in_delta": delta}.get(s, other)
            c[s] = {"label": lab, "usable": usable}
        layers[str(li)] = c
    init_sha = ("1" if name.startswith("Q1") else "2") * 64       # Q1's readings share Q1's init; Q2 has its own
    return {"layers": layers, "init": {"accepted": accepted, "file_sha256": init_sha}, "registered": True, "lane": "qwen",
            "draws": sb.N_NULL,
            "pair_draws": sb.N_NULL_PAIR, "power_draws": sb.N_POWER, "sha256": "b" * 64, "expected_sha256": "b" * 64,
            "step": step, "environment": {"torch": "2.8.0", "cpu_capability": "AVX2", "module_sha256": OWN}}


def _qall(sb, q1, q2, **over):
    d = {"Q1_early": _qfx(sb, "Q1_early", sb.DETECTED, None, None, sb.DETECTED, step=100),
         "Q1_mid": _qfx(sb, "Q1_mid", sb.DETECTED, None, None, sb.DETECTED, step=300), "Q1": q1, "Q2": q2}
    d.update(over)
    return {k: v for k, v in d.items() if v is not None}


def check_qwen_reducer(sb):
    """Amendment 2: P1 to P6 on Q1 and Q2, the reading's conditions, and the outcome rules with Qwen's roles."""
    D, Nd, U = sb.DETECTED, sb.NOT_DETECTED, sb.UNTESTED
    good = _qfx(sb, "Q1", D, Nd, Nd, D)
    out = sb.reduce_qwen(_qall(sb, good, _qfx(sb, "Q2", D, Nd, Nd, D)), OWN)
    if {k: v["verdict"] for k, v in out["predictions"].items()} != {p: sb.HELD for p in ("P1", "P2", "P3", "P4",
                                                                                          "P5", "P6")}:
        return False
    if not out["reading"] or {k: v["outcome"] for k, v in out["outcomes"].items()} != {"dn_out": sb.PILOT,
                                                                                         "gu_in_delta": sb.PILOT}:
        return False
    if sorted(out["trajectory"]) != ["Q1", "Q1_early", "Q1_mid"] or out["trajectory"]["Q1_early"]["step"] != 100:
        return False
    # the reading's conditions
    for bad in ({"Q1": {**good, "sha256": "c" * 64}},
                {"Q1": {**good, "environment": {**good["environment"], "module_sha256": "d" * 64}}},
                {"Q1": {**good, "layers": {k: v for k, v in good["layers"].items() if k != "45"}}},
                {"Q1_mid": {**_qfx(sb, "Q1_mid", D, None, None, D), "layers": {
                    k: {s: c for s, c in v.items() if s != "dn_in_delta"} for k, v in good["layers"].items()}}},
                {"Q1": {**good, "init": {"accepted": "C1"}}}, {"Q1": {**good, "step": 6}},
                {"Q1_mid": {**_qfx(sb, "Q1_mid", D, None, None, D, step=300), "init": {"accepted": "file",
                                                                                     "file_sha256": "3" * 64}}},
                {"Q2": {**_qfx(sb, "Q2", D, Nd, Nd, D), "init": {"accepted": "file", "file_sha256": "1" * 64}}}):
        fx = _qall(sb, good, _qfx(sb, "Q2", D, Nd, Nd, D))
        fx.update(bad)
        if sb.reduce_qwen(fx, OWN)["reading"]:
            return False
    # Q2 does not detect: Q1 alone is no pilot
    out = sb.reduce_qwen(_qall(sb, good, _qfx(sb, "Q2", Nd, Nd, Nd, D)), OWN)
    if out["predictions"]["P6"]["verdict"] != sb.FALSIFIED or out["outcomes"]["dn_out"]["outcome"] == sb.PILOT:
        return False
    # nothing anywhere: the null result needs BOTH runs
    none = _qfx(sb, "Q1", Nd, Nd, Nd, Nd)
    out = sb.reduce_qwen(_qall(sb, none, _qfx(sb, "Q2", Nd, Nd, Nd, Nd)), OWN)
    if {k: v["outcome"] for k, v in out["outcomes"].items()} != {"dn_out": sb.NULL_RESULT,
                                                                 "gu_in_delta": sb.NULL_RESULT}:
        return False
    mixed1, mixed2 = _qfx(sb, "Q1", Nd, Nd, Nd, Nd), _qfx(sb, "Q2", Nd, Nd, Nd, Nd)
    for fx in (mixed1, mixed2):                # 6 of 16 DETECTED on both runs: neither held nor null, and they agree
        for li in sb.QWEN_LAYERS[:6]:
            fx["layers"][str(li)]["dn_out"] = {"label": D, "usable": False}
    out = sb.reduce_qwen(_qall(sb, mixed1, mixed2), OWN)
    if out["predictions"]["P5"]["verdict"] != sb.HELD or out["outcomes"]["dn_out"]["outcome"] != sb.NONE:
        return False
    # Q1 finds nothing but Q2's dn_out is untested: no null result on one run
    out = sb.reduce_qwen(_qall(sb, none, _qfx(sb, "Q2", U, Nd, Nd, Nd)), OWN)
    if out["predictions"]["P5"]["verdict"] != sb.HELD or out["outcomes"]["dn_out"]["outcome"] != sb.NONE:
        return False
    # Q2's dn_out untested: Q1's usable layers alone are no pilot
    q2u = _qfx(sb, "Q2", U, Nd, Nd, D)
    out = sb.reduce_qwen(_qall(sb, good, q2u), OWN)
    if out["predictions"]["P5"]["verdict"] != sb.HELD or out["outcomes"]["dn_out"]["outcome"] != sb.SHARED_ONLY:
        return False
    # Q2 missing: P5 and P6 VOID, so no pilot; Q1's init not reconstructed: P3 UNTESTED
    out = sb.reduce_qwen(_qall(sb, good, None), OWN)
    if out["predictions"]["P5"]["verdict"] != sb.VOID or out["outcomes"]["dn_out"]["outcome"] == sb.PILOT:
        return False
    out = sb.reduce_qwen(_qall(sb, _qfx(sb, "Q1", D, Nd, Nd, D, accepted=None), _qfx(sb, "Q2", D, Nd, Nd, D)), OWN)
    if out["predictions"]["P3"]["verdict"] != U:
        return False
    # the runs disagree: P5 FALSIFIED withholds both sides
    flip = _qfx(sb, "Q2", Nd, Nd, D, Nd)
    out = sb.reduce_qwen(_qall(sb, good, flip), OWN)
    return out["predictions"]["P5"]["verdict"] == sb.FALSIFIED and all(
        v["outcome"] == sb.WITHHELD for v in out["outcomes"].values())


# ---- the tests on the shipped code ----
def test_planted_detected(sb):
    assert check_planted_detected(sb)


def test_hidden_by_heavy_experts(sb):
    assert check_hidden_by_heavy_experts(sb)


def test_random_not_detected(sb):
    assert check_random_not_detected(sb)


def test_null_mean_matches_analytic(sb):
    """L1-c: the simulated mean squared cosine of Haar frames is r/n within 3 standard errors."""
    vals = []
    g = _gen(41)
    for _ in range(20):
        m, _ = sb.pairwise_cos2(sb.haar_frames(g, E, R, N))
        vals.append(m)
    v = torch.cat(vals)
    se = float(v.std()) / math.sqrt(v.numel())
    assert abs(float(v.mean()) - R / N) < 3 * se + 1e-12


def test_exact_spectra(sb):
    assert check_exact_spectra(sb)


def test_gauge(sb):
    assert check_gauge(sb)


def test_eligibility(sb):
    assert check_eligibility(sb)


def test_threshold(sb):
    assert check_threshold(sb)


def test_power(sb):
    assert check_power(sb)


def test_init(sb):
    assert check_init(sb)


def test_reducer(sb):
    assert check_reducer(sb)


def test_withholding(sb):
    assert check_withholding(sb)


def test_agreement(sb):
    assert check_agreement(sb)


def test_reader(sb, tmp_path):
    assert check_reader(sb, tmp_path)


def test_end_to_end(sb, tmp_path):
    assert check_end_to_end(sb, tmp_path)


def test_run_refuses_unregistered(sb, tmp_path):
    path = tmp_path / "x.safetensors"
    _synthetic_adapter(sb, path, layers=1)
    assert sb.main(["run", "--fixture", f"S9X={path}", "--out", str(tmp_path / "o1")]) == 2
    res = sb.analyze_fixture("S3N", path, expect_sha=sb.REGISTERED["S3N"], log=lambda *_: None)
    assert "void" in res and "layers" not in res
    (tmp_path / "o2").mkdir()
    (tmp_path / "o2" / "stale.json").write_text("{}")
    assert sb.main(["run", "--synthetic", "--fixture", f"S3N={path}", "--out", str(tmp_path / "o2")]) == 2
    # Amendment 1: a duplicate name, an --init for no fixture, and reduce over a missing directory are refused
    o3 = str(tmp_path / "o3")
    assert sb.main(["run", "--synthetic", "--fixture", f"S3N={path}", "--fixture", f"S3N={path}", "--out", o3]) == 2
    assert sb.main(["run", "--synthetic", "--fixture", f"S3N={path}", "--init", "S3X=42", "--out", o3]) == 2
    assert sb.main(["reduce", "--out", str(tmp_path / "missing")]) == 2


def test_pilot_needs_controls(sb):
    assert check_pilot_needs_controls(sb)


def test_both_primaries(sb):
    assert check_both_primaries(sb)


def test_usable_needs_capture(sb):
    assert check_usable_needs_capture(sb)


def test_reading(sb):
    assert check_reading(sb)


def test_nonfinite_layer(sb, tmp_path):
    assert check_nonfinite_layer(sb, tmp_path)


def test_lazy_reader(sb, tmp_path):
    assert check_lazy_reader(sb, tmp_path)


def test_init_from_file(sb, tmp_path):
    assert check_init_from_file(sb, tmp_path)


def test_qwen_end_to_end(sb, tmp_path):
    assert check_qwen_end_to_end(sb, tmp_path)


def test_qwen_reducer(sb):
    assert check_qwen_reducer(sb)


def test_qwen_constants_are_amendment_2s(sb):
    assert sb.QWEN_NAMES == ("Q1_early", "Q1_mid", "Q1", "Q2") and sb.QWEN_LAYERS == tuple(range(0, 48, 3))
    assert sb.QWEN_PRIMARY == ("Q1",) and sb.QWEN_INDEPENDENT == "Q2" and len(sb.QWEN_LAYERS) == 16
    assert sb.QWEN_TRAJECTORY_SIDES == ("dn_out", "gu_in_delta", "dn_in_delta")
    assert sb.QWEN_SIDES["Q1"] == sb.QWEN_SIDES["Q2"] == sb.SIDES + sb.DELTA_SIDES
    assert sb.QWEN_STEPS == {"Q1_early": 100, "Q1_mid": 300, "Q1": 1000, "Q2": 1000}


def test_constants_are_the_registered_ones(sb):
    assert (sb.KS, sb.DECISION_M, sb.Q, sb.MARGIN, sb.USABLE_FLOOR, sb.UNTESTABLE_Q) == ((1, 2, 4, 8), 2, 0.99, 0.05,
                                                                                       0.50, 0.95)
    assert (sb.MIN_EXPERTS, sb.N_NULL, sb.N_NULL_PAIR, sb.N_POWER, sb.POWER_F0) == (16, 200, 50, 20, 0.25)
    assert (sb.NULL_SEED, sb.SEED_UNWEIGHTED, sb.SEED_PAIR, sb.SEED_POWER) == (20261216, 50, 75, 25)
    assert (sb.SHARE, sb.MIN_TESTABLE, sb.AGREE_NUM, sb.AGREE_DEN, sb.MIN_AGREE_CELLS) == (0.75, 12, 9, 10, 24)
    assert (sb.INIT_ACCEPT, sb.INIT_MODES, sb.RANK_TOL, sb.P5_SIDES) == (0.5, ("C1", "C2"), 1e-6, ("gu_out", "dn_out"))
    assert sb.SIDES + sb.DELTA_SIDES == ("gu_in", "gu_out", "dn_in", "dn_out", "gu_in_delta", "dn_in_delta")
    assert list(sb.SIDE_INDEX.values()) == [0, 1, 2, 3, 4, 5]
    assert sb.RUN_MODULES == {"db4ab753478e3b2dd20c38db04c84e581723c845bcbce02b60cfffa27f4f9ece"}
    assert sb.REGISTERED == {
        "S3N": "af236d7f908bb31883e3b49199083d25e12bda1837ecbb1a803b07d39f65fe8a",
        "S3D": "89851c3c44401a47942fdbbcd35faf76072a4b1e08cc98c858d199339e99876b",
        "S4N": "f69c5befe6e0ecedfdfdbcbcf1275169a0b88a24457f5e5681ea7f7bc2727974",
        "S4D": "3a7d68fd58b213e8965a1f4adf7c97c302e0e845b5c0027c46de20a72b04dc50",
        "QA": "80cb05096c994a8909e92e8a30bf972288cb56c22ee4ab33df8642e5bda7444b",
    }


# ---- L1-j: the mutants. Each is applied to a fresh copy of the shipped module and must turn a check red ----
def _m_no_transpose(sb):
    orig = sb.side_factor

    def f(t, side):
        if side == "dn_out":
            return t["down_B"].to(torch.float64)
        if side == "gu_out":
            return t["gate_up_B"].to(torch.float64)
        return orig(t, side)

    sb.side_factor = f


def _m_null_keeps_frames(sb):
    sb.null_frames = lambda gen, v: v


def _m_null_common_rotation(sb):
    def f(gen, v):
        n = v.shape[2]
        rot = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))[0]
        return v @ rot

    sb.null_frames = f


def _m_null_flattens_spectrum(sb):
    orig = sb.null_fractions
    sb.null_fractions = lambda w, v, d, s: orig(w.pow(2).mean(1, keepdim=True).sqrt().expand_as(w), v, d, s)


def _m_sigma_not_sigma2(sb):
    orig = sb.stacked_spectrum
    sb.stacked_spectrum = lambda w, v: orig(w, v).sqrt()


def _m_raw_frames(sb):
    def f(x):
        s = torch.linalg.svdvals(x)
        return s, x / x.norm(dim=-1, keepdim=True)

    sb.factor_svd = f


def _m_weighted_only(sb):
    sb.combine = lambda w, u, p: (sb.VOID if sb.VOID in (w, u) else w if w != sb.NOT_DETECTED or p else sb.UNTESTED)


def _m_no_power(sb):
    sb.power_check = lambda *a, **k: {"powered": True}


def _m_no_eligibility(sb):
    sb.eligible_experts = lambda t: torch.ones(t["gate_up_B"].shape[0], dtype=torch.bool)


def _m_median_threshold(sb):
    orig_q = sb._q
    sb._q = lambda x, q: orig_q(x, 0.5 if q == sb.Q else q)


def _m_untested_counts(sb):
    def f(labels, want):
        if not labels or all(lab == sb.VOID for lab in labels):
            return sb.VOID
        testable = [lab for lab in labels if lab != sb.VOID]
        if len(testable) < sb.MIN_TESTABLE:
            return sb.UNTESTED
        hits = sum(1 for lab in testable if lab == want)
        return sb.HELD if hits >= math.ceil(sb.SHARE * len(testable)) else sb.FALSIFIED

    sb.side_verdict = f


def _m_init_order(sb):
    orig = sb.reconstruct_init

    def f(shapes, seed, mode):
        swapped = [(e, r, i, h) for e, r, h, i in shapes]
        return [(b, a) for a, b in orig(swapped, seed, mode)]

    sb.reconstruct_init = f


def _m_init_best_tensor(sb):
    sb.worst_corr = lambda cors: max(c for pair in cors for c in pair)


def _m_delta_adds(sb):
    def f(t, gu0, dn0):
        td = dict(t)
        td["gate_up_A"] = t["gate_up_A"].to(torch.float64) + gu0.to(torch.float64)
        td["down_A"] = t["down_A"].to(torch.float64) + dn0.to(torch.float64)
        return td

    sb.delta_layer = f


def _m_delta_next_layer(sb):
    sb.init_for_layer = lambda init, i: init[(i + 1) % len(init)]


def _load_mutated(old, new):
    """A fresh module whose source has `old` (which must occur exactly once) replaced by `new`."""
    src = SB_PATH.read_text()
    assert src.count(old) == 1, f"mutant anchor not unique: {old!r}"
    mod = types.ModuleType("sb_analyze_mutant")
    mod.__file__ = str(SB_PATH)
    exec(compile(src.replace(old, new), str(SB_PATH), "exec"), mod.__dict__)  # noqa: S102 -- the shipped source
    return mod


def _src(old, new):
    return lambda sb: _load_mutated(old, new)


_PILOT_LINE = "elif all(v == HELD for v in prim.values()) and indep == HELD and all(v == HELD for v in controls.values()):"


def _m_p2_withholds_nothing(sb):
    orig = sb.outcome

    def f(side, per, fixtures):
        per = dict(per)
        per["P2"] = (sb.HELD, {})
        return orig(side, per, fixtures)

    sb.outcome = f


def _m_agreement_one_sided(sb):
    def f(fa, fb, sides):
        same = total = 0
        for li, ca in fa["layers"].items():
            cb = fb["layers"].get(li, {})
            for s in sides:
                la, lb = ca.get(s, {}).get("label"), cb.get(s, {}).get("label")
                if la in (sb.DETECTED, sb.NOT_DETECTED):
                    total += 1
                    same += la == lb
        return same, total

    sb.agreement = f


def _m_no_agree_floor(sb):
    sb.MIN_AGREE_CELLS = 0


def _m_p5_raw_sides(sb):
    sb.P5_SIDES = ("gu_in", "dn_in", "gu_out", "dn_out")


MUTANTS = {
    "out side reads B without transposing": (_m_no_transpose, [check_planted_detected, check_reader]),
    "null keeps the observed frames": (_m_null_keeps_frames, [check_planted_detected]),
    "null rotates every expert by one rotation": (_m_null_common_rotation, [check_planted_detected]),
    "null flattens each expert's own spectrum": (_m_null_flattens_spectrum, [check_random_not_detected]),
    "energy from sigma, not sigma^2": (_m_sigma_not_sigma2, [check_exact_spectra]),
    "unweighted frames not orthonormalized": (_m_raw_frames, [check_gauge]),
    "the weighted statistic alone labels the cell": (_m_weighted_only, [check_hidden_by_heavy_experts]),
    "no power check": (_m_no_power, [check_power]),
    "zero-B experts counted": (_m_no_eligibility, [check_eligibility]),
    "threshold at the null median": (_m_median_threshold, [check_threshold]),
    "UNTESTED layers counted as testable": (_m_untested_counts, [check_reducer]),
    "init drawn down before gate_up": (_m_init_order, [check_init]),
    "init accepted on its best tensor": (_m_init_best_tensor, [check_init]),
    "ΔA adds the init": (_m_delta_adds, [check_end_to_end]),
    "ΔA uses the next layer's init": (_m_delta_next_layer, [check_end_to_end]),
    "the outcome ignores the independent run": (
        _src(_PILOT_LINE, _PILOT_LINE.replace(" and indep == HELD", "")), [check_withholding]),
    "P2 withholds nothing": (_m_p2_withholds_nothing, [check_withholding]),
    "agreement counts one-sided cells": (_m_agreement_one_sided, [check_agreement]),
    "P5 without its 24-cell floor": (_m_no_agree_floor, [check_agreement]),
    "P5 scored on the raw A sides": (_m_p5_raw_sides, [check_agreement]),
    # Amendment 1
    "USABLE without the median capture": (
        _src("and f_obs[DECISION_M] >= USABLE_FLOOR and float(cap.median()) >= USABLE_FLOOR)",
             "and f_obs[DECISION_M] >= USABLE_FLOOR)"), [check_usable_needs_capture]),
    "PILOT on any primary": (
        _src(_PILOT_LINE, _PILOT_LINE.replace("all(v == HELD for v in prim", "any(v == HELD for v in prim")),
        [check_both_primaries]),
    "NULL_RESULT on any primary": (
        _src("elif all(v == HELD for v in absent.values()):", "elif any(v == HELD for v in absent.values()):"),
        [check_both_primaries]),
    "PILOT without its controls": (
        _src(_PILOT_LINE, _PILOT_LINE.replace(" and all(v == HELD for v in controls.values())", "")),
        [check_pilot_needs_controls]),
    "the reading ignores the run module": (
        _src(" and env.get(\"module_sha256\") in RUN_MODULES)", ")"), [check_reading]),
    "the reading allows mixed environments": (
        _src('in RUN_MODULES):\n            return False\n        envs.add((env.get("torch"), env.get("cpu_capability"), '
             'env.get("module_sha256")))\n    return len(envs) == 1',
             'in RUN_MODULES):\n            return False\n    return True'), [check_reading]),
    # Amendment 2
    "the lazy reader ignores its filter": (
        _src('if name == "__metadata__" or (keep is not None and not keep(name)):', 'if name == "__metadata__":'),
        [check_lazy_reader]),
    "an init file with a non-zero B is accepted": (
        _src('elif bool((i["gate_up_B"] != 0).any()) or bool((i["down_B"] != 0).any()):', "elif False:"),
        [check_init_from_file]),
    "merge lets two fragments hold one layer": (
        _src("        if overlap:\n            raise ValueError", "        if False:\n            raise ValueError"),
        [check_qwen_end_to_end]),
    "a fragment is not checked against its snapshot's sha256": (
        _src("res = analyze_fixture(name, path, None, draws=a.draws, expect_sha=expect[name],",
             "res = analyze_fixture(name, path, None, draws=a.draws, expect_sha=None,"), [check_qwen_end_to_end]),
    "the Qwen reading ignores the snapshot's sha256": (
        _src(' and fx.get("sha256") == fx.get("expected_sha256")', ""), [check_qwen_reducer]),
    "the Qwen null result reads Q1 alone": (_src("absent_in=(q1, q2)", "absent_in=(q1,)"), [check_qwen_reducer]),
    "the Qwen reading does not check which run a reading came from": (
        _src("    return len(envs) == 1 and one_run", "    return len(envs) == 1"), [check_qwen_reducer]),
    "merge compares an init refusal's message": (
        _src('return {x: y for x, y in v.items() if x != "why"} if k == "init" and isinstance(v, dict) else v',
             "return v"), [check_qwen_end_to_end]),
    "the Qwen pilot reads Q1 as its independent run": (
        _src("primary=QWEN_PRIMARY, independent=q2,", "primary=QWEN_PRIMARY, independent=q1,"),
        [check_qwen_reducer]),
    "a non-finite layer keeps its ΔA sides": (
        _src("        sides = SIDES + (DELTA_SIDES if init[\"init\"] is not None else ())\n        sides = tuple(",
             "        sides = SIDES\n        sides = tuple("), [check_nonfinite_layer]),
}


_TMP_CHECKS = (check_reader, check_end_to_end, check_nonfinite_layer, check_lazy_reader, check_init_from_file,
               check_qwen_end_to_end)


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_is_caught(name, tmp_path):
    apply, checks = MUTANTS[name]
    mod = _load()
    mutated = apply(mod)
    if mutated is not None:
        mod = mutated
    red = []
    for chk in checks:
        try:
            ok = chk(mod, tmp_path) if chk in _TMP_CHECKS else chk(mod)
        except Exception:  # noqa: BLE001 -- a raise counts as red
            ok = False
        red.append(not ok)
    assert any(red), f"mutant '{name}' passed every check it is registered against"
