# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL's reducer (bench/frl/frl_reduce.py), self-tested on synthetic receipts before a real one exists
(FRL-PREREG.md, Stage 0 and the stop rules). Each case is one the registration names, with the verdict it names.

Part (a), a routes box: each router variant is a run of lane RFM's shape (R1, C1, R2, C2), built as RFM's own reducer
test builds one: R1's top-k set for token t at layer L is ``{(t + 7L + (E/k)j) mod E : j < k}``, and a flip swaps its
lowest id for the id one above it. The local flips of C1 at layers 1 to N-1 are spread over the layers, so P1's counts
``n_b`` and ``n_f`` are exactly what a case asks for. Part (b), a steps box: sixteen step receipts whose losses, step
times, peaks, top-2 sets and adapter hashes a case sets; two boxes make the lane's cross-card cases.

P1's interval edges are found here with this file's own exact arithmetic (``math.comb`` over 3^n), not the reducer's.
"""
import copy
import functools
import importlib.util
import json
import math
import struct
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FRL = REPO / "bench" / "frl"
_spec = importlib.util.spec_from_file_location("frl_reduce", FRL / "frl_reduce.py")
fr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fr)
_spec = importlib.util.spec_from_file_location("rfm_family", FRL / "routes" / "rfm_family.py")
rfm_family = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rfm_family)
_spec = importlib.util.spec_from_file_location("htg_family", FRL / "steps" / "htg_family.py")
htg_family = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(htg_family)

BF16, FP32 = "torch.bfloat16", "torch.float32"
OLMOE_TEXT = "RFM_FAMILY=olmoe\n"
MIXTRAL_TEXT = "RFM_FAMILY=mixtral\n"


# --------------------------------------------------------------------------- #
# part (a): the synthetic routes box
# --------------------------------------------------------------------------- #

def _shape(family):
    return fr.routes_shape(family, rfm_family if family else None)


@functools.lru_cache(maxsize=None)
def _ref_set(la, t, E, k):
    a = (t + 7 * la) % E
    return bytes(sorted((a + (E // k) * j) % E for j in range(k)))


@functools.lru_cache(maxsize=None)
def _flip_set(la, t, E, k):
    s = _ref_set(la, t, E, k)
    return bytes(sorted(set(s[1:]) | {(s[0] + 1) % E}))


@functools.lru_cache(maxsize=None)
def _layer_hex(la, flipped, E, k, T):
    flipped = set(flipped)
    return b"".join(_flip_set(la, t, E, k) if t in flipped else _ref_set(la, t, E, k) for t in range(T)).hex()


def _f32(vals):
    return struct.pack(f"<{len(vals)}f", *vals).hex()


def _evidence(S, variant, calls=3, exact=0):
    n, E = S["n_layers"], S["n_experts"]
    if variant == "bf16":
        return [{"layer": la, "rebound": False} for la in range(n)]
    return [{"layer": la, "rebound": True, "calls": calls, "logits": calls * S["tokens"] * E, "bf16_exact": exact,
             "logits_dtypes": [FP32], "weights_dtypes": [S["stock_weights"]], "copy_class": S["router"],
             "router_class": S["router"], "copy_weight_dtype": FP32, "copy_weight_requires_grad": False,
             "weight_bits_equal": True} for la in range(n)]


def _copies(part, family):
    stage, table, env = (("rfm_measure.py", "rfm_family.py", "rfm_family.env") if part == "a"
                         else ("htg_measure.py", "htg_family.py", "htg_family.env"))
    out = {stage: fr.COPY_SHA256[stage], table: fr.COPY_SHA256[table]}
    if family is not None:
        out[env] = fr.FAMILY_ENV_SHA256[(env, family)]
    return out


def _frl_block(S, variant, part="a"):
    return {"router": variant, "FRL_ROUTER": variant, "probe_dtype": S["stock_weights"],
            "switch": {"router": variant, "probe": {"weights_dtype": S["stock_weights"]},
                       "gradient_checkpointing_at_switch": False, "router_hooks_at_switch": 0},
            "tf32_at_start": dict(fr.TF32_OFF), "tf32_at_receipt": dict(fr.TF32_OFF), "evidence": _evidence(S, variant),
            "copies": _copies(part, S.get("family") if part == "a" else "mixtral")}


def _row(S, la, flipped, tag, variant, shadow=None):
    E, k, T = S["n_experts"], S["top_k"], S["tokens"]
    row = {"sets_hex": _layer_hex(la, tuple(sorted(flipped)), E, k, T),
           "logits_sha256": f"r1-L{la}" if not flipped else f"{tag}-L{la}", "logits_dtype": fr.LOGITS_DTYPE[variant],
           "delta": {"changed_share": 0.0, "max_abs": 0.0, "mean_abs": 0.0}}
    if variant == "bf16":
        row["shadow_sets_hex"] = _layer_hex(la, tuple(sorted(shadow if shadow is not None else flipped)), E, k, T)
    return row


def _proc(S, arm, draw, variant, passes, shadow=None):
    n = S["n_layers"]
    shadow = shadow or {}
    rows = {p: [_row(S, la, passes.get(p, {}).get(la, ()), f"{arm}{draw}{variant}-{p}", variant,
                     shadow.get(p, {}).get(la)) for la in range(n)] for p in fr.PASSES}
    rows["local0"][1]["logits_sha256"] = rows["full"][1]["logits_sha256"]
    dt = fr.ARM_DTYPE[arm]
    calls = {p: [{f"{dt}|{dt}": 2 * len(set(bytes.fromhex(r["sets_hex"])))} for r in rows[p]] for p in fr.PASSES}
    rec = {"schema": "rfm-proc/1", "stage": "route", "arm": arm, "draw": draw,
           "env": {"E4B_INFER_GEMV": "0", "E4B_REFERENCE_EXPERT_ORDER": None, "allow_tf32": False,
                   "float32_matmul_precision": "highest", "allow_tf32_at_receipt": False,
                   "float32_matmul_precision_at_receipt": "highest"},
           "reference_order_calls": 0,
           "model": {"n_layers": n, "n_experts": S["n_experts"], "top_k": S["top_k"], "snapshot": S["revision"]},
           "arm_binding": {"compute_dtypes": [dt] * n, "switched": n if arm == "C" else 0},
           "project_calls": calls, "injected": copy.deepcopy(S["injected"]),
           "fixture": {"ds_sha256": fr.DS_SHA256, "batch": S["batch"], "seq": fr.SEQ, "token_ids_sha256": "t" * 64},
           "r1_files": {"inputs_R1.pt": variant[0] * 64, "logits_R1.pt": variant[1] * 64},
           "passes": rows, "versions": {"torch": "x", "transformers": "5.18.0"}, "gpu": "a card",
           "frl": _frl_block(S, variant)}
    if S["block"] is not None:
        rec["family"] = copy.deepcopy(S["block"])
    return rec


def _margins(S, variant, ulps=1):
    T = S["tokens"]
    U = 2.0 ** -6                                      # one bf16 ulp at 2.0
    lk = [2.0] * T
    lk1 = [2.0 - ulps * U] * T
    if variant == "fp32":                              # an fp32 router's margins are not bf16 values
        lk1 = [x - 2.0 ** -20 for x in lk1]
    return [{"l8_hex": _f32(lk), "l9_hex": _f32(lk1), "p8_hex": _f32([0.2] * T),
             "p9_hex": _f32([0.2 - (t % 97 + 1) * 1e-5 for t in range(T)]),
             "s_margin_hex": _f32([((t * 7919) % T) / T for t in range(T)])} for _ in range(S["n_layers"])]


def _spread(total, n, offset=0):
    """``total`` local flips over layers 1 .. n-1, as tokens per layer."""
    layers = list(range(1, n))
    base, extra = divmod(total, len(layers))
    return {la: tuple(range(offset, offset + base + (1 if i < extra else 0))) for i, la in enumerate(layers)}


def _variant(S, variant, local_total, *, acc_extra=30, shadow_extra=0, shadow_only=0):
    n = S["n_layers"]
    local = _spread(local_total, n)
    acc = {la: tuple(local.get(la, ())) + tuple(range(1000, 1000 + acc_extra)) for la in range(2, n)}
    acc[1] = local.get(1, ())
    c_passes = {"full": acc, "local0": {la: v for la, v in local.items() if la % 2 == 1},
                "local1": {la: v for la, v in local.items() if la % 2 == 0}}
    shadow = None
    if variant == "bf16":                              # the shadow flips the first local flips and some of its own
        def sh(v, la):
            mine = tuple(v[:max(0, len(v) - shadow_extra)]) if shadow_extra else tuple(v)
            return mine + tuple(range(1500, 1500 + (shadow_only if la == 1 else 0)))
        shadow = {p: {la: sh(v, la) for la, v in c_passes[p].items()} for p in ("local0", "local1")}
        shadow["full"] = {la: v for la, v in acc.items()}
    r1 = _proc(S, "R", 1, variant, {})
    r1["margins"] = _margins(S, variant)
    c1 = _proc(S, "C", 1, variant, c_passes, shadow)
    c2 = _proc(S, "C", 1, variant, c_passes, shadow)
    c2["draw"] = 2
    return {"R1": r1, "R2": _proc(S, "R", 2, variant, {}), "C1": c1, "C2": c2}


@functools.lru_cache(maxsize=None)
def _box_json(family, n_b, n_f, shadow_extra=0, shadow_only=0):
    S = _shape(family)
    procs = {}
    for v, variant, total in (("b", "bf16", n_b), ("f", "fp32", n_f)):
        run = _variant(S, variant, total, shadow_extra=shadow_extra, shadow_only=shadow_only)
        for name, rec in run.items():
            procs[f"{name[0]}{name[1]}{v}"] = rec
    return json.dumps(procs)


def box(family="olmoe", n_b=600, n_f=100, **kw):
    """A routes box as dicts {(arm, draw, variant tag): receipt}; a fresh copy every call."""
    raw = json.loads(_box_json(family, n_b, n_f, *(kw.get(x, 0) for x in ("shadow_extra", "shadow_only"))))
    return {(k[0], int(k[1]), k[2]): v for k, v in raw.items()}


def text(family):
    return None if family is None else f"RFM_FAMILY={family}\n"


def reduce_box(procs, family="olmoe"):
    return fr.reduce_routes(procs, text(family))


# --------------------------------------------------------------------------- #
# P1's interval, by this file's own exact arithmetic
# --------------------------------------------------------------------------- #

def _exact_tails(x, n):
    """P(X <= x) and P(X >= x) for X ~ Bin(n, 1/3), as Fractions, straight from the definition."""
    total = 3 ** n
    return (Fraction(sum(math.comb(n, k) * 2 ** (n - k) for k in range(x + 1)), total),
            Fraction(sum(math.comb(n, k) * 2 ** (n - k) for k in range(x, n + 1)), total))


def _first(pred, lo, hi):
    """The smallest x in [lo, hi] with pred(x), pred monotone (False then True)."""
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _held_edge(n_b):
    """The largest n_f with the exact interval's upper bound of r below 0.5 (P(X <= n_f) < 0.025), for this n_b."""
    return _first(lambda x: not _exact_tails(x, x + n_b)[0] < Fraction(1, 40), 0, n_b) - 1


def _falsified_edge(n_b):
    """The smallest n_f with the exact interval's lower bound of r above 0.5 (P(X >= n_f) < 0.025)."""
    return _first(lambda x: _exact_tails(x, x + n_b)[1] < Fraction(1, 40), n_b // 2, 2 * n_b)


def test_the_reducer_uses_the_standard_library_only():
    import ast
    tree = ast.parse((FRL / "frl_reduce.py").read_text())
    names = {a.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for a in node.names}
    names |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert names <= {"importlib", "json", "math", "re", "struct", "sys", "fractions", "pathlib"}, names


@pytest.mark.parametrize("n_b", [200, 300, 1000])
def test_p1_interval_edges_held(n_b):
    x = _held_edge(n_b)
    v, nums = fr.p1(x, n_b)
    assert v == "HELD" and nums["r_interval"][1] < 0.5, nums
    v2, nums2 = fr.p1(x + 1, n_b)
    assert v2 == "UNTESTED" and nums2["r_interval"][1] > 0.5, nums2
    assert nums2["ratio"] < 0.5, "the point ratio would read HELD here: only the interval keeps it UNTESTED"


@pytest.mark.parametrize("n_b", [200, 300, 1000])
def test_p1_interval_edges_falsified(n_b):
    x = _falsified_edge(n_b)
    v, nums = fr.p1(x, n_b)
    assert v == "FALSIFIED" and nums["r_interval"][0] > 0.5, nums
    v2, nums2 = fr.p1(x - 1, n_b)
    assert v2 == "UNTESTED" and nums2["r_interval"][0] < 0.5 and nums2["ratio"] > 0.5, nums2


def test_p1_the_interval_is_clopper_pearsons():
    """At the reported bounds the binomial tails are 0.025 each (checked with exact sums at the bound)."""
    for x, n in ((0, 50), (7, 50), (25, 50), (50, 50), (120, 400)):
        lo, hi = fr.clopper_pearson(x, n)
        if x > 0:
            tail = sum(math.comb(n, k) * lo ** k * (1 - lo) ** (n - k) for k in range(x, n + 1))
            assert abs(tail - 0.025) < 1e-9, (x, n, tail)
        else:
            assert lo == 0.0
        if x < n:
            tail = sum(math.comb(n, k) * hi ** k * (1 - hi) ** (n - k) for k in range(0, x + 1))
            assert abs(tail - 0.025) < 1e-9, (x, n, tail)
        else:
            assert hi == 1.0


def test_p1_floor_and_extremes():
    assert fr.p1(0, 199)[0] == "UNTESTED", "below RFM's floor of 200 bf16 local flips"
    assert fr.p1(0, 200)[0] == "HELD"
    assert fr.p1(400, 200)[0] == "FALSIFIED"
    v, nums = fr.p1(1000, 200)
    assert v == "FALSIFIED" and nums["r_interval"][1] > 1, "an increase is noise, and FALSIFIED reads it"


# --------------------------------------------------------------------------- #
# part (a): the verdict cases
# --------------------------------------------------------------------------- #

def test_a_clean_box_reads_p1_held_and_reports_p2_and_p3():
    doc = reduce_box(box())
    assert doc["run_void"] == [], doc["run_void"]
    assert doc["verdicts"] == {"P1": "HELD", "P2": "REPORTED", "P3": "REPORTED"}
    assert doc["numbers"]["P1"]["n_b"] == 600 and doc["numbers"]["P1"]["n_f"] == 100
    p2 = doc["numbers"]["P2"]
    assert p2["bf16"]["pooled_1_to_last"] == 600 + 30 * 14 and p2["fp32"]["pooled_1_to_last"] == 100 + 30 * 14
    p3 = doc["tables"]["P3"]
    assert p3["paired"]["pooled"] == {"both": 600, "bf16_only": 0, "fp32_only": 0}
    assert sum(p3["margins"]["fp32"]["local_by_layer"][1:]) == 100
    assert sum(sum(r.values()) for r in p3["margins"]["fp32"]["local_by_ulp_bin"]) == 100
    assert p3["ties"]["bf16"]["share"] == 0 and doc["licence"][0].startswith("On allenai/OLMoE-1B-7B-0924-Instruct and ")
    assert doc["family"] == "olmoe" and doc["tables"]["decile_n"] == 205


def test_p1_falsified_when_fp32_keeps_most_local_flips():
    doc = reduce_box(box(n_b=600, n_f=600))
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["numbers"]["P1"]["r_interval"][0] > 0.5


def test_p1_untested_where_the_point_ratio_is_under_the_bar_but_the_interval_is_not():
    doc = reduce_box(box(n_b=300, n_f=140))
    assert doc["verdicts"]["P1"] == "UNTESTED" and doc["numbers"]["P1"]["ratio"] < 0.5
    assert doc["numbers"]["P1"]["r_interval"][0] < 0.5 < doc["numbers"]["P1"]["r_interval"][1]


def test_p1_untested_below_rfms_floor():
    doc = reduce_box(box(n_b=199, n_f=0))
    assert doc["verdicts"]["P1"] == "UNTESTED" and doc["numbers"]["P1"]["n_b"] == 199
    assert reduce_box(box(n_b=200, n_f=0))["verdicts"]["P1"] == "HELD"


@pytest.mark.parametrize("v", "bf")
def test_c2_not_repeating_c1_makes_p1_untested_not_void(v):
    procs = box()
    row = procs[("C", 2, v)]["passes"]["local0"][3]
    row["logits_sha256"] = "moved"
    doc = reduce_box(procs)
    assert doc["verdicts"]["P1"] == "UNTESTED" and doc["numbers"]["P1"] == {"why": "C2 does not repeat C1"}
    assert doc["variants"][fr.VARIANT[v]]["status"] == "C_NOT_REPEATING"
    assert doc["verdicts"]["P2"] == "REPORTED"


@pytest.mark.parametrize("v", "bf")
@pytest.mark.parametrize("what", ["sets", "logit bytes"])
def test_r2_not_repeating_r1_makes_p1_void(v, what):
    procs = box()
    row = procs[("R", 2, v)]["passes"]["full"][5]
    if what == "sets":
        row["sets_hex"] = _layer_hex(5, (17,), 64, 8, 2048)
        dt = fr.ARM_DTYPE["R"]
        procs[("R", 2, v)]["project_calls"]["full"][5] = {f"{dt}|{dt}": 2 * len(set(bytes.fromhex(row["sets_hex"])))}
    else:
        row["logits_sha256"] = "moved"
    doc = reduce_box(procs)
    assert doc["verdicts"]["P1"] == "VOID", doc["run_void"]
    assert any("R2 does not repeat R1" in w for w in doc["run_void"])


@pytest.mark.parametrize("who", [("R", 1), ("R", 2), ("C", 1), ("C", 2)])
@pytest.mark.parametrize("v", "bf")
def test_a_missing_receipt_voids_p1(who, v):
    procs = box()
    del procs[(who[0], who[1], v)]
    doc = reduce_box(procs)
    assert doc["verdicts"]["P1"] == "VOID"
    assert any("missing" in w for w in doc["run_void"])


def test_logits_must_be_fp32_under_fp32_and_bf16_under_bf16():
    procs = box()
    procs[("C", 1, "f")]["passes"]["full"][2]["logits_dtype"] = BF16
    doc = reduce_box(procs)
    assert doc["verdicts"]["P1"] == "VOID" and any("not fp32" in w for w in doc["run_void"])
    procs = box()
    procs[("R", 2, "b")]["passes"]["local1"][4]["logits_dtype"] = FP32
    doc = reduce_box(procs)
    assert doc["verdicts"]["P1"] == "VOID" and any("not bf16" in w for w in doc["run_void"])


def test_the_bf16_value_check_on_the_margins_applies_under_bf16_only():
    procs = box()
    assert not fr.is_bf16(struct.unpack("<f", bytes.fromhex(procs[("R", 1, "f")]["margins"][0]["l9_hex"][:8]))[0])
    assert reduce_box(procs)["run_void"] == [], "fp32 margins that are not bf16 values bind under fp32"
    procs[("R", 1, "b")]["margins"] = copy.deepcopy(procs[("R", 1, "f")]["margins"])
    doc = reduce_box(procs)
    assert doc["verdicts"]["P1"] == "VOID" and any("not a bf16 value" in w for w in doc["run_void"])


@pytest.mark.parametrize("bad", ["share", "calls", "weights", "bits", "rebound", "class", "probe", "tf32", "order"])
def test_the_switch_did_not_take_voids_the_fp32_variant(bad):
    procs = box()
    rec = procs[("C", 1, "f")]
    e = rec["frl"]["evidence"][3]
    if bad == "share":
        e["bf16_exact"] = -(-e["logits"] // 100)                        # 1% or just over: the bar is fewer than 1%
    elif bad == "calls":
        e["calls"] = 2
    elif bad == "weights":
        e["weights_dtypes"] = [FP32]                                    # OLMoE hands on bf16: weights left fp32
    elif bad == "bits":
        e["weight_bits_equal"] = False
    elif bad == "rebound":
        e["rebound"] = False
    elif bad == "class":
        e["copy_class"] = "a.module:AnotherRouter"
    elif bad == "probe":
        rec["frl"]["probe_dtype"] = FP32
    elif bad == "tf32":
        rec["frl"]["tf32_at_receipt"] = {"allow_tf32": True, "float32_matmul_precision": "high"}
    else:
        rec["frl"]["switch"]["gradient_checkpointing_at_switch"] = True
    doc = reduce_box(procs)
    assert doc["verdicts"]["P1"] == "VOID" and doc["variants"]["fp32"]["status"] == "VOID", doc["run_void"]
    assert doc["variants"]["bf16"]["status"] == "BINDS"
    assert any(w.startswith("C1f: ") for w in doc["run_void"]), doc["run_void"]


@pytest.mark.parametrize("which", ["rfm_measure.py", "rfm_family.py", "rfm_family.env", "missing"])
def test_a_process_that_ran_another_copy_does_not_bind(which):
    """FRL-PREREG.md's binding checks: the copied files' sha256 equal the registered ones."""
    procs = box()
    copies = procs[("R", 2, "b")]["frl"]["copies"]
    if which == "missing":
        del copies["rfm_family.env"]
    else:
        copies[which] = "0" * 64
    doc = reduce_box(procs)
    assert doc["verdicts"]["P1"] == "VOID" and any("not the registered ones" in w for w in doc["run_void"])
    steps = steps_box()
    steps[("T", "b", 2711, 1)]["frl"]["copies"]["htg_measure.py"] = "0" * 64
    assert fr.reduce_steps(steps, STEP_TEXT)["verdicts"]["P5"] == "VOID"


def test_the_reducer_pins_the_copies_sources_md_lists():
    text = (FRL / "SOURCES.md").read_text()
    for name, sha in fr.COPY_SHA256.items():
        assert f"/{name}` |" in text and f"`{sha}`" in text, name
    for (env, family), sha in fr.FAMILY_ENV_SHA256.items():
        assert f"/family-{family}/{env}` |" in text and f"`{sha}`" in text, (env, family)


def test_a_share_just_under_one_percent_binds():
    procs = box()
    e = procs[("C", 1, "f")]["frl"]["evidence"][3]
    e["bf16_exact"] = -(-e["logits"] // 100) - 1
    assert reduce_box(procs)["run_void"] == []


def test_under_bf16_no_router_is_rebound():
    procs = box()
    procs[("R", 2, "b")]["frl"]["evidence"][0]["rebound"] = True
    doc = reduce_box(procs)
    assert doc["verdicts"]["P1"] == "VOID" and any("rebound" in w for w in doc["run_void"])


def test_the_mixtral_weights_are_fp32_and_its_token_count_is_its_own():
    S = _shape("mixtral")
    assert (S["tokens"], S["decile_n"], S["batch"], S["stock_weights"]) == (4096, 410, 16, FP32)
    procs = box("mixtral", n_b=400, n_f=40)
    doc = reduce_box(procs, "mixtral")
    assert doc["run_void"] == [] and doc["verdicts"]["P1"] == "HELD" and doc["tables"]["decile_n"] == 410
    procs = box("mixtral", n_b=400, n_f=40)
    for rec in procs.values():
        rec["fixture"]["batch"] = 8                                 # RFM's 8 x 256: not this lane's Mixtral fixture
    assert reduce_box(procs, "mixtral")["verdicts"]["P1"] == "VOID"
    procs = box("mixtral", n_b=400, n_f=40)
    for e in procs[("C", 1, "f")]["frl"]["evidence"]:
        e["weights_dtypes"] = [BF16]                                 # Mixtral's stock router leaves them fp32
    assert reduce_box(procs, "mixtral")["verdicts"]["P1"] == "VOID"


def test_qwen3_without_a_family_file_reads_the_registrations_model():
    doc = reduce_box(box(None, n_b=300, n_f=30), None)
    assert doc["run_void"] == [] and doc["family"] is None and doc["verdicts"]["P1"] == "HELD"
    assert doc["model"] == "Qwen/Qwen3-30B-A3B"
    assert reduce_box(box(None, n_b=300, n_f=30), "olmoe")["verdicts"]["P1"] == "VOID"


@pytest.mark.parametrize("staged", ["RFM_FAMILY=gptoss\n", "RFM_FAMILY=olmoe\r\n", ""])
def test_a_family_file_the_table_refuses_voids_everything(staged):
    doc = fr.reduce_routes(box(), staged)
    assert set(doc["verdicts"].values()) == {"VOID"} and "refused" in doc["run_void"][0]


@pytest.mark.parametrize("what", ["tokens", "versions"])
def test_the_token_ids_and_versions_are_one_across_all_eight_processes(what):
    procs = box()
    if what == "tokens":
        procs[("R", 1, "f")]["fixture"]["token_ids_sha256"] = "u" * 64
    else:
        procs[("R", 1, "f")]["versions"] = {"torch": "y"}
    doc = reduce_box(procs)
    assert doc["verdicts"]["P1"] == "VOID" and doc["variants"]["fp32"]["status"] == "VOID"
    assert doc["variants"]["bf16"]["status"] == "BINDS"


def test_a_wrong_dataset_and_tf32_on_and_gemv_void():
    for edit in (lambda r: r["fixture"].update(ds_sha256="0" * 64), lambda r: r["env"].update(allow_tf32=True),
                 lambda r: r["env"].update(E4B_INFER_GEMV="1")):
        procs = box()
        edit(procs[("C", 2, "b")])
        assert reduce_box(procs)["verdicts"]["P1"] == "VOID"


def test_p3s_paired_diagnostic_counts_both_bf16_only_and_fp32_only():
    procs = box(n_b=600, n_f=100, shadow_extra=1, shadow_only=3)
    doc = reduce_box(procs)
    paired = doc["tables"]["P3"]["paired"]["pooled"]
    # each local layer's last bf16 flip is not the shadow's, and layer 1's shadow flips three tokens of its own
    assert paired == {"both": 600 - 15, "bf16_only": 15, "fp32_only": 3}, paired
    assert doc["verdicts"]["P3"] == "REPORTED"


def test_p3_without_shadow_sets_is_void_and_p1_still_reads():
    procs = box()
    for rec in (procs[("R", 1, "b")], procs[("C", 1, "b")]):
        for p in fr.PASSES:
            for row in rec["passes"][p]:
                row.pop("shadow_sets_hex")
    doc = reduce_box(procs)
    assert doc["verdicts"] == {"P1": "HELD", "P2": "REPORTED", "P3": "VOID"}


def test_a_tie_is_a_margin_of_exactly_zero():
    procs = box()
    procs[("R", 1, "f")]["margins"] = _margins(_shape("olmoe"), "fp32", ulps=0)
    for row in procs[("R", 1, "f")]["margins"]:                     # the fp32 offset keeps l(k+1) below l(k): reset it
        row["l9_hex"] = row["l8_hex"]
    doc = reduce_box(procs)
    assert doc["tables"]["P3"]["ties"]["fp32"]["share"] == 1.0 and doc["tables"]["P3"]["ties"]["bf16"]["share"] == 0


# --------------------------------------------------------------------------- #
# part (b): the synthetic steps box
# --------------------------------------------------------------------------- #

MIX = htg_family.FAMILIES["mixtral"]
NMOD, K2, TOK = MIX["layers"], MIX["top_k"], fr.STEP_BATCH * fr.STEP_SEQ
STEP_TEXT = "HTG_FAMILY=mixtral\n"


@functools.lru_cache(maxsize=None)
def _sets_hex(shift):
    """One step's top-2 sets for every layer: token t picks {t % 8, (t + 1 + shift) % 8} sorted."""
    out = []
    for la in range(NMOD):
        b = bytearray()
        for t in range(TOK):
            a, c = (t + la) % 8, (t + la + 1 + (shift if t < 64 else 0)) % 8
            if a == c:
                c = (c + 1) % 8
            b += bytes(sorted((a, c)))
        out.append(b.hex())
    return tuple(out)


def _hashes(seed):
    return [[f"model.layers.{la}.mlp.experts.{t}", f"{seed:08d}{la:04d}{i}".ljust(64, "a")]
            for la in range(NMOD) for i, t in enumerate(("gate_up_lora_A", "gate_up_lora_B", "down_lora_A",
                                                         "down_lora_B"))]


def _step_rec(arm, v, seed, draw, losses, *, step_s=1.0, peak=20 * 2 ** 30, shift=0, card="L40S"):
    variant, flag = fr.VARIANT[v], dict(fr.STEP_ARMS)[arm]
    S = {"n_layers": NMOD, "n_experts": MIX["experts"], "tokens": TOK, "stock_weights": FP32,
         "router": "transformers.models.mixtral.modeling_mixtral:MixtralTopKRouter"}
    frl = _frl_block(S, variant, part="b")
    calls = 18
    frl["evidence"] = _evidence(S, variant, calls=calls)
    frl.update(seed=seed, token_ids_sha256=f"ids-{seed}", adapter_sha256=_hashes(seed), gate_calls=[calls] * NMOD,
               gate_logits_dtypes=[[fr.LOGITS_DTYPE[variant]]] * NMOD, top_k_sets=[list(_sets_hex(shift))] * fr.N_STEPS,
               env={"CUBLAS_WORKSPACE_CONFIG": None, "E4B_TRAIN_DETERMINISTIC": None, "E4B_HYBRID_TRAIN_GATHER": flag})
    times = [step_s] * fr.N_STEPS if isinstance(step_s, float) else list(step_s)
    return {"schema": "htg-proc/1", "stage": "step", "arm": arm, "placement": "A", "flag_at_enable": flag,
            "enable_count": NMOD, "n_layers": NMOD, "manifest_sha256": "m" * 64,
            "counters": [[9, 9 if arm == "T" else 0]] * NMOD, "stats_gather": [flag],
            "versions": {"torch": "x", "transformers": "5.18.0"}, "gpu": card,
            "fixture": {"batch": fr.STEP_BATCH, "seq": fr.STEP_SEQ, "seed": seed},
            "family": htg_family.expected_block("mixtral"), "draw": draw, "losses": list(losses), "step_s": times,
            "peak_allocated_bytes": peak, "median_step_s": step_s if isinstance(step_s, float) else None,
            "gradient_checkpointing": "gradient_checkpointing_enable() with no arguments", "frl": frl}


BASE = [10.0 - 0.25 * i for i in range(fr.N_STEPS)]       # every value a binary fraction: the gaps below are exact


def _losses(gap, at=7):
    return [x + (gap if i == at else 0.0) for i, x in enumerate(BASE)]


def steps_box(g_b=(0.0625, 0.0625, 0.0625), g_f=(0.0, 0.0, 0.0), card="L40S", repeat_gap=None, shift=None,
              offsets=None):
    """A steps box: per seed, R's losses are BASE (plus the card offset), T's add g at the last step; the repeat
    draws repeat their first draws exactly unless ``repeat_gap`` says otherwise."""
    procs = {}
    offsets = offsets or {}
    for i, s in enumerate(fr.STEP_SEEDS):
        for v, gaps in (("b", g_b), ("f", g_f)):
            off = offsets.get((v, s), 0.0)                     # the card's offset, at every step and in both arms
            procs[("R", v, s, 1)] = _step_rec("R", v, s, 1, [x + off for x in BASE], card=card)
            procs[("T", v, s, 1)] = _step_rec("T", v, s, 1, [x + off for x in _losses(gaps[i])], card=card,
                                              shift=(shift or {}).get((v, s), 0))
    for arm in "RT":
        for v in "bf":
            first = procs[(arm, v, fr.REPEAT_SEED, 1)]["losses"]
            rg = (repeat_gap or {}).get((arm, v), 0.0)
            procs[(arm, v, fr.REPEAT_SEED, 2)] = _step_rec(arm, v, fr.REPEAT_SEED, 2,
                                                           [x + (rg if j == 3 else 0.0) for j, x in enumerate(first)],
                                                           card=card)
    return procs


def test_the_steps_constants_are_the_registrations():
    assert fr.STEP_SEEDS == (1689, 2711, 3733) and fr.REPEAT_SEED == 1689 and fr.N_STEPS == 8
    assert (fr.P5_BAR, fr.P5_GATE, fr.P6_BAR, fr.P6_GATE, fr.P6_MIN_SEEDS) == (0.01, 0.03, 0.05, 0.15, 2)
    assert (fr.P7_SPEED, fr.P7_MEMORY, fr.REPEAT_BAR) == (1.10, 256 * 2 ** 20, 0.01)
    assert len(fr.STEP_PROCS) == 16 and fr.STEP_PROCS[:4] == [("R", "b", 1689, 1), ("T", "b", 1689, 1),
                                                               ("R", "f", 1689, 1), ("T", "f", 1689, 1)]


def test_a_clean_steps_box_reads_p5_and_p7_held():
    doc = fr.reduce_steps(steps_box(), STEP_TEXT)
    assert doc["run_void"] == [], doc["run_void"][:5]
    assert doc["verdicts"] == {"P5": "HELD", "P7": "HELD", "P8": "REPORTED"}
    assert doc["numbers"]["P5"]["G_b"] == 0.0625 and doc["numbers"]["P5"]["G_f"] == 0.0
    assert doc["numbers"]["P8"]["t_vs_r"]["bf16_1689"] == [0] * fr.N_STEPS and len(doc["numbers"]["P8"]["losses"]) == 16


def test_p5_untested_below_its_gate_and_tested_at_it():
    below = fr.reduce_steps(steps_box(g_b=(0.0299, 0.0299, 0.0299)), STEP_TEXT)
    assert below["verdicts"]["P5"] == "UNTESTED" and below["numbers"]["P5"]["tested"] is False
    at = fr.reduce_steps(steps_box(g_b=(0.03125, 0.03125, 0.03125)), STEP_TEXT)
    assert at["verdicts"]["P5"] == "HELD" and at["numbers"]["P5"]["tested"] is True


def test_p5_gate_is_read_on_the_median_over_the_seeds():
    doc = fr.reduce_steps(steps_box(g_b=(0.0, 0.0625, 0.5)), STEP_TEXT)
    assert doc["numbers"]["P5"]["G_b"] == 0.0625 and doc["verdicts"]["P5"] == "HELD"
    doc = fr.reduce_steps(steps_box(g_b=(0.0, 0.0, 0.5)), STEP_TEXT)
    assert doc["numbers"]["P5"]["G_b"] == 0.0 and doc["verdicts"]["P5"] == "UNTESTED"


def test_p5_held_at_the_bar_and_falsified_above_it():
    procs = steps_box()
    for i, s in enumerate(fr.STEP_SEEDS):           # G_f exactly 0.01: T's loss is R's + 0.01 from a loss of zero
        procs[("R", "f", s, 1)]["losses"] = [0.0] * fr.N_STEPS
        procs[("T", "f", s, 1)]["losses"] = [0.0] * 7 + [0.01]
    for arm in "RT":
        procs[(arm, "f", fr.REPEAT_SEED, 2)]["losses"] = list(procs[(arm, "f", fr.REPEAT_SEED, 1)]["losses"])
    doc = fr.reduce_steps(procs, STEP_TEXT)
    assert doc["numbers"]["P5"]["G_f"] == 0.01 and doc["verdicts"]["P5"] == "HELD"
    doc = fr.reduce_steps(steps_box(g_f=(0.0, 0.015625, 0.015625)), STEP_TEXT)
    assert doc["numbers"]["P5"]["G_f"] == 0.015625 and doc["verdicts"]["P5"] == "FALSIFIED"


@pytest.mark.parametrize("arm,v", [("R", "b"), ("T", "b"), ("R", "f"), ("T", "f")])
def test_p5_untested_when_an_arm_does_not_repeat(arm, v):
    doc = fr.reduce_steps(steps_box(repeat_gap={(arm, v): 0.015625}), STEP_TEXT)
    assert doc["verdicts"]["P5"] == "UNTESTED" and doc["numbers"]["repeat"][f"{arm}{v}"] == "DOES_NOT_REPEAT"
    assert doc["verdicts"]["P7"] == "HELD", "a draw that does not repeat still binds"
    ok = fr.reduce_steps(steps_box(repeat_gap={(arm, v): 0.0078125}), STEP_TEXT)
    assert ok["verdicts"]["P5"] == "HELD", "within 0.01 is a repeat"


@pytest.mark.parametrize("key", [("T", "f", 2711, 1), ("R", "b", 1689, 2)])
def test_a_missing_step_voids_p5_and_p7(key):
    procs = steps_box()
    del procs[key]
    doc = fr.reduce_steps(procs, STEP_TEXT)
    assert doc["verdicts"]["P5"] == "VOID" and doc["verdicts"]["P7"] == "VOID"


def test_adapter_hashes_that_differ_within_a_box_void_that_seeds_processes():
    procs = steps_box()
    procs[("T", "f", 2711, 1)]["frl"]["adapter_sha256"][5][1] = "b" * 64
    doc = fr.reduce_steps(procs, STEP_TEXT)
    assert doc["verdicts"]["P5"] == "VOID" and doc["verdicts"]["P7"] == "VOID"
    assert doc["seeds"]["2711"]["adapter_sha256"] is None and doc["seeds"]["1689"]["adapter_sha256"] is not None
    assert not any(ok for name, ok in doc["binds"].items() if "_2711_" in name)


@pytest.mark.parametrize("bad", ["gate dtype", "calls", "deterministic", "seed", "gather", "losses", "hashes", "sets"])
def test_a_step_that_does_not_bind(bad):
    procs = steps_box()
    rec = procs[("R", "f", 3733, 1)]
    if bad == "gate dtype":
        rec["frl"]["gate_logits_dtypes"][4] = [BF16]
    elif bad == "calls":
        rec["frl"]["evidence"][4]["calls"] = 17                     # the copy missed a call the hook saw
    elif bad == "deterministic":
        rec["frl"]["env"]["E4B_TRAIN_DETERMINISTIC"] = "1"
    elif bad == "seed":
        rec["fixture"]["seed"] = 1689
    elif bad == "gather":
        rec["stats_gather"] = ["tokens"]
    elif bad == "losses":
        rec["losses"][2] = float("nan")
    elif bad == "hashes":
        rec["frl"]["adapter_sha256"] = rec["frl"]["adapter_sha256"][:-1]
    else:
        rec["frl"]["top_k_sets"] = rec["frl"]["top_k_sets"][:7]
    doc = fr.reduce_steps(procs, STEP_TEXT)
    assert doc["verdicts"]["P5"] == "VOID" and doc["verdicts"]["P7"] == "VOID", doc["run_void"]
    assert doc["binds"]["Rf_3733_1"] is False


@pytest.mark.parametrize("ratio,held", [(1.10, True), (1.1015625, False)])
def test_p7_speed_bar(ratio, held):
    procs = steps_box()
    for key, rec in procs.items():
        if key[1] == "f":
            rec["step_s"] = [ratio] * fr.N_STEPS
    doc = fr.reduce_steps(procs, STEP_TEXT)
    assert doc["verdicts"]["P7"] == ("HELD" if held else "FALSIFIED"), doc["numbers"]["P7"]


@pytest.mark.parametrize("over,held", [(256 * 2 ** 20, True), (256 * 2 ** 20 + 1, False)])
def test_p7_memory_bar(over, held):
    procs = steps_box()
    procs[("T", "f", 2711, 1)]["peak_allocated_bytes"] += over
    doc = fr.reduce_steps(procs, STEP_TEXT)
    assert doc["verdicts"]["P7"] == ("HELD" if held else "FALSIFIED")
    assert doc["numbers"]["P7"]["T"]["memory_holds"] is held and doc["numbers"]["P7"]["R"]["memory_holds"] is True


def test_p7_reads_the_median_of_every_step_time_over_seeds_and_draws():
    procs = steps_box()
    for key, rec in procs.items():                   # fp32's slow steps are a minority of its 32: the median holds
        if key[1] == "f":
            rec["step_s"] = [1.0] * 4 + [5.0] * 4 if key[2] == 1689 else [1.0] * 8
    doc = fr.reduce_steps(procs, STEP_TEXT)
    assert doc["numbers"]["P7"]["R"]["median_step_s_fp32"] == 1.0 and doc["verdicts"]["P7"] == "HELD"


def test_p8_counts_the_decisions_whose_top2_set_differs():
    doc = fr.reduce_steps(steps_box(shift={("f", 2711): 3}), STEP_TEXT)
    counts = doc["numbers"]["P8"]["t_vs_r"]
    assert counts["fp32_2711"] == [counts["fp32_2711"][0]] * fr.N_STEPS and counts["fp32_2711"][0] > 0
    assert counts["bf16_2711"] == [0] * fr.N_STEPS


@pytest.mark.parametrize("staged", [None, "HTG_FAMILY=olmoe\n", "HTG_FAMILY=gptoss\n"])
def test_a_steps_box_that_is_not_mixtral_voids_everything(staged):
    doc = fr.reduce_steps(steps_box(), staged)
    assert set(doc["verdicts"].values()) == {"VOID"} and doc["run_void"]


# --------------------------------------------------------------------------- #
# the lane: P6, P8 across the cards, P4, and the answers
# --------------------------------------------------------------------------- #

def _write(tmp, name, procs, staged, kind):
    d = tmp / name
    (d / "receipts").mkdir(parents=True)
    for key, rec in procs.items():
        tag = f"route_{key[0]}_{key[1]}_{key[2]}" if kind == "routes" else f"step_{key[0]}_{key[1]}_{key[2]}_{key[3]}"
        (d / "receipts" / f"{tag}.json").write_text(json.dumps(rec))
    if staged is not None:
        (d / ("rfm_family.env" if kind == "routes" else "htg_family.env")).write_text(staged)
    return d


def _lane(tmp, l40s, h100, routes=None):
    boxes = {"frl-step-mixtral-l40s-1": _write(tmp, "l40s", l40s, STEP_TEXT, "steps"),
             "frl-step-mixtral-h100nvl-1": _write(tmp, "h100", h100, STEP_TEXT, "steps")}
    for name, (procs, fam) in (routes or {}).items():
        boxes[name] = _write(tmp, name, procs, text(fam), "routes")
    return fr.reduce_lane(boxes)


def _cards(c_b, c_f):
    """Two steps boxes whose R and T losses differ across the cards by c_b (bf16) and c_f (fp32) per seed."""
    l40s = steps_box(card="L40S")
    h100 = steps_box(card="H100 NVL", offsets={(v, s): (c_b if v == "b" else c_f)[i] for v in "bf"
                                               for i, s in enumerate(fr.STEP_SEEDS)})
    return l40s, h100


def test_p6_held_when_both_arms_are_tested_and_shrink(tmp_path):
    doc = _lane(tmp_path, *_cards((0.25, 0.25, 0.25), (0.03125, 0.03125, 0.03125)))
    assert doc["P6"]["verdict"] == "HELD", doc["P6"]
    assert doc["P6"]["numbers"]["matching_seeds"] == [1689, 2711, 3733]
    assert {a: c["verdict"] for a, c in doc["P6"]["numbers"]["arms"].items()} == {"R": "HELD", "T": "HELD"}
    assert doc["answers"]["b"] == "HELD" and doc["answers"]["cost"] == {n: "HELD" for n in fr.STEP_BOXES}


def test_p6_tested_floor(tmp_path):
    doc = _lane(tmp_path, *_cards((0.140625, 0.140625, 0.140625), (0.0, 0.0, 0.0)))
    assert doc["P6"]["verdict"] == "UNTESTED" and doc["answers"]["b"] == "UNTESTED"
    doc = _lane(tmp_path / "at", *_cards((0.15625, 0.15625, 0.15625), (0.0, 0.0, 0.0)))
    assert doc["P6"]["verdict"] == "HELD"


def test_p6_falsified_when_a_tested_arm_does_not_shrink_under_the_bar(tmp_path):
    doc = _lane(tmp_path, *_cards((0.25, 0.25, 0.25), (0.0625, 0.0625, 0.0625)))
    assert doc["P6"]["verdict"] == "FALSIFIED" and doc["answers"]["b"] == "FALSIFIED"


def test_p6_binds_only_seeds_whose_adapter_hashes_match_across_the_boxes(tmp_path):
    """Seed 3733's hashes differ across the boxes: it binds nothing in P6. With it the median would be 0.0625 (FALSIFIED);
    without it, the median of the two that match is 0.046875 (HELD)."""
    l40s, h100 = _cards((0.25, 0.25, 0.25), (0.03125, 0.0625, 0.0625))
    for key, rec in h100.items():
        if key[2] == 3733:
            rec["frl"]["adapter_sha256"][0][1] = "c" * 64
    doc = _lane(tmp_path, l40s, h100)
    assert doc["P6"]["numbers"]["matching_seeds"] == [1689, 2711]
    assert doc["P6"]["numbers"]["arms"]["R"]["C"]["fp32"]["median"] == 0.046875
    assert doc["P6"]["verdict"] == "HELD"
    assert all(not k.endswith("_3733") for k in doc["P8_cross_card"]["counts"])


def test_p6_needs_two_matching_seeds(tmp_path):
    l40s, h100 = _cards((0.25, 0.25, 0.25), (0.0, 0.0, 0.0))
    for key, rec in h100.items():
        if key[2] in (2711, 3733):
            rec["frl"]["adapter_sha256"][0][1] = "c" * 64
    doc = _lane(tmp_path, l40s, h100)
    assert doc["P6"]["numbers"]["matching_seeds"] == [1689] and doc["P6"]["verdict"] == "UNTESTED"


def test_p6_an_arm_that_does_not_repeat_on_one_box_is_not_tested(tmp_path):
    l40s, h100 = _cards((0.25, 0.25, 0.25), (0.0625, 0.0, 0.0))
    h100 = steps_box(card="H100 NVL", repeat_gap={("T", "f"): 0.015625},
                     offsets={(v, s): ((0.25, 0.25, 0.25) if v == "b" else (0.0625, 0.0, 0.0))[i]
                              for v in "bf" for i, s in enumerate(fr.STEP_SEEDS)})
    doc = _lane(tmp_path, l40s, h100)
    arms = doc["P6"]["numbers"]["arms"]
    assert arms["T"]["tested"] is False and arms["T"]["verdict"] == "UNTESTED" and arms["R"]["verdict"] == "HELD"
    assert doc["P6"]["verdict"] == "HELD"


def test_p8_counts_the_decisions_that_differ_across_the_cards(tmp_path):
    l40s, h100 = _cards((0.25, 0.25, 0.25), (0.0, 0.0, 0.0))
    h100[("R", "b", 2711, 1)]["frl"]["top_k_sets"] = [list(_sets_hex(2))] * fr.N_STEPS
    doc = _lane(tmp_path, l40s, h100)
    counts = doc["P8_cross_card"]["counts"]
    assert counts["bf16_R_2711"][0] > 0 and counts["fp32_R_2711"] == [0] * fr.N_STEPS


def test_the_lane_answers_part_a_per_family_and_qwen3_on_both_cards(tmp_path):
    routes = {"frl-qwen3-5090-1": (box(None, n_b=300, n_f=30), None),
              "frl-qwen3-l40s-1": (box(None, n_b=300, n_f=140), None),
              "frl-olmoe-5090-1": (box("olmoe", n_b=600, n_f=600), "olmoe")}
    doc = _lane(tmp_path, *_cards((0.25,) * 3, (0.0,) * 3), routes=routes)
    assert doc["answers"]["a"] == {"olmoe": "FALSIFIED", "qwen36": "VOID", "mixtral": "VOID", "qwen3": "UNTESTED"}
    assert doc["P4"]["verdict"] == "REPORTED"
    assert doc["P4"]["numbers"]["bf16"]["share"] == 1.0 and doc["P4"]["numbers"]["fp32"]["share"] == 1.0
    assert doc["boxes"]["frl-qwen3-5090-1"]["verdicts"]["P1"] == "HELD"


def test_the_lane_refuses_a_box_name_that_is_not_registered(tmp_path):
    with pytest.raises(ValueError, match="not a registered box"):
        fr.reduce_lane({"frl-qwen3-h100nvl-1": tmp_path})


def test_a_routes_box_with_another_family_than_its_name_is_void(tmp_path):
    routes = {"frl-mixtral-l40s-1": (box("olmoe"), "olmoe")}
    doc = _lane(tmp_path, *_cards((0.25,) * 3, (0.0,) * 3), routes=routes)
    assert set(doc["boxes"]["frl-mixtral-l40s-1"]["verdicts"].values()) == {"VOID"}


def test_the_command_line_reduces_one_box_and_the_lane(tmp_path, capsys):
    d = _write(tmp_path, "box", box(), OLMOE_TEXT, "routes")
    assert fr.main(["frl_reduce.py", str(d)]) == 0
    doc = json.loads((d / "frl_verdict.json").read_text())
    assert doc["part"] == "a" and doc["verdicts"]["P1"] == "HELD"
    s = _write(tmp_path, "steps", steps_box(), STEP_TEXT, "steps")
    assert fr.main(["frl_reduce.py", str(s)]) == 0
    assert json.loads((s / "frl_verdict.json").read_text())["verdicts"]["P5"] == "HELD"
    out = tmp_path / "lane.json"
    assert fr.main(["frl_reduce.py", "--lane", f"frl-olmoe-5090-1={d}", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["answers"]["a"]["olmoe"] == "HELD"
