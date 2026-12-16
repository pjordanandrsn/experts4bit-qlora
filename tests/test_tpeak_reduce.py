# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane TPEAK's reducer, self-tested on synthetic receipts before a real one exists (bench/tpeak/TPEAK-PREREG.md, #2213).

A clean synthetic run is built bracket by bracket as the box's census writes it; each test below mutates it the way one failure
the registration names would, and checks the verdict the registration gives that failure. The boundary tests are there to kill
the plausible wrong reducers: a strict bar where the registration says "at most", the allocated basis where it says requested,
step 1 inside a step-2 comparison, the second-highest bracket where R1 says the highest without delta tensors."""
import copy
import importlib.util
import json
import tempfile
from pathlib import Path

import pytest

TPEAK = Path(__file__).resolve().parents[1] / "bench" / "tpeak"
_spec = importlib.util.spec_from_file_location("tpeak_reduce", TPEAK / "tpeak_reduce.py")
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)

GB = 10 ** 9
STATIC = 19_500_000_000
GRADS = 640_000_000
P8, P32 = 25_000, 35_000
#: per arm: the bracket kind that binds (its extra above the statics, mb 2) and the others' extras
EXTRA = {"fd8": {"loss_bwd": 2_300_000_000, "moe": 1_000_000_000, "rc": 900_000_000, "optimizer": 640_000_000},
         "fd32": {"loss_bwd": 1_700_000_000, "moe": 1_850_000_000, "rc": 1_600_000_000, "optimizer": 640_000_000},
         "f32a8": {"loss_bwd": 2_300_000_000, "moe": 2_600_000_000, "rc": 2_000_000_000, "optimizer": 1_280_000_000}}


def _rows_for(name):
    """The bracket sequence the census marks, with peaks: STATIC + the kind's extra (+ GRADS in micro-batch 2), + the layer in
    bytes so ties never happen."""
    extra = EXTRA.get({"pre8": "fd8", "pre32": "fd32"}.get(name, name), EXTRA["fd8"])
    rows = []

    def add(step, mb, kind, layer=None):
        base = STATIC + (GRADS if mb == 2 or kind == "optimizer" else 0)
        peak = base + extra.get(kind, 100_000_000) + (layer or 0) * 1000
        rows.append({"id": len(rows), "step": step, "mb": mb, "kind": kind, "layer": layer, "open_alloc": base, "open_req": base,
                     "peak_alloc": peak, "peak_req": peak - 4096, "peak_res": peak + 300_000_000, "trace_peak_req": peak - 4096,
                     "delta": {}})
    for s in range(1, 9):
        add(s, 0, "gap")
        add(s, 0, "zero_grad")
        add(s, 0, "gap")
        for j in (1, 2):
            for k in ("data", "gap", "fwd", "loss_fwd", "gap", "loss_bwd"):
                add(s, j, k)
            for i in range(47, -1, -1):
                if name == "keep8":
                    seq = ("moe", "attn")
                elif name == "ref8":
                    seq = ("moe", "rc", "attn")          # HF's non-reentrant checkpoint stops its recompute early
                else:
                    seq = ("rc", "gl", "moe", "attn")
                for k in seq:
                    add(s, j, k, i)
            for k in ("gap", "loss_sync", "gap"):
                add(s, j, k)
        add(s, 2, "optimizer")
        add(s, 2, "gap")
    return rows


def _calls_for(name, rows):
    if name == "ref8":
        return []
    out, rows8 = [], tr.ROWS[name]
    P = P32 if rows8 == 32 else P8
    path = "compact_bucketed" if rows8 == 32 else "padded"
    s_ad = 4 if name == "f32a8" else 2
    for r in rows:
        if r["kind"] == "fwd":
            for i in range(48):
                for proj, (K, N) in (("gu", (2048, 1536)), ("dn", (768, 2048))):
                    grad = name == "keep8"
                    out.append([r["id"], r["step"], r["mb"], path, rows8 * 128 * 8, 120, 700, P + i, K, N, 8, s_ad, 2, grad,
                                f"{r['step']}-{r['mb']}-{i}-{proj}"])
        if r["kind"] == "rc":
            for proj, (K, N) in (("gu", (2048, 1536)), ("dn", (768, 2048))):
                out.append([r["id"], r["step"], r["mb"], path, rows8 * 128 * 8, 120, 700, P + r["layer"], K, N, 8, s_ad, 2, True,
                            f"{r['step']}-{r['mb']}-{r['layer']}-{proj}"])
    return out


def _receipt(name):
    rows = _rows_for(name)
    side = tr.SIDE[name]
    m = tr.ROWS[name]
    fused = name != "ref8"
    return {"schema": "tpeak-arm/1", "arm": name, "status": "ok", "why": None, "tokens_sha256": "t" * 64,
            "code": {"experts4bit-qlora": {"commit": "e" * 40}, "grouped-nf4-gemm": {"commit": tr.GNF4[side][0]},
                     "nf4_qlora": {"git_blob": tr.GNF4[side][1]}},
            "shapes": [[s, j, m, 128] for s in range(1, 9) for j in (1, 2)], "train_meta": {"token_budget_effective": m * 128},
            "losses": [2.0 - 0.01 * s for s in range(8)], "census": {"record": {"style": "current"}, "requested_peak_resets": True},
            "facts": {"n_layers": 48, "vocab": 151_936, "moe_children": 48, "experts_lora_modules": 48,
                      "FAST_TRAIN_STATS": {"patched": 48 if fused else 0}, "MOE_KEEP_STATS": {"layers": 48 if name == "keep8" else 0},
                      "CKPT_OFFLOAD_STATS": {"layers": 0 if name in ("keep8", "ref8") else 48}, "ckpt_layers": 48,
                      "trainable_by_dtype": {"float32" if name == "f32a8" else "bfloat16": 321_000_000},
                      "nf4_flags": {"compact_delta": name in ("cd8", "keep8"), "pad_buckets": "auto", "lora_path": "auto",
                                    "compact_buckets": True}},
            "chunked_lm_loss": {"chunked_calls": tr.chunked_calls(name, 151_936), "small_calls": 16 - tr.chunked_calls(name, 151_936)},
            "rows": rows, "call_keys": list(tr_call_keys()), "calls": _calls_for(name, rows), "targets": {},
            "static_after_train": {"classified_bytes": STATIC + GRADS}, "estimate": {"device_bytes": tr.ESTIMATE.get(name)}}


def tr_call_keys():
    return ("b", "step", "mb", "path", "total", "G", "widest", "P", "K", "N", "r", "s_ad", "s_act", "grad", "h")


def _bound(rec, mb, layer):
    rows = {r["id"]: r for r in rec["rows"]}
    calls = [dict(zip(tr_call_keys(), c)) for c in rec["calls"]]
    return max(c["P"] * (c["N"] + c["r"]) * c["s_ad"] for c in calls
               if c["step"] == 2 and c["mb"] == mb and c["grad"] and rows[c["b"]]["kind"] == "rc" and rows[c["b"]]["layer"] == layer)


def _clean():
    recs = {n: _receipt(n) for n in tr.ORDER}
    # #594 at 32 x 128: the pre build's MoE-backward brackets peak higher by gd (P x 1536 x 2) in every step
    for r in recs["pre32"]["rows"]:
        if r["kind"] == "moe":
            gd = (P32 + r["layer"]) * 1536 * 2
            r["peak_req"] += gd
            r["peak_alloc"] += gd
    for name in ("fd32", "pre32"):
        for r in recs[name]["rows"]:
            if r["kind"] == "moe":
                r["delta"] = {"PN": (P32 + r["layer"]) * 1536 * 2, "PK": (P32 + r["layer"]) * 2048 * 2}
    return recs


def _doc(mutate=None):
    recs = _clean()
    if mutate:
        mutate(recs)
    return tr.reduce_run(recs)


def _step2(rec, kind=None, mb=None, layer=None):
    return [r for r in rec["rows"] if r["step"] == 2 and (kind is None or r["kind"] == kind)
            and (mb is None or r["mb"] == mb) and (layer is None or r["layer"] == layer)]


# --------------------------------------------------------------------------- #

def test_the_chunked_loss_gate_picks_the_32_row_arms_at_qwen3s_vocabulary():
    """chunked_lm_loss.py 106: chunked where T x V x 4 >= 1 GiB. 1,024 x 151,936 x 4 = 0.62 GB, 4,096 x 151,936 x 4 = 2.49 GB."""
    assert {n: tr.chunked_calls(n, 151_936) for n in tr.ORDER} == {n: 16 if n in ("fd32", "pre32", "cl8") else 0 for n in tr.ORDER}
    assert tr.chunked_calls("fd32", 512) == 0 and tr.chunked_calls("cl8", 512) == 16
    from experts4bit_qlora.engines.chunked_lm_loss import AUTO_MIN_LOGITS_BYTES
    assert tr.AUTO_GATE_BYTES == AUTO_MIN_LOGITS_BYTES


def test_the_synthetic_receipts_match_the_census_and_bind():
    """The generator writes what tpeak_census.py writes (its call keys, its kinds), and every arm binds."""
    spec = importlib.util.spec_from_file_location("tpeak_census", TPEAK / "tpeak_census.py")
    tc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tc)
    assert tuple(tc.CALL_KEYS) == tr_call_keys() and set(tc.ORDER) == set(tr.ORDER)
    assert {r["kind"] for r in _receipt("fd8")["rows"]} <= set(tc.KINDS)
    assert {n: tc.ARMS[n]["rows"] for n in tc.ORDER} == tr.ROWS
    assert tc.GNF4 == tr.GNF4 and (tc.N_LAYERS, tc.STEPS, tc.ACCUM, tc.SEQ) == (tr.N_LAYERS, tr.STEPS, tr.ACCUM, tr.SEQ)
    doc = _doc()
    assert doc["arms_void"] == {}, doc["arms_void"]


def test_a_clean_run_holds_every_prediction():
    doc = _doc()
    assert doc["verdicts"] == {p: "HELD" for p in ("P0", "P1", "P2", "P3", "P4", "P5", "P6")}, (doc["verdicts"], doc["P5"], doc["P6"])
    assert doc["P5"]["moe_lowered"] == 96 and doc["P5"]["moe_brackets"] == 96
    assert doc["P6"]["pre_binding"][1] == "moe" and doc["P6"]["drop_requested"] == (P32 + 47) * 1536 * 2
    assert doc["R2"]["rule"] == "NO CHANGE" and "loss_bwd" in doc["R2"]["why"]
    assert doc["R1"]["rule"] == "KEEP" and doc["R1"]["arms"]["fd8"]["rule"] == "KEEP"
    assert doc["R3"]["fd8"]["lever"].startswith("the loss") and doc["R3"]["fd32"]["lever"].startswith("the compact bucket")
    assert doc["report"]["fd8"]["binding"] == [2, 2, "loss_bwd", None]
    assert doc["deltas"]["pre8-fd8"] == 0


# ---- P0 ---------------------------------------------------------------------

def _set_peak(rec, value, kind="loss_bwd"):
    best = max((r for r in tr.window_rows(rec)), key=lambda r: r["peak_alloc"])
    best["peak_alloc"] = value


def test_p0_a_peak_at_the_estimate_holds_and_one_byte_over_falsifies():
    doc = _doc(lambda r: _set_peak(r["fd8"], tr.ESTIMATE["fd8"]))
    assert doc["cells"]["P0"]["fd8"] == "HELD"
    doc = _doc(lambda r: _set_peak(r["fd8"], tr.ESTIMATE["fd8"] + 1))
    assert doc["cells"]["P0"]["fd8"] == "FALSIFIED" and doc["verdicts"]["P0"] == "FALSIFIED"
    assert any(x.startswith("P0 fd8") for x in doc["licence"])


def test_p0_reads_steps_2_to_8_only():
    """Step 1 has no optimizer state: a step-1 bracket over the estimate is outside the registered window."""
    def m(r):
        r["fd8"]["rows"][5]["peak_alloc"] = 99 * GB
        assert r["fd8"]["rows"][5]["step"] == 1
    assert _doc(m)["cells"]["P0"]["fd8"] == "HELD"


# ---- P1, P2, P3 -------------------------------------------------------------

def test_p1_falsified_when_a_moe_backward_binds_at_8x128():
    def m(r):
        for x in r["fd8"]["rows"]:
            if x["kind"] == "moe":
                x["peak_alloc"] += 2 * GB
    doc = _doc(m)
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["verdicts"]["P0"] == "FALSIFIED"


def test_p2_falsified_when_the_optimizer_binds_at_32x128():
    def m(r):
        for x in r["fd32"]["rows"]:
            if x["kind"] == "optimizer":
                x["peak_alloc"] += 2 * GB
    assert _doc(m)["verdicts"]["P2"] == "FALSIFIED"


@pytest.mark.parametrize("kind,want", [("loss_bwd", "HELD"), ("attn", "FALSIFIED"), ("fwd", "FALSIFIED")])
def test_p2_holds_for_any_backward_bracket_and_only_those(kind, want):
    def m(r):
        for x in r["fd32"]["rows"]:
            if x["kind"] == kind:
                x["peak_alloc"] += 3 * GB
    assert _doc(m)["verdicts"]["P2"] == want


def test_p3_falsified_when_the_loss_binds_with_fp32_adapters():
    def m(r):
        for x in r["f32a8"]["rows"]:
            if x["kind"] == "loss_bwd":
                x["peak_alloc"] += GB
    assert _doc(m)["verdicts"]["P3"] == "FALSIFIED"


# ---- validity -----------------------------------------------------------------

@pytest.mark.parametrize("arm,mutation,affected", [
    ("fd8", lambda rec: rec.update(status="oom", why="CUDA out of memory"), "P1"),
    ("fd8", lambda rec: rec["shapes"].__setitem__(5, [3, 2, 4, 128]), "P1"),                      # train.py's OOM backoff
    ("fd8", lambda rec: rec["train_meta"].update(token_budget_effective=512), "P1"),
    ("fd8", lambda rec: rec["facts"]["FAST_TRAIN_STATS"].update(patched=47), "P1"),
    ("fd8", lambda rec: rec["calls"][7].__setitem__(3, "loop"), "P1"),                              # a delta call off the path
    ("fd8", lambda rec: rec["calls"].pop(), "P1"),                                                  # a call not recorded
    ("fd8", lambda rec: rec["rows"].__setitem__(9, dict(rec["rows"][9], kind="gl")), "P1"),         # a layer's recompute unseen
    ("fd8", lambda rec: rec["chunked_lm_loss"].update(chunked_calls=1, small_calls=15), "P1"),
    ("fd8", lambda rec: rec["facts"]["nf4_flags"].update(compact_delta=True), "P1"),
    ("fd8", lambda rec: rec["facts"]["trainable_by_dtype"].update(float32=8), "P1"),
    ("fd8", lambda rec: rec["losses"].__setitem__(3, float("nan")), "P1"),
    ("fd32", lambda rec: rec["calls"][0].__setitem__(3, "padded"), "P2"),                          # a single block at 32 x 128
    ("f32a8", lambda rec: rec["facts"]["trainable_by_dtype"].update(bfloat16=1), "P3"),
    ("pre8", lambda rec: rec["code"]["nf4_qlora"].update(git_blob=tr.GNF4["post"][1]), "P4"),       # the pre arm on the pin
    ("pre8", lambda rec: rec["code"]["grouped-nf4-gemm"].update(commit=tr.GNF4["post"][0]), "P4"),
    ("pre8", lambda rec: rec["code"]["experts4bit-qlora"].update(commit="f" * 40), "P4"),
    ("fd8", lambda rec: rec["census"].update(errors=["mark rc: RuntimeError: x"]), "P1"),           # a bracket edge failed
])
def test_what_voids_an_arm(arm, mutation, affected):
    doc = _doc(lambda r: mutation(r[arm]))
    assert arm in doc["arms_void"], doc["arms_void"]
    assert doc["verdicts"][affected] == "VOID", (affected, doc["verdicts"])


def test_a_missing_receipt_voids_its_cells():
    doc = _doc(lambda r: r.__setitem__("fd32", None))
    assert doc["arms_void"]["fd32"] == ["no receipt"]
    assert doc["verdicts"]["P2"] == "VOID" and doc["cells"]["P0"]["fd32"] == "VOID" and doc["verdicts"]["P5"] == "VOID"
    assert doc["verdicts"]["P1"] == "HELD"


def test_keep_and_reference_arms_bind_on_their_own_bracket_shapes():
    doc = _doc()
    assert "keep8" not in doc["arms_void"] and "ref8" not in doc["arms_void"]
    doc = _doc(lambda r: r["keep8"]["rows"].insert(20, dict(r["keep8"]["rows"][20], kind="rc", layer=3)))
    assert "keep8" in doc["arms_void"]


# ---- P4: the null control ----------------------------------------------------

def test_p4_one_requested_byte_falsifies_and_untests_the_594_reads():
    def m(r):
        _step2(r["pre8"], "moe", 2, 30)[0]["peak_req"] += 1
    doc = _doc(m)
    assert doc["verdicts"]["P4"] == "FALSIFIED" and doc["P4"]["requested_differ"] == 1
    assert doc["verdicts"]["P5"] == doc["verdicts"]["P6"] == "UNTESTED"


def test_p4_reads_the_requested_basis_not_the_allocated():
    """The caching allocator's block sizes depend on what was freed before; the requested bytes do not. An allocated-only
    difference is reported, never a falsification."""
    def m(r):
        _step2(r["pre8"], "moe", 2, 30)[0]["peak_alloc"] += 512
    doc = _doc(m)
    assert doc["verdicts"]["P4"] == "HELD" and doc["P4"]["allocated_differ"] == 1


def test_p4_reads_step_2_only():
    def m(r):
        next(x for x in r["pre8"]["rows"] if x["step"] == 3 and x["kind"] == "moe")["peak_req"] += 10 ** 6
        next(x for x in r["pre8"]["rows"] if x["step"] == 1 and x["kind"] == "moe")["peak_req"] += 10 ** 6
    assert _doc(m)["verdicts"]["P4"] == "HELD"


@pytest.mark.parametrize("mutation,why", [
    (lambda r: r["pre8"]["calls"][400].__setitem__(14, "other-routing"), "routing"),                    # a step-2 call
    (lambda r: r["pre8"]["census"].update(requested_peak_resets=False), "reset"),
    (lambda r: r["pre8"]["rows"].pop(next(i for i, x in enumerate(r["pre8"]["rows"]) if x["step"] == 2 and x["kind"] == "gap")),
     "sequences"),
])
def test_p4_is_untested_when_its_precondition_fails(mutation, why):
    doc = _doc(mutation)
    if why == "sequences":                                         # a dropped bracket also fails the arm's own row checks
        assert doc["verdicts"]["P4"] in ("UNTESTED", "VOID")
    else:
        assert doc["verdicts"]["P4"] == "UNTESTED" and why in doc["P4"]["why"]
    assert doc["verdicts"]["P5"] in ("UNTESTED", "VOID")


# ---- P5, P6: #594 at 32 x 128 -------------------------------------------------

def test_p5_a_drop_at_the_bound_holds_and_one_byte_over_falsifies():
    def at(extra):
        def m(r):
            x = _step2(r["pre32"], "moe", 1, 12)[0]
            post = _step2(r["fd32"], "moe", 1, 12)[0]
            x["peak_req"] = post["peak_req"] + _bound(r["fd32"], 1, 12) + extra
        return m
    assert _doc(at(0))["verdicts"]["P5"] == "HELD"
    doc = _doc(at(1))
    assert doc["verdicts"]["P5"] == "FALSIFIED" and doc["P5"]["outside"][0][1:3] == ("moe", 12)


def test_p5_a_rise_falsifies():
    def m(r):
        x = _step2(r["pre32"], "moe", 2, 5)[0]
        x["peak_req"] = _step2(r["fd32"], "moe", 2, 5)[0]["peak_req"] - 1
    assert _doc(m)["verdicts"]["P5"] == "FALSIFIED"


@pytest.mark.parametrize("kind", ["attn", "rc", "gl", "loss_bwd", "optimizer"])
def test_p5_any_change_outside_a_moe_backward_falsifies(kind):
    def m(r):
        _step2(r["pre32"], kind)[0]["peak_req"] += 2
    assert _doc(m)["verdicts"]["P5"] == "FALSIFIED"


def test_p5_a_layer_whose_calls_took_the_loop_has_a_zero_bound():
    def m(r):
        ids = {x["id"] for x in _step2(r["fd32"], "rc", 1, 7)}
        for c in r["fd32"]["calls"]:
            if c[0] in ids:
                c[3] = "loop"
        for c in r["pre32"]["calls"]:
            if c[0] in ids:
                c[3] = "loop"
    doc = _doc(m)
    assert doc["verdicts"]["P5"] == "FALSIFIED" and doc["P5"]["outside"][0][2] == 7


def test_p6_a_peak_held_outside_the_moe_backward_must_not_move():
    def m(r):
        for name in ("fd32", "pre32"):
            for x in r[name]["rows"]:
                if x["kind"] == "loss_bwd":
                    x["peak_req"] += 3 * GB
                    x["peak_alloc"] += 3 * GB
    doc = _doc(m)
    assert doc["verdicts"]["P6"] == "HELD" and doc["P6"]["pre_binding"][1] == "loss_bwd" and doc["P6"]["drop_requested"] == 0

    def m2(r):
        m(r)
        _step2(r["pre32"], "loss_bwd", 2)[0]["peak_req"] += 7
    doc = _doc(m2)
    assert doc["verdicts"]["P6"] == "FALSIFIED"


# ---- R1, R2 -------------------------------------------------------------------

def _r1_fd32(margin, pn=(P32 + 47) * 1536 * 2):
    def m(r):
        rows = tr.window_rows(r["fd32"])
        b = max(rows, key=lambda x: x["peak_alloc"])
        assert b["kind"] == "moe"
        b["delta"] = {"PN": pn}
        others = [x for x in rows if x is not b and x["kind"] != "moe"]
        top = max(x["peak_alloc"] for x in others)
        for x in rows:
            if x is not b and x["kind"] == "moe":
                x["peak_alloc"] = min(x["peak_alloc"], b["peak_alloc"] - margin - 1)
                x["delta"] = {"PN": pn}                            # with delta tensors: not "without them"
        for x in others:
            x["peak_alloc"] = int(x["peak_alloc"] - top + b["peak_alloc"] - margin)
    return m


def test_r1_reopens_when_the_delta_binds_by_the_bar():
    doc = _doc(_r1_fd32(300_000_000, pn=400_000_000))
    assert doc["R1"]["rule"] == "REOPEN" and doc["R1"]["arms"]["fd32"]["min"] == 300_000_000
    assert any(x.startswith("R1: a tile-local") for x in doc["licence"])


def test_r1_takes_the_smaller_of_the_delta_and_the_margin():
    assert _doc(_r1_fd32(300_000_000, pn=249_999_999))["R1"]["rule"] == "KEEP"
    assert _doc(_r1_fd32(249_999_999, pn=400_000_000))["R1"]["rule"] == "KEEP"
    assert _doc(_r1_fd32(250_000_000, pn=250_000_000))["R1"]["rule"] == "REOPEN"


def test_r1_measures_the_margin_to_the_highest_bracket_without_delta_tensors():
    """A second MoE bracket just under the peak, with delta tensors live, does not count: the margin is to the highest bracket
    without them (the second-highest bracket overall would give a margin of a few bytes)."""
    doc = _doc(_r1_fd32(300_000_000, pn=400_000_000))
    rows = tr.window_rows(_clean()["fd32"])
    assert doc["R1"]["arms"]["fd32"]["margin"] == 300_000_000 and len(rows) > 100


def test_r1_counts_a_bracket_without_a_live_set_as_without_and_untests_an_unreduced_peak():
    def m(r):
        _r1_fd32(300_000_000, pn=400_000_000)(r)
        rows = tr.window_rows(r["fd32"])
        b = max(rows, key=lambda x: x["peak_alloc"])
        nxt = max((x for x in rows if x["kind"] == "moe" and x is not b), key=lambda x: x["peak_alloc"])
        nxt["peak_alloc"] = b["peak_alloc"] - 100_000_000
        del nxt["delta"]                                           # unreduced: conservatively "without"
    doc = _doc(m)
    assert doc["R1"]["rule"] == "KEEP" and doc["R1"]["arms"]["fd32"]["margin"] == 100_000_000

    def m2(r):
        del max(tr.window_rows(r["fd32"]), key=lambda x: x["peak_alloc"])["delta"]
    assert _doc(m2)["R1"]["rule"] == "UNTESTED"


def test_r2_proposes_only_when_the_single_block_binds_and_the_compact_node_saves_the_bar():
    def binds(r, cd_drop):
        for x in r["fd8"]["rows"]:
            if x["kind"] == "moe":
                x["peak_alloc"] += 2 * GB
                x["delta"] = {"PN": 300_000_000, "PK": 400_000_000}
        top = max(x["peak_alloc"] for x in tr.window_rows(r["fd8"]))
        for x in r["cd8"]["rows"]:
            x["peak_alloc"] = min(x["peak_alloc"], top - cd_drop)
        tr.window_rows(r["cd8"])[0]["peak_alloc"] = top - cd_drop
    doc = _doc(lambda r: binds(r, 250_000_000))
    assert doc["R2"]["rule"] == "PROPOSE" and doc["R2"]["drop"] == 250_000_000
    doc = _doc(lambda r: binds(r, 249_999_999))
    assert doc["R2"]["rule"] == "NO CHANGE"
    doc = _doc(lambda r: (binds(r, 300_000_000), r["cd8"].update(status="error")))
    assert doc["R2"]["rule"] == "UNTESTED"


def test_r3_names_static_levers_when_the_transient_is_small():
    def m(r):
        r["fd8"]["static_after_train"]["classified_bytes"] = max(x["peak_alloc"] for x in tr.window_rows(r["fd8"])) - 10 ** 6
    assert _doc(m)["R3"]["fd8"]["lever"].startswith("static")


def test_the_verdict_file_round_trips(tmp_path):
    recs = _clean()
    (tmp_path / "receipts").mkdir()
    for n, rec in recs.items():
        (tmp_path / "receipts" / f"{n}.json").write_text(json.dumps(rec))
    assert tr.main(["tpeak_reduce.py", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "tpeak_verdict.json").read_text())
    assert doc["verdicts"] == _doc()["verdicts"] and copy.deepcopy(doc) == doc


# --------------------------------------------------------------------------- #
# the census's own reduction (bench/tpeak/tpeak_census.py: pure functions, run on the box)
# --------------------------------------------------------------------------- #

_cspec = importlib.util.spec_from_file_location("tpeak_census", TPEAK / "tpeak_census.py")
tc = importlib.util.module_from_spec(_cspec)
_cspec.loader.exec_module(tc)
SENT = [{"filename": "tpeak_census.py", "line": 1, "name": tc.SENTINEL}, {"filename": "tpeak_census.py", "line": 2, "name": "mark"}]
_KERNEL = Path(tempfile.mkdtemp(prefix="tpeak_kernel_")) / "nf4_qlora.py"          # grouped-nf4-gemm's file, for the frames' lines
_KERNEL.write_bytes((TPEAK / "gnf4" / "nf4_qlora.b4c44dbf.py.txt").read_bytes())
SITE = [{"filename": str(_KERNEL), "line": 834, "name": "backward"}]               # gd = g.new_zeros(...): a [P, N] buffer


def _snapshot(drop_first=0):
    """Three brackets (ids 10 fwd, 11 gap, 12 moe): a [P, N]-sized block D1 allocated in the forward, one of the same size D2
    allocated in a gap, a transient T1, a block X live at the end, and a static block S alive throughout."""
    ev = [("alloc", 900, 1, SENT), ("free_requested", 900, 1, SENT), ("alloc", 200, 96, SITE), ("alloc", 210, 64, SITE),
          ("free_requested", 200, 96, SITE), ("alloc", 901, 1, SENT), ("free_requested", 901, 1, SENT), ("alloc", 220, 96, SITE),
          ("free_requested", 210, 64, SITE), ("alloc", 902, 1, SENT), ("free_requested", 902, 1, SENT), ("alloc", 300, 50, SITE),
          ("free_requested", 220, 96, SITE)]
    trace = [{"action": a, "addr": b, "size": c, "frames": d} for a, b, c, d in ev][drop_first:]
    blocks = [{"address": 5000, "size": 1024, "requested_size": 1000, "state": "active_allocated", "frames": []},
              {"address": 300, "size": 512, "requested_size": 50, "state": "active_allocated", "frames": SITE}]
    return {"segments": [{"device": 0, "blocks": blocks}], "device_traces": [trace]}


KINDS10 = {10: "fwd", 11: "gap", 12: "moe"}
CLASSES = {96: {"PN"}}


def test_reduce_brackets_splits_at_the_sentinels_and_finds_each_brackets_peak():
    out = tc.reduce_brackets(_snapshot(), last_id=12, classes=CLASSES, kinds=KINDS10)
    assert sorted(out) == [10, 11, 12]
    assert out[10]["trace_peak_req"] == 1160 and out[10]["delta"] == {"PN": 96} and out[10]["delta_bytes"] == 96
    assert out[11]["trace_peak_req"] == 1160 and out[11]["delta_bytes"] == 0, "a delta-sized block from a gap is not a delta buffer"
    assert out[12]["trace_peak_req"] == 1146 and out[12]["delta_bytes"] == 0


def test_reduce_brackets_drops_a_bracket_whose_sentinel_left_the_ring():
    out = tc.reduce_brackets(_snapshot(drop_first=2), last_id=12, classes=CLASSES, kinds=KINDS10)
    assert sorted(out) == [11, 12] and out[11]["trace_peak_req"] == 1160


def test_reduce_brackets_groups_the_live_set_at_a_targets_peak():
    out = tc.reduce_brackets(_snapshot(), last_id=12, classes=CLASSES, kinds=KINDS10, targets={10},
                             static_ranges=[(5000, 1000, "frozen_expert_weights")], site_of=lambda fr: "nf4_qlora.py:834 backward")
    top = {g["group"]: (g["bytes"], g["count"]) for g in out[10]["top"]}
    assert top == {"static:frozen_expert_weights | alloc:static": (1000, 1), "delta:PN | alloc:fwd": (96, 1),
                   "site:nf4_qlora.py:834 backward | alloc:fwd": (64, 1)}
    assert "top" not in out[11]


def test_delta_classes_and_packing():
    calls = [{"P": 10, "K": 4, "N": 6, "r": 2, "s_ad": 2, "s_act": 2, "total": 7},
             {"P": 0, "K": 4, "N": 6, "r": 2, "s_ad": 2, "s_act": 2, "total": 7},          # the loop: no padded block
             {"P": 5, "K": 3, "N": 7, "r": 2, "s_ad": 4, "s_act": 2, "total": 4}]          # fp32 adapters: the cast copy too
    assert tc.delta_classes(calls) == {120: {"PN"}, 80: {"PK"}, 40: {"Pr"}, 140: {"PN"}, 60: {"PK"}, 48: {"cast"}}
    ex = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}, {"input_ids": [4, 5, 6, 7], "labels": [-100, -100, 6, 7]}]
    assert tc.pack(ex, seq=3) == [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}, {"input_ids": [4, 5, 6], "labels": [-100, -100, 6]}]
    rows = [{"a": i} for i in range(10)]
    assert tc._split({"train": rows}, "train[2:5]") == rows[2:5] and tc._split({"train": rows}, "train") == rows


def test_the_datasets_stand_in_answers_what_encode_alpaca_calls():
    """prepare runs train.encode_alpaca on the pinned rows through _Rows: the calls it makes are the ones _Rows answers."""
    import inspect

    import experts4bit_qlora.train as train
    src = inspect.getsource(train.encode_alpaca)
    assert 'load_dataset("tatsu-lab/alpaca", split=split)' in src
    assert "ds.map(encode, remove_columns=ds.column_names)" in src and "ds.filter(lambda ex:" in src
    r = tc._Rows([{"x": 1, "y": 2}, {"x": 3, "y": 4}]).map(lambda ex: {"z": ex["x"] * 10}, remove_columns=["x", "y"])
    assert list(r) == [{"z": 10}, {"z": 30}] and len(r.filter(lambda ex: ex["z"] > 10)) == 1


@pytest.mark.parametrize("err", ["reduce s3.mb2: MemoryError: x", "write: RuntimeError: x", "stop: RuntimeError: x"])
def test_a_census_error_that_loses_no_bracket_does_not_void_an_arm(err):
    doc = _doc(lambda r: r["fd8"]["census"].update(errors=[err]))
    assert "fd8" not in doc["arms_void"]


def test_a_failed_census_setup_voids_the_arm():
    doc = _doc(lambda r: r["fd8"]["census"].update(errors=["arm: RuntimeError: x"]))
    assert "fd8" in doc["arms_void"]


def test_keep8_must_route_no_layer_through_the_reentrant_checkpoint():
    doc = _doc(lambda r: r["keep8"]["facts"]["CKPT_OFFLOAD_STATS"].update(layers=48))
    assert any("reentrant checkpoint routed 48" in w for w in doc["arms_void"]["keep8"])


def test_a_collided_size_is_settled_by_the_allocations_statement(tmp_path):
    """At Qwen3's widths one layer's gate_up and down calls share P, so gate_up's [P, K = 2,048] and down's [P, N = 2,048] are the
    same bytes. The statement that allocated a block settles it: the compact node's gd and d are [P, N], its x and gx [P, K]; with
    no grouped-nf4-gemm frame the block is autograd's C++ backward of the single block, which allocates [P, K] and r-wide grads
    only. A size-only rule (keep the first role) labels every down [P, N] buffer PK and starves R1."""
    src = tmp_path / "nf4_qlora.py"
    src.write_bytes((TPEAK / "gnf4" / "nf4_qlora.b4c44dbf.py.txt").read_bytes())
    P = 108_000
    calls = [{"P": P, "K": 2048, "N": 1536, "r": 8, "s_ad": 2, "s_act": 2, "total": 32768},     # gate_up, recorded first
             {"P": P, "K": 768, "N": 2048, "r": 8, "s_ad": 2, "s_act": 2, "total": 32768}]     # down
    classes = tc.delta_classes(calls)
    both = P * 2048 * 2
    assert classes[both] == {"PK", "PN"}

    def at(line):
        return [{"filename": str(src), "line": line, "name": "f"}, {"filename": "/torch/utils/checkpoint.py", "line": 1, "name": "g"}]
    assert tc.delta_role(both, at(834), classes) == "PN"           # gd = g.new_zeros(...): down's padded output grad
    assert tc.delta_role(both, at(813), classes) == "PN"           # d = torch.empty(P, N, ...)
    assert tc.delta_role(both, at(847), classes) == "PK"           # x = torch.zeros(P, K, ...): gate_up's rebuilt block
    assert tc.delta_role(both, at(849), classes) == "PK"           # gx = torch.empty_like(x)
    assert tc.delta_role(both, at(627), classes) == "PN"           # the single block's d, read from its statement's first line
    assert tc.delta_role(both, [{"filename": "/torch/autograd/graph.py", "line": 1, "name": "x"}], classes) == "PK"
    assert tc.delta_role(P * 1536 * 2, [], classes) is None        # gate_up's [P, N] size from no kernel statement: not a buffer
    assert tc.delta_role(P * 1536 * 2, at(834), classes) == "PN"
    assert tc.delta_role(P * 8 * 2, at(836), classes) == "Pr"
    cast = tc.delta_classes([{"P": 10, "K": 4, "N": 6, "r": 2, "s_ad": 4, "s_act": 2, "total": 7}])
    assert tc.delta_role(7 * 4 * 4, [], cast) is None, "an fp32 copy of the activations' size from elsewhere is not the cast"
    assert tc.delta_role(7 * 4 * 4, at(848), cast) == "cast"


def test_a_kernel_statement_that_binds_no_padded_buffer_is_not_one_whatever_its_size(tmp_path):
    """With fp32 adapters gate_up's cast copy [rows, 2,048] fp32 is the same bytes as down's fp32 outputs gathered back to the
    caller's rows (`_GatherRows.forward`'s `return src.index_select(...)`, `_scaled`'s `return scaling * d`). Those statements bind
    no padded buffer, so they are not one; the cast is the `.to(A.dtype)` copy itself, and the inner product of the single
    block's `d = torch.bmm(torch.bmm(...), ...)` is [P, r]."""
    src = tmp_path / "nf4_qlora.py"
    src.write_bytes((TPEAK / "gnf4" / "nf4_qlora.b4c44dbf.py.txt").read_bytes())
    total, P = 8192, 20_000
    classes = tc.delta_classes([{"P": P, "K": 2048, "N": 1536, "r": 8, "s_ad": 4, "s_act": 2, "total": total},
                                {"P": P, "K": 768, "N": 2048, "r": 8, "s_ad": 4, "s_act": 2, "total": total}])
    size = total * 2048 * 4
    assert classes[size] == {"cast"}

    def at(line):
        return [{"filename": str(src), "line": line, "name": "f"}]
    for line in (418, 436):
        assert tc.delta_role(size, at(line), classes) is None, line
    assert tc.delta_role(size, at(625), classes) == "cast"
    assert tc.delta_role(P * 8 * 4, at(626), classes) == "Pr"
