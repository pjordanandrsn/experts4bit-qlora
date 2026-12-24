"""TC1 amendment 85 (qwen3pos85): the current releases of both frameworks at TC1's field recipe.

The fixtures are amendment 80's committed receipts (tc1-5090-pos80: a real box, real arms, real profiles), renamed to this family and its
pins. What the new releases would record and no box has recorded yet is written here: Unsloth's launch counts, its varying expert forwards,
and the step stamps. The expected launch counts are typed by hand from amendment 85's text, never computed by the code under test. The
box-side pieces are cut from tc1_run.sh and run under bash with stubs, so no GPU, network or model is needed.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TC1 = REPO / "bench" / "tc1"
COMMON = REPO / "bench" / "common"
RUN = (TC1 / "tc1_run.sh").read_text()
P80 = REPO / "bench" / "h2h-2026-10-02" / "tc1" / "receipts" / "tc1-5090-pos80"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


K = _load(TC1 / "pos85.py", "pos85")
T = K._reducer()
#: the pins are typed once in the code (pos85.py) and once in the amendment's text, and the last tests hold the two together
E4B_SHA, GNF4_SHA, STACK = K.E4B_SHA, K.GNF4_SHA, K.STACK
PIN_ARGS = " ".join(f"{k}=={v}" for k, v in K.PINS.items())
OURS = " ".join(PIN_ARGS.split()[:2])
ED, ED2, UV, UV2 = ("e4b", "fused_attn4_m_fd"), ("e4b", "fused_attn4_m_fd_d2"), ("unsloth", "ckpt_unsloth_m_fv"), ("unsloth", "ckpt_unsloth_m_fv_d2")
DRAWS = [ED, UV, UV2, ED2]
GATES = [("e4b", "fused_attn4_m_fd_gate"), ("unsloth", "ckpt_unsloth_m_fv_gate")]
EXTRAS = [("e4b", "fused_attn4_m_fd_s22"), ("unsloth", "ckpt_unsloth_m_fv_s22"), ("unsloth", "ckpt_unsloth_m_fv_keep0")]
#: steps 23, 24, 25 of every Unsloth fixture arm, their sum (898) and what the source says they launch: 2 x 898 + 6 x 192, 4 x 898 + 12 x 192, 12 x 192
F_WINDOW = (300, 288, 310)
LAUNCHES = {"_nf4_grouped_kernel": 2948, "_grouped_gemm_kernel": 5896, "_grouped_wgrad_kernel": 2304}
OVER_CAP = [6, 18, 22, 27, 32, 36, 38, 40, 52, 54, 58]
T0 = 1798200000


# ------------------------------------------------------------------ a run directory, from amendment 80's receipts
def _sync(fam_arm, r, prof):
    """The receipt's profile block is the file's summary, as the arm writes both."""
    r["profile"] = {**prof["summary"], "path": f"qwen3pos85_{fam_arm}_profile.json", "top_device": prof["top_device"][:40], "top_cpu": prof["top_cpu"][:40]}


def _arm(side, tag, *, keep=True):
    """(receipt, profile) of one arm."""
    src = "fused_attn4_m_fd" if side == "e4b" else "ckpt_unsloth_m_fv"
    src += "_d2" if tag.endswith("_d2") else ""
    r = json.loads((P80 / "public" / f"qwen3pos80_{side}_{src}.json").read_text())
    prof = json.loads((P80 / "tc1" / f"qwen3pos80_{side}_{src}_profile.json").read_text())
    n = 28 if tag.endswith("_gate") else 22 if tag.endswith("_s22") else 60
    warm, steps = (21, 1) if tag.endswith("_s22") else (22, 3)
    r.update(fam="qwen3pos85", tag=tag, steps=n, profile_steps=steps, profile_warm=warm)
    r["env"].update({**K.PINS, "torch": K.TORCH, **{k: STACK[k] for k in ("bitsandbytes", "peft", "transformers", "triton")}})
    if side == "unsloth":
        F = [432] + [384 if i + 1 in OVER_CAP or not keep else 296 for i in range(1, 60)]
        if keep:
            F[22:25] = F_WINDOW
        r["kernel_calls_per_step"] = F
        r["kernel_calls_all"] = [dict(c, moe_bnb4bit_backend=f, unsloth_grouped_mm=f, experts_forward=f) for c, f in zip(r["kernel_calls_all"], F)]
        r["kernel_calls_per_step_min"] = r["experts_forward_calls_per_step_min"] = min(F)
        r["unsloth_backend_calls_per_step_min"].update(unsloth_grouped_mm=min(F), moe_bnb4bit_backend=min(F))
        if tag.endswith("_keep0"):
            r["env"]["unsloth_env"]["UNSLOTH_GC_KEEP_LAYERS"] = "0"
        count = LAUNCHES if keep else {"_nf4_grouped_kernel": 3456, "_grouped_gemm_kernel": 6912, "_grouped_wgrad_kernel": 2304}
        if steps == 1:                                       # step 22: a micro-batch over the cap takes a path of its own, here an invented count of a real kernel
            count = {"_nf4_dequant_kernel": 77, "_grouped_gemm_kernel": 1234}
        rows = [x for x in prof["top_device"] if x["name"] not in (*LAUNCHES, "_nf4_dequant_kernel")]
        prof["top_device"] = [dict(name=k, family="fused_kernel", device=True, count=c, self_cpu_ms=0.0, self_device_ms=900.0) for k, c in count.items()] + rows
    for x in prof["top_device"]:
        if x["name"].startswith("Optimizer.step#"):
            x["count"] = steps
    prof["summary"]["profiled_steps"] = steps
    for key in ("losses", "step_ms", "kernel_calls_per_step", "kernel_calls_all", "microbatch_padded_len", "lr_per_step", "tokens_per_step", "lora_loop_share",
                "tokens_padded_per_step"):
        r[key] = r[key][:n]
    r["eval_curve"] = [e for e in r["eval_curve"] if e["step"] <= n]
    t, edges = T0 + 0.5, []
    for i, ms in enumerate(r["step_ms"]):
        edges.append({"i": i, "t": round(t, 3)})
        t += ms / 1000 + 0.02 + (6 if (i + 1) % 20 == 0 else 0)
    edges.append({"i": n, "t": round(t, 3)})
    r["arm_hook"] = {"spec": "card_clock_timed:make", "file": "card_clock_timed.py", "sha256": hashlib.sha256((COMMON / "card_clock_timed.py").read_bytes()).hexdigest(),
                     "phases": ["step_edge", "record"], "calls": {"step_edge": n + 1, "record": 1}, "seconds": {"step_edge": 0.0002},
                     "record": {"card_clock_timed": 1, "edges": edges}}
    _sync(f"{side}_{tag}", r, prof)
    return r, prof


def _put(d, r, prof, mhz=2880, mask=0):
    base = f"qwen3pos85_{r['framework']}_{r['tag']}"
    (d / f"{base}.json").write_text(json.dumps(r))
    (d / f"{base}_profile.json").write_text(json.dumps(prof))
    end = int(r["arm_hook"]["record"]["edges"][-1]["t"]) + 5 if "arm_hook" in r else T0 + 300
    (d / f"gpuclk_{base}.txt").write_text("".join(f"{s} {mhz}, 14001, 50, 0x{mask:016x}\n" for s in range(T0 - 5, end)))


def _box(d):
    """The box's own records, as tc1_run.sh writes them."""
    pins = PIN_ARGS
    burn = {"rule": "timed_steps", "floor_mhz": 2700.0, "stock_watts": 575.0, "mode": "clock", "pass": True, "sm_median": 2872}
    (d / "summary.txt").write_text(
        K.pins_line() + "\nSINGLE_THREAD 29.36 Mops (median of 5; floor 15; amendment 85)\nCARD_CLOCK " + json.dumps(burn) +
        f"\nRELEASE_PROOF fastcheck OK {pins} pycache_prefix /tmp/tc1-pycache-aaaaaa\nRELEASE_PROOF binding OK {pins} pycache_prefix /tmp/tc1-pycache-bbbbbb\n"
        "POS85_KNOB_ENV none\n")
    own = {"experts4bit-qlora": "experts4bit_qlora", "grouped-nf4-gemm": "nf4_qlora", "unsloth": "unsloth", "unsloth_zoo": "unsloth_zoo"}
    recs = [{"dist": k, "version": v, "wheel": f"{k.replace('-', '_')}-{v}-py3-none-any.whl", "record": "RECORD equal", "record_equal": True, "first_diff": None,
             "sha256": K.WHEEL_SHA256[k], "imports": {own[k]: "/v"}, "pycache_prefix": "/tmp/tc1-pycache-bbbbbb", "pycache_fresh": True} for k, v in (p.split("==") for p in pins.split())]
    (d / "release_proof_pos85_binding.json").write_text("".join(json.dumps(r) + "\n" for r in recs))
    e4b, gnf4 = K.PINS["experts4bit-qlora"], K.PINS["grouped-nf4-gemm"]
    (d / "versions.txt").write_text(f"e4b(t212) {e4b} (PyPI)\ngnf4(t212) {gnf4} (PyPI)\ntorch(e4b-t212) {K.TORCH}\n" +
                                    "".join(f"{k}(t212) {STACK[k]}\n" for k in ("bitsandbytes", "peft", "accelerate", "transformers", "trl", "triton")))
    (d / "box.json").write_text((P80 / "public" / "box.json").read_text())


@pytest.fixture(scope="module")
def arms():
    return {k: _arm(*k, keep=not k[1].endswith("_keep0")) for k in (*GATES, *DRAWS, *EXTRAS)}


@pytest.fixture
def run(tmp_path, arms):
    """A whole run, every arm as it should be. ``edit(key, fn)`` changes one arm's receipt and profile; the two stay one arm's own."""
    d = tmp_path / "w"
    (d / "logs").mkdir(parents=True)
    _box(d)
    now = {k: copy.deepcopy(v) for k, v in arms.items()}
    for r, prof in now.values():
        _put(d, r, prof)

    def edit(key, fn, sync=True, **clock):
        r, prof = now[key]
        fn(r, prof)
        if sync:
            _sync("_".join(key), r, prof)
        _put(d, r, prof, **clock)
    d_edit = type("Run", (), {})()
    d_edit.dir, d_edit.edit = d, edit
    return d_edit


def _score(run):
    return K.score(T, str(run.dir))


def _gpu(x):
    return lambda r, p: p["summary"].update(device_ms=3 * x)


def _wall(x):
    return lambda r, p: r.update(s_per_step_median_11plus=x)


def _figures(run, gpu, wall):
    """gpu and wall: two draws a side, (e4b, e4b_d2, unsloth, unsloth_d2)."""
    for key, g, w in zip((ED, ED2, UV, UV2), gpu, wall):
        run.edit(key, _gpu(g))
        run.edit(key, _wall(w))


# ------------------------------------------------------------------ pins
def test_every_pinned_digest_is_the_files_and_the_versions_are_the_registered_ones():
    assert K.HELPER_SHA256 == {n: hashlib.sha256((folder / f"{n}.py").read_bytes()).hexdigest()
                               for n, folder in (("release_proof", TC1), ("card_clock", COMMON), ("card_clock_timed", COMMON))}
    assert set(K.PINS) == set(K.WHEEL_SHA256) == {"experts4bit-qlora", "grouped-nf4-gemm", "unsloth", "unsloth_zoo"}
    assert all(re.fullmatch(r"[0-9a-f]{64}", x) for x in K.WHEEL_SHA256.values()) and all(re.fullmatch(r"[0-9a-f]{40}", x) for x in (E4B_SHA, GNF4_SHA))


def test_the_pins_are_written_nowhere_else_in_the_kits_code():
    """Another release is one edit of pos85.py's block and of the amendment's tables: no other file of the kit may carry a pin of its own."""
    code = (TC1 / "pos85.py").read_text()
    for want in (*K.PINS.values(), *K.WHEEL_SHA256.values(), E4B_SHA, GNF4_SHA):
        assert code.count(f'"{want}"') == 1, want
        for other in ("tc1_drive.sh", "pos85_manifest_template.json"):
            assert want not in (TC1 / other).read_text(), (other, want)
        assert not [ln for ln in RUN.splitlines() if want in ln and "85" in ln] and want not in Path(__file__).read_text(), want


GOOD = dict(families="qwen3pos85", e4b_sha=E4B_SHA, gnf4_sha=GNF4_SHA, unsloth=K.PINS["unsloth"], zoo=K.PINS["unsloth_zoo"])
WRONG = [({"families": "qwen3pos85 qwen3"}, "runs alone"), ({"families": ""}, "runs alone"), ({"e4b_sha": "cd" * 20}, "E4B_SHA cdcd"), ({"gnf4_sha": ""}, "GNF4_SHA unset"),
         ({"unsloth": "2026.1.1"}, "TC1_UNSLOTH_VERSION 2026.1.1"), ({"zoo": "2026.1.1"}, "TC1_UNSLOTH_ZOO_VERSION 2026.1.1"),
         ({"e4b_env": "E4B_X=1"}, "TC1_E4B_ENV is set"), ({"extra_env": "K=V"}, "TC1_ARM_EXTRA_ENV is set")]


def test_the_pins_pass_as_registered_and_every_other_value_is_refused():
    assert K.pins_why(**GOOD) == []
    for change, want in WRONG:
        assert any(want in w for w in K.pins_why(**{**GOOD, **change})), change


def test_a_helper_that_is_missing_or_changed_on_the_box_is_refused(tmp_path):
    for n, folder in (("release_proof", TC1), ("card_clock", COMMON), ("card_clock_timed", COMMON)):
        (tmp_path / f"{n}.py").write_bytes((folder / f"{n}.py").read_bytes())
    assert K.pins_why(**GOOD, staged=str(tmp_path)) == []
    (tmp_path / "card_clock.py").write_text("x")
    (tmp_path / "release_proof.py").unlink()
    why = " ".join(K.pins_why(**GOOD, staged=str(tmp_path)))
    assert "card_clock.py is sha256" in why and "release_proof.py is absent" in why and "card_clock_timed.py" not in why


# ------------------------------------------------------------------ Unsloth's engagement
def test_the_registered_counts_read_engaged_and_the_detail_carries_them(arms):
    for key in (GATES[1], UV, UV2):
        r, prof = copy.deepcopy(arms[key])
        r["_profile_file"] = prof
        v, why, x = K.engagement(T, r)
        assert v == "ENGAGED", why
        assert x["F"] == [300, 288, 310] and x["P"] == 192 and x["got"] == {**LAUNCHES, "aten::_grouped_mm": 0} == x["want"]


def test_an_arm_that_keeps_no_layer_has_its_own_exact_counts(arms):
    """F = 384 on all three steps: 1,152 / 2,304 / 768 a step, amendment 85's worked figures."""
    r, prof = copy.deepcopy(arms[EXTRAS[2]])
    r["_profile_file"] = prof
    assert K.engagement(T, r)[0] == "ENGAGED"
    assert K.engagement(T, r)[2]["want"] == {"_nf4_grouped_kernel": 3 * 1152, "_grouped_gemm_kernel": 3 * 2304, "_grouped_wgrad_kernel": 3 * 768, "aten::_grouped_mm": 0}


def _count(name, change):
    def fn(r, p):
        for x in p["top_device"]:
            if x["name"] == name:
                x["count"] = change(x["count"])
    return fn


def _all_kernels(factor):
    def fn(r, p):
        for x in p["top_device"]:
            if x["name"] in LAUNCHES:
                x["count"] = int(x["count"] * factor)
    return fn


def _drop_kernel(r, p):
    p["top_device"] = [x for x in p["top_device"] if x["name"] != "_nf4_grouped_kernel"]


def _drop_from_a_full_list(r, p):
    _drop_kernel(r, p)
    p["top_device"] += [dict(p["top_device"][-1], name=f"other {i}") for i in range(80 - len(p["top_device"]))]


def _torch_op(r, p):
    p["top_cpu"][-1].update(name="aten::_grouped_mm", count=1)


def _backend(name, n=1):
    return lambda r, p: r["kernel_calls_all"][23].update({name: n})


def _forwards(step, f):
    def fn(r, p):
        r["kernel_calls_per_step"][step - 1] = f
        r["kernel_calls_all"][step - 1].update(moe_bnb4bit_backend=f, unsloth_grouped_mm=f)
    return fn


def _heavy(r, p):
    r["microbatch_padded_len"][23][0] = 513             # 2 rows x 513 tokens = 1,026 slots


MISMATCH = {"one launch more of each": _count("_nf4_grouped_kernel", lambda c: c + 1), "one fewer weight gradient": _count("_grouped_wgrad_kernel", lambda c: c - 1),
            "twice the launches": _all_kernels(2), "half of them bypassed": _all_kernels(0.5), "the kernel is absent from a short list": _drop_kernel, "the torch op ran": _torch_op,
            "one more forward than launches": _forwards(24, 289), "fewer forwards than layers": _forwards(23, 191), "more than every layer twice": _forwards(25, 385),
            "the per-expert loop ran": _backend("unsloth_loop"), "the manual fallback ran": _backend("manual_grouped_mm"), "torch's grouped product ran": _backend("torch_grouped_mm"),
            "a forward left the grouped backend": _backend("unsloth_grouped_mm", 287)}
UNREAD = {"the kernel is cut from a full list": _drop_from_a_full_list, "a profiled step is over the slot cap": _heavy,
          "no forward counts": lambda r, p: r.update(kernel_calls_per_step=None), "another counter": lambda r, p: r.update(kernel_counter_key="experts_forward"),
          "a boolean count": _count("_nf4_grouped_kernel", lambda c: True), "no lengths": lambda r, p: r.update(microbatch_padded_len=None)}


@pytest.mark.parametrize("name", sorted(MISMATCH))
def test_every_count_off_the_source_is_a_mismatch_and_ends_without_an_answer(run, name):
    run.edit(UV, MISMATCH[name])
    v, why, x = K.engagement(T, K.load_arm(str(run.dir), *UV))
    assert v == "MISMATCH" and x["got"], why
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and any("engagement MISMATCH" in w for w in res["why"])
    text = K.render(T, str(run.dir))
    assert "gave no valid reading. No side is named, and no ratio is given." in text and not re.search(r"\d+\.\d+x", text)
    assert f"_grouped_gemm_kernel {x['got']['_grouped_gemm_kernel']}" in text           # the counts are published
    assert dict((p, v) for p, v, _ in K.predictions(T, str(run.dir), res))["P239"] == "FALSIFIED"


@pytest.mark.parametrize("name", sorted(UNREAD))
def test_a_count_that_cannot_be_read_is_unread_and_never_a_mismatch(run, name):
    run.edit(UV, UNREAD[name])
    assert K.engagement(T, K.load_arm(str(run.dir), *UV))[0] == "UNREAD"
    res = _score(run)
    assert res["verdict"] == "NOT_READ"
    assert dict((p, v) for p, v, _ in K.predictions(T, str(run.dir), res))["P239"] == "UNTESTED"


# ------------------------------------------------------------------ the rule
def test_a_whole_run_reads_and_the_general_predicates_pass_every_arm(run):
    res = _score(run)
    assert res["verdict"] == "READ", res["why"]
    assert res["gate"] and [x["why"] for x in res["rows"]] == [[]] * 4
    assert res["measures"]["gpu"]["draws"]["e4b"][0] == pytest.approx(5715.8 / 3) and res["measures"]["wall"]["draws"]["unsloth"][0] == 1.3303
    assert res["headline"] == "unsloth"
    assert {p: v for p, v, _ in K.predictions(T, str(run.dir), res)} == {"P239": "HELD", "P240": "HELD", "P241": "HELD"}


CASES = {   # name: (gpu for A, gpu for B, wall for A, wall for B) -> (gpu state, wall state, is B named)
    "both ahead": ((1000, 1010), (800, 808), (2.0, 2.02), (1.6, 1.62), "AHEAD", "AHEAD", True),
    "gpu ahead, wall under the bar the same way": ((1000, 1010), (800, 808), (2.0, 2.02), (1.95, 1.96), "AHEAD", "NO_DIFFERENCE", True),
    "gpu ahead, wall under the bar the other way": ((1000, 1010), (800, 808), (1.95, 1.96), (2.0, 2.02), "AHEAD", "NO_DIFFERENCE", False),
    "gpu one way, wall the other": ((1000, 1010), (800, 808), (1.6, 1.62), (2.0, 2.02), "AHEAD", "AHEAD", False),
    "neither passes the bar": ((1000, 1010), (980, 985), (2.0, 2.02), (1.97, 1.96), "NO_DIFFERENCE", "NO_DIFFERENCE", False),
    "gpu draws apart": ((1000, 1100), (800, 808), (2.0, 2.02), (1.6, 1.62), "UNSTABLE", "AHEAD", False),
    "wall draws apart": ((1000, 1010), (800, 808), (2.0, 2.02), (1.5, 1.62), "AHEAD", "UNSTABLE", False),
}


@pytest.mark.parametrize("b", ["unsloth", "e4b"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_every_result_reads_from_both_directions(run, name, b):
    """The same figures with the sides exchanged give the same states and exchange the named side. No clause can favour one of them."""
    ga, gb, wa, wb, gpu, wall, named = CASES[name]
    _figures(run, *((*ga, *gb), (*wa, *wb)) if b == "unsloth" else ((*gb, *ga), (*wb, *wa)))
    res = _score(run)
    assert res["verdict"] == "READ", res["why"]
    assert (res["measures"]["gpu"]["state"], res["measures"]["wall"]["state"]) == (gpu, wall)
    assert res["headline"] == (b if named else None)
    text = K.sentences(res)
    assert (re.search(r"\d+\.\d\dx .* GPU time a step.* and \d+\.\d\dx its wall time", text[0]) is not None) is named       # a ratio is always the pair
    assert ("no side is named" in text[0]) is not named
    if named:
        slow = "Unsloth" if b == "e4b" else "e4b"
        assert f": {slow} took " in text[0]


def test_swapping_the_two_sides_swaps_only_the_names():
    for ga, gb, *_ in CASES.values():
        x, y = K.measure(ga, gb), K.measure(gb, ga)
        assert x["state"] == y["state"] and x["median"]["e4b"] == y["median"]["unsloth"] and (x["ahead"], y["ahead"]) in (("unsloth", "e4b"), ("e4b", "unsloth"), (None, None))


@pytest.mark.parametrize("low, state", [(950.0, "AHEAD"), (950.1, "NO_DIFFERENCE")])
def test_the_bar_is_five_percent_of_the_slower_side(low, state):
    assert K.measure((1000, 1000), (low, low))["state"] == state
    assert K.measure((low, low), (1000, 1000))["state"] == state


def test_a_side_that_reads_ahead_has_both_draws_below_both_of_the_others():
    """The two bars together leave no room for overlapping draws, so the rule needs no clause of its own for that."""
    ahead = 0
    for a in range(0, 60, 2):
        for b in range(880, 1060, 2):
            for w in range(0, 60, 2):
                m = K.measure((1000, 1000 + a), (b, b + w))
                if m["ahead"]:
                    ahead += 1
                    other = "e4b" if m["ahead"] == "unsloth" else "unsloth"
                    assert max(m["draws"][m["ahead"]]) < min(m["draws"][other]), m
    assert ahead > 1000


@pytest.mark.parametrize("better", ["e4b", "unsloth"])
def test_a_quality_gap_names_no_side_whichever_is_better(run, better):
    for key in (ED, ED2) if better == "unsloth" else (UV, UV2):
        run.edit(key, lambda r, p: r.update(eval_loss_final=r["eval_loss_final"] + 0.02))
    res = _score(run)
    assert res["verdict"] == "QUALITY_DIFFERS" and res["headline"] is None
    assert "so no side is named" in K.sentences(res)[0] and not re.search(r"\d+\.\d+x", " ".join(K.sentences(res)))


def test_forwards_that_differ_between_two_draws_are_reported_and_not_void(run):
    def fn(r, p):
        _forwards(23, 310)(r, p)
        for name, add in (("_nf4_grouped_kernel", 20), ("_grouped_gemm_kernel", 40)):
            _count(name, lambda c, a=add: c + a)(r, p)
    run.edit(UV2, fn)
    res = _score(run)
    assert res["verdict"] == "READ", res["why"]
    assert "| ckpt_unsloth_m_fv | 23 to 25 | 300/288/310 |" in K.render(T, str(run.dir)) and "| ckpt_unsloth_m_fv_d2 | 23 to 25 | 310/288/310 |" in K.render(T, str(run.dir))


def _pop(*keys):
    def fn(r, p):
        for k in keys:
            r.pop(k, None)
    return fn


DRAW_FAULTS = {
    "an arm that ran out of memory": (lambda r, p: r.update(status="oom", reason="OOM at step 9"), "did not finish"),
    "frozen weights changed": (lambda r, p: r.update(C1_bit_exact=False, status="c1_failed"), "C1 FAILED"),
    "another torch": (lambda r, p: r["env"].update(torch="2.14.1+cu130"), "torch '2.14.1+cu130', not the pinned"),
    "another release": (lambda r, p: r["env"].update(unsloth="2026.1.1"), "unsloth '2026.1.1', not the pinned"),
    "another stack": (lambda r, p: r["env"].update(transformers="5.17.0"), "transformers '5.17.0', not the pinned"),
    "a setting in the arm's environment": (lambda r, p: r["env"]["unsloth_env"].update(UNSLOTH_MOE_NF4_AUTOTUNE="1"), "UNSLOTH_MOE_NF4_AUTOTUNE"),
    "no stamps": (_pop("arm_hook"), "step stamps"),
    "another hook": (lambda r, p: r["arm_hook"].update(sha256="0" * 64), "step stamps"),
    "a NaN wall time": (lambda r, p: r.update(s_per_step_median_11plus=float("nan")), "s_per_step_median_11plus nan"),
    "an infinite held-out loss": (lambda r, p: r.update(eval_loss_final=float("inf")), "eval_loss_final inf"),
    "a NaN GPU time": (lambda r, p: p["summary"].update(device_ms=float("nan")), "GPU time"),
    "a re-derived GPU time": (lambda r, p: p["summary"].update(device_ms_method="kernels_only_derived"), "GPU time"),
    "another window": (lambda r, p: r.update(profile_warm=20), "not 3 after 22"),
    "a short run": (lambda r, p: r.update(steps=59, losses=r["losses"][:59]), "step count"),
    "other tokens": (lambda r, p: r["tokens"].update(sha256="0" * 64), "tokens sha differs"),
}


@pytest.mark.parametrize("name", sorted(DRAW_FAULTS))
@pytest.mark.parametrize("key", [ED2, UV2], ids=["e4b", "unsloth"])
def test_one_faulty_draw_leaves_the_run_without_a_reading(run, name, key):
    fn, want = DRAW_FAULTS[name]
    run.edit(key, fn)
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and any(want in w for w in res["why"]), res["why"]
    assert res["headline"] is None and not res["measures"]
    K.render(T, str(run.dir))


def test_e4b_without_its_chunked_loss_or_with_a_refusal_is_not_read(run):
    run.edit(ED, lambda r, p: r["chunked_lm_loss"].update(runtime_refusals=1))
    run.edit(ED2, lambda r, p: r.update(chunked_lm_loss=None))
    assert sum("chunked loss" in w for w in _score(run)["why"]) == 2


@pytest.mark.parametrize("clock, want", [({"mhz": 2400}, "card REFUSE"), ({"mask": 0x40}, "card REFUSE"), ({"mhz": 180}, "card UNREAD")])
def test_a_slow_slowed_or_unread_card_leaves_the_run_without_a_reading(run, clock, want):
    run.edit(UV, lambda r, p: None, **clock)
    assert any(want in w for w in _score(run)["why"])


def test_a_receipt_or_a_profile_under_another_arms_name_is_refused(run):
    base = run.dir / "qwen3pos85_unsloth_ckpt_unsloth_m_fv"
    base2 = f"{base}_d2"
    Path(f"{base2}_profile.json").write_text(Path(f"{base}_profile.json").read_text())
    assert any("not this receipt's own" in w for w in _score(run)["why"])
    Path(f"{base2}.json").write_text(Path(f"{base}.json").read_text())
    assert any("did not finish" in w and "the receipt under this name is" in w for w in _score(run)["why"])


@pytest.mark.parametrize("missing", ["POS85_PINS", "RELEASE_PROOF fastcheck", "RELEASE_PROOF binding", "POS85_KNOB_ENV", "CARD_CLOCK", "SINGLE_THREAD"])
@pytest.mark.parametrize("how", ["absent", "twice"])
def test_every_box_record_must_be_there_once(run, missing, how):
    p = run.dir / "summary.txt"
    lines = p.read_text().splitlines()
    got = [ln for ln in lines if ln.startswith(missing)]
    p.write_text("\n".join([ln for ln in lines if how == "twice" or ln not in got] + (got if how == "twice" else [])) + "\n")
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and res["why"] == K.box_why(str(run.dir))[1] and res["why"]


@pytest.mark.parametrize("change", [{"pass": False}, {"rule": None}, {"floor_mhz": 2600.0}, {"stock_watts": 450.0}, {"mode": "soft"}])
def test_a_burn_of_another_rule_floor_or_limit_is_no_burn(run, change):
    p = run.dir / "summary.txt"
    burn = json.loads(re.search(r"^CARD_CLOCK (.*)$", p.read_text(), re.M).group(1))
    p.write_text(re.sub(r"^CARD_CLOCK .*$", "CARD_CLOCK " + json.dumps({**burn, **change}), p.read_text(), flags=re.M))
    assert any("no single passing burn" in w for w in _score(run)["why"])


def test_a_proof_a_version_and_a_knob_off_the_kit_are_box_failures(run):
    p = run.dir / "release_proof_pos85_binding.json"
    p.write_text(p.read_text().replace('"record_equal": true', '"record_equal": false', 1))
    v = run.dir / "versions.txt"
    v.write_text(v.read_text().replace(f"triton(t212) {STACK['triton']}", "triton(t212) 0.0.1"))
    s = run.dir / "summary.txt"
    s.write_text(s.read_text().replace("POS85_KNOB_ENV none", "POS85_KNOB_ENV UNSLOTH_MOE_NF4_AUTOTUNE"))
    why = " ".join(K.box_why(str(run.dir))[1])
    assert f"no single proof that experts4bit-qlora {K.PINS['experts4bit-qlora']}" in why and f"triton(t212) {STACK['triton']}" in why and "POS85_KNOB_ENV" in why


# ------------------------------------------------------------------ the gate, and the profiler's own effect
def test_the_gate_passes_a_whole_run_and_reads_a_short_clock_log_as_no_fault(run):
    assert K.gate(T, str(run.dir)) == (True, [])
    log = run.dir / "gpuclk_qwen3pos85_unsloth_ckpt_unsloth_m_fv_gate.txt"
    log.write_text("".join(log.read_text().splitlines(True)[:18]))                      # under 20 busy samples: too few to judge
    assert K.gate(T, str(run.dir))[0]


@pytest.mark.parametrize("key, fn, clock, want", [
    (GATES[1], MISMATCH["one launch more of each"], {}, "engagement MISMATCH"), (GATES[1], _pop("arm_hook"), {}, "step stamps"),
    (GATES[0], DRAW_FAULTS["another release"][0], {}, "not the pinned"), (GATES[0], lambda r, p: None, {"mhz": 2400}, "card REFUSE"),
    (GATES[1], DRAW_FAULTS["an arm that ran out of memory"][0], {}, "did not finish")])
def test_a_gate_arm_that_fails_stops_the_rule_whatever_the_draws_say(run, key, fn, clock, want):
    run.edit(key, fn, **clock)
    passed, why = K.gate(T, str(run.dir))
    assert not passed and any(want in w for w in why), why
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and res["why"][0].startswith("the gate failed") and not res["measures"]


def _stop_after(step):
    def fn(r, p):
        for i in range(step, len(r["kernel_calls_per_step"])):
            r["kernel_calls_per_step"][i] = 384
            r["kernel_calls_all"][i].update(moe_bnb4bit_backend=384, unsloth_grouped_mm=384)
    return fn


@pytest.mark.parametrize("key", [GATES[1], UV], ids=["gate", "draw"])
def test_layers_that_stop_being_kept_after_the_profiler_leave_the_run_without_a_reading(run, key):
    run.edit(key, _stop_after(25))
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and any("the profiler may have switched that off" in w for w in res["why"]), res["why"]


def test_an_arm_that_keeps_no_layer_at_all_is_not_blamed_on_the_profiler(arms):
    assert K.planner_stopped(arms[EXTRAS[2]][0]) == "" and K.planner_stopped(arms[UV][0]) == ""


def test_the_gates_command_prints_one_line_and_an_exit_code(run):
    cmd = [sys.executable, str(TC1 / "pos85.py"), "gate", str(run.dir)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert (p.returncode, p.stdout) == (0, "POS85_GATE PASS\n"), p.stderr
    run.edit(GATES[1], MISMATCH["twice the launches"])
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 1 and p.stdout.startswith("POS85_GATE FAIL unsloth: engagement MISMATCH") and p.stdout.count("\n") == 1


# ------------------------------------------------------------------ the report
def test_the_report_carries_every_arm_and_never_ranks_the_peaks(run):
    text = K.render(T, str(run.dir))
    for key in (*GATES, *DRAWS, *EXTRAS):
        assert f"| {'/'.join(key)} |" in text
    assert "11 of the 60 steps hold a micro-batch over 1,024 token slots" in text and "6, 18, 22, 27, 32, 36, 38, 40, 52, 54, 58" in text
    assert "**Peak memory is reported and not ranked.**" in text and "UNSLOTH_GC_KEEP_LAYERS=0" in text
    for s in K.sentences(_score(run)):
        assert "GB" not in s and "peak" not in s.lower() and "memory" not in s.lower()
    heavy = next(ln for ln in text.splitlines() if ln.startswith("| ckpt_unsloth_m_fv_s22 | 22 to 22 |"))
    assert "| 384 | _nf4_dequant_kernel 77, _grouped_gemm_kernel 1234, " in heavy and heavy.endswith("aten::_grouped_mm 0 | none |")
    assert "| 288 to 384, median 296 | 0 to 96, median 88 | 2880 (PASS) |" in text and "| 384 | 0 | 2880 (PASS) |" in text      # no first step in either


def test_an_extra_arm_that_fails_or_never_ran_changes_nothing(run):
    want = _score(run)
    run.edit(EXTRAS[1], _all_kernels(3))
    run.edit(EXTRAS[2], lambda r, p: r.update(status="oom", reason="OOM"))
    (run.dir / "qwen3pos85_e4b_fused_attn4_m_fd_s22.json").unlink()
    got = _score(run)
    assert (got["verdict"], got["headline"], got["measures"]) == (want["verdict"], want["headline"], want["measures"])
    text = K.render(T, str(run.dir))
    assert "unsloth/ckpt_unsloth_m_fv_keep0 (reported only): did not finish (oom)" in text and "e4b/fused_attn4_m_fd_s22 (reported only): did not finish (no receipt)" in text


def test_an_empty_run_still_gives_a_report(tmp_path):
    text = K.render(T, str(tmp_path))
    assert "**Rule: NOT_READ**" in text and not re.search(r"\d+\.\d+x", text) and "| P240 | **UNTESTED** |" in text


# ------------------------------------------------------------------ the box script
def _cut(start, end):
    at = RUN.index(start)
    return RUN[at:RUN.index(end, at) + len(end)]


SAY = 'say(){ echo "SAY $*"; }\nfinish(){ echo "FINISH $1"; exit $1; }\n'


def _bash(script, cwd, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "NF4_QLORA_", "GNF4_", "TC1_", "UNSLOTH_", "PYTHONPYCACHEPREFIX", "RELEASE_PROOF"))}
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=cwd, env={**clean, **env})


def _stage(w):
    (w / "logs").mkdir(parents=True, exist_ok=True)
    for src in (TC1 / "pos85.py", TC1 / "tc1_reduce.py", TC1 / "release_proof.py", COMMON / "card_clock.py", COMMON / "card_clock_timed.py"):
        (w / src.name).write_bytes(src.read_bytes())
    return w


PINS = _cut('case " $FAMILIES " in *" qwen3pos85 "*)\n  why=$(python3', "\nesac\n")


def test_the_box_refuses_every_wrong_pin_before_any_install(tmp_path):
    w = _stage(tmp_path / "w")
    names = {"families": "FAMILIES", "e4b_sha": "E4B_SHA", "gnf4_sha": "GNF4_SHA", "unsloth": "TC1_UNSLOTH_VERSION", "zoo": "TC1_UNSLOTH_ZOO_VERSION", "e4b_env": "TC1_E4B_ENV",
             "extra_env": "TC1_ARM_EXTRA_ENV"}

    def box(**change):
        (w / "summary.txt").unlink(missing_ok=True)
        assigns = "".join(f"{names[k]}={shlex.quote(v)}\n" for k, v in {**GOOD, **change}.items())
        p = _bash(f"{SAY}W={w}\n{assigns}{PINS}echo PASSED\n", w)
        return p, (w / "summary.txt").read_text()
    p, summary = box()
    assert p.returncode == 0 and "PASSED" in p.stdout and summary == K.pins_line() + "\n", p.stdout + p.stderr
    for change, want in WRONG:
        if change.get("families") == "":
            continue                                                                   # not this box at all
        p, summary = box(**change)
        assert p.returncode == 78 and "PASSED" not in p.stdout and "BOX_REFUSED pos85_pins" in summary and want in summary, (change, p.stdout)
    (w / "card_clock_timed.py").write_text("x")
    p, summary = box()
    assert p.returncode == 78 and "card_clock_timed.py is sha256" in summary
    assert RUN.index("BOX_REFUSED pos85_pins") < RUN.index("pip(e4b) rc=")


FLOORS = _cut("# TC1 amendment 85's host floors", "\nesac\n")


@pytest.mark.parametrize("mops, burn, rc", [("29.36", 0, 0), ("12.00", 0, 18), ("", 0, 18), ("29.36", 18, 18), ("29.36", 142, 18)])
def test_the_host_floors(tmp_path, mops, burn, rc):
    w = _stage(tmp_path / "w")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "python3").write_text(f"#!/usr/bin/env bash\ncase \"$*\" in *card_clock_timed.py*burn*) echo \"ARGS $*\" >> {tmp_path}/args; echo 'CARD_CLOCK {{}}'; exit {burn};; "
                                  f"*) exec {sys.executable} \"$@\";; esac\n")
    (bin_ / "python3").chmod(0o755)
    consts = re.search(r"^POS85_CLOCK_FLOOR=\d+; POS85_STOCK_WATTS=\d+", RUN, re.M).group(0)
    p = _bash(f"export PATH={bin_}:$PATH\n{SAY}single_thread_mops(){{ echo '{mops}'; }}\nW={w}\nFAMILIES=qwen3pos85\nPOS77_MIN_MOPS=15\n{consts}\n{FLOORS}echo PASSED\n", w)
    summary = (w / "summary.txt").read_text()
    assert p.returncode == rc and ("PASSED" in p.stdout) is (rc == 0) and ("BOX_REFUSED" in summary) is (rc != 0), p.stdout + p.stderr
    args = (tmp_path / "args").read_text() if (tmp_path / "args").exists() else ""
    assert ("--floor 2700 --stock-watts 575 --seconds 20" in args) is (mops == "29.36")
    assert (K.CLOCK_FLOOR, K.STOCK_WATTS, K.MIN_MOPS) == (2700, 575, 15) and re.search(r"POS77_MIN_MOPS=15\b", RUN)


PROOF = _cut("pos85_release_proof(){", "\n  return 0; }\n")


def test_the_two_proofs_run_at_the_pins_and_only_the_binding_one_is_exported(tmp_path):
    w = _stage(tmp_path / "w")
    py = tmp_path / "py"
    py.write_text(f"#!/usr/bin/env bash\necho \"$PWD|$PYTHONPYCACHEPREFIX|$RELEASE_PROOF_FRESH_PYCACHE|$(ls -A $PYTHONPYCACHEPREFIX | wc -l | tr -d ' ')|$*\" >> {tmp_path}/calls\n"
                  "[ -n \"${FAKE_FAIL:-}\" ] && { echo 'refused: a file differs' >&2; exit 1; }\necho '{}'\n")
    py.chmod(0o755)
    body = f"{SAY}W={w}\nPY_UNS={py}\n{PROOF}pos85_release_proof fastcheck; echo \"RC=$? ${{PYTHONPYCACHEPREFIX:-none}}\"\npos85_release_proof binding; echo \"RC=$? ${{PYTHONPYCACHEPREFIX:-none}}\"\n"
    p = _bash(body, w, E4B_SHA="a", GNF4_SHA="b")
    calls = [ln.split("|") for ln in (tmp_path / "calls").read_text().splitlines()]
    pins = PIN_ARGS
    assert [c[4] for c in calls] == [f"{w}/release_proof.py {pins}"] * 2 and calls[0][1] != calls[1][1]
    assert all(os.path.realpath(c[0]) == os.path.realpath(w) and c[1] == c[2] and c[1].startswith("/tmp/tc1-pycache-") and c[3] == "0" for c in calls)    # each prefix is empty
    assert re.findall(r"RC=(\d) (\S+)", p.stdout) == [("0", "none"), ("0", calls[1][1])], p.stdout + p.stderr
    summary = (w / "summary.txt").read_text()
    assert f"RELEASE_PROOF binding OK {pins} pycache_prefix {calls[1][1]}" in summary and summary.count("POS85_KNOB_ENV none") == 1
    p = _bash(body, w, FAKE_FAIL="1")
    assert re.findall(r"RC=(\d)", p.stdout) == ["1", "1"] and "RELEASE_PROOF binding FAILED rc=1 refused: a file differs" in (w / "summary.txt").read_text()


@pytest.mark.parametrize("uns, t212, proof, rc", [(1, 1, 0, 0), (0, 1, 0, 9), (1, 0, 0, 9), (1, 1, 1, 9)])
def test_no_arm_runs_without_both_installs_and_the_binding_proof(tmp_path, uns, t212, proof, rc):
    line = next(ln for ln in RUN.splitlines() if ln.startswith('[ "$FAMILIES" = qwen3pos85 ] && { {'))
    p = _bash(f"{SAY}FAMILIES=qwen3pos85 UNS_OK={uns} T212_OK={t212}\npos85_release_proof(){{ return {proof}; }}\n{line}\necho ARMS\n", tmp_path)
    assert p.returncode == rc and ("ARMS" in p.stdout) is (rc == 0)
    assert RUN.index("pos85_release_proof(){") < RUN.index("pos85_release_proof fastcheck") < RUN.index(line) < RUN.index('for FAM in $FAMILIES; do case "$FAM" in')


INSTALL = "if" + _cut('elif [ "$UNS_OK" = 1 ] && [ "$FAMILIES" = qwen3pos85 ]; then', '\nelif [ "$UNS_OK" = 1 ]; then')[4:].rsplit("\nelif", 1)[0] + "\nfi\n"


@pytest.mark.parametrize("fail, ok", [("", 1), ("pip", 0), ("tripwire", 0), ("proof", 0)])
def test_the_install_takes_both_of_ours_from_the_index_and_any_failure_leaves_the_arms_off(tmp_path, fail, ok):
    w = _stage(tmp_path / "w")
    py = tmp_path / "py"
    py.write_text(f"#!/usr/bin/env bash\necho \"$*\" >> {tmp_path}/calls\ncase \"$*\" in *'pip install'*) exit {int(fail == 'pip')};; *tripwire*) echo said; exit {int(fail == 'tripwire')};; esac\n")
    py.chmod(0o755)
    p = _bash(f"{SAY}W={w}\nPY_UNS={py}\nFAMILIES=qwen3pos85\nUNS_OK=1\nT212_OK=0\npos85_release_proof(){{ echo \"PROOF $1\"; return {int(fail == 'proof')}; }}\n{INSTALL}echo \"T212=$T212_OK [$T212_REASON]\"\n", w)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert f"T212={ok}" in p.stdout, p.stdout + p.stderr
    pip = calls[0]
    assert "--index-url https://pypi.org/simple" in pip and OURS in pip and "git+" not in pip
    assert "--only-binary experts4bit-qlora,grouped-nf4-gemm" in pip and "torchao" not in pip and f"triton=={STACK['triton']}" in pip
    assert ("PROOF fastcheck" in p.stdout) is (fail in ("", "proof"))


def test_unsloths_own_install_carries_the_whole_stack():
    line = next(ln for ln in RUN.splitlines() if ln.startswith('  [ "$FAMILIES" = qwen3pos85 ] && UNS_PINS=('))
    p = _bash(f"W={TC1}\nFAMILIES=qwen3pos85\nUNS_PINS=()\n{line}\necho \"${{#UNS_PINS[@]}} ${{UNS_PINS[*]}}\"\n", TC1)
    assert p.stdout.split() == ["7", *(f"{k}=={STACK[k]}" for k in ("bitsandbytes", "peft", "accelerate", "transformers", "trl", "triton", "torchao"))]


FAMILY = _cut("tc1_pos85_family(){", "free_family $FAM ${MID//\\//--}; }\n")


def _family(tmp_path, arms, gate="real", spoil=None):
    """The family function with the real gate and reduce, and arms that write the fixtures' receipts."""
    w, src = _stage(tmp_path / "w"), tmp_path / "src"
    src.mkdir()
    _box(w)
    for key, (r, prof) in arms.items():
        r, prof = copy.deepcopy((r, prof))
        if spoil and key == spoil[0]:
            spoil[1](r, prof)
            _sync("_".join(key), r, prof)
        _put(src, r, prof)
    py = sys.executable
    if gate == "crash":
        py = tmp_path / "py"
        py.write_text("#!/usr/bin/env bash\necho 'POS85_GATE PASSED?'\nexit 1\n")
        py.chmod(0o755)
    script = (f"{SAY}W={w}\nPY_E4B={py}\nMATCHED_SEED=3407 UT7=ut7\ntc1_prepare(){{ echo \"ALL $5\"; TOK=tok TS=ts; }}\ncan_run(){{ return 0; }}\nfree_family(){{ :; }}\n"
              "sha256sum(){ shasum -a 256 \"$1\"; }\n"
              f"arm(){{ echo \"ARM venv=${{E4B_VENV:-}} extra=${{TC1_ARM_EXTRA_ENV:-}} hook=$TC1_ARM_HOOK:$TC1_ARM_HOOK_SHA256 $*\"; cp {src}/*qwen3pos85_$2_$3.* {src}/*qwen3pos85_$2_$3_profile.json $W/; echo \"$1/$2/$3 rc=0 CELL OK\" >> summary.txt; }}\n"
              "draw2(){ local f=$1 s=$2 t=$3; shift 3; arm $f $s ${t}_d2 \"$@\"; }\nstubw(){ echo \"STUB $*\"; }\n"
              + FAMILY + f"cd {w}\ntc1_pos85_family qwen3pos85 M R 1 2 3\necho \"HOOK_AFTER=${{TC1_ARM_HOOK:-none}}\"\n")
    return _bash(script, w), w


def _arm_lines(out):
    return [(m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)) for m in re.finditer(r"^ARM venv=(\S*) extra=(\S*) hook=(\S+) qwen3pos85 (\S+ \S+) (.*)$", out, re.M)]


def test_the_family_runs_the_gate_then_abba_then_the_reported_only_arms(tmp_path, arms):
    p, w = _family(tmp_path, arms)
    got = _arm_lines(p.stdout)
    assert [g[3] for g in got] == [" ".join(k) for k in (*GATES, *DRAWS, *EXTRAS)], p.stdout + p.stderr
    assert "ALL e4b:fused_attn4_m_fd_gate:fused unsloth:ckpt_unsloth_m_fv_gate:unsloth e4b:fused_attn4_m_fd:fused unsloth:ckpt_unsloth_m_fv:unsloth unsloth:ckpt_unsloth_m_fv_d2:unsloth e4b:fused_attn4_m_fd_d2:fused" in p.stdout
    hook = "card_clock_timed:make:" + K.HELPER_SHA256["card_clock_timed"]
    for venv, extra, h, arm, flags in got:
        assert h == hook and venv == ("t212" if arm.startswith("e4b") else "")
        assert extra == ("UNSLOTH_GC_KEEP_LAYERS=0" if arm.endswith("_keep0") else "")
        assert "--adapter-dtype fp32 --lora-init matched:3407" in flags
        assert (("--attn-4bit 1" in flags) if arm.startswith("e4b") else ("--grad-ckpt unsloth --unsloth-targets ut7 --unsloth-moe-backend grouped_mm" in flags))
        want = "--profile-steps 1 --profile-warm 21 --steps 22" if arm.endswith("_s22") else "--profile-steps 3 --profile-warm 22" + (" --steps 28" if arm.endswith("_gate") else "")
        assert flags.endswith(want)
    # one side's flags are the same in the gate, both draws and the extra arms, but for the window and the length
    for side in ("e4b", "unsloth"):
        assert len({re.sub(r" --profile-steps .*", "", g[4]) for g in got if g[3].startswith(side)}) == 1
    summary = (w / "summary.txt").read_text()
    assert "POS85_GATE PASS\n" in summary and "QWEN3POS85 DONE" in summary and "STUB" not in p.stdout and "HOOK_AFTER=none" in p.stdout
    assert K.score(T, str(w))["verdict"] == "READ"


@pytest.mark.parametrize("how", ["a mismatch", "a crash"])
def test_a_failed_gate_runs_no_draw_and_the_box_still_ends_with_a_reading_of_nothing(tmp_path, arms, how):
    p, w = _family(tmp_path, arms, gate="crash" if how == "a crash" else "real", spoil=(GATES[1], MISMATCH["one launch more of each"]))
    assert [g[3] for g in _arm_lines(p.stdout)] == [" ".join(k) for k in GATES], p.stdout + p.stderr
    stubs = re.findall(r"^STUB qwen3pos85 (\S+) (\S+) (\S+) not_run", p.stdout, re.M)
    assert stubs == [(s, t, "fused" if s == "e4b" else "unsloth") for s, t in DRAWS]
    assert "QWEN3POS85 DONE" in (w / "summary.txt").read_text() and K.score(T, str(w))["verdict"] == "NOT_READ"


def test_the_box_reads_this_family_with_its_own_rule(run):
    line = _cut('if [ "$FAMILIES" = qwen3pos85 ]; then $PY_E4B $W/pos85.py reduce', "fi; tail -40 RESULTS.txt\n")
    _stage(run.dir)
    p = _bash(f"W={run.dir}\nPY_E4B={sys.executable}\nFAMILIES=qwen3pos85\nREDUCE_STEPS='--steps 60'\n{line}", run.dir)
    assert (run.dir / "RESULTS-tc1.md").read_text() == (run.dir / "RESULTS.txt").read_text() and "**Rule: READ**" in (run.dir / "RESULTS.txt").read_text(), p.stdout + p.stderr
    p = _bash(f"W={run.dir}\nPY_E4B=echo\nFAMILIES=qwen3\nREDUCE_STEPS='--steps 60'\n{line}", run.dir)
    assert p.stdout == f"{run.dir}/tc1_reduce.py {run.dir} --md {run.dir}/RESULTS-tc1.md --steps 60\n"           # every other family as before


def test_the_dispatch_runs_amendment_80s_model_at_its_pinned_revision():
    model = "Qwen/Qwen3-30B-A3B ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 5400 3600 3600;;"
    assert f"  qwen3pos80) tc1_pos80_family qwen3pos80 {model}" in RUN and f"  qwen3pos85) tc1_pos85_family qwen3pos85 {model}" in RUN


def test_the_reducer_leaves_every_other_family_as_it_was():
    fresh = _load(TC1 / "tc1_reduce.py", "tc1_reduce_fresh")
    assert fresh.OWN_ENGAGEMENT_FAMS == {"qwen3pos80"} and "qwen3pos85" not in fresh.EXPECTED and "qwen3pos85" not in fresh.FAMS


# ------------------------------------------------------------------ the tripwire over stand-in installs
def _site(tmp_path, versions, *, direct=(), cuda=True, dgrad=True, torch="2.12.1+cu130"):
    s = tmp_path / "site"
    for dist, v in versions.items():
        info = s / f"{dist.replace('-', '_')}-{v}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {v}\n")
        if dist in direct:
            (info / "direct_url.json").write_text("{}")
    (s / "torch.py").write_text(f"__version__ = {torch!r}\nclass cuda:\n    is_available = staticmethod(lambda: {cuda})\n")
    (s / "experts4bit_qlora.py").write_text("enable_fast_train = load_moe_4bit_streaming = None\n")
    (s / "nf4_qlora.py").write_text(f"def fused_grouped_lora(x{', dgrad_kernel=None' if dgrad else ''}): pass\n")
    p = subprocess.run([sys.executable, str(TC1 / "pos85.py"), "tripwire", str(tmp_path / "versions.txt")], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(s)})
    return p, ((tmp_path / "versions.txt").read_text() if (tmp_path / "versions.txt").exists() else "")


ASSERTED = {**K.PINS, "bitsandbytes": "0.51.0", "peft": "0.22.0", "accelerate": "1.16.0", "transformers": "5.18.0", "trl": "1.20.0", "triton": "3.7.1"}


def test_the_tripwire_passes_the_pins_and_writes_the_lines_the_rule_reads(tmp_path):
    p, versions = _site(tmp_path, ASSERTED)
    assert p.returncode == 0 and versions.splitlines() == K.version_lines(), p.stderr


@pytest.mark.parametrize("change, kw", [*(({k: "9.9.9"}, {}) for k in sorted(ASSERTED)), ({}, {"direct": ("grouped-nf4-gemm",)}), ({}, {"cuda": False}), ({}, {"dgrad": False}),
                                        ({}, {"torch": "2.14.1+cu130"})])
def test_the_tripwire_refuses_every_other_install(tmp_path, change, kw):
    p, versions = _site(tmp_path, {**ASSERTED, **change}, **kw)
    assert p.returncode != 0 and "tripwire:" in p.stderr and versions == ""


def test_the_knob_line_names_every_foreign_setting_and_only_those():
    env = {"E4B_SHA": "a", "GNF4_SHA": "b", "GNF4_SHA_B": "", "E4B_VENV": "", "E4B_RENT_RUN_ID": "x", "PATH": "/bin", "UNSLOTH_MOE_NF4_AUTOTUNE": "1", "NF4_QLORA_X": "1", "E4B_CHUNKED_LM_LOSS": "0"}
    assert K.knobs(env) == ["E4B_CHUNKED_LM_LOSS", "NF4_QLORA_X", "UNSLOTH_MOE_NF4_AUTOTUNE"]


# ------------------------------------------------------------------ the kit and the drive
TEMPLATE = json.loads((TC1 / "pos85_manifest_template.json").read_text())


def _drive(tmp_path, **override):
    """The template's command as the launcher runs it: one shell line, from the e4b checkout. ``override`` replaces an assignment in it."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "TC1_", "GNF4_"))}
    env.update(TC1_DRIVE_DRYRUN="1", E4B_RENT_SSH_HOST="fixture.invalid", E4B_RENT_SSH_PORT="22", E4B_RENT_SSH_OPTS="-o BatchMode=yes", E4B_RENT_RUN_DIR=str(tmp_path),
               E4B_RENT_RUN_ID="tc1-5090-pos85", E4B_RENT_DEADLINE_EPOCH=str(int(time.time()) + 7200), E4B_RENT_INSTANCE_ID="fixture-no-instance")
    line = TEMPLATE["command"].replace(" bash ", " " + "".join(f"{k}={shlex.quote(v)} " for k, v in override.items()) + "bash ")
    return subprocess.run(["sh", "-c", f"cd {shlex.quote(str(REPO))} && {line}"], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=60)


def test_the_templates_command_stages_every_file_the_box_opens(tmp_path):
    p = _drive(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    staged = set(re.search(r"DRYRUN stage \[(.*?)\]", p.stdout).group(1).split())
    assert {"pos85.py", "release_proof.py", "card_clock.py", "card_clock_timed.py", "tc1_run.sh", "tc1_arm.py", "tc1_reduce.py"} <= staged and "f15v2.py" not in staged


@pytest.mark.parametrize("override", [{"E4B_SHA": "cd" * 20}, {"GNF4_SHA": "ef" * 20}, {"TC1_UNSLOTH_VERSION": "2026.1.1"}, {"TC1_UNSLOTH_ZOO_VERSION": "2026.1.1"},
                                      {"TC1_E4B_ENV": "E4B_X=1"}, {"TC1_FAMILIES": "qwen3pos85 qwen3"}])
def test_the_drive_refuses_a_wrong_pin_before_it_stages_anything(tmp_path, override):
    p = _drive(tmp_path, **override)
    assert p.returncode == 78 and "refusing (amendment 85 pins)" in p.stdout and "DRYRUN stage" not in p.stdout, p.stdout + p.stderr


def test_the_templates_worst_case_is_under_the_ceiling_and_its_guards_name_real_text():
    rec, t = TEMPLATE["lane_record"], TEMPLATE
    assert rec["worst_usd"] == t["wallclock_h"] * t["usd_per_hour"] + t["download_gb"] * t["max_download_usd_per_gb"] == 5.5
    nonstart = 1470 / 3600 * t["usd_per_hour"] + 1.17 * t["max_download_usd_per_gb"]
    assert nonstart <= rec["nonstart_usd"] < nonstart + 0.01 and rec["lane_worst_usd"] == pytest.approx(rec["worst_usd"] + 3 * rec["nonstart_usd"]) and rec["lane_worst_usd"] <= 7.00
    for g in t["guards"]:
        if g["pattern"] != "### Amendment 85 ":                   # written when the maintainer registers the draft
            assert g["pattern"] in (REPO / g["path"]).read_text(), g


# ------------------------------------------------------------------ the text and the code are one kit
TEXT = (TC1 / "DRAFT-amendment-85.md").read_text()


def test_the_amendments_text_carries_the_codes_own_numbers():
    for want in (*K.PINS.values(), *K.STACK.values(), K.TORCH, K.E4B_SHA, K.GNF4_SHA, K.HELPER_SHA256["release_proof"], K.HELPER_SHA256["card_clock"],
                 K.HELPER_SHA256["card_clock_timed"], "**575 W**", "**2700 MHz**", "at most 1,024 token slots", "**192 <= F <= 384**", "steps 23, 24 and 25",
                 ", ".join(map(str, OVER_CAP)), "differ by more than 0.01", "`_nf4_grouped_kernel` | 2F + 2P | 1,152 |", "`_grouped_gemm_kernel` | 4F + 4P | 2,304 |",
                 "`_grouped_wgrad_kernel` | 4P | 768 |", "in the ten steps before the profiler"):
        assert want in TEXT, want
    assert (K.STEPS, K.WINDOW, K.GATE_STEPS, K.HEAVY_STEPS, K.HEAVY_WINDOW, K.SLOT_CAP, K.HELDOUT_MAX, K.BAR, K.BEFORE_PROFILER) == (60, (3, 22), 28, 22, (1, 21), 1024, 0.01, 0.05, 10)


def test_every_wheel_digest_stands_beside_its_own_wheel_in_the_text():
    for dist, digest in K.WHEEL_SHA256.items():
        assert f"| `{dist.replace('-', '_')}-{K.PINS[dist]}-py3-none-any.whl` | `{digest}` |" in TEXT, dist


def test_the_profiled_steps_hold_no_micro_batch_over_the_cap_and_step_22_holds_one(arms):
    assert K.over_cap(arms[ED][0]) == K.over_cap(arms[UV][0]) == OVER_CAP and not {23, 24, 25} & set(OVER_CAP)


# ------------------------------------------------------------------ one test for each break the rest let through
@pytest.mark.parametrize("f", [191, 385])
def test_a_forward_count_outside_its_range_is_a_mismatch_even_when_the_launches_agree_with_it(run, f):
    def fn(r, p):
        r["kernel_calls_per_step"][23] = f
        r["kernel_calls_all"][23].update(moe_bnb4bit_backend=f, unsloth_grouped_mm=f, experts_forward=f)
        total = sum(r["kernel_calls_per_step"][22:25])
        for x in p["top_device"]:
            if x["name"] in K.KERNELS:
                a, b = {"_nf4_grouped_kernel": (2, 384), "_grouped_gemm_kernel": (4, 768), "_grouped_wgrad_kernel": (0, 768)}[x["name"]]
                x["count"] = a * total + 3 * b
    run.edit(UV, fn)
    why = " ".join(_score(run)["why"])
    assert f"step 24: {f} expert forwards, outside 192 to 384" in why and "launched" not in why


def test_a_gate_arm_whose_stamps_cannot_be_used_fails_the_gate(run):
    """The hook ran at its pin and wrote a stamp too few: UNREAD for a fault of ours, not for a short run."""
    run.edit(GATES[0], lambda r, p: r["arm_hook"]["record"]["edges"].pop(5))
    ok, why = K.gate(T, str(run.dir))
    assert not ok and any("card UNREAD" in w for w in why), why


def test_a_receipt_that_names_another_arms_profile_is_refused(run):
    run.edit(UV2, lambda r, p: r["profile"].update(path="qwen3pos85_unsloth_ckpt_unsloth_m_fv_profile.json"), sync=False)
    assert any("the receipt's profile was written to" in w for w in _score(run)["why"])


def test_a_prediction_is_falsified_when_the_other_side_is_ahead(run):
    _figures(run, (500, 505, 900, 905), (4.0, 4.02, 7.0, 7.05))
    res = _score(run)
    assert res["headline"] and {p: v for p, v, _ in K.predictions(T, str(run.dir), res)} == {"P239": "HELD", "P240": "FALSIFIED", "P241": "FALSIFIED"}


def test_a_slow_host_in_the_records_is_a_box_failure(run):
    p = run.dir / "summary.txt"
    p.write_text(p.read_text().replace("SINGLE_THREAD 29.36 Mops", "SINGLE_THREAD 14.99 Mops"))
    assert any("single-thread speed" in w for w in _score(run)["why"])


def test_another_wheel_of_the_same_version_is_no_proof(run):
    p = run.dir / "release_proof_pos85_binding.json"
    p.write_text(p.read_text().replace(K.WHEEL_SHA256["unsloth"], "0" * 64))
    assert any("the registered wheel" in w and "unsloth 2026" in w for w in _score(run)["why"])
