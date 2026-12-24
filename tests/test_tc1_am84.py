"""TC1 amendment 84: amendment 80's box (qwen3pos80) read from the commit that will launch it. The rule reads amendment 81's at-source
device time as recorded, refuses anything a damaged receipt can carry, and pins the shared stack amendment 79's box ran.

The run directory is tests/test_tc1_pos80.py's, built from amendment 79's committed receipts; every damage is an edit of it. The box-side
pieces are cut from tc1_run.sh and run under bash and python with stubs. No GPU, network or model is needed.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TC1 = REPO / "bench" / "tc1"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T80 = _load(REPO / "tests" / "test_tc1_pos80.py", "tc1_pos80_fixture")
RED, F2, RUN, P79 = T80.RED, T80.F2, T80.RUN, T80.P79
A84 = T80.PREREG[T80.PREREG.index("### Amendment 84 "):]
ARMS = [("e4b", "fused_attn4_m_fd"), ("unsloth", "ckpt_unsloth_m_fv"), ("unsloth", "ckpt_unsloth_m_fv_d2"), ("e4b", "fused_attn4_m_fd_d2")]
STACK = {"bitsandbytes": "0.50.2", "peft": "0.21.2", "accelerate": "1.15.0", "transformers": "5.17.0"}
NAN, INF = float("nan"), float("inf")


def _legacy(fw, tag):
    return json.loads((P79 / "tc1" / f"qwen3pos79_{fw}_{tag}_profile.json").read_text())


def _edit(d, fw, tag, fn, profile=False, own=True):
    """Edit a receipt or its profile. A profile edit reaches the receipt's copy of the summary too, as if the arm had written it, so that
    the clause under test is the one that fires and not the comparison of the two; own=False edits the file alone."""
    p = d / f"qwen3pos80_{fw}_{tag}{'_profile' if profile else ''}.json"
    j = json.loads(p.read_text())
    out = fn(j)
    j = j if out is None else out
    p.write_text(json.dumps(j))
    if profile and own and isinstance(j, dict) and isinstance(j.get("summary"), dict):
        _edit(d, fw, tag, lambda r: r.update(profile={**j["summary"], "path": r["profile"]["path"]}))


def _agree(d):
    """Unsloth's second draw at its first's device time, so the rule runs to its last step instead of stopping at UNSTABLE."""
    first = json.loads((d / "qwen3pos80_unsloth_ckpt_unsloth_m_fv_profile.json").read_text())["summary"]["device_ms"]
    _edit(d, "unsloth", "ckpt_unsloth_m_fv_d2", lambda j: j["summary"].update(device_ms=first), profile=True)
    return d


def _read(d):
    F = RED.reduce_dir(str(d))
    rows = {(x["fw"], x["tag"]): x for x in F["qwen3pos80"]["rows"]}
    return RED.score_pos80(F, str(d)), rows, F


# ------------------------------------------------------------------ the figure
def test_the_method_is_the_one_the_live_arm_writes():
    arm = (TC1 / "tc1_arm.py").read_text()
    assert re.search(r'^DEVICE_MS_METHOD = "(\w+)"', arm, re.MULTILINE).group(1) == RED.POS80_DEVICE_METHOD == "kernels_only_at_source"
    assert "`device_ms_method` is exactly `kernels_only_at_source`" in A84


@pytest.mark.parametrize("fw, tag", ARMS)
def test_the_at_source_figure_is_the_subtraction_on_every_real_draw(fw, tag):
    legacy = _legacy(fw, tag)
    want, ann, _ = F2.kernels_only_device_ms(legacy)
    got = RED._pos80_device_ms(T80.at_source(legacy), F2)
    assert abs(got[0] - want) < 0.017 and abs(got[1] - ann) < 0.034                  # 0.05 ms of rounding over three steps
    assert f"| {want:.3f} | {got[0]:.3f} |" in A84                                    # the registration's table is these numbers
    assert legacy["summary"]["device_ms"] / 3 - got[0] > 50                           # and the span really is out


@pytest.mark.parametrize("fw, tag", ARMS)
def test_what_the_arm_itself_writes_for_these_rows_reads_the_same(tmp_path, fw, tag):
    """tc1_arm.summarize_profile, not a copy of it: its events are the real profile's rows, plus one row for the time below the kept 80."""
    torch = pytest.importorskip("torch")
    arm = _load(TC1 / "tc1_arm.py", "tc1_arm_am84")
    legacy = _legacy(fw, tag)

    class Ev:
        def __init__(self, r, cuda):
            self.key, self.count, self.is_user_annotation = r["name"], r["count"], cuda and bool(F2.ANNOTATION_RE.match(r["name"]))
            self.self_cpu_time_total, self.self_device_time_total = r["self_cpu_ms"] * 1e3, r["self_device_ms"] * 1e3
            self.device_type = torch.autograd.DeviceType.CUDA if cuda else torch.autograd.DeviceType.CPU

    rest = legacy["summary"]["device_ms"] - sum(r["self_device_ms"] for r in legacy["top_device"])
    rows = legacy["top_device"] + [{"name": "below the kept rows", "count": 3, "self_cpu_ms": 0.0, "self_device_ms": rest}]
    events = [Ev(r, True) for r in rows] + [Ev(r, False) for r in legacy["top_cpu"]]
    prof = type("P", (), {"key_averages": lambda self: events})()
    out = tmp_path / "x_profile.json"
    arm.summarize_profile(prof, wall_s=17.95, n_steps=3, out_path=str(out))
    written = json.loads(out.read_text())
    assert RED._pos80_device_ms(written, F2) == RED._pos80_device_ms(T80.at_source(legacy), F2)


def test_a_whole_box_reads_the_same_figures_as_the_subtraction_and_reaches_the_quote(tmp_path):
    d = T80._run_dir(tmp_path)
    (v, ev, _), rows, F = _read(d)
    assert [x["verdict"] for x in rows.values()] == ["VALID"] * 4 and v == "UNSTABLE", ev      # amendment 79's two Unsloth draws, 16 % apart
    e, u = RED._pos80_sides(F["qwen3pos80"])
    for side, tags in ((e, [ARMS[0], ARMS[3]]), (u, [ARMS[1], ARMS[2]])):
        assert side["draws"]["dev"] == pytest.approx([F2.kernels_only_device_ms(_legacy(*k))[0] for k in tags], abs=0.017)
    (v, ev, q), _, F = _read(_agree(d))
    assert v == "QUOTED" and "Unsloth ahead" in ev[-1] and q["device"] == pytest.approx(1670.2 / 1975.63, abs=1e-3)
    assert "| 1979.5 | 85.3 |" in RED.render(F, str(d))                               # the table: kernels only, and the span beside it


# ------------------------------------------------------------------ damaged receipts
def _s(**kw):
    return lambda j: j["summary"].update(kw)


def _opt(j):
    return next(r for r in j["top_device"] if r["name"].startswith("Optimizer.step#"))


PROFILE_DAMAGE = {
    "no method field": lambda j: j["summary"].pop("device_ms_method") and None,
    "method None": _s(device_ms_method=None),
    "legacy all_cuda": _s(device_ms_method="all_cuda"),
    "no device rows": _s(device_ms_method="no_device_rows"),
    "re-derived": _s(device_ms_method="kernels_only_rederived"),
    "device_ms NaN": _s(device_ms=NAN), "device_ms inf": _s(device_ms=INF), "device_ms 0": _s(device_ms=0.0), "device_ms negative": _s(device_ms=-1.0),
    "device_ms missing": lambda j: j["summary"].pop("device_ms") and None, "device_ms a string": _s(device_ms="5938.5"), "device_ms true": _s(device_ms=True),
    "steps 0": _s(profiled_steps=0), "steps NaN": _s(profiled_steps=NAN), "steps a fraction": _s(profiled_steps=2.5), "steps not the row's count": _s(profiled_steps=2),
    "span NaN": _s(user_annotation_ms=NAN), "span missing": lambda j: j["summary"].pop("user_annotation_ms") and None,
    "span not its row's": _s(user_annotation_ms=200.0), "row time NaN": lambda j: _opt(j).update(self_device_ms=NAN),
    "row gone": lambda j: j["top_device"].remove(_opt(j)), "row twice": lambda j: j["top_device"].append(dict(_opt(j))),
    "row twice, both in the span": lambda j: (j["top_device"].append(dict(_opt(j))), j["summary"].update(user_annotation_ms=2 * j["summary"]["user_annotation_ms"])) and None,
    "row count": lambda j: _opt(j).update(count=2), "row unflagged": lambda j: _opt(j).pop("user_annotation") and None,
    "another span unflagged": lambda j: j["top_device"].append({"name": "ProfilerStep#21", "count": 3, "self_cpu_ms": 0.0, "self_device_ms": 30.0, "device": True, "family": "other"}),
    "count a string": lambda j: j["top_device"][0].update(count="3"), "device_ms past any float": _s(device_ms=10**400),
    "no device list": lambda j: j.pop("top_device") and None, "no cpu list": lambda j: j.pop("top_cpu") and None, "no summary": lambda j: j.pop("summary") and None,
    "not an object": lambda j: [1],
}


@pytest.mark.parametrize("fw, tag", ARMS[:2])
@pytest.mark.parametrize("damage", PROFILE_DAMAGE)
def test_a_damaged_profile_voids_its_draw_and_the_box_is_not_read(tmp_path, fw, tag, damage):
    d = _agree(T80._run_dir(tmp_path))
    assert _read(d)[0][0] == "QUOTED"                                                 # undamaged, this box reaches the quote
    _edit(d, fw, tag, PROFILE_DAMAGE[damage], profile=True)
    (v, _, q), rows, F = _read(d)
    assert rows[(fw, tag)]["verdict"] == "VOID" and v == "NOT_READ" and q is None, (damage, rows[(fw, tag)].get("why"), v)
    assert [k for k, x in rows.items() if x["verdict"] != "VALID"] == [(fw, tag)]     # that draw alone
    RED.render(F, str(d))                                                             # and the report still prints


@pytest.mark.parametrize("key, values", [("s_per_step_median_11plus", (NAN, INF, 0.0, -1.0, None, "2.9")), ("eval_loss_final", (NAN, INF, None, "1.2"))])
@pytest.mark.parametrize("fw, tag", ARMS)
def test_a_figure_the_rule_cannot_compare_voids_its_draw(tmp_path, fw, tag, key, values):
    d = _agree(T80._run_dir(tmp_path))
    for x in values:
        _edit(d, fw, tag, lambda j: j.update({key: x}))
        (v, _, _), rows, _ = _read(d)
        assert rows[(fw, tag)]["verdict"] == "VOID" and key in rows[(fw, tag)]["why"] and v == "NOT_READ", (x, v, rows[(fw, tag)].get("why"))


def _from(d, fw, tag):
    return json.loads((d / f"qwen3pos80_{fw}_{tag}_profile.json").read_text())


def _doubled(j):
    j["summary"]["profiled_steps"] *= 2
    _opt(j)["count"] *= 2


FOREIGN = {
    "the other framework's": lambda d, fw, tag: lambda j, new=_from(d, *next(k for k in ARMS if k[0] != fw)): new,
    "its sibling draw's": lambda d, fw, tag: lambda j, new=_from(d, *next(k for k in ARMS if k[0] == fw and k[1] != tag)): new,
    "its own, device_ms halved": lambda d, fw, tag: lambda j: j["summary"].update(device_ms=j["summary"]["device_ms"] / 2),
    "its own, steps doubled": lambda d, fw, tag: _doubled,
    "its own, one other field": lambda d, fw, tag: lambda j: j["summary"].update(cpu_ops_per_step=1),
    "its own, a field gone": lambda d, fw, tag: lambda j: j["summary"].pop("cpu_ops_per_step") and None,
}


def _p225(F, d):
    return next(v for pid, _, v, _ in RED.score_pos80_predictions(F, str(d)) if pid == "P225")


@pytest.mark.parametrize("fw", ["e4b", "unsloth"])
@pytest.mark.parametrize("what", FOREIGN)
def test_a_profile_that_is_not_its_receipts_own_voids_both_draws_and_is_never_quoted(tmp_path, fw, what):
    """Each of these is a whole, well-formed at-source profile. On both e4b draws, the first, third and fourth used to turn 0.845x into "e4b ahead"."""
    d = _agree(T80._run_dir(tmp_path))
    mine = [k for k in ARMS if k[0] == fw]
    for (_, tag), fn in [(k, FOREIGN[what](d, *k)) for k in mine]:
        _edit(d, fw, tag, fn, profile=True, own=False)
    (v, _, q), rows, F = _read(d)
    assert v == "NOT_READ" and q is None and all((x["verdict"] == "VOID") == (k in mine) for k, x in rows.items())
    assert all("not this receipt's own" in rows[k]["why"] for k in mine[:1])
    assert _p225(F, d) == ("UNTESTED" if fw == "unsloth" else "HELD")                 # the prediction is never scored from a refused profile
    RED.render(F, str(d))


@pytest.mark.parametrize("src, dst", [(ARMS[1], (ARMS[0], ARMS[3])), (ARMS[3], (ARMS[0],)), (ARMS[2], (ARMS[1],))],
                         ids=["Unsloth's draw as both of e4b's", "e4b's second draw as its first", "Unsloth's second draw as its first"])
def test_a_draw_copied_whole_under_another_arms_name_is_unreadable(tmp_path, src, dst):
    """Receipt and profile together agree with each other. The first pair used to be quoted at 1.000x with "e4b ahead", the second counted one draw twice."""
    d = _agree(T80._run_dir(tmp_path))
    for fw, tag in dst:
        for end in ("", "_profile"):
            (d / f"qwen3pos80_{fw}_{tag}{end}.json").write_text((d / f"qwen3pos80_{src[0]}_{src[1]}{end}.json").read_text())
    (v, _, q), rows, F = _read(d)
    assert v == "NOT_READ" and q is None and [k for k in ARMS if rows[k]["verdict"] != "VALID"] == sorted(dst, key=ARMS.index)
    assert f"qwen3pos80/{src[0]}/{src[1]}'s" in RED.render(F, str(d)) and _p225(F, d) == ("UNTESTED" if ARMS[1] in dst else "HELD")


@pytest.mark.parametrize("key", ["n_layers", "accum"])
def test_an_unsloth_draw_without_a_count_is_void_and_says_which(tmp_path, key):
    d = _agree(T80._run_dir(tmp_path))
    _edit(d, *ARMS[1], lambda j: j.pop(key) and None)
    (v, _, _), rows, F = _read(d)
    assert v == "NOT_READ" and rows[ARMS[1]]["verdict"] == "VOID" and f"no whole {key}" in rows[ARMS[1]]["why"] and _p225(F, d) == "UNTESTED"
    assert "F15 v1 (reported, not binding): unread" in RED.render(F, str(d))


@pytest.mark.parametrize("damage", [lambda r: r.pop("profile") and None, lambda r: r["profile"].update(path="qwen3pos80_e4b_x_profile.json"), lambda r: r.update(profile_warm=3),
                                    lambda r: r.update(profile_steps=6)], ids=["no summary in the receipt", "another file named", "another warm-up", "another window"])
def test_a_receipt_that_does_not_name_its_profile_and_window_is_void(tmp_path, damage):
    d = _agree(T80._run_dir(tmp_path))
    _edit(d, *ARMS[0], damage)
    (v, _, _), rows, _ = _read(d)
    assert v == "NOT_READ" and "profile: " in rows[ARMS[0]]["why"] and [k for k, x in rows.items() if x["verdict"] == "VOID"] == [ARMS[0]]


def test_the_figure_is_held_to_the_receipt_and_not_added_up_from_the_rows(tmp_path):
    """The gap the amendment states: only the annotation's row is left. e4b's draw is still read; Unsloth's is VOID, since its engagement is
    read from the rows that are gone."""
    d = _agree(T80._run_dir(tmp_path))
    for arm in ARMS[:2]:
        _edit(d, *arm, lambda j: j.update(top_device=[x for x in j["top_device"] if x.get("user_annotation")], top_cpu=[]), profile=True, own=False)
    rows = _read(d)[1]
    assert rows[ARMS[0]]["verdict"] == "VALID" and rows[ARMS[1]]["verdict"] == "VOID"
    assert "lost its kernel rows but still matches its" in A84


def test_a_window_the_receipt_and_its_profile_agree_on_is_still_amendment_80s(tmp_path):
    d = _agree(T80._run_dir(tmp_path))
    _edit(d, *ARMS[0], _doubled, profile=True)
    assert _read(d)[0][0] == "NOT_READ"
    assert RED.POS80_PROFILE_WINDOW == (int(re.search(r"^PROFILE_STEPS=\$\{TC1_PROFILE_STEPS:-(\d+)\}", RUN, re.MULTILINE).group(1)), int(T80._run_const("POS80_PROFILE_WARM")))


STUBS = {"skipped at the deadline": ("not_run", {}), "failed download": ("fetch_failed", {}), "alarm": ("timeout", {"rc": 142})}


@pytest.mark.parametrize("leftover", [False, True], ids=["no profile", "a profile left beside it"])
@pytest.mark.parametrize("stub", STUBS)
@pytest.mark.parametrize("fw, tag", ARMS)
def test_an_arm_that_never_finished_leaves_a_report_and_no_reading(tmp_path, fw, tag, stub, leftover):
    """The row the box script writes for a skip, a failed download or an alarm has no layer count, which used to end the report with a KeyError."""
    d = _agree(T80._run_dir(tmp_path))
    status, extra = STUBS[stub]
    (d / f"qwen3pos80_{fw}_{tag}.json").write_text(json.dumps({"schema": "tc1/1", "fam": "qwen3pos80", "framework": fw, "tag": tag, "status": status, "reason": "x", **extra}))
    if not leftover:
        (d / f"qwen3pos80_{fw}_{tag}_profile.json").unlink()
    p = subprocess.run([sys.executable, str(TC1 / "tc1_reduce.py"), str(d), "--md", str(tmp_path / "RESULTS.md")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-600:]
    text = (tmp_path / "RESULTS.md").read_text()
    assert ("| P225 | qwen3pos80 | **UNTESTED** |" in text) == (fw == "unsloth")
    assert "**Amendment 80 rule: NOT_READ**" in text and ("F15 v1 (reported, not binding): unread" in text) == (fw == "unsloth")


def test_a_receipt_that_is_not_an_object_is_unreadable_and_the_peak_is_printed_and_never_ruled(tmp_path):
    d = _agree(T80._run_dir(tmp_path))
    _edit(d, *ARMS[0], lambda j: j.update(peak_vram_gb=31.987))
    (v, _, _), _, F = _read(d)
    table = RED.render(F, str(d)).split("**Amendment 80 rule")[0]                    # the report's general table prints it too: read this rule's own
    row = [ln for ln in table.splitlines() if ln.startswith("| e4b/fused_attn4_m_fd |")][-1]
    assert v == "QUOTED" and "| 31.987 |" in row and "VALID" in row
    for arm in ARMS[:2]:
        d = _agree(T80._run_dir(tmp_path / arm[0]))
        _edit(d, *arm, lambda j: [1])
        (v, _, _), _, F = _read(d)
        assert v == "NOT_READ" and "not a JSON object" in RED.render(F, str(d))


@pytest.mark.parametrize("fw, tag", ARMS)
@pytest.mark.parametrize("what", ["the draw", "its profile"])
def test_one_absent_draw_or_profile_is_not_read(tmp_path, fw, tag, what):
    d = _agree(T80._run_dir(tmp_path))
    (d / f"qwen3pos80_{fw}_{tag}{'' if what == 'the draw' else '_profile'}.json").unlink()
    (v, ev, q), _, _ = _read(d)
    assert v == "NOT_READ" and q is None and ("e4b missing" if fw == "e4b" else "Unsloth missing") in ev[0], ev


@pytest.mark.parametrize("legacy", ["e4b", "unsloth", "both"])
def test_methods_are_never_mixed_between_the_arms_and_a_legacy_box_is_not_read(tmp_path, legacy):
    d = _agree(T80._run_dir(tmp_path))
    for fw, tag in ARMS:
        if legacy in (fw, "both"):
            _edit(d, fw, tag, lambda j, fw=fw, tag=tag: _legacy(fw, tag), profile=True)
    (v, _, _), rows, _ = _read(d)
    assert v == "NOT_READ" and all((x["verdict"] == "VOID") == (legacy in (k[0], "both")) for k, x in rows.items())
    assert all("device_ms_method None" in x["why"] for x in rows.values() if x["verdict"] == "VOID")


# ------------------------------------------------------------------ the shared stack
def test_the_stack_is_one_set_of_values_and_it_is_what_amendment_79s_box_recorded():
    kit = {"bitsandbytes": T80._run_const("POS80_BNB"), "peft": T80._run_const("POS80_PEFT"), "accelerate": T80._run_const("POS80_ACCELERATE"),
           "transformers": T80._run_const("POS80_TRANSFORMERS")}
    assert kit == RED.POS80_STACK == STACK
    for k, v in STACK.items():
        assert f"`{k}` **{v}**" in A84 and f"`{k}(t212) {v}`" in A84
    for fw, tag in ARMS:
        env = json.loads((P79 / "public" / f"qwen3pos79_{fw}_{tag}.json").read_text())["env"]
        assert {k: env[k] for k in RED.POS80_STACK_IN_ENV} == {k: STACK[k] for k in ("bitsandbytes", "peft", "transformers")} and "accelerate" not in env


@pytest.mark.parametrize("pkg, other", [("bitsandbytes", "0.51.0"), ("peft", "0.22.0"), ("transformers", "6.0.0"), ("bitsandbytes", None)])
@pytest.mark.parametrize("arm", ARMS[:2])
def test_an_arm_off_the_stack_is_void(tmp_path, arm, pkg, other):
    d = _agree(T80._run_dir(tmp_path))
    _edit(d, *arm, lambda j: j["env"].update({pkg: other}))
    (v, _, _), rows, _ = _read(d)
    assert v == "NOT_READ" and f"env {pkg} {other!r} != {STACK[pkg]}" in rows[arm]["why"]


@pytest.mark.parametrize("pkg", STACK)
@pytest.mark.parametrize("line", [None, "9.9.9"])
def test_a_stack_line_missing_or_other_in_versions_txt_is_not_read(tmp_path, pkg, line):
    d = _agree(T80._run_dir(tmp_path))
    vp = d / "versions.txt"
    vp.write_text(vp.read_text().replace(f"{pkg}(t212) {STACK[pkg]}\n", f"{pkg}(t212) {line}\n" if line else ""))
    (v, ev, _), _, _ = _read(d)
    assert v == "NOT_READ" and any(f"{pkg}(t212) {STACK[pkg]}" in x for x in ev), ev


INSTALL = T80._cut(r"^UNS_OK=0\nif \[ \"\$CU130_OK\".*?^fi\n")
SECOND = RUN[RUN.index('if [ "$UNS_OK" = 1 ] && [ "$FAMILIES" = qwen3pos80 ]; then'):RUN.index('elif [ "$UNS_OK" = 1 ]; then')] + "fi\n"
TRIP = re.search(r"<<'PYT80'[^\n]*\n(.*?)\nPYT80\n", RUN, re.DOTALL).group(1)


@pytest.mark.parametrize("family, pinned", [("qwen3pos80", True), ("qwen3pos79", False)])
def test_both_installs_carry_the_pins_on_this_box_and_no_other_familys_install_moves(tmp_path, family, pinned):
    """The two install blocks, cut from the box script and run with a python that records its arguments."""
    (tmp_path / "logs").mkdir()
    py = tmp_path / "py"
    py.write_text('#!/usr/bin/env bash\n[ "$2 $3" = "pip install" ] && echo "PIP $*" >> "$CALLS"\nexit 0\n')
    py.chmod(0o755)
    calls = tmp_path / "calls"
    script = ("set -uo pipefail\nsay(){ :; }\npip_fresh(){ :; }\npos80_release_proof(){ :; }\n" + f"W={tmp_path}\nPY_BASE={py}\nPY_UNS={py}\nFAMILIES={family}\n"
              "CU130_OK=1 NEED_UNSLOTH=1 SKIP_UNS_CU130=0 UNS_VER=2026.10.8 ZOO_VER=2026.10.8\n"
              + "".join(T80._cut(rf"^{n}=.*?\n") for n in ("POS80_E4B", "POS80_BNB")) + INSTALL + "T212_OK=0\n" + SECOND)
    p = subprocess.run(["bash", "-c", script], cwd=tmp_path, env={**os.environ, "CALLS": str(calls)}, capture_output=True, text=True)
    lines = calls.read_text().splitlines()
    assert p.returncode == 0 and len(lines) == (2 if pinned else 1), p.stdout + p.stderr
    pins = [f"{k}=={v}" for k, v in STACK.items()]
    assert all([w for w in ln.split() if w.split("==")[0] in STACK] == (pins if pinned else []) for ln in lines), lines
    assert "unsloth[cu130-torch2121]==2026.10.8" in lines[0] and "unsloth_zoo==2026.10.8" in lines[0] and "huggingface_hub>=0.23" in lines[0]


BINDING = T80._cut(r'^\[ "\$FAMILIES" = qwen3pos80 \] && \{ \{.*?\n')


@pytest.mark.parametrize("fails", [None, "first install", "second install", "tripwire", "freeze"])
def test_a_failed_install_or_tripwire_ends_the_box_before_any_arm_and_the_versions_are_kept(tmp_path, fails):
    """The box script's own blocks in its own order (install, second install, tripwire, version list, the gate before the arms), with a python
    that fails at one named call. The gate is where the script says rc 9."""
    (tmp_path / "logs").mkdir()
    py = tmp_path / "py"
    py.write_text('#!/usr/bin/env bash\ncase "$*" in\n  *"pip install"*unsloth\\[*) c="first install";;\n  *"pip install"*) c="second install";;\n  *"pip freeze"*) c=freeze; echo "accelerate==1.15.0";;\n'
                  '  -) cat > /dev/null; c=tripwire;;\n  *) c=other;;\nesac\n[ "$c" = "$FAILS" ] && { echo "refused by $c" >&2; exit 1; }\nexit 0\n')
    py.chmod(0o755)
    script = ("set -uo pipefail\nsay(){ :; }\npip_fresh(){ :; }\npos80_release_proof(){ echo \"PROOF $1\"; }\nfinish(){ echo \"FINISH $1\"; exit \"$1\"; }\n"
              f"W={tmp_path}\nPY_BASE={py}\nPY_UNS={py}\nFAMILIES=qwen3pos80\nCU130_OK=1 NEED_UNSLOTH=1 SKIP_UNS_CU130=0 UNS_VER=2026.10.8 ZOO_VER=2026.10.8\n"
              + "".join(T80._cut(rf"^{n}=.*?\n") for n in ("POS80_E4B", "POS80_BNB")) + INSTALL + 'T212_OK=0; T212_REASON=""\n' + SECOND + BINDING + "echo ARMS\n")
    p = subprocess.run(["bash", "-c", script], cwd=tmp_path, env={**os.environ, "FAILS": fails or ""}, capture_output=True, text=True)
    stops = fails in ("first install", "second install", "tripwire")
    assert p.returncode == (9 if stops else 0) and ("ARMS" in p.stdout) != stops and ("PROOF binding" in p.stdout) != stops, p.stdout + p.stderr
    if fails != "first install":
        assert (tmp_path / "logs" / "pip_freeze_unsloth.txt").read_text() == "accelerate==1.15.0\n"
    assert ("PIP_FREEZE FAILED" in p.stdout) == (fails == "freeze")


@pytest.mark.parametrize("moved", [None, *STACK])
def test_the_tripwire_refuses_a_moved_stack_and_writes_the_lines_the_reducer_reads(tmp_path, moved):
    """The tripwire's own python, over stand-in distributions: real metadata directories, stub modules."""
    site = tmp_path / "site"
    for name, ver in {**STACK, "experts4bit-qlora": "0.58.1", "grouped-nf4-gemm": "0.51.0", **({moved: "9.9.9"} if moved else {})}.items():
        di = site / f"{name.replace('-', '_')}-{ver}.dist-info"
        di.mkdir(parents=True)
        (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {ver}\n")
    (site / "experts4bit_qlora.py").write_text("__version__ = '0.58.1'\nenable_fast_train = load_moe_4bit_streaming = None\n")
    (site / "nf4_qlora.py").write_text("LORA_PATH_STATS = {}\ndef fused_grouped_lora(dgrad_kernel=None): pass\n")
    (site / "torch.py").write_text("__version__ = '2.12.1+cu130'\nclass cuda:\n    is_available = staticmethod(lambda: True)\n")
    call = re.search(r'^    (POS80_E4B="\$POS80_E4B".*?) \$PY_UNS - <<\'PYT80\'', RUN, re.MULTILINE).group(1)       # the kit's own environment line
    script = "".join(T80._cut(rf"^{n}=.*?\n") for n in ("POS80_E4B", "POS80_BNB")) + f"{call} \"$PY\" -S -\n"
    env = {"PATH": os.environ["PATH"], "PY": sys.executable, "PYTHONPATH": str(site), "TC1_W": str(tmp_path)}
    p = subprocess.run(["bash", "-c", script], input=TRIP, env=env, cwd=tmp_path, capture_output=True, text=True)
    if moved:
        assert p.returncode != 0 and "9.9.9" in p.stderr and not (tmp_path / "versions.txt").exists(), p.stdout + p.stderr
        return
    assert p.returncode == 0, p.stderr
    wrote = (tmp_path / "versions.txt").read_text().splitlines()
    assert {"e4b(t212) 0.58.1 (PyPI)", "gnf4(t212) 0.51.0 (PyPI)", *(f"{k}(t212) {v}" for k, v in STACK.items())} <= set(wrote), wrote


# ------------------------------------------------------------------ the registration
def test_the_amendment_names_the_card_rule_the_dataset_code_and_the_launch_commit():
    assert RED.POS80_HELPER_SHA256["card_clock"] in A84 and "`clock` mode" in A84
    assert "**A dataset refusal is rc 29**" in A84 and "DATASET MISMATCH alpaca" in RUN and "finish 29; }" in RUN
    assert "**Launch commit:** this amendment's merge" in A84 and T80.POS80_FROZEN[:8] in A84
    assert "amendment 84's merge" in T80.TEMPLATE["preregistration"] and "rc 29" in T80.TEMPLATE["failure_criteria"]
    assert {"### Amendment 84 ", 'POS80_DEVICE_METHOD = "kernels_only_at_source"'} <= {g["pattern"] for g in T80.TEMPLATE["guards"]}


def test_amendment_80s_helper_still_refuses_an_at_source_profile_for_every_other_caller():
    with pytest.raises(F2.AnnotationError, match="corrected twice"):
        F2.kernels_only_device_ms(T80.at_source(_legacy(*ARMS[0])))
    assert copy.deepcopy(RED.POS80_HELPER_SHA256)["f15v2"] == T80._sha(TC1 / "f15v2.py")
