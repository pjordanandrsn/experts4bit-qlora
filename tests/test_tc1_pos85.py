"""TC1 amendment 85 (qwen3pos85): the main branches of both frameworks, by commit, at TC1's field recipe.

The fixtures are amendment 80's committed receipts (tc1-5090-pos80: a real box, real arms, real profiles), renamed to this family and its
pins and cut to the fields that tc1_trainer_arm.py writes. What the pinned commits would record and no box has recorded yet is written here:
Unsloth's launch counts, the layers it keeps, its cache and graph state, and the step stamps. The expected launch counts are typed by hand
from amendment 85's text, never computed by the code under test. The box-side pieces are cut from tc1_run.sh and run under bash with stubs,
so no GPU, network or model is needed.
"""
from __future__ import annotations

import ast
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
COMMITS = {k: commit for k, (_, commit) in K.SOURCE.items()}
PIN_ARGS = " ".join(f"{k}@git+{url}@{commit}" for k, (url, commit) in K.SOURCE.items())
OURS = " ".join(PIN_ARGS.split()[:2])
ED, ED2, UV, UV2 = ("e4b", "fused_attn4_m_fd"), ("e4b", "fused_attn4_m_fd_d2"), ("unsloth", "ckpt_unsloth_m_fv"), ("unsloth", "ckpt_unsloth_m_fv_d2")
EP, EP2, UP, UP2 = ("e4b", "fused_attn4_m_fd_prof"), ("e4b", "fused_attn4_m_fd_prof_d2"), ("unsloth", "ckpt_unsloth_m_fv_prof"), ("unsloth", "ckpt_unsloth_m_fv_prof_d2")
GATES, REST = [EP, UP], [ED, UV, UV2, ED2, UP2, EP2]
JUDGED = GATES + REST
ES, US, KEEP0, OLD = ("e4b", "fused_attn4_m_fd_s27"), ("unsloth", "ckpt_unsloth_m_fv_s27"), ("unsloth", "ckpt_unsloth_m_fv_keep0"), ("unsloth", "ckpt_unsloth_m_fv_oldloop")
EXTRAS = [ES, US, KEEP0, OLD]
UNS_JUDGED = [UP, UV, UV2, UP2]
#: the layers kept in each micro-batch of steps 28, 29 and 30 of every Unsloth fixture arm, the F they give (384 less their sum), and what the
#: source says those launch: 2 x 898 + 6 x 192, 4 x 898 + 12 x 192, 12 x 192
KEPT_WINDOW = [[21, 21, 21, 21], [24, 24, 24, 24], [18, 18, 19, 19]]
F_WINDOW = [300, 288, 310]
LAUNCHES = {"_nf4_grouped_kernel": 2948, "_grouped_gemm_kernel": 5896, "_grouped_wgrad_kernel": 2304}
#: the registered rows end to end: the tokens of each micro-batch, four to a step
PACKED = [127, 254, 482, 151, 451, 613, 245, 123, 431, 129, 461, 182, 420, 310, 187, 411, 404, 242, 536, 369, 125, 255, 603, 686, 198, 742, 520, 144, 256, 203, 448, 225,
          441, 266, 605, 211, 141, 579, 305, 289, 840, 205, 131, 271, 368, 348, 476, 398, 401, 237, 502, 345, 847, 194, 174, 423, 244, 143, 469, 589, 172, 234, 435, 338,
          530, 368, 499, 424, 615, 451, 661, 395, 358, 434, 656, 429, 683, 543, 463, 365, 311, 747, 465, 340, 450, 788, 545, 129, 361, 228, 321, 661, 255, 482, 217, 197,
          361, 484, 425, 245, 278, 377, 193, 502, 1064, 340, 324, 530, 410, 386, 165, 255, 451, 490, 485, 390, 272, 516, 609, 464, 188, 453, 428, 673, 277, 751, 536, 624,
          138, 456, 332, 275, 415, 336, 168, 446, 539, 546, 567, 473, 636, 338, 462, 415, 312, 259, 538, 421, 144, 636, 245, 231, 699, 218, 230, 175, 212, 237, 692, 442,
          766, 289, 133, 349, 132, 498, 369, 300, 641, 469, 332, 220, 497, 140, 313, 181, 157, 263, 336, 546, 446, 374, 429, 643, 591, 517, 526, 260, 583, 411, 165, 719,
          542, 199, 368, 413, 327, 591, 272, 692, 171, 506, 144, 542, 461, 608, 320, 259, 293, 998, 254, 607, 275, 718, 636, 609, 378, 747, 134, 293, 294, 501, 559, 349,
          165, 265, 230, 653, 476, 868, 398, 182, 565, 292, 313, 309, 136, 466, 262, 143]
PACKED = [PACKED[i:i + 4] for i in range(0, 240, 4)]
T0 = 1798200000
WHY_OFF = "graphs save too little here"


def _cell_keys():
    """The fields tc1_trainer_arm.py writes, read from its source: the receipt's dict, the hook's block and the phase clock's."""
    tree = ast.parse((TC1 / "tc1_trainer_arm.py").read_text())
    cell = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "cell" and isinstance(n.value, ast.Dict))
    return {k.value for k in cell.keys if k is not None} | {"arm_hook", "phase_seconds", "phase_budget_s", "prologue_s", "prologue_unattributed_s"}


CELL = _cell_keys()


# ------------------------------------------------------------------ a run directory, from amendment 80's receipts
def _sync(fam_arm, r, prof):
    """The receipt's profile block is the file's summary, as the arm writes both. A timed arm has neither."""
    if prof is not None:
        r["profile"] = {**prof["summary"], "path": f"qwen3pos85_{fam_arm}_profile.json", "top_device": prof["top_device"][:40], "top_cpu": prof["top_cpu"][:40]}


BF16, FP32 = "torch.bfloat16", "torch.float32"
SETTINGS = {"float32_matmul_precision": "highest", "cuda_fp32_precision": "none", "cuda_allow_tf32": False}
START = "ab" * 32


def _trained_in(experts, attention, rounded=True):
    """An arm's record of its adapters: the types, and Unsloth's rounding when ``rounded`` is not None."""
    n = {BF16: 0, FP32: 0}
    n[experts] += 192
    n[attention] += 384
    on = bool(rounded and n[BF16])
    x = None if rounded is None else {"enabled": True, "in_the_update": on, "bf16_weights": n[BF16], "bf16_weights_covered": n[BF16] if on else 0, "seed": 3407 if on else None, "by_itself": False,
                                      "optimizer_class": "bitsandbytes.optim.adamw.AdamW8bit", "counts": {"_unsloth_sr_multi_tensor_steps": 60} if on else {}}
    return {k: {"experts": {experts: 192}, "attention": {attention: 384}, "rounding": copy.deepcopy(x)} for k in ("before_step_1", "after_the_last_step")}


def _new_fields(side, r, *, keep, graphs):
    """What the new arm records and amendment 80's did not."""
    padded = [[2 * n for n in s] for s in r["microbatch_padded_len"]]
    slots = padded if side == "e4b" else PACKED
    new = {"arm_file": {"name": "tc1_trainer_arm.py", "sha256": hashlib.sha256((TC1 / "tc1_trainer_arm.py").read_bytes()).hexdigest(),
                        "tc1_arm_sha256": hashlib.sha256((TC1 / "tc1_arm.py").read_bytes()).hexdigest()},
           "forwards_per_step": [4] * 60, "extra_forwards_per_step": [0] * 60, "positions_per_step": [sum(s) for s in slots], "slots_per_forward": copy.deepcopy(slots),
           "trained_tokens_per_step": [sum(s) - 8 for s in PACKED], "packed_forwards_per_step": [0 if side == "e4b" else 4] * 60, "wrong_batches": [], "n_wrong_batches": 0,
           "start_sha_as_bf16": START, "adapter_precision": _trained_in(BF16, FP32, None) if side == "e4b" else _trained_in(BF16, BF16), "adapter_dtype": "native",
           "adapter_dtypes_after": {BF16: 192, FP32: 384} if side == "e4b" else {FP32: 576}, "matched_init_sha": ("e" if side == "e4b" else "f") * 64,
           "matmul_settings": {k: dict(SETTINGS) for k in ("before_step_1", "after_the_last_step")},
           "other_optimizer_steps": 0, "layers_kept_per_forward": None, "unsloth_state": None, "loop": {"loop": "plain", "mixed_precision": "no"}, "peak_is_from_training": True, "counter_note": None}
    if side == "unsloth":
        kept = [[0] * 4] + [[22] * 4 for _ in range(59)] if keep else [[0] * 4 for _ in range(60)]
        if keep:
            kept[26], kept[27:30] = [0, 22, 22, 22], copy.deepcopy(KEPT_WINDOW)
        steps = [{"cache_hits": 90 * i, "cache_misses": 10 * i, "cache_held": 30, "cache_foreign_off": 0, "graphs": "probe" if i < 3 else graphs, "foreign_step_hooks": []} for i in range(60)]
        new.update(layers_kept_per_forward=kept, counter_note="not counted", moe_backend_selected="grouped_mm",
                   unsloth_state={"layers_retry_rule": True, "weight_cache": {"hits": 90 * 59}, "clip_folding": {"deferred": 60, "folded": 60}, "block_graphs": {"phase": graphs, "why": WHY_OFF if graphs == "off" else None}, "packed_rows": "as_is", "steps": steps},
                   loop={"loop": "trainer", "mixed_precision": "bf16", "trainer_class": "unsloth.trainer.SFTTrainer", "callbacks": ["transformers.trainer_callback.DefaultFlowCallback", "unsloth.x.Y"]},
                   kernel_counter_key=None, kernel_calls_per_step=None, kernel_calls_per_step_min=None, kernel_calls_all=None)
    return new


def _arm(side, tag, *, keep=True, graphs="off"):
    """(receipt, profile) of one arm. The profile is None for a timed one."""
    src = "fused_attn4_m_fd" if side == "e4b" else "ckpt_unsloth_m_fv"
    src += "_d2" if tag.endswith("_d2") else ""
    r = json.loads((P80 / "public" / f"qwen3pos80_{side}_{src}.json").read_text())
    prof = json.loads((P80 / "tc1" / f"qwen3pos80_{side}_{src}_profile.json").read_text())
    warm, steps = (26, 1) if tag.endswith("_s27") else (27, 3) if "_prof" in tag else (0, 0)
    r["env"].update({**K.PINS, "torch": K.TORCH, **{k: STACK[k] for k in K.STACK_ASSERTED}, "commits": dict(COMMITS), "unsloth_env": {"UNSLOTH_ENABLE_LOGGING": "1"}})
    if side == "unsloth":
        r["unsloth_knobs"].update(moe_backend_requested="default", env_set={})
    if (side, tag) != OLD:
        r.update(_new_fields(side, r, keep=keep, graphs=graphs))
        r = {k: r.get(k) for k in CELL}
    if tag.endswith("_keep0"):
        r["env"]["unsloth_env"]["UNSLOTH_GC_KEEP_LAYERS"] = "0"
    r.update(fam="qwen3pos85", tag=tag, profile_steps=steps, profile_warm=warm)
    if steps and side == "unsloth":
        count = LAUNCHES
        if steps == 1:                                       # step 27: a micro-batch over the cap takes a path of its own, here an invented count of a real kernel
            count = {"_nf4_dequant_kernel": 77, "_grouped_gemm_kernel": 1234}
        rows = [x for x in prof["top_device"] if x["name"] not in (*LAUNCHES, "_nf4_dequant_kernel")]
        prof["top_device"] = [dict(name=k, family="fused_kernel", device=True, count=c, self_cpu_ms=0.0, self_device_ms=900.0) for k, c in count.items()] + rows
    for x in prof["top_device"]:
        if x["name"].startswith("Optimizer.step#"):
            x["count"] = steps
    prof["summary"]["profiled_steps"] = steps
    t, edges = T0 + 0.5, []
    for i, ms in enumerate(r["step_ms"]):
        edges.append({"i": i, "t": round(t, 3)})
        t += ms / 1000 + 0.02
    edges.append({"i": 60, "t": round(t, 3)})
    r["arm_hook"] = {"spec": "card_clock_timed:make", "file": "card_clock_timed.py", "sha256": hashlib.sha256((COMMON / "card_clock_timed.py").read_bytes()).hexdigest(),
                     "phases": ["step_edge", "record"], "calls": {"step_edge": 61, "record": 1}, "seconds": {"step_edge": 0.0002},
                     "record": {"card_clock_timed": 1, "edges": edges}}
    r["profile"], prof = None, prof if steps else None
    _sync(f"{side}_{tag}", r, prof)
    return r, prof


def _put(d, r, prof, mhz=2880, mask=0, first=None):
    """``first``: the clock while the first step runs, when it differs."""
    base = f"qwen3pos85_{r['framework']}_{r['tag']}"
    (d / f"{base}.json").write_text(json.dumps(r))
    if prof is not None:
        (d / f"{base}_profile.json").write_text(json.dumps(prof))
    edges = r["arm_hook"]["record"]["edges"] if r.get("arm_hook") else [{"t": T0}, {"t": T0 + 5}, {"t": T0 + 300}]
    end, second = int(edges[-1]["t"]) + 5, edges[1]["t"]
    (d / f"gpuclk_{base}.txt").write_text("".join(f"{s} {first if first and s < second else mhz}, 14001, 50, 0x{mask:016x}\n" for s in range(T0 - 5, end)))


def _box(d):
    """The box's own records, as tc1_run.sh writes them."""
    pins = PIN_ARGS
    burn = {"rule": "timed_steps", "floor_mhz": 2700.0, "stock_watts": 575.0, "mode": "clock", "pass": True, "sm_median": 2872}
    (d / "summary.txt").write_text(
        K.pins_line() + "\nSINGLE_THREAD 29.36 Mops (median of 5; floor 15; amendment 85)\nCARD_CLOCK " + json.dumps(burn) +
        f"\nSOURCE_PROOF fastcheck OK {pins} pycache_prefix /tmp/tc1-pycache-aaaaaa\nSOURCE_PROOF binding OK {pins} pycache_prefix /tmp/tc1-pycache-bbbbbb\n"
        "POS85_KNOB_ENV none\nDRIVER 595.99.02 cu130_ok=1\n")
    own = {"experts4bit-qlora": "experts4bit_qlora", "grouped-nf4-gemm": "nf4_qlora", "unsloth": "unsloth", "unsloth_zoo": "unsloth_zoo"}
    recs = [{"dist": k, "version": K.PINS[k], "url": url, "commit": commit, "source": "SOURCE equal", "source_equal": True, "first_diff": None,
             "imports": {own[k]: "/v"}, "pycache_prefix": "/tmp/tc1-pycache-bbbbbb", "pycache_fresh": True} for k, (url, commit) in K.SOURCE.items()]
    (d / "source_proof_pos85_binding.json").write_text("".join(json.dumps(r) + "\n" for r in recs))
    names = {"e4b": "experts4bit-qlora", "gnf4": "grouped-nf4-gemm", "unsloth": "unsloth", "unsloth_zoo": "unsloth_zoo"}
    (d / "versions.txt").write_text("".join(f"{k}(t212) {K.PINS[v]} @{COMMITS[v]}\n" for k, v in names.items()) + f"torch(e4b-t212) {K.TORCH}\n" +
                                    "".join(f"{k}(t212) {STACK[k]}\n" for k in ("bitsandbytes", "peft", "accelerate", "transformers", "trl", "triton", "datasets")))
    (d / "box.json").write_text((P80 / "public" / "box.json").read_text())


@pytest.fixture(scope="module")
def arms():
    return {k: _arm(*k, keep=k != KEEP0) for k in (*JUDGED, *EXTRAS)}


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


def _render(run):
    return K.render(T, str(run.dir))


def _predictions(run, res):
    return {p: v for p, v, _ in K.predictions(T, str(run.dir), res)}


def _gpu(x):
    return lambda r, p: p["summary"].update(device_ms=3 * x)


def _wall(x):
    return lambda r, p: r.update(s_per_step_median_11plus=x)


def _figures(run, gpu, wall):
    """gpu and wall: two draws a side, (e4b, e4b's second, unsloth, unsloth's second)."""
    for key, g in zip((EP, EP2, UP, UP2), gpu):
        run.edit(key, _gpu(g))
    for key, w in zip((ED, ED2, UV, UV2), wall):
        run.edit(key, _wall(w))


def _graphs(run, state, keys=UNS_JUDGED, since=3):
    """Unsloth's recorded graph state from step ``since + 1`` on."""
    def fn(r, p):
        for x in r["unsloth_state"]["steps"][since:]:
            x["graphs"] = state
        r["unsloth_state"]["block_graphs"].update(phase=state, why=None)
    for key in keys:
        run.edit(key, fn)


def test_the_fixtures_have_the_fields_the_new_arm_writes_and_the_registered_rows(arms):
    for key in (*JUDGED, ES, US, KEEP0):
        assert set(arms[key][0]) == CELL, key
    assert sum(arms[UV][0]["positions_per_step"]) == 95482 == sum(json.loads((P80 / "public" / "qwen3pos80_e4b_fused_attn4_m_fd.json").read_text())["tokens_per_step"])
    assert sum(arms[ED][0]["positions_per_step"]) == 129460 and sum(arms[ED][0]["trained_tokens_per_step"]) == 95002


# ------------------------------------------------------------------ pins
def test_every_pinned_digest_is_the_files_and_the_versions_are_the_registered_ones():
    assert K.HELPER_SHA256 == {n: hashlib.sha256((folder / f"{n}.py").read_bytes()).hexdigest()
                               for n, folder in (("source_proof", TC1), ("release_proof", TC1), ("card_clock", COMMON), ("card_clock_timed", COMMON))}
    assert list(K.PINS) == list(K.SOURCE) == ["experts4bit-qlora", "grouped-nf4-gemm", "unsloth", "unsloth_zoo"]
    assert all(re.fullmatch(r"[0-9a-f]{40}", x) for x in COMMITS.values()) and (E4B_SHA, GNF4_SHA) == tuple(COMMITS.values())[:2]
    assert [url for url, _ in K.SOURCE.values()] == ["https://github.com/" + x for x in ("pjordanandrsn/experts4bit-qlora", "pjordanandrsn/grouped-nf4-gemm", "unslothai/unsloth", "unslothai/unsloth-zoo")]
    assert K.UNSLOTH_EXTRA == "cu130-torch" + K.TORCH.split("+")[0].replace(".", "")


def test_the_pins_are_written_nowhere_else_in_the_kits_code():
    """Another commit is one edit of pos85.py's block and of the amendment's tables: no other file of the kit may carry a pin of its own."""
    code = (TC1 / "pos85.py").read_text()
    for want in (*K.PINS.values(), *COMMITS.values()):
        assert code.count(f'"{want}"') == 1, want
        for other in ("tc1_drive.sh", "tc1_trainer_arm.py", "pos85_manifest_template.json"):
            assert want not in (TC1 / other).read_text(), (other, want)
        assert not [ln for ln in RUN.splitlines() if want in ln and "85" in ln] and want not in Path(__file__).read_text(), want
    assert K.UNSLOTH_EXTRA not in RUN and "2.14.1" not in "".join(ln for ln in RUN.splitlines() if "85" in ln)


GOOD = dict(families="qwen3pos85", e4b_sha=E4B_SHA, gnf4_sha=GNF4_SHA, unsloth=K.PINS["unsloth"], zoo=K.PINS["unsloth_zoo"])
WRONG = [({"families": "qwen3pos85 qwen3"}, "runs alone"), ({"families": ""}, "runs alone"), ({"e4b_sha": "cd" * 20}, "E4B_SHA cdcd"), ({"gnf4_sha": ""}, "GNF4_SHA unset"),
         ({"unsloth": "2026.1.1"}, "TC1_UNSLOTH_VERSION 2026.1.1"), ({"zoo": "2026.1.1"}, "TC1_UNSLOTH_ZOO_VERSION 2026.1.1"),
         ({"e4b_env": "E4B_X=1"}, "TC1_E4B_ENV is set"), ({"extra_env": "K=V"}, "TC1_ARM_EXTRA_ENV is set")]


def test_the_pins_pass_as_registered_and_every_other_value_is_refused():
    assert K.pins_why(**GOOD) == []
    for change, want in WRONG:
        assert any(want in w for w in K.pins_why(**{**GOOD, **change})), change


def test_a_helper_that_is_missing_or_changed_on_the_box_is_refused(tmp_path):
    for n, folder in (("source_proof", TC1), ("release_proof", TC1), ("card_clock", COMMON), ("card_clock_timed", COMMON)):
        (tmp_path / f"{n}.py").write_bytes((folder / f"{n}.py").read_bytes())
    assert K.pins_why(**GOOD, staged=str(tmp_path)) == []
    (tmp_path / "card_clock.py").write_text("x")
    (tmp_path / "release_proof.py").unlink()
    why = " ".join(K.pins_why(**GOOD, staged=str(tmp_path)))
    assert "card_clock.py is sha256" in why and "release_proof.py is absent" in why and "card_clock_timed.py" not in why


# ------------------------------------------------------------------ Unsloth's engagement
def test_the_registered_counts_read_engaged_and_the_detail_carries_them(arms):
    for key in (UP, UP2):
        r, prof = copy.deepcopy(arms[key])
        r["_profile_file"] = prof
        v, why, x = K.engagement(T, r)
        assert v == "ENGAGED", why
        assert x["F"] == F_WINDOW and x["P"] == 192 and x["want"] == {**LAUNCHES, "aten::_grouped_mm": 0}
        assert x["got"] == {**LAUNCHES, "aten::_grouped_mm": "not in the kept rows"}     # amendment 80's list of CPU ops is full, so it can't say zero


def _set_counts(p, counts):
    for x in p["top_device"]:
        if x["name"] in counts:
            x["count"] = counts[x["name"]]


@pytest.mark.parametrize("kept, f, a_step", [(0, 384, (1152, 2304, 768)), (48, 192, (768, 1536, 768))])
def test_no_layer_kept_and_every_layer_kept_have_their_own_exact_counts(arms, kept, f, a_step):
    """Both ends of the range are healthy: amendment 85's worked figures for F = 384, and for F = 192."""
    r, prof = copy.deepcopy(arms[UP])
    r["layers_kept_per_forward"][27:30] = [[kept] * 4 for _ in range(3)]
    want = {k: 3 * n for k, n in zip(LAUNCHES, a_step)}
    _set_counts(prof, want)
    r["_profile_file"] = prof
    v, why, x = K.engagement(T, r)
    assert v == "ENGAGED" and x["F"] == [f] * 3 and x["want"] == {**want, "aten::_grouped_mm": 0}, why


def test_a_micro_batch_of_exactly_the_cap_is_under_it(arms):
    r, prof = copy.deepcopy(arms[UP])
    r["_profile_file"] = prof
    r["slots_per_forward"][28][0] = 1024
    assert K.engagement(T, r)[0] == "ENGAGED" and K.over_cap(r) == [27]
    r["slots_per_forward"][28][0] = 1025
    assert K.engagement(T, r)[0] == "UNREAD" and K.over_cap(r) == [27, 29]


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


def _to_80(rows):
    rows += [dict(rows[-1], name=f"other {i}") for i in range(80 - len(rows))]


def _drop_from_a_full_list(r, p):
    _drop_kernel(r, p)
    _to_80(p["top_device"])


def _torch_op(r, p):
    p["top_cpu"][-1].update(name="aten::_grouped_mm", count=1)


def _kept(step, layers):
    return lambda r, p: r["layers_kept_per_forward"].__setitem__(step - 1, layers)


MISMATCH = {"one launch more of one kernel": _count("_nf4_grouped_kernel", lambda c: c + 1), "one fewer weight gradient": _count("_grouped_wgrad_kernel", lambda c: c - 1),
            "twice the launches": _all_kernels(2), "half of them bypassed": _all_kernels(0.5), "the kernel is absent from a short list": _drop_kernel, "the torch op ran": _torch_op,
            "one kept layer less than the launches show": _kept(29, [24, 24, 24, 23]), "one more": _kept(28, [21, 21, 21, 22])}
UNREAD = {"the kernel is cut from a full list": _drop_from_a_full_list, "a profiled step is over the slot cap": lambda r, p: r["slots_per_forward"][28].__setitem__(0, 1026),
          "no record of kept layers": lambda r, p: r.update(layers_kept_per_forward=None), "a forward too many": _kept(29, [24, 24, 24, 24, 24]), "a forward that did not end": _kept(29, [24, 24, None, 24]),
          "more layers than the model has": _kept(29, [24, 24, 24, 49]), "a boolean count": _count("_nf4_grouped_kernel", lambda c: True), "no slots": lambda r, p: r.update(slots_per_forward=None)}


@pytest.mark.parametrize("name", sorted(MISMATCH))
def test_every_count_off_the_source_is_a_mismatch_and_ends_without_an_answer(run, name):
    run.edit(UP2, MISMATCH[name])
    v, why, x = K.engagement(T, K.load_arm(str(run.dir), *UP2))
    assert v == "MISMATCH" and x["got"], why
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and any("engagement MISMATCH" in w for w in res["why"])
    text = _render(run)
    assert "gave no valid reading, for the reasons listed. No side is named, and no ratio is given." in text and not re.search(r"\d+\.\d+x", text)
    assert f"_grouped_gemm_kernel {x['got']['_grouped_gemm_kernel']}" in text           # the counts are published
    assert _predictions(run, res) == {"P239": "FALSIFIED", "P240": "UNTESTED", "P241": "UNTESTED"}


@pytest.mark.parametrize("name", sorted(UNREAD))
def test_a_count_that_cannot_be_read_is_unread_and_never_a_mismatch(run, name):
    run.edit(UP2, UNREAD[name])
    assert K.engagement(T, K.load_arm(str(run.dir), *UP2))[0] == "UNREAD"
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and _predictions(run, res)["P239"] == "UNTESTED"


def test_the_torch_op_reads_zero_only_from_a_list_that_was_not_cut(run):
    assert _score(run)["verdict"] == "READ" and "aten::_grouped_mm not in the kept rows |" in _render(run)
    run.edit(UP, lambda r, p: p.update(top_cpu=p["top_cpu"][:79]))
    run.edit(US, lambda r, p: p.update(top_cpu=p["top_cpu"][:79]))
    assert K.engagement(T, K.load_arm(str(run.dir), *UP))[2]["got"]["aten::_grouped_mm"] == 0
    text = _render(run)
    assert all("aten::_grouped_mm 0 |" in next(ln for ln in text.splitlines() if ln.startswith(f"| {tag} | {steps} |")) for tag, steps in ((UP[1], "28 to 30"), (US[1], "27 to 27")))


# ------------------------------------------------------------------ Unsloth's graphs
def test_with_graphs_on_in_every_draw_its_state_is_the_proof_and_the_launches_are_only_reported(run):
    _graphs(run, "on")
    run.edit(UP, _count("_nf4_grouped_kernel", lambda c: c + 1))                         # no formula holds here
    res = _score(run)
    assert res["verdict"] == "READ" and res["graphs"] == "on", res["why"]
    assert K.engagement(T, K.load_arm(str(run.dir), *UP))[0] == "REPLAYED" and _predictions(run, res)["P239"] == "UNTESTED"
    text = _render(run)
    assert "It ran them in every draw here." in text and "Unsloth's own state is the proof of its fast path" in text and "The kernel counts prove" not in text
    row = next(ln for ln in text.splitlines() if ln.startswith("| ckpt_unsloth_m_fv_prof | 28 to 30 |"))
    assert "_nf4_grouped_kernel 2949" in row and row.endswith("| none |")


def test_with_graphs_on_the_kept_layers_and_the_cache_are_reported_and_not_required(run):
    """A replayed graph never asks the cache, and may take the memory that kept layers would use."""
    _graphs(run, "on")
    for key in UNS_JUDGED:
        run.edit(key, lambda r, p: (_cache_stops(r, p), r.update(layers_kept_per_forward=[[0] * 4] * 60)))
    res = _score(run)
    assert res["verdict"] == "READ", res["why"]
    assert "| unsloth/ckpt_unsloth_m_fv | timed | yes | - | 1.3303 | 0 | 1,152 | 0% | 0% | on |" in _render(run)


@pytest.mark.parametrize("counts, ok", [({"_nf4_grouped_kernel": 2304}, True), ({"_nf4_grouped_kernel": 2303}, False), ({"_nf4_grouped_kernel": 3456}, True), ({"_nf4_grouped_kernel": 3457}, False),
                                        ({"_grouped_wgrad_kernel": 2303}, False), ({"_grouped_gemm_kernel": 4607}, False)])
def test_replayed_kernels_the_profiler_did_not_see_leave_only_the_wall_time(run, counts, ok):
    """4P to 6P base launches a step, 12 x 192 to 18 x 192 over three, is all that any number of kept layers allows."""
    _graphs(run, "on")
    run.edit(UP2, lambda r, p: _set_counts(p, counts))
    res = _score(run)
    assert res["verdict"] == ("READ" if ok else "WALL_ONLY"), res["why"]
    if not ok:
        assert set(res["measures"]) == {"wall"} and res["headline"] is None and "launched" in res["why"][0]
        said = K.sentences(res)
        assert len(said) == 1 and "no side is named, because only the wall time could be read" in said[0] and "The GPU time could not be read." in said[0]
        assert not re.search(r"\d+\.\d+x", said[0]) and "| GPU ms a step, steps 28 to 30 | unread | unread |" in _render(run)
        assert _predictions(run, res) == {"P239": "UNTESTED", "P240": "UNTESTED", "P241": "HELD"}


@pytest.mark.parametrize("keys, since", [([UV2], 3), ([UP], 3), ([UP, UP2], 3), (UNS_JUDGED, 20)], ids=["one timed draw", "one profiled draw", "both profiled draws", "every draw from step 21"])
def test_draws_in_different_graph_states_are_listed_apart_and_never_averaged(run, keys, since):
    _graphs(run, "on", keys, since)
    if since == 20:                                                                      # changed within the judged steps
        assert K.graph_state(K.load_arm(str(run.dir), *UV)) == "changed"
    res = _score(run)
    assert res["verdict"] == "STATES_DIFFER" and not res["measures"] and res["headline"] is None and res["graphs"] is None, res["why"]
    page = " ".join(K.conditions(res))                                                    # what did not differ is still said as it was
    assert "Unsloth in bf16. Unsloth rounded their steps stochastically (seed 3407)" in page and "not alike in all its draws" not in page
    assert "Its draws here were not in one state." in page and "Where graphs were on, Unsloth's own state is the proof" in page and "The kernel counts prove" not in page
    said = K.sentences(res)
    assert len(said) == 1 and "no average, side or ratio" in said[0]
    text = _render(run)
    assert not re.search(r"\d+\.\d+x", text) and "spread e4b" not in text and "| 1.3303 |" in text        # each draw's own figure stays
    assert set(_predictions(run, res).values()) <= {"UNTESTED", "HELD"} and _predictions(run, res)["P241"] == "UNTESTED"


def test_a_draw_that_was_still_deciding_replayed_nothing_and_an_unknown_state_is_unread(arms):
    r = copy.deepcopy(arms[UV][0])
    for x in r["unsloth_state"]["steps"]:
        x["graphs"] = "probe"
    assert K.graph_state(r) == "off"
    r["unsloth_state"]["steps"][40]["graphs"] = None
    assert K.graph_state(r) is None and K.graph_state({}) is None and K.graph_state(arms[ED][0]) is None


# ------------------------------------------------------------------ the adapters' precision
def _in(experts, attention, rounded=True):
    return lambda r, p: r.update(adapter_precision=_trained_in(experts, attention, rounded))


def test_unsloth_that_stays_at_fp32_is_read_and_the_page_says_so(run):
    """That is its default as well, on a card with more room."""
    for key in UNS_JUDGED:
        run.edit(key, _in(FP32, FP32))
    res = _score(run)
    assert res["verdict"] == "READ", res["why"]
    assert res["precision"] == {"e4b": {"experts": BF16, "attention": FP32}, "unsloth": {"experts": FP32, "attention": FP32}} and res["rounding"] == "off"
    assert "with adapters in bf16 on the experts and fp32 on attention (e4b) and in fp32 (Unsloth): " in K.sentences(res)[0]
    line = next(c for c in K.conditions(res) if "own default precision" in c)
    assert "Unsloth in fp32. Nothing was rounded stochastically." in line and "seed" not in line
    assert "stochastic rounding off (0 of 0 bf16 weights, seed None, no counters)" in _render(run)


def test_a_rounding_that_is_switched_on_and_has_no_bf16_weight_to_round_is_off(run):
    for key in UNS_JUDGED:
        run.edit(key, lambda r, p: r.update(adapter_precision=_trained_in(FP32, FP32)))
        run.edit(key, lambda r, p: [x["rounding"].update(in_the_update=True, seed=3407) for x in r["adapter_precision"].values()])
    res = _score(run)
    assert res["verdict"] == "READ" and res["rounding"] == "off", res["why"]


def test_the_page_says_stochastic_only_when_it_was_on(run):
    for key in UNS_JUDGED:
        run.edit(key, _in(BF16, BF16, rounded=False))
    res = _score(run)
    assert res["verdict"] == "READ" and res["rounding"] == "off", res["why"]
    assert "Unsloth in bf16. Nothing was rounded stochastically." in " ".join(K.conditions(res))


@pytest.mark.parametrize("keys, fn, named", [
    ([UV2], _in(FP32, FP32), "adapters and stochastic rounding"), ([UP], _in(FP32, FP32), "adapters and stochastic rounding"), ([UP, UP2], _in(FP32, FP32), "adapters and stochastic rounding"),
    ([UV2], _in(BF16, FP32), "adapters"), ([UP2], _in(BF16, BF16, rounded=False), "stochastic rounding")],
    ids=["one timed draw", "one profiled draw", "both profiled draws", "attention alone", "the rounding alone"])
def test_unsloth_draws_in_different_precisions_are_listed_apart_and_never_averaged(run, keys, fn, named):
    for key in keys:
        run.edit(key, fn)
    res = _score(run)
    assert res["verdict"] == "STATES_DIFFER" and not res["measures"] and res["headline"] is None and res["differ"] == named.split(" and "), res["why"]
    assert f"Unsloth's {named} did not stay the same over all its draws" in K.sentences(res)[0] and "no average, side or ratio" in K.sentences(res)[0]
    text = _render(run)
    assert not re.search(r"\d+\.\d+x", text) and "with adapters in" not in K.sentences(res)[0]
    assert ("Unsloth not alike in all its draws. The table gives each one's." in text) is ("adapters" in named)
    assert ("Unsloth in bf16. Unsloth rounded their steps stochastically in some of its draws only, which the list" in text) is (named == "stochastic rounding")
    assert res["graphs"] == "off" and "It did not here." in text and "Its draws here were not in one state" not in text and "The kernel counts prove Unsloth's fast path" in text


def test_graphs_that_were_on_in_every_draw_are_said_so_when_only_the_types_differ(run):
    _graphs(run, "on")
    run.edit(UV2, _in(FP32, FP32))
    text = _render(run)
    assert "**Rule: STATES_DIFFER**" in text and "It ran them in every draw here." in text and "With graphs on, Unsloth's own state is the proof" in text and "The kernel counts prove" not in text


# ------------------------------------------------------------------ Unsloth's own check of rows laid end to end
PADDED_LEN = [[2 * n for n in s] for s in json.loads((P80 / "public" / "qwen3pos80_e4b_fused_attn4_m_fd.json").read_text())["microbatch_padded_len"]]     # these rows, padded to the longest


def _pads(verdict="mixes", every=True):
    """An arm of Unsloth's that padded: every micro-batch of the odd steps, or of all of them."""
    def fn(r, p):
        r["unsloth_state"]["packed_rows"] = verdict
        for i in range(60):
            if every or i % 2:
                r["packed_forwards_per_step"][i], r["slots_per_forward"][i], r["positions_per_step"][i] = 0, list(PADDED_LEN[i]), sum(PADDED_LEN[i])
    return fn


def test_a_run_that_unsloths_own_check_pads_is_read_and_the_page_says_so(run):
    for key in UNS_JUDGED:
        run.edit(key, _pads())
    res = _score(run)
    assert res["verdict"] == "READ" and res["padding"] == "by its own check", res["why"]
    page = " ".join(K.conditions(res))
    assert "and Unsloth's 129,460, with padding too: its own check of this model found that rows laid end to end would mix. A ratio per trained token" in page
    assert "Steps 18, 22, 27, 32, 36, 38, 40, 52, 54, 58 hold an Unsloth micro-batch over 1,024 positions, which" in page and "first timed draw" not in page.replace("After step 10, in its first timed draw", "")
    row = next(ln for ln in _render(run).splitlines() if ln.startswith("| unsloth/ckpt_unsloth_m_fv | timed |"))
    assert "| off | yes, by its own check | bf16 / bf16 |" in row


@pytest.mark.parametrize("key", [UP, UV2], ids=["at the gate", "in a timed draw"])
@pytest.mark.parametrize("fn", [_pads("as_is"), _pads(None), _pads(every=False)], ids=["its check allowed such rows", "no verdict", "some micro-batches only"])
def test_padding_that_unsloths_own_check_does_not_account_for_is_not_read(run, key, fn):
    run.edit(key, fn)
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and any("not every micro-batch came without padding, and no check of Unsloth's own accounts for that" in w for w in res["why"]), res["why"]


@pytest.mark.parametrize("key, tag, size", [(UV2, "ckpt_unsloth_m_fv_d2", "95,482"), (UV, "ckpt_unsloth_m_fv", "129,460")], ids=["the second timed draw", "the first timed draw"])
def test_draws_that_do_not_all_pad_alike_are_listed_apart(run, key, tag, size):
    """Every size then differs between the draws, so the page says whose it gives."""
    run.edit(key, _pads())
    res = _score(run)
    page = " ".join(K.conditions(res))
    assert "(Unsloth, in its first timed draw) of the mean positions" in page and "over 1,024 positions, in its first timed draw, which takes" in page
    assert res["verdict"] == "STATES_DIFFER" and res["differ"] == ["padding"] and res["padding"] is None and not res["measures"], res["why"]
    assert f"{tag} by its own check" in res["why"][0] and f"Unsloth's {size} in its first timed draw. Its draws did not all pad alike." in page


def test_no_padded_micro_batch_on_the_profiled_steps_takes_the_other_kernel_path(arms):
    """So the registered counts hold for a padded run too. e4b's receipt has the padded lengths."""
    assert max(max(s) for s in arms[ED][0]["slots_per_forward"][27:30]) == 886 < K.SLOT_CAP


def _spoil(path, value):
    def fn(r, p):
        at = r["adapter_precision"]
        for k in path[:-1]:
            at = at[k]
        at[path[-1]] = value
    return fn


FIRST, LAST = "before_step_1", "after_the_last_step"
PRECISION_FAULTS = {
    "no record": (lambda r, p: r.update(adapter_precision=None), "the adapters' types are unread"),
    "no record before the first step": (lambda r, p: r["adapter_precision"].pop(FIRST), "the adapters' types are unread"),
    "no record after the last step": (lambda r, p: r["adapter_precision"].pop(LAST), "the adapters' types are unread"),
    "another type after the last step": (_spoil((LAST, "experts"), {"torch.float16": 192}), "not the same before step 1 and after step 60"),
    "a third type throughout": (lambda r, p: [x.update(experts={"torch.float16": 192}) for x in r["adapter_precision"].values()], "the adapters' types are unread"),
    "two types in one kind": (lambda r, p: [x.update(attention={BF16: 1, FP32: 383}) for x in r["adapter_precision"].values()], "the adapters' types are unread, mixed"),
    "a tensor too few": (lambda r, p: [x.update(attention={FP32: 383}) for x in r["adapter_precision"].values()], "the adapters' types are unread"),
    "a third kind of tensor": (lambda r, p: [x.update(other={FP32: 1}) for x in r["adapter_precision"].values()], "the adapters' types are unread"),
}


@pytest.mark.parametrize("name", sorted(PRECISION_FAULTS))
@pytest.mark.parametrize("key", [ED2, UV2, EP2, UP2], ids=["e4b timed", "unsloth timed", "e4b profiled", "unsloth profiled"])
def test_an_arm_whose_precision_cannot_be_read_leaves_the_run_without_a_reading(run, name, key):
    fn, want = PRECISION_FAULTS[name]
    run.edit(key, fn)
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and any(want in w for w in res["why"]), res["why"]
    _render(run)


@pytest.mark.parametrize("experts, attention", [(FP32, FP32), (BF16, BF16)])
def test_e4b_away_from_its_own_default_is_not_read(run, experts, attention):
    run.edit(ED2, _in(experts, attention, None))
    assert any("not in its default bf16 on the experts and fp32 on attention" in w for w in _score(run)["why"])


@pytest.mark.parametrize("name, fn", [
    ("no word on it", _in(BF16, BF16, None)), ("some of the weights", _spoil((LAST, "rounding", "bf16_weights_covered"), 575)), ("not in the update", _spoil((LAST, "rounding", "in_the_update"), False)),
    ("switched off", _spoil((LAST, "rounding", "enabled"), False)), ("no seed", _spoil((LAST, "rounding", "seed"), None)), ("gone after the last step", _spoil((LAST, "rounding", "bf16_weights_covered"), 0)),
    ("only before the first step", _spoil((FIRST, "rounding", "bf16_weights_covered"), 0)),
    ("some of the weights throughout", lambda r, p: [x["rounding"].update(bf16_weights_covered=192) for x in r["adapter_precision"].values()]),
    ("a covered count that is no number", lambda r, p: [x["rounding"].update(bf16_weights_covered=None) for x in r["adapter_precision"].values()]),
    ("an optimizer that rounds by itself", lambda r, p: [x["rounding"].update(bf16_weights_covered=0, by_itself=True) for x in r["adapter_precision"].values()]),
    ("no word on whether it rounds by itself", lambda r, p: [x["rounding"].update(bf16_weights_covered=0, by_itself=None) for x in r["adapter_precision"].values()])])
def test_a_rounding_that_is_neither_wholly_on_nor_off_is_not_read(run, name, fn):
    run.edit(UV2, fn)
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and any("how Unsloth's optimizer rounded its bf16 adapters is unread" in w for w in res["why"]), res["why"]


@pytest.mark.parametrize("key", JUDGED, ids=["_".join(k) for k in JUDGED])
@pytest.mark.parametrize("value", ["cd" * 32, None, "x"])
def test_every_judged_arm_must_start_from_the_same_adapter_values(run, key, value):
    run.edit(key, lambda r, p: r.update(start_sha_as_bf16=value))
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and any("did not start from the same adapter values" in w for w in res["why"]), res["why"]
    assert res["gate"] is (key not in GATES)


def test_the_same_start_must_have_been_read(run):
    for key in JUDGED:
        run.edit(key, lambda r, p: r.update(start_sha_as_bf16=None))
    assert _score(run)["verdict"] == "NOT_READ"


# ------------------------------------------------------------------ the rule
def test_a_whole_run_reads_and_the_general_predicates_pass_every_arm(run):
    res = _score(run)
    assert res["verdict"] == "READ", res["why"]
    assert res["gate"] and [x["why"] for x in res["rows"]] == [[]] * 8 and {(x["side"], x["tag"]) for x in res["rows"]} == set(JUDGED)
    assert res["measures"]["gpu"]["draws"]["e4b"][0] == pytest.approx(5715.8 / 3) and res["measures"]["wall"]["draws"]["unsloth"][0] == 1.3303
    assert res["headline"] == "unsloth" and _predictions(run, res) == {"P239": "HELD", "P240": "HELD", "P241": "HELD"}


def test_the_wall_time_is_the_timed_draws_and_the_gpu_time_the_profiled_ones(run):
    """No judged second comes from an arm that ran the profiler, and no judged GPU time from one that did not."""
    _figures(run, (1000, 1010, 800, 808), (2.0, 2.02, 1.6, 1.62))
    for key in (EP, EP2, UP, UP2):
        run.edit(key, _wall(9.0))
    m = _score(run)["measures"]
    assert m["wall"]["draws"] == {"e4b": [2.0, 2.02], "unsloth": [1.6, 1.62]} and m["gpu"]["draws"] == {"e4b": [1000, 1010], "unsloth": [800, 808]}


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


WHERE = (f"On 2026-12-25, on one RTX 5090 ({json.loads((P80 / 'public' / 'box.json').read_text())['cpu']}) and torch {K.TORCH}, at TC1's field recipe, "
         f"the main branches of e4b (`{E4B_SHA[:8]}`) and Unsloth (`{COMMITS['unsloth'][:8]}`) of 24 December 2026, "
         "with adapters in bf16 on the experts and fp32 on attention (e4b) and in bf16 (Unsloth)")


@pytest.mark.parametrize("name, b, want", [
    ("both ahead", "unsloth", ": e4b took 1.25x Unsloth's GPU time a step and 1.25x its wall time. GPU time a step: e4b 1005 ms, Unsloth 804 ms (steps 28 to 30, kernels only). "
     "Wall time a step: e4b 2.010 s, Unsloth 1.610 s (median of steps 11 to 60)."),
    ("both ahead", "e4b", ": Unsloth took 1.25x e4b's GPU time a step and 1.25x its wall time. GPU time a step: e4b 804 ms, Unsloth 1005 ms (steps 28 to 30, kernels only). "
     "Wall time a step: e4b 1.610 s, Unsloth 2.010 s (median of steps 11 to 60)."),
    ("gpu ahead, wall under the bar the same way", "unsloth", ": e4b took 1.25x Unsloth's GPU time a step and 1.03x its wall time (under our 5 % bar). GPU time a step: e4b 1005 ms, "
     "Unsloth 804 ms (steps 28 to 30, kernels only). Wall time a step: e4b 2.010 s, Unsloth 1.955 s (median of steps 11 to 60)."),
    ("gpu ahead, wall under the bar the same way", "e4b", ": Unsloth took 1.25x e4b's GPU time a step and 1.03x its wall time (under our 5 % bar). GPU time a step: e4b 804 ms, "
     "Unsloth 1005 ms (steps 28 to 30, kernels only). Wall time a step: e4b 1.955 s, Unsloth 2.010 s (median of steps 11 to 60)."),
    ("gpu one way, wall the other", "unsloth", ": no side is named. GPU time shows a gap over our 5 % bar, wall time a gap over our 5 % bar. GPU time a step: e4b 1005 ms, Unsloth 804 ms "
     "(steps 28 to 30, kernels only). Wall time a step: e4b 1.610 s, Unsloth 2.010 s (median of steps 11 to 60)."),
    ("wall draws apart", "e4b", ": no side is named. GPU time shows a gap over our 5 % bar, wall time not stable between a side's own two draws. GPU time a step: e4b 804 ms, Unsloth 1005 ms "
     "(steps 28 to 30, kernels only). Wall time a step: e4b 1.560 s, Unsloth 2.010 s (median of steps 11 to 60).")])
def test_the_published_sentence_is_exactly_this(run, name, b, want):
    ga, gb, wa, wb, *_ = CASES[name]
    _figures(run, *((*ga, *gb), (*wa, *wb)) if b == "unsloth" else ((*gb, *ga), (*wb, *wa)))
    res = _score(run)
    assert K.sentences(res) == [WHERE + want] and f"> {WHERE}{want}" in _render(run)


def test_the_conditions_under_the_figures_are_exactly_these(run):
    assert K.conditions(_score(run)) == [
        f"Both sides are the main branch as it stood at 19:07 UTC on 24 December 2026, by commit and unreleased: experts4bit-qlora `{E4B_SHA[:8]}`, grouped-nf4-gemm `{GNF4_SHA[:8]}`, unsloth `{COMMITS['unsloth'][:8]}`, "
        f"unsloth_zoo `{COMMITS['unsloth_zoo'][:8]}`.",
        "Unsloth trained in its own trainer at its defaults. e4b trained in a plain loop around `enable_fast_train`, the fast path its README gives. Its command-line trainer, which sorts rows by "
        "length and pads less, was not used, because both sides had to see the same rows in the same order.",
        "Both weight the loss by the step's tokens and clip gradients at 1.0. Our older rows did neither, and ran both sides in one shared loop.",
        "Each side trained its adapters at its own default precision, read before the first step and after the last: e4b in bf16 on the experts and fp32 on attention, Unsloth in bf16. "
        "Unsloth rounded their steps stochastically (seed 3407), which e4b does not do. That is the type the adapters are stored in. The type they are "
        "multiplied in and the type of their gradients were not read. The rows, the number of updates, the rank and the starting values, compared as bf16, were matched. "
        "Our older matched rows set both sides to fp32.",
        "Both sides trained on the same rows in the same order: 95,002 tokens in 60 steps. e4b's batches hold 129,460 positions, with padding, and Unsloth's 95,482, laid end to end. A ratio per trained token "
        "is therefore the ratio per step.",
        "Wall time comes from draws that ran no profiler, GPU time from separate profiled draws. The profiled steps hold 100.0% (e4b) and 99.8% (Unsloth) of the mean positions of steps 11 to 60.",
        "Each figure has two draws a side, on one box. They show that a side repeats itself there, within 5%, and not how boxes differ. A gap under 5% is never called one.",
        "The kernel counts prove Unsloth's fast path on the profiled steps, not on every step.",
        f"Both sides ran on torch {K.TORCH}. Our older rows ran on 2.12.1. They also differ in the training loop, the loss weighting, the adapters' precision and "
        "Unsloth's release, so this result and theirs are not a before and an after.",
        "Unsloth can run its layers as recorded CUDA graphs. It did not here. By its own rule, as we read it, a run with these rows needs about 110 steps or more before they can pay, and this one "
        "has 60. They may switch on in a full pass over a few thousand rows, which this run doesn't test.",
        "Unsloth's trainer spends free memory on speed. After step 10, in its first timed draw, it kept the activations of 21.8 of 48 layers a micro-batch on average, and its cache of decoded weights served "
        "90% of the reads it counted.",
        "This is no test of Unsloth's automatic offloading: the model fits on this card, and nothing asked for it.",
        "When a run is set in epochs, Unsloth's trainer packs rows by default if its own check of the model allows that. A fixed number of steps turns it off. We did not measure it.",
        "Step 27 holds an Unsloth micro-batch over 1,024 positions, which takes another kernel path. The wall time includes it and the GPU time does not."]


def test_the_table_of_measures_has_these_columns_and_rows(run):
    _figures(run, (1000, 1010, 800, 808), (2.0, 2.02, 1.95, 1.96))
    text = _render(run)
    assert f"| measure (torch {K.TORCH}) | e4b draws | Unsloth draws | spread e4b / Unsloth | reads |\n|---|---|---|---|---|\n" in text
    assert "| GPU ms a step, steps 28 to 30 | 1000.0 / 1010.0 | 800.0 / 808.0 | 1.00% / 1.00% | AHEAD Unsloth |\n" in text
    assert "| wall s a step, median of 11 to 60 | 2.0000 / 2.0200 | 1.9500 / 1.9600 | 1.00% / 0.51% | NO_DIFFERENCE |\n" in text


def test_swapping_the_two_sides_swaps_only_the_names():
    for ga, gb, *_ in CASES.values():
        x, y = K.measure(ga, gb), K.measure(gb, ga)
        assert x["state"] == y["state"] and x["median"]["e4b"] == y["median"]["unsloth"] and (x["ahead"], y["ahead"]) in (("unsloth", "e4b"), ("e4b", "unsloth"), (None, None))


@pytest.mark.parametrize("low, state", [(950.0, "AHEAD"), (950.1, "NO_DIFFERENCE")])
def test_the_bar_is_five_percent_of_the_slower_side(low, state):
    assert K.measure((1000, 1000), (low, low))["state"] == state
    assert K.measure((low, low), (1000, 1000))["state"] == state


@pytest.mark.parametrize("draws, state", [((975, 1025), "AHEAD"), ((974.9, 1025.1), "UNSTABLE")])
def test_two_draws_exactly_five_percent_apart_are_still_stable(draws, state):
    assert K.measure(draws, (500, 500))["state"] == state and K.measure((500, 500), draws)["state"] == state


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
    for key in (ED, ED2, EP, EP2) if better == "unsloth" else (UV, UV2, UP, UP2):
        run.edit(key, lambda r, p: r.update(eval_loss_final=r["eval_loss_final"] + 0.02))
    res = _score(run)
    assert res["verdict"] == "QUALITY_DIFFERS" and res["headline"] is None
    text = _render(run)
    assert "so no side is named" in K.sentences(res)[0] and not re.search(r"\d+\.\d+x", text) and "AHEAD Unsloth" not in text and "AHEAD e4b" not in text
    assert ", no side named |" in text or res["measures"]["gpu"]["ahead"] is res["measures"]["wall"]["ahead"] is None


@pytest.mark.parametrize("gap, verdict", [(0.0078125, "READ"), (0.01, "READ"), (0.0100001, "QUALITY_DIFFERS")])
def test_the_held_out_bar_lets_exactly_its_own_figure_pass(run, monkeypatch, gap, verdict):
    monkeypatch.setattr(K, "HELDOUT_MAX", 0.0078125 if gap == 0.0078125 else 0.01)       # a power of two is exact in floating point, 0.01 is held to its nearest
    for key in JUDGED:
        run.edit(key, lambda r, p, k=key: r.update(eval_loss_final=gap if k[0] == "e4b" else 0.0))
    assert _score(run)["verdict"] == verdict


def test_kept_layers_that_differ_between_two_draws_are_reported_and_not_void(run):
    def fn(r, p):
        _kept(28, [19, 19, 18, 18])(r, p)                                                # 74 kept: ten forwards more
        for name, add in (("_nf4_grouped_kernel", 20), ("_grouped_gemm_kernel", 40)):
            _count(name, lambda c, a=add: c + a)(r, p)
    run.edit(UP2, fn)
    res = _score(run)
    assert res["verdict"] == "READ", res["why"]
    assert "| ckpt_unsloth_m_fv_prof | 28 to 30 | 300/288/310 |" in _render(run) and "| ckpt_unsloth_m_fv_prof_d2 | 28 to 30 | 310/288/310 |" in _render(run)


def _pop(*keys):
    def fn(r, p):
        for k in keys:
            r.pop(k, None)
    return fn


DRAW_FAULTS = {
    "an arm that ran out of memory": (lambda r, p: r.update(status="oom", reason="OOM at step 9"), "did not finish"),
    "frozen weights changed": (lambda r, p: r.update(C1_bit_exact=False, status="c1_failed"), "C1 FAILED"),
    "another torch": (lambda r, p: r["env"].update(torch="2.12.1+cu130"), "torch '2.12.1+cu130', not the pinned"),
    "another release": (lambda r, p: r["env"].update(unsloth="2026.1.1"), "unsloth '2026.1.1', not the pinned"),
    "another stack": (lambda r, p: r["env"].update(transformers="5.17.0"), "transformers '5.17.0', not the pinned"),
    "another datasets": (lambda r, p: r["env"].update(datasets="4.0.0"), "datasets '4.0.0', not the pinned"),
    "a commit of ours that is another one": (lambda r, p: r["env"]["commits"].update({"grouped-nf4-gemm": "cd" * 20}), "grouped-nf4-gemm was installed from 'cdcd"),
    "a commit of theirs that is unread": (lambda r, p: r["env"]["commits"].pop("unsloth_zoo"), "unsloth_zoo was installed from None"),
    "no commits": (lambda r, p: r["env"].pop("commits"), "experts4bit-qlora was installed from None"),
    "a setting in the arm's environment": (lambda r, p: r["env"]["unsloth_env"].update(UNSLOTH_MOE_NF4_AUTOTUNE="1"), "UNSLOTH_MOE_NF4_AUTOTUNE"),
    "no stamps": (_pop("arm_hook"), "step stamps"),
    "another hook": (lambda r, p: r["arm_hook"].update(sha256="0" * 64), "step stamps"),
    "a NaN wall time": (lambda r, p: r.update(s_per_step_median_11plus=float("nan")), "s_per_step_median_11plus nan"),
    "an infinite held-out loss": (lambda r, p: r.update(eval_loss_final=float("inf")), "eval_loss_final inf"),
    "no peak": (_pop("peak_vram_gb"), "peak_vram_gb None"),
    "a short run": (lambda r, p: r.update(steps=59, losses=r["losses"][:59]), "step count"),
    "other tokens": (lambda r, p: r["tokens"].update(sha256="0" * 64), "tokens sha differs"),
    "another arm file": (lambda r, p: r["arm_file"].update(sha256="0" * 64), "did not run from this kit's tc1_trainer_arm.py"),
    "the old arm": (lambda r, p: r["arm_file"].update(name="tc1_arm.py"), "did not run from this kit's tc1_trainer_arm.py"),
    "another harness under it": (lambda r, p: r["arm_file"].update(tc1_arm_sha256="0" * 64), "did not run from this kit's tc1_trainer_arm.py"),
    "a row out of order": (lambda r, p: r.update(n_wrong_batches=1), "1 forwards were not the registered rows"),
    "no word on the rows": (_pop("n_wrong_batches"), "None forwards were not the registered rows"),
    "a second optimizer": (lambda r, p: r.update(other_optimizer_steps=2), "2 steps of another optimizer"),
    "no token counts": (_pop("trained_tokens_per_step"), "are unread"),
    "the other side's loop": (lambda r, p: r["loop"].update(loop="trainer" if r["framework"] == "e4b" else "plain"), "trained in"),
}


@pytest.mark.parametrize("name", sorted(DRAW_FAULTS))
@pytest.mark.parametrize("key", [ED2, UV2, EP2, UP2], ids=["e4b timed", "unsloth timed", "e4b profiled", "unsloth profiled"])
def test_one_faulty_draw_leaves_the_run_without_a_reading(run, name, key):
    fn, want = DRAW_FAULTS[name]
    run.edit(key, fn)
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and any(want in w for w in res["why"]), res["why"]
    assert res["headline"] is None and not res["measures"]
    _render(run)


PROFILE_FAULTS = {"a NaN GPU time": (lambda r, p: p["summary"].update(device_ms=float("nan")), "GPU time"),
                  "a re-derived GPU time": (lambda r, p: p["summary"].update(device_ms_method="kernels_only_derived"), "GPU time"),
                  "another window": (lambda r, p: r.update(profile_warm=20), "not 3 after 27"),
                  "a profiled step that was run again": (lambda r, p: r["extra_forwards_per_step"].__setitem__(28, 1), "a profiled step was run again")}


@pytest.mark.parametrize("name", sorted(PROFILE_FAULTS))
@pytest.mark.parametrize("key", [EP2, UP2], ids=["e4b", "unsloth"])
def test_a_faulty_profile_leaves_the_run_without_a_reading(run, name, key):
    fn, want = PROFILE_FAULTS[name]
    run.edit(key, fn)
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and any(want in w for w in res["why"]), res["why"]


@pytest.mark.parametrize("key", [ED, UV])
def test_a_timed_draw_that_ran_the_profiler_is_no_timed_draw(run, arms, key):
    prof = copy.deepcopy(arms[(key[0], key[1] + "_prof")][1])
    (run.dir / f"qwen3pos85_{'_'.join(key)}_profile.json").write_text(json.dumps(prof))
    assert any("a timed arm ran under the profiler" in w for w in _score(run)["why"])


UNSLOTH_FAULTS = {
    "a padded micro-batch": (lambda r, p: r["packed_forwards_per_step"].__setitem__(40, 3), "not every micro-batch came without padding"),
    "a callback of ours": (lambda r, p: r["loop"]["callbacks"].append("tc1_trainer_arm.Watch"), "not all its libraries' own"),
    "no word on the callbacks": (lambda r, p: r["loop"].pop("callbacks"), "the trainer's callbacks are unread"),
    "another expert backend": (lambda r, p: r.update(moe_backend_selected="native_torch"), "Unsloth's experts ran on 'native_torch'"),
    "no word on the kept layers": (lambda r, p: r.update(layers_kept_per_forward=None), "the expert forwards per step are unread"),
    "a callback that switched the cache off": (lambda r, p: r["unsloth_state"]["weight_cache"].update(user_callbacks_off=1), "a callback switched Unsloth's weight cache off"),
    "no counters of the cache": (lambda r, p: r["unsloth_state"].update(weight_cache=None), "the counters of Unsloth's weight cache are unread"),
    "an optimizer hook of ours without its mark": (lambda r, p: r["unsloth_state"]["steps"][7]["foreign_step_hooks"].append("__main__.StepWatch._stepped"),
                                                   "kept Unsloth from folding the clip into its optimizer step (__main__.StepWatch._stepped)"),
    "no word on the optimizer hooks": (lambda r, p: r["unsloth_state"]["steps"][59].pop("foreign_step_hooks"), "the optimizer hooks beside Unsloth's own are unread"),
    "no record of its state": (lambda r, p: r.update(unsloth_state=None), "Unsloth's graph state is unread"),
}


@pytest.mark.parametrize("name", sorted(UNSLOTH_FAULTS))
def test_an_unsloth_draw_that_did_not_run_as_its_user_would_is_not_read(run, name):
    fn, want = UNSLOTH_FAULTS[name]
    run.edit(UV2, fn)
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and any(want in w for w in res["why"]), res["why"]


def test_a_micro_batch_run_again_outside_the_profiled_steps_is_reported_and_not_void(run):
    def fn(r, p):
        r["extra_forwards_per_step"][39], r["forwards_per_step"][39], r["packed_forwards_per_step"][39] = 1, 5, 5
        r["layers_kept_per_forward"][39] = [None, 20, 20, 20, 20]
    run.edit(UV2, fn)
    res = _score(run)
    assert res["verdict"] == "READ", res["why"]
    assert "- unsloth/ckpt_unsloth_m_fv_d2: 1 micro-batches were run again after an out-of-memory error" in _render(run)


def test_draws_that_trained_on_different_numbers_of_tokens_are_not_compared(run):
    run.edit(UV2, lambda r, p: r["trained_tokens_per_step"].__setitem__(3, 1))
    assert any("the same number of tokens" in w for w in _score(run)["why"])


def test_e4b_without_its_chunked_loss_or_with_a_refusal_is_not_read(run):
    run.edit(ED, lambda r, p: r["chunked_lm_loss"].update(runtime_refusals=1))
    run.edit(ED2, lambda r, p: r.update(chunked_lm_loss=None))
    assert sum("chunked loss" in w for w in _score(run)["why"]) == 2


@pytest.mark.parametrize("clock, want", [({"mhz": 2400}, "card REFUSE"), ({"mask": 0x40}, "card REFUSE"), ({"mhz": 180}, "card UNREAD")])
def test_a_slow_slowed_or_unread_card_leaves_the_run_without_a_reading(run, clock, want):
    run.edit(UV, lambda r, p: None, **clock)
    assert any(want in w for w in _score(run)["why"])


def test_the_first_steps_clock_is_left_out_and_no_other_steps(run, arms):
    """A first step of 200 s of compilation at an idle clock would else outweigh every other sample."""
    def slow(r, p):
        r["step_ms"][0] += 200_000
        for e in r["arm_hook"]["record"]["edges"][1:]:
            e["t"] += 200
    run.edit(UV, slow, first=1500)
    r = K.load_arm(str(run.dir), *UV)
    assert r["_clock"]["verdict"] == "PASS" and r["_clock"]["sm_median"] == 2880 and r["_clock"]["whole_log_sm_median"] == 1500
    assert _score(run)["verdict"] == "READ"
    run.edit(UV, lambda r, p: None, mhz=1500)
    assert K.load_arm(str(run.dir), *UV)["_clock"]["verdict"] == "REFUSE"


def test_the_profilers_first_step_is_still_left_out_after_the_shift(run):
    seen = {}

    class Clock:
        step_windows = staticmethod(K._clock().step_windows)

        @staticmethod
        def read_draw(path, r, floor):
            seen.update(r)
            return {}
    r = json.loads((run.dir / "qwen3pos85_unsloth_ckpt_unsloth_m_fv_prof.json").read_text())
    K.read_clock(Clock, "x", r)
    assert seen["profile_warm"] == 26 and seen["step_ms"] == r["step_ms"][1:] and [e["i"] for e in seen["arm_hook"]["record"]["edges"]] == list(range(60))
    assert seen["arm_hook"]["record"]["edges"][26]["t"] == r["arm_hook"]["record"]["edges"][27]["t"]


def test_a_receipt_or_a_profile_under_another_arms_name_is_refused(run):
    base = run.dir / "qwen3pos85_unsloth_ckpt_unsloth_m_fv_prof"
    base2 = f"{base}_d2"
    Path(f"{base2}_profile.json").write_text(Path(f"{base}_profile.json").read_text())
    assert any("not this receipt's own" in w for w in _score(run)["why"])
    Path(f"{base2}.json").write_text(Path(f"{base}.json").read_text())
    assert any("did not finish" in w and "the receipt under this name is" in w for w in _score(run)["why"])


@pytest.mark.parametrize("missing", ["POS85_PINS", "SOURCE_PROOF fastcheck", "SOURCE_PROOF binding", "POS85_KNOB_ENV", "CARD_CLOCK", "SINGLE_THREAD", "DRIVER"])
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


@pytest.mark.parametrize("field, value", [("source_equal", False), ("source", "SOURCE differs"), ("first_diff", "x.py"), ("pycache_fresh", False), ("pycache_prefix", "/tmp/tc1-pycache-aaaaaa"),
                                          ("imports", {"other": "/v"}), ("url", "https://github.com/other/unsloth"), ("version", "2026.1.1"), ("commit", "0" * 40)])
def test_every_field_of_a_commits_proof_is_held(run, field, value):
    p = run.dir / "source_proof_pos85_binding.json"
    recs = [json.loads(ln) for ln in p.read_text().splitlines()]
    next(r for r in recs if r["dist"] == "unsloth")[field] = value
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert K.box_why(str(run.dir))[1] == [f"no single proof that unsloth on the box is the registered commit {COMMITS['unsloth'][:16]}"]


def test_a_box_without_its_cpu_is_a_box_failure(run):
    (run.dir / "box.json").write_text("{}")
    assert K.box_why(str(run.dir))[1] == ["no host CPU in box.json"]


def test_a_version_and_a_knob_off_the_kit_are_box_failures(run):
    v = run.dir / "versions.txt"
    v.write_text(v.read_text().replace(f"triton(t212) {STACK['triton']}", "triton(t212) 0.0.1"))
    s = run.dir / "summary.txt"
    s.write_text(s.read_text().replace("POS85_KNOB_ENV none", "POS85_KNOB_ENV UNSLOTH_MOE_NF4_AUTOTUNE"))
    why = " ".join(K.box_why(str(run.dir))[1])
    assert f"triton(t212) {STACK['triton']}" in why and "POS85_KNOB_ENV" in why


# ------------------------------------------------------------------ the gate, and the profiler's own effect
def test_the_gate_reads_the_first_profiled_draw_of_each_side_alone(run):
    assert K.gate(T, str(run.dir)) == (True, [])
    for key in REST:
        (run.dir / f"qwen3pos85_{'_'.join(key)}.json").unlink()
    assert K.gate(T, str(run.dir)) == (True, [])


@pytest.mark.parametrize("key, fn, clock, want", [
    (UP, MISMATCH["one launch more of one kernel"], {}, "engagement MISMATCH"), (UP, _pop("arm_hook"), {}, "step stamps"), (UP, UNSLOTH_FAULTS["a callback that switched the cache off"][0], {}, "weight cache off"),
    (EP, DRAW_FAULTS["another release"][0], {}, "not the pinned"), (EP, lambda r, p: None, {"mhz": 2400}, "card REFUSE"),
    (EP, lambda r, p: r.update(lora_path_loop_steps=[3], lora_loop_share=[0.5] * 60), {}, "per-expert LoRA loop ran"),
    (EP, lambda r, p: r.update(kernel_calls_per_step_min=383), {}, "kernel calls/step min 383"),
    (UP, DRAW_FAULTS["an arm that ran out of memory"][0], {}, "did not finish")])
def test_a_gate_arm_that_fails_stops_the_rule_whatever_the_draws_say(run, key, fn, clock, want):
    """Either side's: our own fast path has no published reading on this torch, so its engagement is checked here too."""
    run.edit(key, fn, **clock)
    passed, why = K.gate(T, str(run.dir))
    assert not passed and any(want in w for w in why), why
    res = _score(run)
    assert res["verdict"] == "NOT_READ" and res["why"][0].startswith("the gate failed") and not res["measures"]


def _keeps_nothing_there(r, p):
    r["layers_kept_per_forward"][27:30] = [[0] * 4 for _ in range(3)]
    if p is not None:
        _set_counts(p, {"_nf4_grouped_kernel": 3456, "_grouped_gemm_kernel": 6912, "_grouped_wgrad_kernel": 2304})


def test_a_profiler_that_switched_the_kept_layers_off_leaves_only_the_wall_time(run):
    run.edit(UP2, _keeps_nothing_there)
    res = _score(run)
    assert res["verdict"] == "WALL_ONLY" and "ran 1,152 expert forwards on the profiled steps, where the timed draws ran 898 and 898" in res["why"][0] and set(res["measures"]) == {"wall"}


@pytest.mark.parametrize("mine, theirs, same", [
    ((945, 900), (900, 900), True), ((946, 900), (900, 900), False), ((900, 946), (900, 900), False), ((855, 900), (900, 900), True), ((854, 900), (900, 900), False),
    ((1000, 700), (720, 960), True), ((1009, 960), (720, 960), False), ((683, 960), (720, 960), False), ((900, 900), (None, 900), True), ((946, 900), (None, 900), False),
    ((900, 900), (None, None), False), ((None, 900), (900, 900), False)])
def test_profiled_and_timed_draws_must_have_done_the_same_work_on_the_profiled_steps(monkeypatch, mine, theirs, same):
    """Within 5 % of the timed draws' own range, on either side: more work or less is as wrong."""
    monkeypatch.setattr(K, "window_forwards", lambda r: r)
    assert (K.profiler_effect(mine, theirs) == "") is same


@pytest.mark.parametrize("mine, theirs, same", [
    ((0.90, 0.85), (0.90, 0.90), True), ((0.90, 0.84), (0.90, 0.90), False), ((0.95, 0.90), (0.90, 0.90), True), ((0.96, 0.90), (0.90, 0.90), False), ((0.60, 0.60), (0.55, 0.80), True),
    ((0.0, 0.0), (0.0, 0.0), True), ((0.0, 0.0), (0.0, 0.9), True), ((None, 0.9), (0.9, 0.9), False), ((0.9, 0.9), (None, 0.9), False), ((0.9, 0.9), (None, None), False)])
def test_the_cache_must_have_served_alike_with_and_without_the_profiler(monkeypatch, mine, theirs, same):
    """Within five points of the timed draws' own range, on either side."""
    monkeypatch.setattr(K, "cache_share", lambda r, first, last: r["share"] if (first, last) == (28, 30) else 1 / 0)
    monkeypatch.setattr(K, "_grown", lambda r, key, first, last: 7 if (first, last) == (28, 30) else 1 / 0)
    wrap = lambda v: [{"share": x} for x in v]                                                                                        # noqa: E731
    assert (K.profiler_on_the_cache(wrap(mine), wrap(theirs)) == "") is same


@pytest.mark.parametrize("mine, theirs, same", [
    ((945, 900), (900, 900), True), ((946, 900), (900, 900), False), ((855, 900), (900, 900), True), ((854, 900), (900, 900), False), ((900, 1009), (720, 960), False),
    ((0, 0), (0, 0), True), ((0, 900), (900, 900), False), ((1, 0), (0, 0), False)])
def test_the_cache_must_have_counted_as_many_reads_with_and_without_the_profiler(monkeypatch, mine, theirs, same):
    """Within 5 % of the timed draws' own range, on either side."""
    monkeypatch.setattr(K, "cache_share", lambda r, first, last: 0.9)
    monkeypatch.setattr(K, "_grown", lambda r, key, first, last: {"cache_hits": r, "cache_misses": 0, "cache_foreign_off": 0}[key])
    why = K.profiler_on_the_cache(mine, theirs)
    assert (why == "") is same and (same or "reads on the profiled steps" in why)


def test_a_cache_lost_after_the_first_profiled_step_is_seen_although_no_share_moves(run):
    """Its counters stand still once it is dropped. A timed draw that had dropped its own long before does not hide that."""
    def lost(r, p):
        for x in r["unsloth_state"]["steps"][28:]:
            x.update(cache_hits=90 * 27, cache_misses=10 * 27, cache_foreign_off=0)
    run.edit(UV, _drops_the_cache(5))
    assert _score(run)["verdict"] == "READ"
    for key in (UP, UP2):
        run.edit(key, lost)
    res = _score(run)
    assert res["verdict"] == "WALL_ONLY" and "counted 100 reads on the profiled steps of a profiled draw, where it counted 300 and 300" in res["why"][0], res["why"]
    for key in (UP, UP2):
        run.edit(key, _drops_the_cache(28))
    res = _score(run)
    assert res["verdict"] == "WALL_ONLY" and "Unsloth emptied its cache on the profiled steps" in res["why"][0], res["why"]


def _drops_the_cache(step):
    def fn(r, p):
        for x in r["unsloth_state"]["steps"][step - 1:]:
            x["cache_foreign_off"] = 1
    return fn


@pytest.mark.parametrize("keys, step, verdict", [([UP2], 30, "WALL_ONLY"), ([UP2], 28, "WALL_ONLY"), ([UP2], 31, "READ"), ([UP2], 27, "READ"), ([UV2], 28, "READ"), ([UP2, UV], 28, "READ")],
                         ids=["at step 30", "at step 28", "after the profiled steps", "before the profiled steps", "in a timed draw alone", "in both kinds"])
def test_a_cache_that_only_the_profiled_draws_lost_leaves_only_the_wall_time(run, keys, step, verdict):
    for key in keys:
        run.edit(key, _drops_the_cache(step))
    res = _score(run)
    assert res["verdict"] == verdict, res["why"]
    if verdict == "WALL_ONLY":
        assert "Unsloth emptied its cache on the profiled steps of a profiled draw because of memory it did not know, more often than in either timed draw" in res["why"][0] and set(res["measures"]) == {"wall"}


def test_a_cache_the_profiler_starved_leaves_only_the_wall_time(run):
    def starved(r, p):
        for i, x in enumerate(r["unsloth_state"]["steps"]):
            if i >= 27:
                x.update(cache_hits=90 * 26, cache_misses=10 * 26 + 100 * (i - 26))
    run.edit(UP, starved)
    res = _score(run)
    assert res["verdict"] == "WALL_ONLY" and "served 0% of the reads it counted on the profiled steps" in res["why"][0], res["why"]


def test_kept_layers_that_fall_partly_are_seen_as_well(run):
    """One of 48 layers kept instead of about 21: the launches match the marks, and the work is still not the timed draws'."""
    def few(r, p):
        r["layers_kept_per_forward"][27:30] = [[1] * 4 for _ in range(3)]
        _set_counts(p, {"_nf4_grouped_kernel": 2 * 1140 + 1152, "_grouped_gemm_kernel": 4 * 1140 + 2304, "_grouped_wgrad_kernel": 2304})
    run.edit(UP, few)
    run.edit(UP2, few)
    res = _score(run)
    assert res["verdict"] == "WALL_ONLY" and "ran 1,140 expert forwards" in res["why"][0], res["why"]


# ------------------------------------------------------------------ what Unsloth's two memory features did is told, not judged
def _cache_stops(r, p):
    for x in r["unsloth_state"]["steps"][9:]:
        x.update(cache_hits=810)


def test_a_draw_in_which_a_memory_feature_did_nothing_is_valid_and_the_page_says_so(run):
    """Unsloth gives its free memory to either feature by its own reckoning, so a cache with no room is a healthy run."""
    for key in UNS_JUDGED:
        run.edit(key, _keeps_nothing_there)
        run.edit(key, _cache_stops)
        run.edit(key, lambda r, p: r.update(layers_kept_per_forward=[[22] * 4] * 10 + [[0] * 4] * 50))
    res, text = _score(run), _render(run)
    assert res["verdict"] == "READ", res["why"]
    assert "it kept the activations of 0.0 of 48 layers a micro-batch on average, and its cache of decoded weights served 0% of the reads it counted" in text
    assert "| yes | - | 1.3303 | 0 | 1,152 | 0% | 0% | off |" in next(ln for ln in text.splitlines() if ln.startswith("| unsloth/ckpt_unsloth_m_fv | timed |"))


HAS = "float32_matmul_precision highest, cuda_fp32_precision none, cuda_allow_tf32 False"


def test_the_page_names_the_kernels_and_settings_of_products_and_what_they_do_not_say(run):
    text = _render(run).splitlines()
    for (side, tag), cast in zip(JUDGED, ["no" if side == "e4b" else "bf16" for side, _ in JUDGED]):
        assert f"- {side}/{tag}: autocast {cast}; {HAS}" in text
    ours, theirs = (next(ln for ln in text if ln.startswith(f"- {'/'.join(key)}: `")) for key in (EP, UP))
    assert "`_gemm_nf4_grouped` " in ours and "simt_sgemm_64x64_8x5_tn_align1>` " in ours and "tensorop_bf16_s16816gemm" in ours
    assert "`_grouped_gemm_kernel` " in theirs and "tensorop_bf16_s16816gemm" in theirs and "sgemm_" not in theirs
    assert sum(ln.startswith(f"- {'/'.join(key)}: `") for ln in text for key in JUDGED) == 4
    assert not [key for key in JUDGED if f"- {'/'.join(key)}: unread" in text]                                  # a timed draw has no profile, and no line that says so
    assert "Matrix kernels on steps 28 to 30, with their launches, among the 80 rows with the most GPU time (reported, never judged):" in text
    assert sorted(ln.split(":")[0] for ln in text if ": autocast " in ln) == sorted(f"- {'/'.join(key)}" for key in JUDGED)                      # the judged draws alone


def _product_types(text):
    """The page's three lines on the type that adapters are multiplied in, below the sentence that says it was not read."""
    lines = text.splitlines()
    at = next(i for i, ln in enumerate(lines) if ln.startswith("**This run does not read the type in which either side multiplies its adapters.**"))
    return lines[at + 1:at + 4]


def test_the_page_gives_both_sides_product_types_as_far_as_their_sources_do(run):
    ours, experts, rest = _product_types(_render(run))
    assert ours.startswith("- **e4b:** in the type its adapters are stored in, so bf16 on the experts and fp32 on attention.") and "its loop ran without autocast" in ours
    assert experts.startswith("- **Unsloth's experts:** for this model every route to `_grouped_gemm_kernel` takes bf16 or fp16 operands only") and "however they are stored" in experts
    assert rest.startswith("- **Unsloth's other adapter products,**") and rest.endswith(": unknown.")


def _fp32_experts(r, p):
    for when in r["adapter_precision"].values():
        when["experts"] = {"torch.float32": sum(when["experts"].values())}


@pytest.mark.parametrize("damage", [*(lambda r, p, cast=cast: r["loop"].update(mixed_precision=cast) for cast in ("bf16", None, ["no"], {"no": 1})),
                                    lambda r, p: r.pop("loop"), _fp32_experts, lambda r, p: r.pop("adapter_precision")],
                         ids=["bf16", "None", "a list", "a dict", "no loop", "fp32 experts", "no precision"])
def test_our_product_type_is_unknown_unless_every_draw_was_read_as_our_source_has_it(run, damage):
    run.edit(EP, damage)                                                                                         # one draw of the four is enough
    ours, experts, _ = _product_types(_render(run))
    assert ours == "- **e4b:** unknown here, because not every judged draw was read as running without autocast and with its adapters at their default types."
    assert "16 bits" in experts


@pytest.mark.parametrize("name", ["cutlass_simt_SGEMM<x>", "magmablas_sgemv<x>", "_Grouped_kernel", "void MatMul_kernel<x>"])
def test_every_name_of_a_matrix_kernel_is_listed_in_any_case(arms, name):
    r, prof = arms[EP]
    assert K._product_kernels(T, dict(r, _profile_file=dict(prof, top_device=[dict(name=name, count=3), dict(name="Memcpy", count=9)]))) == f"`{name}` 3"


def test_a_kernels_launches_are_the_profiles_own(arms):
    r, prof = arms[EP]
    names = re.findall(r"`([^`]+)` ([\d,]+)", K._product_kernels(T, dict(r, _profile_file=prof)))
    rows = [x for x in prof["top_device"] if re.search("gemm|gemv|grouped|matmul", x["name"], re.I)]
    assert sum(int(n.replace(",", "")) for _, n in names) == sum(x["count"] for x in rows) > 0
    assert len({k for k, _ in names}) == len(names) and all(any(x["name"].startswith(k) for x in rows) for k, _ in names)
    two = [dict(name=f"void magma_sgemmEx_kernel<float, 3, 4>(int, {x})", count=n) for x, n in (("Tensor", 5), ("Batched", 7))]              # one kernel, called in two ways
    assert K._product_kernels(T, dict(r, _profile_file={**prof, "top_device": [*two, dict(name="Memcpy", count=9)]})) == "`void magma_sgemmEx_kernel<float, 3, 4>` 12"
    assert K._product_kernels(T, dict(r, _profile_file=None)) == "unread" == K._product_kernels(T, dict(r, _profile_file={**prof, "top_device": [dict(name=None, count=1)]}))


@pytest.mark.parametrize("fn, said", [
    (lambda r, p: r.update(matmul_settings=None), "autocast no; unread"), (lambda r, p: r["loop"].pop("mixed_precision"), f"autocast unread; {HAS}"),
    (lambda r, p: r["matmul_settings"]["after_the_last_step"].update(cuda_allow_tf32=True), f"autocast no; {HAS} before step 1, {HAS[:-5]}True after the last step")],
    ids=["no settings", "no autocast", "changed on the way"])
def test_the_settings_of_products_are_reported_and_never_judged(run, fn, said):
    before = _score(run)
    run.edit(ED, fn)
    after = _score(run)
    assert (after["verdict"], after["measures"], after["headline"]) == (before["verdict"], before["measures"], before["headline"]) and after["verdict"] == "READ", after["why"]
    assert f"- {'/'.join(ED)}: {said}" in _render(run).splitlines()


def test_an_optimizer_hook_of_a_library_is_no_fault_of_the_arm(run):
    run.edit(UV, lambda r, p: [x["foreign_step_hooks"].append("accelerate.x.hook") for x in r["unsloth_state"]["steps"]])
    assert _score(run)["verdict"] == "READ"


def test_the_share_the_cache_served_is_of_the_named_steps_and_never_guessed(arms):
    r = {"steps": 60, "unsloth_state": {"steps": [{"cache_hits": max(0, i - 29), "cache_misses": min(i, 29) * 3} for i in range(60)]}}
    assert K.cache_share(r) == 30 / (30 + 60) and K.cache_share(r, 28, 30) == 0 / 9 and K.cache_share(r, 31, 60) == 1.0
    assert K.cache_share(dict(r, unsloth_state={"steps": [{"cache_hits": 5, "cache_misses": 5}] * 60})) == 0.0            # no read at all
    r["unsloth_state"]["steps"][59]["cache_misses"] = None
    assert K.cache_share(r) is None and K.cache_share({"unsloth_state": None}) is None and K.cache_share(arms[ED][0]) is None


def test_steps_on_which_no_draw_keeps_a_layer_are_not_blamed_on_the_profiler(run):
    for key in UNS_JUDGED:
        run.edit(key, _keeps_nothing_there)
    assert _score(run)["verdict"] == "READ"


def test_the_gates_command_prints_one_line_and_an_exit_code(run):
    cmd = [sys.executable, str(TC1 / "pos85.py"), "gate", str(run.dir)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert (p.returncode, p.stdout) == (0, "POS85_GATE PASS\n"), p.stderr
    run.edit(UP, MISMATCH["twice the launches"])
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 1 and p.stdout.startswith("POS85_GATE FAIL unsloth: engagement MISMATCH") and p.stdout.count("\n") == 1


# ------------------------------------------------------------------ the report
def test_the_report_carries_every_arm_and_never_ranks_the_peaks(run):
    text = _render(run)
    for key in (*JUDGED, *EXTRAS):
        assert f"| {'/'.join(key)} |" in text
    assert ("| arm | use | valid | GPU ms a profiled step | wall s a step | kept layers a micro-batch, from step 11 | expert forwards, steps 28 to 30 | cache served, from step 11 | "
            "cache served, steps 28 to 30 | graphs | rows padded | adapters, experts / attention | clock MHz in steps 2 to 60 | peak GB | last held-out |") in text
    table = [ln.count("|") for ln in text.splitlines() if ln.startswith(("| arm | use", "| e4b/", "| unsloth/"))]
    assert len(table) == 13 and set(table) == {16}
    assert "**Peak memory is reported and not ranked.**" in text and "UNSLOTH_GC_KEEP_LAYERS=0" in text
    for s in K.sentences(_score(run)):
        assert "GB" not in s and "peak" not in s.lower() and "memory" not in s.lower()
    heavy = next(ln for ln in text.splitlines() if ln.startswith("| ckpt_unsloth_m_fv_s27 | 27 to 27 |"))
    assert "| 318 | _nf4_dequant_kernel 77, _grouped_gemm_kernel 1234, " in heavy and heavy.endswith("aten::_grouped_mm not in the kept rows | none |")
    row = next(ln for ln in text.splitlines() if ln.startswith("| unsloth/ckpt_unsloth_m_fv | timed |"))
    assert "| yes | - | 1.3303 | 0 to 24, median 22 | 898 | 90% | 90% | off | no | bf16 / bf16 | 2880 (PASS) |" in row
    assert "| - | - | - | - | - | yes | bf16 / fp32 | 2880 (PASS) |" in next(ln for ln in text.splitlines() if ln.startswith("| e4b/fused_attn4_m_fd | timed |"))
    assert "| - | - | - | - | - | yes | read before training only |" in next(ln for ln in text.splitlines() if ln.startswith("| unsloth/ckpt_unsloth_m_fv_oldloop |"))
    assert ("- ckpt_unsloth_m_fv: gradient clips put off to the optimizer step 60, folded in there 60; stochastic rounding on (576 of 576 bf16 weights, seed 3407, _unsloth_sr_multi_tensor_steps 60); "
            "hooks from other libraries: none") in text
    assert "| unsloth/ckpt_unsloth_m_fv_keep0 | reported only | yes | - | 1.3303 | 0 | 1,152 | 90% | 90% | off |" in text
    assert ("is Unsloth in the shared loop of our older rows, one draw: 1.330 s a step, against 1.328 s in its own trainer. That loop never reaches the point at which Unsloth's trainer "
            "turns its adapters to bf16, so the two may differ in precision as well as in the loop, and this arm explains nothing about the timed draws.") in text
    assert f"- ckpt_unsloth_m_fv: graphs off, {WHY_OFF}" in text


def test_an_arm_that_was_run_again_for_the_hosts_load_is_listed_with_every_attempt(run):
    assert "Load gate" not in _render(run)
    with open(run.dir / "summary.txt", "a") as fh:
        fh.write("LOADGATE qwen3pos85/e4b/fused_attn4_m_fd attempt 0 load1_median 9.1 gate 6.0 status ok over 1\n"
                 "LOADGATE qwen3pos85/e4b/fused_attn4_m_fd attempt 0 VOID (host load1 median 9.1 > 6.0): re-run 1 of 2\n"
                 "LOADGATE qwen3pos85/e4b/fused_attn4_m_fd attempt 1 load1_median 1.2 gate 6.0 status ok over 0\n")
    text = _render(run)
    assert "1 draw(s) voided for host load and run again" in text and "- `qwen3pos85/e4b/fused_attn4_m_fd attempt 0 VOID" in text and _score(run)["verdict"] == "READ"


def test_a_peak_reached_while_loading_is_marked(run):
    run.edit(ED, lambda r, p: r.update(peak_is_from_training=False))
    assert re.search(r"^\| e4b/fused_attn4_m_fd \| timed .* \d+\.\d{3} \(loading\) \|", _render(run), re.M)


def test_an_extra_arm_that_fails_or_never_ran_changes_nothing(run):
    want = _score(run)
    run.edit(US, _all_kernels(3))
    run.edit(KEEP0, lambda r, p: r.update(status="oom", reason="OOM"))
    (run.dir / "qwen3pos85_e4b_fused_attn4_m_fd_s27.json").unlink()
    (run.dir / "qwen3pos85_unsloth_ckpt_unsloth_m_fv_oldloop.json").unlink()
    got = _score(run)
    assert (got["verdict"], got["headline"], got["measures"]) == (want["verdict"], want["headline"], want["measures"])
    text = _render(run)
    assert "unsloth/ckpt_unsloth_m_fv_keep0 (reported only): did not finish (oom)" in text and "e4b/fused_attn4_m_fd_s27 (reported only): did not finish (no receipt)" in text
    row = next(ln for ln in text.splitlines() if ln.startswith("| e4b/fused_attn4_m_fd_s27 |"))
    assert "| - | - | - | - | - | unread | unread |" in row                                                 # an arm that never ran says nothing of its rows
    assert "shared loop of our older rows, one draw" not in text


def test_an_arm_that_a_failed_gate_left_out_says_nothing_of_its_rows(run):
    """The runner then writes a short receipt with the status not_run for each of them."""
    for side, tag in (ED, ED2, UV, UV2, EP2, UP2, *EXTRAS):
        (run.dir / f"qwen3pos85_{side}_{tag}.json").write_text(json.dumps({"fam": "qwen3pos85", "framework": side, "tag": tag, "status": "not_run", "reason": "the gate failed"}))
    rows = {ln.split(" | ")[0][2:]: ln.split(" | ")[10] for ln in _render(run).splitlines() if re.match(r"\| (e4b|unsloth)/", ln)}
    assert len(rows) == 12 and {k: v for k, v in rows.items() if v != "unread"} == {"/".join(EP): "yes", "/".join(UP): "no"}, rows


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
    for src in (TC1 / "pos85.py", TC1 / "tc1_trainer_arm.py", TC1 / "tc1_arm.py", TC1 / "tc1_reduce.py", TC1 / "source_proof.py", TC1 / "release_proof.py", COMMON / "card_clock.py", COMMON / "card_clock_timed.py"):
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


@pytest.mark.parametrize("driver, mops, burn, rc", [
    ("595.99.02", "29.36", 0, 0), ("595.99.02", "12.00", 0, 18), ("595.99.02", "", 0, 18), ("595.99.02", "29.36", 18, 18), ("595.99.02", "29.36", 142, 18),
    ("614.10", "29.36", 0, 0), ("615.71", "29.36", 0, 18), ("620.73", "29.36", 0, 18), ("", "29.36", 0, 18), ("[N/A]", "29.36", 0, 18)])
def test_the_host_floors(tmp_path, driver, mops, burn, rc):
    w = _stage(tmp_path / "w")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "python3").write_text(f"#!/usr/bin/env bash\ncase \"$*\" in *card_clock_timed.py*burn*) echo \"ARGS $*\" >> {tmp_path}/args; echo 'CARD_CLOCK {{}}'; exit {burn};; "
                                  f"*) exec {sys.executable} \"$@\";; esac\n")
    (bin_ / "python3").chmod(0o755)
    (bin_ / "nvidia-smi").write_text(f"#!/usr/bin/env bash\n[ \"$*\" = '--query-gpu=driver_version --format=csv,noheader' ] || exit 2\necho '{driver}'\n")
    (bin_ / "nvidia-smi").chmod(0o755)
    consts = re.search(r"^POS85_CLOCK_FLOOR=\d+; POS85_STOCK_WATTS=\d+; POS85_DRIVER_BELOW=\d+", RUN, re.M).group(0)
    p = _bash(f"export PATH={bin_}:$PATH\n{SAY}single_thread_mops(){{ echo '{mops}'; }}\nW={w}\nFAMILIES=qwen3pos85\nPOS77_MIN_MOPS=15\n{consts}\n{FLOORS}echo PASSED\n", w)
    summary = (w / "summary.txt").read_text()
    assert p.returncode == rc and ("PASSED" in p.stdout) is (rc == 0) and ("BOX_REFUSED" in summary) is (rc != 0), p.stdout + p.stderr
    args = (tmp_path / "args").read_text() if (tmp_path / "args").exists() else ""
    sound = driver in ("595.99.02", "614.10")
    assert ("--floor 2700 --stock-watts 575 --seconds 20" in args) is (mops == "29.36" and sound) and ("BOX_REFUSED driver=" in summary) is not sound
    assert (K.CLOCK_FLOOR, K.STOCK_WATTS, K.MIN_MOPS, K.DRIVER_BELOW) == (2700, 575, 15, 615) and "POS85_DRIVER_BELOW=615" in consts and re.search(r"POS77_MIN_MOPS=15\b", RUN)


PROOF = _cut("pos85_source_proof(){", "\n  return 0; }\n")


def test_the_two_proofs_run_at_the_pins_and_only_the_binding_one_is_exported(tmp_path):
    w = _stage(tmp_path / "w")
    py = tmp_path / "py"
    py.write_text(f"#!/usr/bin/env bash\necho \"$PWD|$PYTHONPYCACHEPREFIX|$RELEASE_PROOF_FRESH_PYCACHE|$(ls -A $PYTHONPYCACHEPREFIX | wc -l | tr -d ' ')|$*\" >> {tmp_path}/calls\n"
                  "[ -n \"${FAKE_FAIL:-}\" ] && { echo 'refused: a file differs' >&2; exit 1; }\necho '{}'\n")
    py.chmod(0o755)
    body = f"{SAY}W={w}\nPY_UNS={py}\n{PROOF}pos85_source_proof fastcheck; echo \"RC=$? ${{PYTHONPYCACHEPREFIX:-none}}\"\npos85_source_proof binding; echo \"RC=$? ${{PYTHONPYCACHEPREFIX:-none}}\"\n"
    p = _bash(body, w, E4B_SHA="a", GNF4_SHA="b")
    calls = [ln.split("|") for ln in (tmp_path / "calls").read_text().splitlines()]
    pins = PIN_ARGS
    assert [c[4] for c in calls] == [f"{w}/source_proof.py {pins}"] * 2 and calls[0][1] != calls[1][1]
    assert all(os.path.realpath(c[0]) == os.path.realpath(w) and c[1] == c[2] and c[1].startswith("/tmp/tc1-pycache-") and c[3] == "0" for c in calls)    # each prefix is empty
    assert re.findall(r"RC=(\d) (\S+)", p.stdout) == [("0", "none"), ("0", calls[1][1])], p.stdout + p.stderr
    summary = (w / "summary.txt").read_text()
    assert f"SOURCE_PROOF binding OK {pins} pycache_prefix {calls[1][1]}" in summary and summary.count("POS85_KNOB_ENV none") == 1
    p = _bash(body, w, FAKE_FAIL="1")
    assert re.findall(r"RC=(\d)", p.stdout) == ["1", "1"] and "SOURCE_PROOF binding FAILED rc=1 refused: a file differs" in (w / "summary.txt").read_text()


@pytest.mark.parametrize("uns, t212, proof, rc", [(1, 1, 0, 0), (0, 1, 0, 9), (1, 0, 0, 9), (1, 1, 1, 9)])
def test_no_arm_runs_without_both_installs_and_the_binding_proof(tmp_path, uns, t212, proof, rc):
    line = next(ln for ln in RUN.splitlines() if ln.startswith('[ "$FAMILIES" = qwen3pos85 ] && { {'))
    p = _bash(f"{SAY}FAMILIES=qwen3pos85 UNS_OK={uns} T212_OK={t212}\npos85_source_proof(){{ return {proof}; }}\n{line}\necho ARMS\n", tmp_path)
    assert p.returncode == rc and ("ARMS" in p.stdout) is (rc == 0)
    assert RUN.index("pos85_source_proof(){") < RUN.index("pos85_source_proof fastcheck") < RUN.index(line) < RUN.index('for FAM in $FAMILIES; do case "$FAM" in')


INSTALL = "if" + _cut('elif [ "$UNS_OK" = 1 ] && [ "$FAMILIES" = qwen3pos85 ]; then', '\nelif [ "$UNS_OK" = 1 ]; then')[4:].rsplit("\nelif", 1)[0] + "\nfi\n"


@pytest.mark.parametrize("fail, ok", [("", 1), ("pip", 0), ("tripwire", 0), ("proof", 0)])
def test_the_install_takes_both_of_ours_from_their_commits_and_any_failure_leaves_the_arms_off(tmp_path, fail, ok):
    w = _stage(tmp_path / "w")
    py = tmp_path / "py"
    py.write_text(f"#!/usr/bin/env bash\necho \"$*\" >> {tmp_path}/calls\ncase \"$*\" in *'pip install'*) exit {int(fail == 'pip')};; *tripwire*) echo said; exit {int(fail == 'tripwire')};; esac\n")
    py.chmod(0o755)
    p = _bash(f"{SAY}W={w}\nPY_UNS={py}\nFAMILIES=qwen3pos85\nUNS_OK=1\nT212_OK=0\npos85_source_proof(){{ echo \"PROOF $1\"; return {int(fail == 'proof')}; }}\n{INSTALL}echo \"T212=$T212_OK [$T212_REASON]\"\n", w)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert f"T212={ok}" in p.stdout, p.stdout + p.stderr
    pip = calls[0]
    assert "--index-url https://pypi.org/simple" in pip and OURS in pip and pip.count("git+") == 2 and "--only-binary" not in pip
    assert "torchao" not in pip and f"triton=={STACK['triton']}" in pip
    assert ("PROOF fastcheck" in p.stdout) is (fail in ("", "proof"))


UNSLOTH_INSTALL = _cut("  UNS_PINS=();", "> logs/pip_unsloth.log 2>&1\n")


@pytest.mark.parametrize("family", ["qwen3pos85", "qwen3"])
def test_unsloths_own_install_takes_the_kits_torch_and_stack_and_every_other_family_its_old_one(tmp_path, family):
    w = _stage(tmp_path / "w")
    (w / "unslothc==1").write_text("")                                                   # the extra's brackets are no file pattern
    body = f"{SAY}W={w}\nFAMILIES={family}\nUNS_VER={K.PINS['unsloth']} ZOO_VER={K.PINS['unsloth_zoo']}\nPY_BASE=true PY_UNS=UNS\npip_fresh(){{ :; }}\nperl(){{ shift 2; echo \"CALL $*\" >&3; }}\n"
    p = _bash(body + "exec 3>calls\n" + UNSLOTH_INSTALL, w)
    call = (w / "calls").read_text().split()
    want = [f"unsloth[{K.UNSLOTH_EXTRA}]@git+https://github.com/unslothai/unsloth@{COMMITS['unsloth']}",
            f"unsloth_zoo@git+https://github.com/unslothai/unsloth-zoo@{COMMITS['unsloth_zoo']}", *(f"{k}=={v}" for k, v in STACK.items())]
    if family == "qwen3":
        want = [f"unsloth[cu130-torch2121]=={K.PINS['unsloth']}", f"unsloth_zoo=={K.PINS['unsloth_zoo']}"]
    assert call[call.index("https://download.pytorch.org/whl/cu130") + 1:] == [*want, "datasets", "safetensors", "huggingface_hub>=0.23"], p.stdout + p.stderr
    assert len(STACK) == 8 and list(STACK) == ["bitsandbytes", "peft", "accelerate", "transformers", "trl", "triton", "datasets", "torchao"]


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
              f"arm(){{ echo \"ARM venv=${{E4B_VENV:-}} extra=${{TC1_ARM_EXTRA_ENV:-}} file=${{TC1_ARM_FILE:-}} hook=$TC1_ARM_HOOK:$TC1_ARM_HOOK_SHA256 $*\"; cp {src}/*qwen3pos85_$2_$3.* $W/; cp {src}/qwen3pos85_$2_$3_profile.json $W/ 2>/dev/null; echo \"$1/$2/$3 rc=0 CELL OK\" >> summary.txt; }}\n"
              "draw2(){ local f=$1 s=$2 t=$3; shift 3; arm $f $s ${t}_d2 \"$@\"; }\nstubw(){ echo \"STUB $*\"; }\n"
              + FAMILY + f"cd {w}\ntc1_pos85_family qwen3pos85 M R 1 2 3\necho \"HOOK_AFTER=${{TC1_ARM_HOOK:-none}}${{TC1_ARM_FILE:-none}}\"\n")
    return _bash(script, w), w


def _arm_lines(out):
    return [m.groups() for m in re.finditer(r"^ARM venv=(\S*) extra=(\S*) file=(\S*) hook=(\S+) qwen3pos85 (\S+ \S+) (.*)$", out, re.M)]


def test_the_family_runs_the_gate_then_the_draws_in_abba_order_then_the_reported_only_arms(tmp_path, arms):
    p, w = _family(tmp_path, arms)
    got = _arm_lines(p.stdout)
    assert [g[4] for g in got] == [" ".join(k) for k in (*GATES, *REST, *EXTRAS)], p.stdout + p.stderr
    assert "ALL " + " ".join(f"{s}:{t}:{'fused' if s == 'e4b' else 'unsloth'}" for s, t in JUDGED) + "\n" in p.stdout
    hook = "card_clock_timed:make:" + K.HELPER_SHA256["card_clock_timed"]
    for venv, extra, file, h, arm, flags in got:
        assert h == hook and venv == ("t212" if arm.startswith("e4b") else "")
        assert extra == ("UNSLOTH_GC_KEEP_LAYERS=0" if arm.endswith("_keep0") else "")
        assert file == ("tc1_arm.py" if arm.endswith("_oldloop") else "tc1_trainer_arm.py")
        want = "--attn-4bit 1 " if arm.startswith("e4b") else "--grad-ckpt unsloth --unsloth-targets ut7 "
        want += "--adapter-dtype native --lora-init matched:3407"                          # the same start, and nobody's adapters are given another type
        want += " --profile-steps 1 --profile-warm 26" if arm.endswith("_s27") else " --profile-steps 3 --profile-warm 27" if "_prof" in arm else ""
        assert flags.endswith("tok ts " + want), flags                                   # so one side's arms differ by the profiler alone, and no backend is asked for
    summary = (w / "summary.txt").read_text()
    assert "POS85_GATE PASS\n" in summary and "QWEN3POS85 DONE" in summary and "STUB" not in p.stdout and "HOOK_AFTER=nonenone" in p.stdout
    assert K.score(T, str(w))["verdict"] == "READ"


def test_the_box_starts_the_arm_file_the_family_names_and_tc1_arm_for_every_other_family():
    line = next(ln for ln in RUN.splitlines() if "$PY -u $W/${TC1_ARM_FILE:-tc1_arm.py} --framework $FW" in ln)
    assert RUN.count("TC1_ARM_FILE") == RUN[RUN.index("tc1_pos85_family(){"):RUN.index("tc1_pos69mc_family(){")].count("TC1_ARM_FILE") + line.count("TC1_ARM_FILE")


@pytest.mark.parametrize("how", ["a mismatch", "a crash"])
def test_a_failed_gate_runs_no_draw_and_the_box_still_ends_with_a_reading_of_nothing(tmp_path, arms, how):
    p, w = _family(tmp_path, arms, gate="crash" if how == "a crash" else "real", spoil=(UP, MISMATCH["one launch more of one kernel"]))
    assert [g[4] for g in _arm_lines(p.stdout)] == [" ".join(k) for k in GATES], p.stdout + p.stderr
    stubs = re.findall(r"^STUB qwen3pos85 (\S+) (\S+) (\S+) not_run", p.stdout, re.M)
    assert stubs == [(s, t, "fused" if s == "e4b" else "unsloth") for s, t in REST]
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
    assert fresh.OWN_ENGAGEMENT_FAMS == {"qwen3pos80"} and fresh.UNCOUNTED_FAMS == set() and "qwen3pos85" not in fresh.EXPECTED and "qwen3pos85" not in fresh.FAMS


# ------------------------------------------------------------------ the tripwire over stand-in installs
def _site(tmp_path, versions, *, direct=(), cuda=True, dgrad=True, torch=K.TORCH):
    s = tmp_path / "site"
    for dist, v in versions.items():
        info = s / f"{dist.replace('-', '_')}-{v}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {v}\n")
        if dist in K.SOURCE and direct != (dist, None):
            (info / "direct_url.json").write_text(json.dumps({"url": K.SOURCE[dist][0], "vcs_info": {"vcs": "git", "commit_id": direct[1] if dist in direct else COMMITS[dist]}}))
    (s / "torch.py").write_text(f"__version__ = {torch!r}\nclass cuda:\n    is_available = staticmethod(lambda: {cuda})\n")
    (s / "experts4bit_qlora.py").write_text("enable_fast_train = load_moe_4bit_streaming = None\n")
    (s / "nf4_qlora.py").write_text(f"def fused_grouped_lora(x{', dgrad_kernel=None' if dgrad else ''}): pass\n")
    p = subprocess.run([sys.executable, str(TC1 / "pos85.py"), "tripwire", str(tmp_path / "versions.txt")], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(s)})
    return p, ((tmp_path / "versions.txt").read_text() if (tmp_path / "versions.txt").exists() else "")


ASSERTED = {**K.PINS, "bitsandbytes": "0.51.0", "peft": "0.22.0", "accelerate": "1.16.0", "transformers": "5.18.0", "trl": "1.20.0", "triton": "3.8.0", "datasets": "4.8.5"}


def test_the_tripwire_passes_the_pins_and_writes_the_lines_the_rule_reads(tmp_path):
    p, versions = _site(tmp_path, ASSERTED)
    assert p.returncode == 0 and versions.splitlines() == K.version_lines(), p.stderr


@pytest.mark.parametrize("change, kw", [*(({k: "9.9.9"}, {}) for k in sorted(ASSERTED)), *(({}, {"direct": (k, v)}) for k in sorted(COMMITS) for v in (None, "cd" * 20)), ({}, {"cuda": False}), ({}, {"dgrad": False}),
                                        ({}, {"torch": "2.12.1+cu130"})])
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
    assert {"pos85.py", "source_proof.py", "release_proof.py", "card_clock.py", "card_clock_timed.py", "tc1_run.sh", "tc1_arm.py", "tc1_trainer_arm.py", "tc1_reduce.py"} <= staged and "f15v2.py" not in staged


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
        assert g["pattern"] in (REPO / g["path"]).read_text(), g


# ------------------------------------------------------------------ the text and the code are one kit
TEXT = re.split(r"(?m)^### Amendment ", (TC1 / "TC1-PREREG.md").read_text().split("\n### Amendment 85 ", 1)[1])[0]


def test_the_amendments_text_carries_the_codes_own_numbers():
    for want in (*K.PINS.values(), *K.STACK.values(), K.TORCH, K.UNSLOTH_EXTRA, *COMMITS.values(), K.HELPER_SHA256["source_proof"], K.HELPER_SHA256["release_proof"], K.HELPER_SHA256["card_clock"],
                 K.HELPER_SHA256["card_clock_timed"], "**575 W**", "**2700 MHz**", "at most 1,024 positions", "**192 <= F <= 384**", "steps 28, 29 and 30",
                 "differ by more than 0.01", "more than 5 % outside theirs", "more than 5 points outside theirs", "its adapters' precision, its stochastic rounding, or its padding", "bf16 on the experts, fp32 on attention",
                 "`--adapter-dtype native`", "`matched:3407`", "`_nf4_grouped_kernel` | 2F + 2P | 1,152 |", "`_grouped_gemm_kernel` | 4F + 4P | 2,304 |",
                 "`_grouped_wgrad_kernel` | 4P | 768 |", *("`%s`" % v for v in ("NOT_READ", "STATES_DIFFER", "QUALITY_DIFFERS", "WALL_ONLY", "READ"))):
        assert want in TEXT, want
    assert (K.STEPS, K.STEADY, K.WINDOW, K.HEAVY_WINDOW, K.SLOT_CAP, K.HELDOUT_MAX, K.BAR) == (60, 10, (3, 27), (1, 26), 1024, 0.01, 0.05)


def test_the_amendments_text_is_whole():
    assert re.findall(r"(?m)^#### (.*)$", TEXT) == ["How each side trains", "The box", "The versions", "What must be on in Unsloth's draws", "Unsloth's kernel launches", "The card and the gate", "The rule",
                                                   "Predictions", "What gets published", "Running it"]
    assert TEXT.rstrip().endswith("with the new fields written in.")
    assert sum(bool(ln.strip()) for ln in TEXT.splitlines()) == 144, "a line of the amendment went missing or came in: read it again, then set the new count"


def test_every_commit_stands_beside_its_own_package_and_version_in_the_text():
    for dist, commit in COMMITS.items():
        assert f"| `{dist}` | `{commit}` | {K.PINS[dist]} |" in TEXT, dist
    assert f"about {K.GRAPH_STEPS} steps" in TEXT and K.HEADS_DAY in TEXT


def test_the_box_builds_no_environment_that_no_arm_uses(tmp_path):
    """Amendment 85 has no arm in the torch 2.8 environment, and its log does not call that an error."""
    block = _cut("UNS_T28_OK=0\nif [", "\nfi\n")
    last = next(ln for ln in RUN.splitlines() if "NO torch-2.8 UNSLOTH ROW" in ln)
    for family, builds in (("qwen3pos85", False), ("qwen3", True)):
        p = _bash(f"{SAY}W={tmp_path}\nFAMILIES={family}\nNEED_UNSLOTH=1 UNS_VER=1 ZOO_VER=1\nPY_BASE=true PY_UNS_T28=UNS\nmkdir -p logs\npip_fresh(){{ :; }}\nperl(){{ echo INSTALLS >&2; return 1; }}\n"
                  f"{block}{last}\n", tmp_path)
        assert ("PIP FAIL (unsloth-t28)" in p.stdout) is builds and ("NO torch-2.8" in p.stdout) is builds and ("no arm in it" in p.stdout) is not builds, p.stdout + p.stderr


def test_step_27_alone_is_over_the_cap_for_unsloth_and_the_profiled_steps_carry_the_mean_work(arms):
    assert K.over_cap(arms[UV][0]) == [27] == [K.HEAVY_WINDOW[1] + 1]
    for key in (ED, UV):
        v = arms[key][0]["positions_per_step"]
        assert sum(v[27:30]) / 3 / (sum(v[10:]) / 50) == pytest.approx(1, abs=0.002)


# ------------------------------------------------------------------ one test for each break the rest let through
def test_a_gate_arm_whose_stamps_cannot_be_used_fails_the_gate(run):
    """The hook ran at its pin and wrote a stamp too few."""
    run.edit(EP, lambda r, p: r["arm_hook"]["record"]["edges"].pop(5))
    ok, why = K.gate(T, str(run.dir))
    assert not ok and any("card UNREAD" in w for w in why), why


def test_a_receipt_that_names_another_arms_profile_is_refused(run):
    run.edit(UP2, lambda r, p: r["profile"].update(path="qwen3pos85_unsloth_ckpt_unsloth_m_fv_prof_profile.json"), sync=False)
    assert any("the receipt's profile was written to" in w for w in _score(run)["why"])


def test_a_prediction_is_falsified_when_the_other_side_is_ahead(run):
    _figures(run, (500, 505, 900, 905), (4.0, 4.02, 7.0, 7.05))
    res = _score(run)
    assert res["headline"] and _predictions(run, res) == {"P239": "HELD", "P240": "FALSIFIED", "P241": "FALSIFIED"}


def test_a_slow_host_in_the_records_is_a_box_failure(run):
    p = run.dir / "summary.txt"
    p.write_text(p.read_text().replace("SINGLE_THREAD 29.36 Mops", "SINGLE_THREAD 14.99 Mops"))
    assert any("single-thread speed" in w for w in _score(run)["why"])


@pytest.mark.parametrize("line, ok", [("614.99.01 cu130_ok=1", True), ("615.00.01 cu130_ok=1", False), ("620.73 cu130_ok=1", False), (" cu130_ok=0", False), ("579.10 cu130_ok=0", False)])
def test_the_driver_in_the_records_must_be_below_the_first_one_that_the_clock_rule_cannot_read(run, line, ok):
    p = run.dir / "summary.txt"
    p.write_text(p.read_text().replace("DRIVER 595.99.02 cu130_ok=1", "DRIVER " + line))
    assert K.box_why(str(run.dir))[1] == ([] if ok else ["no single driver below 615 in summary.txt"])
    assert re.search(r'^echo "DRIVER \$DRIVER cu130_ok=\$CU130_OK" \| tee -a summary.txt$', RUN, re.M)
