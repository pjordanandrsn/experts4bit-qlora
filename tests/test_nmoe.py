# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""NMOE's verdict and its checkpoint cutter (bench/nmoe). No model and no network."""

import copy
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.nmoe import nmoe_reduce as R
from bench.sapi import sapi_reduce as base

IDS = base.frozen_ids()


def rows(task, right, n=base.N_TEST):
    return [{"id": i, "ok": int(k < right), "why": base.GOOD[task], "tokens": 5, "text": "x"} for k, i in enumerate(IDS[task][:n])]


def evidence(right, arms=R.ARMS, wall=600.0, batch=32):
    """Every file of a run whose arms answer the first ``right[arm]`` items of (SQL, API) correctly."""
    out = {"launch.json": dict(R.PINS, original=R.ORIGINAL, nested=R.NESTED, keep=R.KEEP, ids_sha256=R.ids_sha(), head="a" * 40,
                               main="e" * 40, gpu="card", gpu_bytes=34e9, prompts=dict.fromkeys(("original", "nested"), "b" * 64),
                               schema=R.SCHEMA)}
    for arm in arms:
        n, made = R.EXPERTS[arm], arm in R.KEEP
        out[f"arm-{arm}.json"] = {
            "schema": R.SCHEMA, "arm": arm, "experts": [n] * 40, "router_rows": [n] * 40, "config_experts": n, "fused": True,
            "expert_bytes": R.expert_bytes(n), "config_sha256": None if made else R.SOURCE[arm]["config_sha256"],
            "prompts_sha256": "b" * 64, "allocated": 1, "peak": 2, "wall_s": wall, "batch": batch,
            "cut": {"experts": n, "keep_sha256": R.KEEP[arm], "compared": 1026, "layers": 40, "routed": 120,
                    "source_config_sha256": R.SOURCE[arm]["config_sha256"]} if made else None}
        for t, k in zip(R.TASKS, right[arm]):
            out[f"passes/{arm}-chat-{t}.json"] = one(arm, t, rows(t, k), batch)
    for t, k in zip(R.TASKS, right["orig256"]):
        out[f"passes/repeat-chat-{t}.json"] = one("orig256", t, rows(t, k, R.REPEAT), batch // 2)
    return out


def one(arm, task, rr, batch):
    return {"schema": R.SCHEMA, "model": arm, "task": task, "form": "chat", "batch": batch, "cap": base.CAP, "wall_s": 9.0,
            "steps": 5 * base.batches(len(rr), batch), "rows": rr}


def verdict(tmp_path, files):
    for name, doc in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc))
    return R.reduce_dir(tmp_path)


FULL = {"orig256": (560, 550), "rec128": (540, 540), "razor128": (500, 500), "rec256": (560, 555)}


@pytest.mark.parametrize("change,want,control", [
    ({}, "PASS", False),
    ({"rec128": (528, 518)}, "PASS", False),                            # exactly 4 points behind on both tasks
    ({"rec128": (527, 540)}, "DROP_TRAILS", False),                     # one item more on SQL
    ({"rec128": (540, 517)}, "DROP_TRAILS", False),                     # one item more on API
    ({"razor128": (540, 508)}, "PASS", False),                          # ahead of the control by exactly 2 points
    ({"razor128": (540, 509)}, "DROP_MATCHED", False),
    ({"razor128": (528, 518)}, "PASS", True),                           # the control itself exactly 4 points behind on both
    ({"razor128": (545, 545)}, "DROP_MATCHED", True),                   # a frozen cut that also stays inside the bar
    ({"rec128": (500, 540), "razor128": (545, 545)}, "DROP_TRAILS", True),
    ({"orig256": (400, 550), "rec128": (400, 550), "razor128": (380, 500)}, "PASS", False),     # exactly half right on SQL
    ({"orig256": (399, 550)}, "UNTESTED", None),                        # too little to lose on SQL
])
def test_verdicts(tmp_path, change, want, control):
    if change.get("razor128") == (528, 518):
        change = dict(change, rec128=(545, 533))                        # 32 items ahead of it
    right = dict(FULL, **change)
    doc = verdict(tmp_path, evidence(right, R.ARMS[:1] if want == "UNTESTED" else R.ARMS))
    assert doc["verdict"] == want, doc
    assert doc.get("control_within_bar") is control


def test_a_lead_inside_two_standard_errors_is_not_a_lead(tmp_path):
    """Forty items ahead of the control, once with few items changing sides and once with a third of them."""
    files = evidence(dict(FULL, razor128=(500, 540)))
    doc = verdict(tmp_path / "steady", files)
    assert doc["verdict"] == "PASS" and doc["lead_over_control"]["items"] == 40
    control = files["passes/razor128-chat-api.json"]["rows"]
    for r in control[:260]:
        r["ok"] = 0
    for r in control[540:]:
        r["ok"] = 1
    doc = verdict(tmp_path / "noisy", files)
    lead = doc["lead_over_control"]
    assert lead["items"] == 40 and lead["gain"] == 40 / 1600 and doc["verdict"] == "DROP_MATCHED", doc
    d = [x["ok"] - y["ok"] for t in R.TASKS for x, y in zip(*(files[f"passes/{a}-chat-{t}.json"]["rows"] for a in ("rec128", "razor128")))]
    by_hand = (sum(x * x for x in d) - sum(d) ** 2 / 1600) ** .5
    assert lead["se"] * 1600 == pytest.approx(by_hand, rel=2e-2) and 2 * by_hand > 40


@pytest.mark.parametrize("flipped,want", [(10, "PASS"), (11, "UNTESTED")])
def test_unsteady_scores_are_untested(tmp_path, flipped, want):
    files = evidence(FULL, R.ARMS if want == "PASS" else R.ARMS[:1])
    for r in files["passes/repeat-chat-sql.json"]["rows"][:flipped]:
        r["ok"] = 0
    assert verdict(tmp_path, files)["verdict"] == want


@pytest.mark.parametrize("ran,cut,left,want", [
    (3, False, 899.0, "PASS"), (3, False, 900.0, "PASS"), (2, True, 1299.0, "REPRICE"), (2, True, 1300.0, "VOID"),
    (2, False, 899.0, "REPRICE"), (2, False, 900.0, "VOID"), (1, True, 1299.0, "REPRICE"), (0, False, 1499.0, "REPRICE"),
    (0, True, 1.0, "VOID"), (0, False, 1500.0, "VOID"), (4, False, 10.0, "PASS")])
def test_a_stop_for_time(tmp_path, ran, cut, left, want):
    files = evidence(FULL, R.ARMS[:ran])
    if ran == 0:
        files = {"launch.json": files["launch.json"]}
    files["price.json"] = {"schema": R.SCHEMA, "next": (*R.ARMS, None)[ran], "cut": cut, "left_s": left}
    doc = verdict(tmp_path, files)
    assert doc["verdict"] == want
    if ran < 3 and want == "REPRICE":
        for wrong in {*R.ARMS, None} - {R.ARMS[ran]}:
            files["price.json"]["next"] = wrong
            assert verdict(tmp_path, files)["verdict"] == "VOID", wrong
    if ran >= 3:
        assert "rec256" in doc["not_read"] and set(doc["arms"]) == set(R.DECIDING)


def test_the_last_arm_cannot_undo_the_others(tmp_path):
    whole = evidence(FULL)
    assert "not_read" not in verdict(tmp_path, whole)
    want = {k: v for k, v in R.reduce_dir(tmp_path).items() if k in ("verdict", "lost", "lead_over_control", "readable", "control_within_bar")}
    for name in [n for n in whole if "rec256" in n]:
        for doc in (None, {}, [], dict(whole[name], prompts_sha256="c" * 64, rows=[])):
            (tmp_path / name).unlink() if doc is None else (tmp_path / name).write_text(json.dumps(doc))
            got = R.reduce_dir(tmp_path)
            assert got["not_read"].startswith("rec256") and set(got["arms"]) == set(R.DECIDING)
            assert {k: got[k] for k in want} == want
        (tmp_path / name).write_text(json.dumps(whole[name]))


def test_every_file_and_field_is_needed(tmp_path):
    whole = evidence(FULL)
    broken = []
    for name in [n for n in whole if "rec256" not in n]:
        broken += [(name, None), (name, {}), (name, [])]
    for arm in R.DECIDING:
        f, n = f"arm-{arm}.json", R.EXPERTS[arm]
        broken += [(f, dict(whole[f], **d)) for d in (
            {"arm": "x"}, {"experts": [n] * 39}, {"experts": [n] * 39 + [n // 2]}, {"router_rows": [n + 1] * 40}, {"fused": False},
            {"config_experts": n * 2}, {"expert_bytes": R.expert_bytes(n) * 98 // 100}, {"expert_bytes": None}, {"prompts_sha256": "c" * 64},
            {"peak": None}, {"allocated": 0}, {"wall_s": float("nan")}, {"wall_s": 17.9}, {"batch": 16}, {"batch": 64},
            {"config_sha256": "0" * 64})]
        made = whole[f]["cut"]
        broken += [(f, dict(whole[f], cut=dict(made, **d))) for d in (
            {"experts": 64}, {"keep_sha256": "0" * 64}, {"source_config_sha256": "0" * 64}, {"compared": 1025}, {"layers": 39},
            {"routed": 119})] + [(f, dict(whole[f], cut=None))] if made else [(f, dict(whole[f], cut={"experts": n}))]
        for t in R.TASKS:
            p = f"passes/{arm}-chat-{t}.json"
            silent = [dict(whole[p]["rows"][0], tokens=0), *whole[p]["rows"][1:]]
            broken += [(p, dict(whole[p], **d)) for d in (
                {"model": "x"}, {"form": "raw"}, {"batch": 128}, {"rows": whole[p]["rows"][:-1]}, {"rows": silent})]
    first = whole["launch.json"]
    broken += [("launch.json", dict(first, **d)) for d in (
        {"nested": R.ORIGINAL}, {"original": R.NESTED}, {"tree": "0"}, {"package_sha256": "0"}, {"kernel": "0"}, {"versions": {}},
        {"head": "x"}, {"gpu_bytes": 25e9}, {"gpu_bytes": None}, {"ids_sha256": "0" * 64}, {"keep": dict(R.KEEP, razor128="0" * 64)},
        {"prompts": dict(first["prompts"], nested="c" * 64)}, {"prompts": {"original": "b" * 64}}, {"prompts": None})]
    broken += [("launch.json", {k: v for k, v in first.items() if k != gone}) for gone in ("main", "gpu", "versions", "keep")]
    assert verdict(tmp_path / "ok", copy.deepcopy(whole))["verdict"] == "PASS"
    verdict(tmp_path / "bad", whole)
    for name, doc in broken:
        file = tmp_path / "bad" / name
        file.unlink() if doc is None else file.write_text(json.dumps(doc))
        assert R.reduce_dir(tmp_path / "bad")["verdict"] == "VOID", (name, doc if doc is None else list(doc)[:3])
        file.write_text(json.dumps(whole[name]))


def test_an_arm_beside_a_closed_gate_is_void(tmp_path):
    assert verdict(tmp_path, evidence(dict(FULL, orig256=(150, 550))))["verdict"] == "VOID"


def test_the_smaller_batch_is_read_the_same_way(tmp_path):
    doc = verdict(tmp_path, evidence(FULL, batch=16))
    assert doc["verdict"] == "PASS" and doc["batch"] == 16


# ---- the runner, with stand-in processes and cuts -------------------------------------------------------------------
@pytest.fixture()
def box(tmp_path, monkeypatch):
    """``go(...)`` runs the kit's own ``run()``: every process writes its finished evidence, or fails, or takes long."""
    pytest.importorskip("torch")
    from bench.nmoe import nmoe_run as N

    args = types.SimpleNamespace(original=tmp_path / "o", nested=tmp_path / "n", razor=tmp_path / "r.json", items=tmp_path / "items",
                                 scratch=tmp_path / "scratch", out=tmp_path / "out")
    log = []

    def go(files, left=100_000, fails=(), takes=lambda step: 0):
        args.deadline = time.time() + left + R.RESERVE

        def process(cmd, **k):
            opt = dict(zip(cmd[3::2], cmd[4::2]))
            arm = opt["--arm"]
            log.append((arm, opt.get("--batch"), sorted(p.name for p in args.scratch.glob("*"))))
            assert 0 < k["timeout"] <= args.deadline - time.time() and k["check"]
            args.deadline -= takes(arm)
            if arm in fails:
                raise subprocess.CalledProcessError(1, cmd)
            for name, doc in files.items():
                if name == f"{arm}.json" or arm in name or arm == "orig256" and "repeat" in name:
                    (args.out / name).write_text(json.dumps(doc))

        def cut(source, dest, keep, n):
            assert (source, keep, n) == ((args.nested, args.nested / "expert_order.json", 128) if dest.name == "rec128"
                                         else (args.original, args.razor, 128))
            dest.mkdir()
            args.deadline -= takes("cut")
            return {}
        monkeypatch.setattr(N.subprocess, "run", process)
        monkeypatch.setattr(N.nmoe_cut, "cut", cut)
        try:
            N.run(args)
        except subprocess.CalledProcessError:
            assert set(fails) & set(R.DECIDING), "a missing last arm must not fail the run"
        return json.loads((args.out / "verdict.json").read_text()), [x[0] for x in log]
    go.log = log
    return go


def test_the_runner_runs_the_arms_in_order_with_the_first_ones_batch(box):
    doc, ran = box(evidence(FULL, batch=16))
    assert doc["verdict"] == "PASS" and "not_read" not in doc and ran == ["launch", *R.ARMS]
    assert box.log == [("launch", None, []), ("orig256", None, []), ("rec128", "16", ["rec128"]), ("razor128", "16", ["razor128"]),
                       ("rec256", "16", [])]


def test_the_runner_stops_at_a_closed_gate(box):
    doc, ran = box(evidence(dict(FULL, orig256=(399, 550))))
    assert doc["verdict"] == "UNTESTED" and ran == ["launch", "orig256"]


def test_the_runner_pays_for_nothing_when_the_launch_check_fails(box):
    files = evidence(FULL)
    files["launch.json"]["prompts"] = {"original": "b" * 64, "nested": "c" * 64}
    with pytest.raises(base.Void, match="launch: prompts"):
        box(files)
    assert [x[0] for x in box.log] == ["launch"]


@pytest.mark.parametrize("left,takes,want,ran", [
    (1499, {}, "REPRICE", 0),                                           # not enough for the first arm
    (2799, {"orig256": 1500}, "REPRICE", 1),                            # enough for the arm, not for its cut
    (4000, {"orig256": 600, "cut": 2600}, "REPRICE", 1),                # a cut much slower than its allowance
    (5000, {"orig256": 600, "rec128": 600, "razor128": 600, "cut": 1200}, "PASS", 3)])          # no time for the last arm
def test_the_runner_stops_for_time_and_the_verdict_agrees(box, left, takes, want, ran):
    doc, names = box(evidence(FULL), left=left, takes=lambda step: takes.get(step, 0))
    assert doc["verdict"] == want and names == ["launch", *R.ARMS[:ran]], doc
    assert doc["price"]["next"] == R.ARMS[ran]


@pytest.mark.parametrize("arm,want", [("orig256", "VOID"), ("rec128", "VOID"), ("razor128", "VOID"), ("rec256", "PASS")])
def test_a_process_that_fails(box, arm, want):
    doc, ran = box(evidence(FULL), fails=(arm,))
    assert doc["verdict"] == want and ran[-1] == arm and ("not_read" in doc) is (want == "PASS")


def test_the_first_batch_that_fits_is_taken(monkeypatch):
    pytest.importorskip("torch")
    from bench.nmoe import nmoe_run as N

    class Full(RuntimeError):
        pass
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=Full, empty_cache=lambda: None))
    items = {t: {"test": [{"task": t, "n": k} for k in range(40)]} for t in R.TASKS}
    monkeypatch.setattr(N.sapi, "text_prompt", lambda tok, it, form: "x" * (it["n"] + (it["task"] == "api")))
    tried, fits = [], 32

    def complete(torch, model, tok, some, form, *, batch, cap, device):
        tried.append((batch, [len(N.sapi.text_prompt(tok, it, form)) for it in some]))
        if batch > fits:
            raise Full
    monkeypatch.setattr(N.sapi, "complete", complete)

    def settle():
        return N.settled_batch(torch, None, lambda text, **k: {"input_ids": text}, items, types.SimpleNamespace(device="cuda"))
    assert settle() == 32 and tried == [(32, sorted([*range(40), *range(1, 41)], reverse=True)[:32])]
    fits = 16
    assert settle() == 16 and [b for b, _ in tried[1:]] == [32, 16] and len(tried[-1][1]) == 16
    fits = 8
    with pytest.raises(base.Void, match="no registered batch size"):
        settle()


def test_expert_bytes_of_the_released_shapes():
    # 3 x 512 x 2,048 weights an expert, 40 layers: the 128 experts taken away are 7.50 GiB of NF4 and 0.24 GiB of scales
    assert R.expert_bytes(256) == 16_617_392_960 and R.expert_bytes(128) == 8_308_738_880


# ---- the cutter -----------------------------------------------------------------------------------------------------
def checkpoint(folder, layers=2, experts=8):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    folder.mkdir()
    torch.manual_seed(0)
    t = {"model.language_model.embed_tokens.weight": torch.randn(5, 4), "mtp.layers.0.mlp.gate.weight": torch.randn(experts, 4)}
    for i in range(layers):
        p = f"model.language_model.layers.{i}.mlp."
        t.update({p + "experts.gate_up_proj": torch.randn(experts, 6, 4), p + "experts.down_proj": torch.randn(experts, 4, 3),
                  p + "gate.weight": torch.randn(experts, 4), p + "shared_expert.down_proj.weight": torch.randn(experts, 3)})
    t = {k: v.to(torch.bfloat16) for k, v in t.items()}
    names = sorted(t)
    for f, part in (("a.safetensors", names[::2]), ("b.safetensors", names[1::2])):
        save_file({k: t[k] for k in part}, folder / f)
    (folder / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {k: "ab"[i % 2] + ".safetensors" for i, k in enumerate(names)}}))
    (folder / "config.json").write_text(json.dumps(
        {"text_config": {"num_hidden_layers": layers, "num_experts": experts, "num_experts_per_tok": 2}}))
    (folder / "tokenizer.json").write_text("{}")
    return t


ORDER = [[5, 0, 7, 2, 1, 3, 4, 6], [3, 6, 1, 0, 2, 4, 5, 7]]


def test_a_cut_keeps_the_ranked_rows_and_nothing_else_changes(tmp_path):
    from bench.nmoe import nmoe_cut as C

    whole = checkpoint(tmp_path / "src")
    import torch
    from safetensors.torch import load_file
    order, kept = tmp_path / "order.json", tmp_path / "kept.json"
    order.write_text(json.dumps({"order": ORDER}))
    kept.write_text(json.dumps({"main_0": [0, 2, 5, 7], "main_1": [0, 1, 3, 6], "mtp_0": [0]}))
    for keep_file in (order, kept):
        dest = tmp_path / keep_file.stem
        doc = C.cut(tmp_path / "src", dest, keep_file, 4)
        got = {**load_file(dest / "a.safetensors"), **load_file(dest / "b.safetensors")}
        assert set(got) == {n for n in whole if not n.startswith("mtp.")} and doc["compared"] == len(got) == 9
        for n, t in got.items():
            layer = int(n.split(".")[3]) if ".layers." in n else None
            cut = n.endswith(("experts.gate_up_proj", "experts.down_proj", "mlp.gate.weight"))
            assert torch.equal(t, whole[n][[[0, 2, 5, 7], [0, 1, 3, 6]][layer]] if cut else whole[n]), n
        assert json.loads((dest / "config.json").read_text())["text_config"]["num_experts"] == 4
        assert json.loads((dest / "cut.json").read_text()) == doc and (dest / "tokenizer.json").exists()


def test_the_comparison_sees_one_wrong_row_or_value(tmp_path):
    from bench.nmoe import nmoe_cut as C

    checkpoint(tmp_path / "src")
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    (tmp_path / "order.json").write_text(json.dumps({"order": ORDER}))
    C.cut(tmp_path / "src", tmp_path / "dst", tmp_path / "order.json", 4)
    keep, seen = [sorted(r[:4]) for r in ORDER], 0
    for f, names in C.files_of(tmp_path / "src").items():
        good, file = load_file(tmp_path / "dst" / f), tmp_path / "dst" / f
        with safe_open(tmp_path / "src" / f, "pt") as src:
            seen += C.check(src, file, names, keep)
            for n in good:
                bad = {k: v.clone() for k, v in good.items()}
                bad[n] = bad[n].flip(0)
                save_file(bad, file)
                with pytest.raises(base.Void, match="the cut differs"):
                    C.check(src, file, names, keep)
            save_file({n: t.clone() for n, t in list(good.items())[1:]}, file)
            with pytest.raises(base.Void, match="other tensors"):
                C.check(src, file, names, keep)
            save_file(good, file)
            if any(C.ROUTED.match(n) for n in names):
                with pytest.raises(base.Void, match="the cut differs"):
                    C.check(src, file, names, [[0, 1, 2, 4], [0, 1, 2, 4]])
    assert seen == 9


def test_stacks_that_disagree_with_the_config_are_not_cut(tmp_path):
    from bench.nmoe import nmoe_cut as C

    checkpoint(tmp_path / "src", experts=9)
    config = {"text_config": {"num_hidden_layers": 2, "num_experts": 8, "num_experts_per_tok": 2}}
    (tmp_path / "src" / "config.json").write_text(json.dumps(config))
    (tmp_path / "order.json").write_text(json.dumps({"order": ORDER}))
    with pytest.raises(base.Void, match="rows"):
        C.cut(tmp_path / "src", tmp_path / "dst", tmp_path / "order.json", 4)


@pytest.mark.parametrize("doc", [{"order": [[0] * 8, ORDER[1]]}, {"order": ORDER[:1]}, {"order": [r[:4] for r in ORDER]},
                                 {"main_0": [0, 1, 2], "main_1": [0, 1, 2, 3]}, {"main_0": [0, 1, 2, 2], "main_1": [0, 1, 2, 3]},
                                 {"main_0": [0, 1, 2, 8], "main_1": [0, 1, 2, 3]}])
def test_a_kept_list_that_does_not_fit_is_refused(tmp_path, doc):
    from bench.nmoe import nmoe_cut as C

    (tmp_path / "k.json").write_text(json.dumps(doc))
    with pytest.raises(base.Void):
        C.keep_sets(tmp_path / "k.json", 2, 8, 4)
