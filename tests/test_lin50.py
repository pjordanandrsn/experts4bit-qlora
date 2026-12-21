# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CPU-only LIN50 decision and integrity tests. All measurements in this file are synthetic."""

import argparse
import copy
import math
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.lin50 import lin50_reduce as rule
from bench.lin50 import lin50_run as runner

HEAD = "a" * 40
LAUNCH = {
    "head": HEAD,
    "main": rule.MAIN,
    "tree": rule.TREE,
    "kernel": rule.KERNEL,
    "versions": rule.VERSIONS,
    "revision": rule.REV,
    "config_sha256": rule.CONFIG,
    "run": rule.RUN,
    "gpu": "NVIDIA H100 NVL",
    "order": list(map(rule.tag, rule.ORDER)),
    "package_sha256": rule.PACKAGE,
    "registration_sha256": rule.REGISTRATION,
    "device_sha256": "c" * 64,
}


def mock_arm(cell, loss=None):
    _, rank, draw = cell
    if loss is None:
        loss = 1.0 if draw == rule.N else (0.9 if rank == 2 else 0.99)
    fused = {"patched": 40, "rebound": 40, "skipped": {}, "dgrad": [True], "recurrent_fallbacks": rule.RECURRENT}
    path = dict(
        rule.PATH,
        fused=fused,
        trainable_params=rank * 57_886_720,
        layer_major=False,
        offload_experts=False,
        backward_prefetch={"engaged": False},
        backward_index_cache={"engaged": False},
    )
    steps = [
        {
            "step": i,
            "micro_count": 4,
            "loss": 1.0,
            "micro_losses": [1.0] * 4,
            "lr": rule.expected_lr(i),
            "grad_norm": 0.5,
            "max_norm": 1,
            "clipped": False,
            "wall_s": 4.0,
        }
        for i in range(1, 51)
    ]
    return copy.deepcopy(
        {
            "schema": rule.SCHEMA,
            "rehearsal": False,
            "tag": rule.tag(cell),
            "ordinal": rule.ORDER.index(cell),
            "launch": LAUNCH,
            "settings": rule.settings(cell),
            "path": path,
            "steps": steps,
            "peak_bytes": 27_000_000_000,
            "dgrad": {"grouped_mm": 16000, "kernel": 0, "loop": 0, "dense": 0, "decoded": 0},
            "initial_zero_b": True,
            "attention_scaling": [2],
            "draw": {"lora_init": [draw], "attention_lora_init": [draw], "rank": rank, "scaling": [2]},
            "oom_backoffs": [],
            "elapsed_s": 300,
            "splits": rule.SPLITS,
            "test_rows": 256,
            "test_sha256": "d" * 64,
            "validation": {"0": 0.8, "10": 1.0, "20": 0.9, "30": 0.9, "40": 1.0, "50": 1.2},
            "checkpoint": {
                "step": 20,
                "sha256": "e" * 64,
                "loaded_sha256": "e" * 64,
                "bytes": 10**9,
                "reload_validation": 0.9,
            },
            "test_losses": [loss] * 256,
            "base_losses": [1.4] * 256,
        }
    )


class TestDecision(unittest.TestCase):
    def setUp(self):
        self.docs = [mock_arm(c) for c in rule.ORDER]

    def verdict(self):
        return rule.reduce(LAUNCH, self.docs, HEAD)

    def set_losses(self, rank, draw, values):
        for (s, r, d), x in zip(rule.ORDER, self.docs):
            if (r, d) == (rank, draw):
                x["test_losses"] = [values[s - 3]] * 256

    def test_registered_design(self):
        self.assertEqual(runner.sha(runner.REG), rule.REGISTRATION)
        self.assertEqual(
            set(rule.ORDER), {(s, r, d) for s in (3, 4, 5) for r in (2, 8) for d in ("normal", "fanin_normal")}
        )
        self.assertEqual(len(rule.ORDER), 12)
        self.assertEqual(
            [rule.tag(c) for c in rule.ORDER],
            [
                f"s{s}_r{x[0]}_" + ("normal" if x[1] == "N" else "fanin_normal")
                for s, xs in enumerate(("2N 2F 8F 8N", "8N 8F 2F 2N", "2F 2N 8N 8F"), 3)
                for x in xs.split()
            ],
        )
        self.assertEqual(rule.expected_lr(1), 0)
        self.assertAlmostEqual(rule.expected_lr(2), 4e-5)
        self.assertEqual(rule.expected_lr(6), 2e-4)
        self.assertLess(rule.expected_lr(50), 3e-7)
        self.assertEqual(runner.FIT_NEED, 6375)
        self.assertGreaterEqual(runner.BOOT, 420 + 120)
        self.assertLessEqual(runner.BOOT * 1.25 + runner.FIT_NEED, runner.GUARD)
        self.assertLessEqual(runner.GUARD / 3600 * 3.50 + 80 * 0.02, 8.60)

    def test_preinstall_bounds(self):
        self.assertAlmostEqual(runner.preinstall_guard(100, 640, 7300, 3.50, 1.60), 8.60)
        for args in [
            (100, 640, 7301, 3.50, 1.60),
            (100, 926, 7300, 3.50, 1.60),
            (100, 640, 7149, 3.50, 1.60),
            (100, 640, 7300, 3.51, 1.60),
            (100, 640, 7300, 3.50, 1.61),
            (100, 640, 7300, math.nan, 0),
        ]:
            with self.subTest(terms=args), self.assertRaises(ValueError):
                runner.preinstall_guard(*args)

    def test_positive_control_and_selection(self):
        self.set_losses(2, rule.F, [0.90, 0.91, 0.89])
        v = self.verdict()
        self.assertEqual(v["verdict"], "PROPOSE_R2", v.get("reason"))
        self.assertAlmostEqual(v["rank2"]["mean"], -0.1)
        self.assertAlmostEqual(v["rank2"]["se"], 0.01 / math.sqrt(3))
        self.assertAlmostEqual(v["interaction"]["mean"], -0.09)
        self.assertEqual(len(v["spreads"]), 6)
        self.assertEqual(v["arms"]["s3_r2_normal"]["step"], 20)

    def test_paired_uncertainty_and_decision(self):
        for key, rank, draw, values in [
            ("quality", 2, rule.F, [0.96] * 3),
            ("quality", 2, rule.F, [0.99, 0.98, 0.6]),
            ("consistent", 2, rule.F, [0.8, 1.0, 0.9]),
            ("interaction", 8, rule.F, [0.9] * 3),
            ("interaction", 8, rule.F, [0.82, 0.97, 0.98]),
            ("economics", 8, rule.N, [0.88] * 3),
        ]:
            with self.subTest(gate=key, values=values):
                self.setUp()
                self.set_losses(rank, draw, values)
                self.assertEqual(self.verdict()["verdict"], "KEEP_NORMAL")
                self.assertFalse(self.verdict()["gates"][key])
        self.docs[1]["base_losses"] = [0.89] * 256
        self.assertFalse(self.verdict()["gates"]["consistent"])

    def test_exact_cutoffs(self):
        self.set_losses(2, rule.F, [0.95] * 3)
        self.set_losses(8, rule.N, [0.94] * 3)
        self.docs[-1]["peak_bytes"] = 27_135_000_000
        for step in self.docs[-1]["steps"]:
            step["wall_s"] = 4.12
        self.assertEqual(self.verdict()["verdict"], "PROPOSE_R2")

    def test_one_bad_pair_blocks(self):
        self.docs[-1]["peak_bytes"] = 27_162_000_000
        for step in self.docs[-1]["steps"]:
            step["wall_s"] *= 1.031
        v = self.verdict()
        self.assertEqual(v["verdict"], "KEEP_NORMAL")
        self.assertFalse(v["gates"]["memory"])
        self.assertFalse(v["gates"]["time"])

    def test_every_required_input_missing_or_empty(self):
        arm = self.docs[0]
        for obj in (
            LAUNCH,
            arm,
            arm["checkpoint"],
            arm["draw"],
            arm["path"],
            arm["path"]["fused"],
            arm["dgrad"],
            arm["steps"][0],
            arm["validation"],
        ):
            for k in list(obj):
                old = obj.pop(k)
                try:
                    with self.subTest(field=k, condition="absent"):
                        self.assertEqual(self.verdict()["verdict"], "VOID")
                    obj[k] = None
                    with self.subTest(field=k, condition="null"):
                        self.assertEqual(self.verdict()["verdict"], "VOID")
                finally:
                    obj[k] = old

    def test_tampered_receipts(self):
        for key, value in [
            ("tag", "foreign"),
            ("test_sha256", "8" * 64),
            ("test_rows", 255),
            ("oom_backoffs", [1]),
            ("settings.SEED", "0"),
            ("settings.ALPHA", "8"),
            ("draw.attention_lora_init", ["fanin_normal"]),
            ("launch.kernel", "0" * 40),
            ("launch.device_sha256", "0" * 64),
            ("rehearsal", True),
            ("path.fast_train", False),
            ("path.fused.skipped", {"one": 1}),
            ("path.fused.rebound", 39),
            ("dgrad.loop", 1),
            ("path.backward_prefetch.engaged", True),
            ("path.layer_major", True),
            ("path.trainable_params", 1),
            ("initial_zero_b", False),
            ("attention_scaling", [1]),
            ("checkpoint.step", 30),
            ("checkpoint.reload_validation", 0.901),
            ("checkpoint.bytes", 0),
            ("checkpoint.loaded_sha256", "9" * 64),
            ("validation.20", 1.2),
            ("base_losses", []),
            ("test_losses", [1] * 255),
            ("peak_bytes", -1),
            ("steps", []),
        ]:
            with self.subTest(field=key):
                item = mock_arm(rule.ORDER[0])
                obj = item
                *path, k = key.split(".")
                for part in path:
                    obj = obj[part]
                obj[k] = value
                self.docs[0] = item
                self.assertEqual(self.verdict()["verdict"], "VOID")
        self.docs[0] = mock_arm(rule.ORDER[0])
        self.docs[0]["steps"][1]["lr"] = 1e-5  # LIN's 20-step warmup
        self.assertEqual(self.verdict()["verdict"], "VOID")

    def test_incomplete_or_diverged(self):
        for k in ("base_losses", "test_losses"):
            prev = self.docs[0][k][1]
            self.docs[0][k][1] = "nan"
            self.assertEqual(self.verdict()["verdict"], "DIVERGED")
            self.docs[0][k][1] = prev
        self.docs[-1]["steps"][7]["loss"] = math.inf
        self.assertEqual(self.verdict()["verdict"], "DIVERGED")
        self.docs.pop()
        self.assertEqual(self.verdict()["verdict"], "VOID")
        self.docs.append(self.docs[0])
        self.assertEqual(self.verdict()["verdict"], "VOID")

    def test_disk_roundtrip_rejects_mixed_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            receipts = root / "receipts"
            receipts.mkdir()
            runner.write(root / "launch.json", LAUNCH)
            for doc in self.docs:
                runner.write(receipts / (doc["tag"] + ".json"), doc)
            self.assertEqual(rule.reduce_dir(root, HEAD), self.verdict())
            self.assertEqual(rule.reduce_dir(root, "f" * 40)["verdict"], "VOID")
            a = receipts / "s3_r2_normal.json"
            extra = receipts / "duplicate.json"
            extra.write_bytes(a.read_bytes())
            self.assertEqual(rule.reduce_dir(root, HEAD)["verdict"], "VOID")
            extra.unlink()
            a.write_text('{"tag":1,"tag":2}')
            self.assertEqual(rule.reduce_dir(root, HEAD)["verdict"], "VOID")
            a.unlink()
            a.symlink_to(receipts / "s3_r2_fanin_normal.json")
            self.assertEqual(rule.reduce_dir(root, HEAD)["verdict"], "VOID")

    def test_disjoint_prompts(self):
        def row(i, y=0):
            return {"input_ids": [1, i, y], "labels": [-100, -100, y]}

        candidates = [row(2, 1), row(3, 2), row(4, 7), row(4, 6)] + [row(i) for i in range(5, 300)]
        held = runner.holdout([row(2)], [row(3)], candidates)
        self.assertEqual(held, [row(4, 7)] + [row(i) for i in range(5, 260)])
        with self.assertRaises(ValueError):
            runner.holdout([], [], candidates[:255])

    def test_foreign_settings_and_deadline(self):
        with patch.dict(os.environ, {"TRAIN_ROUTER": "1"}, clear=True), self.assertRaises(ValueError):
            runner.environment(rule.ORDER[0], Path("snapshot"), Path("scratch"))
        with self.assertRaises(ValueError):
            runner.run(argparse.Namespace(out=Path("unused"), deadline=0))

    def test_runner_stops_on_failure_or_finishes_in_order(self):
        for stop in (4, None):
            with tempfile.TemporaryDirectory() as d:
                args = argparse.Namespace(
                    out=Path(d) / "out", deadline=int(time.time()) + 7000, snapshot=Path("snapshot"), head=HEAD
                )
                calls = []

                def worker(cmd, calls=calls, stop=stop, args=args, **opts):
                    i = int(cmd[cmd.index("--ordinal") + 1])
                    self.assertEqual(i, len(calls))
                    self.assertLessEqual(opts["timeout"], 6400)
                    calls.append(i)
                    if i == stop:
                        raise subprocess.CalledProcessError(1, cmd)
                    item = self.docs[i]
                    runner.write(args.out / "receipts" / (item["tag"] + ".json"), item)

                with (
                    patch.object(runner, "provenance", return_value=LAUNCH),
                    patch.object(runner.subprocess, "run", side_effect=worker),
                ):
                    if stop is None:
                        runner.run(args)
                    else:
                        with self.assertRaises(subprocess.CalledProcessError):
                            runner.run(args)
                self.assertEqual(len(calls), 12 if stop is None else stop + 1)
                v = rule.read_json(args.out / "verdict.json")
                self.assertEqual(v["verdict"], "PROPOSE_R2" if stop is None else "VOID")


if __name__ == "__main__":
    unittest.main()
