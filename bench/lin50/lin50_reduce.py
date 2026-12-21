# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""LIN50's paired decision. No torch, model or network required."""

import argparse
import json
import math
import re
import statistics as st
from pathlib import Path

from bench.lin.lin_reduce import fused_path_problems

MAIN = "6103c00bdee14c4b21c62f6adb70a76d8628478e"
TREE = "38b158a972dcd2d2c6982ec18da8c70c769a6b50"
KERNEL = "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d"
REV = "995ad96eacd98c81ed38be0c5b274b04031597b0"
CONFIG = "93a4693fa9d8392fbfccd4b3c9873f4bfdcb14fdede978b123d07d19675efe99"
PACKAGE = "b3cc41af29241b0a771f7211bc84267d18e8297a49f064f0b3d563fea1cc4ad8"
REGISTRATION = "3f58a9c6ac4b92e64cdbf275c35b24ecf48dadc1e8e188e9bd48980be815854d"
VERSIONS = {
    "torch": "2.8.0+cu128",
    "triton": "3.4.0",
    "transformers": "5.18.0",
    "bitsandbytes": "0.50.2",
    "datasets": "5.2.0",
    "grouped-nf4-gemm": "0.52.0",
}
SPLITS = {
    "train[:2000]": {"rows": 1999, "sha256": "60dbe083bfcdf72b69e790e8aca14b95d33ca7f018d626b862c95eb7d4e1b5ee"},
    "train[2000:2064]": {"rows": 64, "sha256": "58db0f5d0bc63720330ce350fe4c9b581aadfc03d2b40a97f9ee17bc54978e32"},
}
SCHEMA = "lin50/1"
RUN = "lin50-h100nvl-1"
SEEDS = (3, 4, 5)
N, F = "normal", "fanin_normal"
ORDER = (
    (3, 2, N),
    (3, 2, F),
    (3, 8, F),
    (3, 8, N),
    (4, 8, N),
    (4, 8, F),
    (4, 2, F),
    (4, 2, N),
    (5, 2, F),
    (5, 2, N),
    (5, 8, N),
    (5, 8, F),
)
CHECKS = (10, 20, 30, 40, 50)
RECURRENT = sorted(
    "modeling_qwen3_5_moe." + f
    for f in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
    )
)
PATH = {
    "fast_train": True,
    "fast_train_env": "1",
    "expert_modules": 40,
    "attention_adapters": 40,
    "train_experts": True,
    "train_attention": True,
    "train_attn_4bit": False,
    "train_router": False,
    "absmax_dq": True,
    "chunked_lm_loss": True,
    "token_budget": 2048,
    "adapter_dtype": "torch.bfloat16",
    "dtype": "torch.bfloat16",
    "quant_type": "nf4",
    "optimizer": "AdamW",
    "param_groups": 1,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "weight_decay": 0.01,
    "oom_backoffs": 0,
}


def tag(cell):
    seed, rank, draw = cell
    return f"s{seed}_r{rank}_{draw}"


def settings(cell):
    seed, rank, draw = cell
    return {
        "SEED": str(seed),
        "R": str(rank),
        "ALPHA": str(2 * rank),
        "E4B_LORA_INIT": draw,
        "FAST_TRAIN": "1",
        "LR": "2e-4",
        "STEPS": "50",
        "EVAL_EVERY": "10",
        "SEQ": "192",
        "N_TRAIN": "2000",
        "TOKEN_BUDGET": "2048",
        "GRAD_ACCUM": "4",
        "E4B_ABSMAX_DQ": "1",
    }


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value, size=64):
    return isinstance(value, str) and len(value) == size and re.fullmatch(r"[0-9a-f]+", value) is not None


def number(x, *, loss=False):
    if loss and (x in ("nan", "inf", "-inf") or (isinstance(x, float) and not math.isfinite(x))):
        raise FloatingPointError("nonfinite loss")
    require(type(x) in (int, float) and math.isfinite(x) and x >= 0, "bad numeric evidence")
    return x


def scores(values, count):
    require(isinstance(values, list) and len(values) == count, "wrong number of examples")
    return st.mean(number(x, loss=True) for x in values)


def check_launch(launch, head):
    require(
        digest(head, 40)
        and launch["head"] == head
        and launch["main"] == MAIN
        and launch["tree"] == TREE
        and launch["kernel"] == KERNEL
        and launch["versions"] == VERSIONS
        and launch["revision"] == REV
        and launch["config_sha256"] == CONFIG
        and launch["run"] == RUN
        and launch["gpu"] == "NVIDIA H100 NVL"
        and launch["order"] == list(map(tag, ORDER))
        and launch["package_sha256"] == PACKAGE
        and launch["registration_sha256"] == REGISTRATION
        and digest(launch["device_sha256"]),
        "launch or stack mismatch",
    )


def expected_lr(step):
    i = step - 1  # AdamW runs before sched.step()
    return 2e-4 * (i / 5 if i < 5 else (1 + math.cos(math.pi * (i - 5) / 45)) / 2)


def check_path(doc, rank, draw):
    path = doc["path"]
    require(not fused_path_problems(path), "unregistered expert path")
    for key, value in PATH.items():
        require(type(path[key]) is type(value) and path[key] == value, f"trainer mismatch: {key}")
    require(path["trainable_params"] == rank * 57_886_720, "trainable count")
    require(sorted(path["fused"]["recurrent_fallbacks"]) == RECURRENT, "recurrent path changed")
    ctr = doc["dgrad"]
    # Two projections x 40 layers x 4 microbatches x 50 optimizer steps.
    require(
        ctr["grouped_mm"] == 16_000 and all(ctr[k] == 0 for k in ("loop", "kernel", "dense", "decoded")),
        "dgrad route changed",
    )
    chk = doc["draw"]
    require(
        chk["rank"] == rank
        and chk["lora_init"] == chk["attention_lora_init"] == [draw]
        and chk["scaling"] == [2]
        and doc["initial_zero_b"] is True
        and doc["attention_scaling"] == [2],
        "adapter draw or scale mismatch",
    )


def check_steps(steps):
    require(isinstance(steps, list) and len(steps) == 50, "incomplete steps")
    times, clipped = [], 0
    for i, step in enumerate(steps, 1):
        require(
            step["step"] == i
            and step["micro_count"] == 4
            and step["max_norm"] == 1
            and math.isclose(number(step["lr"]), expected_lr(i), abs_tol=1e-14),
            "training schedule",
        )
        require(
            math.isclose(number(step["loss"], loss=True), scores(step["micro_losses"], 4), abs_tol=1e-12),
            "microbatch loss",
        )
        require(step["clipped"] is (number(step["grad_norm"]) > 1), "clip record")
        clipped += int(step["clipped"])
        require(number(step["wall_s"]) > 0, "missing step time")
        times.append(step["wall_s"])
    return st.median(times), clipped


def selected(curve):
    require(set(curve) == {str(i) for i in (0, *CHECKS)}, "missing or extra validation")
    for v in curve.values():
        number(v, loss=True)
    return min(CHECKS, key=lambda i: curve[str(i)])


def read_arm(doc, cell, launch):
    _, rank, draw = cell
    require(
        doc["schema"] == SCHEMA
        and doc["rehearsal"] is False
        and doc["launch"] == launch
        and doc["tag"] == tag(cell)
        and doc["ordinal"] == ORDER.index(cell)
        and doc["settings"] == settings(cell)
        and doc["oom_backoffs"] == [],
        "wrong arm, rehearsal or OOM",
    )
    require(doc["splits"] == SPLITS and doc["test_rows"] == 256 and digest(doc["test_sha256"]), "data mismatch")
    check_path(doc, rank, draw)
    median_s, clipped = check_steps(doc["steps"])
    peak = doc["peak_bytes"]
    require(type(peak) is int and peak > 0 and number(doc["elapsed_s"]) > 0, "missing cost")
    curve = doc["validation"]
    best = selected(curve)
    cp = doc["checkpoint"]
    require(
        cp["step"] == best
        and digest(cp["sha256"])
        and cp["sha256"] == cp["loaded_sha256"]
        and type(cp["bytes"]) is int
        and cp["bytes"] >= 2 * doc["path"]["trainable_params"]
        and abs(number(cp["reload_validation"], loss=True) - curve[str(best)]) <= 1e-4,
        "checkpoint binding",
    )
    return {
        "loss": scores(doc["test_losses"], 256),
        "base": scores(doc["base_losses"], 256),
        "step": best,
        "validation": curve,
        "median_s": median_s,
        "peak_bytes": peak,
        "elapsed_s": doc["elapsed_s"],
        "adapter_bytes": cp["bytes"],
        "trainable": doc["path"]["trainable_params"],
        "clipped": clipped,
    }


def contrast(values):
    return {"paired": values, "mean": st.mean(values), "se": st.stdev(values) / math.sqrt(len(values))}


def decide(arms):
    def losses(rank, draw):
        return [arms[tag((s, rank, draw))]["loss"] for s in SEEDS]

    def diff(a, b):
        return [x - y for x, y in zip(a, b, strict=True)]

    d2 = diff(losses(2, F), losses(2, N))
    d8 = diff(losses(8, F), losses(8, N))
    cross = diff(losses(2, F), losses(8, N))
    delta, interaction = contrast(d2), contrast(diff(d2, d8))
    spreads = {}
    for s in SEEDS:
        for r in (2, 8):
            pair = [arms[tag((s, r, draw))] for draw in (N, F)]
            spreads[f"s{s}_r{r}"] = {
                k: max(x[k] for x in pair) / min(x[k] for x in pair) - 1 for k in ("peak_bytes", "median_s")
            }

    # Avoid flipping inclusive cutoffs on floating-point subtraction. Strict tests stay strict.
    def at_most(value, limit):
        return value <= limit or math.isclose(value, limit, abs_tol=1e-15, rel_tol=0)

    gates = {
        "quality": at_most(delta["mean"], -0.05) and delta["mean"] < -3 * delta["se"],
        "consistent": all(x < 0 for x in d2)
        and all(arm["loss"] < arm["base"] for arm in (arms[tag((s, 2, F))] for s in SEEDS)),
        "economics": at_most(st.mean(cross), 0.01),
        "interaction": interaction["mean"] < -3 * interaction["se"],
        "memory": all(at_most(p["peak_bytes"], 0.005) for p in spreads.values()),
        "time": all(at_most(p["median_s"], 0.03) for p in spreads.values()),
    }
    return {
        "verdict": "PROPOSE_R2" if all(gates.values()) else "KEEP_NORMAL",
        "gates": gates,
        "arms": arms,
        "rank2": delta,
        "rank8": contrast(d8),
        "interaction": interaction,
        "cross_rank": contrast(cross),
        "spreads": spreads,
    }


def reduce(launch, docs, head):
    try:
        check_launch(launch, head)
        require(len(docs) == len(ORDER), "need twelve receipts")
        require(len({d["test_sha256"] for d in docs}) == 1, "test sets differ")
        arms = {tag(c): read_arm(doc, c, launch) for c, doc in zip(ORDER, docs, strict=True)}
        return decide(arms)
    except FloatingPointError as exc:
        return {"verdict": "DIVERGED", "reason": str(exc)}
    except (LookupError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
        return {"verdict": "VOID", "reason": str(exc)}


def unique(items):
    require(len(dict(items)) == len(items), "duplicate JSON field")
    return dict(items)


def read_json(p):
    require(p.is_file() and not p.is_symlink(), "missing or linked receipt")
    return json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=unique)


def reduce_dir(root, head):
    try:
        receipts = root / "receipts"
        require(
            root.is_dir()
            and not root.is_symlink()
            and not receipts.is_symlink()
            and not any(p.is_symlink() for p in root.rglob("*")),
            "linked evidence",
        )
        if (root / "failure.json").exists():
            failure = read_json(root / "failure.json")
            require(failure["verdict"] == "DIVERGED" and failure["tag"] in list(map(tag, ORDER)), "failed arm")
            return {"verdict": "DIVERGED", "reason": failure["tag"]}
        want = [tag(c) + ".json" for c in ORDER]
        require(sorted(p.name for p in receipts.iterdir()) == sorted(want), "unexpected receipt set")
        return reduce(read_json(root / "launch.json"), [read_json(receipts / f) for f in want], head)
    except (OSError, ValueError, LookupError, TypeError) as exc:
        return {"verdict": "VOID", "reason": str(exc)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--head", required=True, help="independently recorded launch SHA")
    args = parser.parse_args()
    verdict = reduce_dir(args.directory, args.head)
    print(json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False))
    raise SystemExit(int(verdict["verdict"] in ("VOID", "DIVERGED")))
