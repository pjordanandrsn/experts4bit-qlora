# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""VSQ's measurement on one prepared host (VSQ-PREREG.md). Every training and every reading is a process of its own.

    vsq_run.py pilot ...    the untrained model on the development items, one training without speed settings, five steps with them, and what the training brought
    vsq_run.py pairs ...    on the first machine the untrained model on the test items, then pair after pair while the time lasts: two trainings, then one process that reads both
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import vsq_data as D
import vsq_reduce as R

SEQ, BATCH, SPARE = 512, 64, 16                          # tokens of a row; prompts read at once; tokens an answer may be longer than the longest reference
SLOW, NO_ROOM, REFUSED = 21, 22, 23                      # exit codes: a pilot that stops early, twice, and a run that is not the plan's


def write(path, doc):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, allow_nan=False)
        f.write("\n")


# ---- the model ------------------------------------------------------------------------------------------------------
def build(torch, args, setup, seed):
    from experts4bit_qlora import QLoRASetup, prepare_qlora_training
    torch.manual_seed(seed)
    made = prepare_qlora_training(args.model, QLoRASetup(**setup), device=args.device, revision=args.revision, optimizer=R.TRAINING["optimizer"])
    made.model.eval()
    return made


def adapters(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def digest(torch, tensors):
    """Of names, shapes, dtypes and bytes."""
    h = hashlib.sha256()
    for n in sorted(tensors):
        t = tensors[n].detach().cpu().contiguous()
        h.update(f"{n} {tuple(t.shape)} {t.dtype}\n".encode())
        h.update(t.view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def stacks(model):
    from experts4bit_qlora.lora import ExpertsLoRA
    return [m for m in model.modules() if isinstance(m, ExpertsLoRA)]


def base_digest(torch, model):
    """The frozen experts' packed weights, the embedding and the head: what both sides hold in the same form. Read on the card, where it takes no time."""
    h = hashlib.sha256()

    def add(name, t):
        raw = t.detach().contiguous().view(-1).view(torch.uint8)
        raw = raw[: raw.numel() // 8 * 8].view(torch.int64)
        at = torch.arange(1, raw.numel() + 1, device=raw.device)
        h.update(f"{name} {tuple(t.shape)} {int(raw.sum())} {int((raw * at).sum())}\n".encode())
    for i, m in enumerate(stacks(model)):
        add(f"{i} up", m.base.gate_up_proj)
        add(f"{i} down", m.base.down_proj)
    add("in", model.get_input_embeddings().weight)
    add("out", model.get_output_embeddings().weight)
    return h.hexdigest()


# ---- training -------------------------------------------------------------------------------------------------------
def encode(tok, rows):
    out = []
    for it in rows:
        head = tok(D.prompt(it), add_special_tokens=True)["input_ids"]
        full = tok(D.prompt(it) + it["meaning"] + tok.eos_token, add_special_tokens=True)["input_ids"]
        R.require(full[:len(head)] == head and len(head) < len(full) <= SEQ, f"{it['id']} does not fit, or its answer does not start where the prompt ends")
        out.append((full, len(head)))
    return out


def collate(torch, rows, pad, device):
    """Right-padded to the longest row. Only the answer counts for the loss."""
    width = max(len(ids) for ids, _ in rows)
    ids = torch.tensor([r + [pad] * (width - len(r)) for r, _ in rows], device=device)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r, _ in rows], device=device)
    labels = torch.tensor([[-100] * n + r[n:] + [-100] * (width - len(r)) for r, n in rows], device=device)
    return ids, mask, labels


def optimizer(params):
    import bitsandbytes
    return bitsandbytes.optim.AdamW8bit(params, lr=R.TRAINING["lr"], weight_decay=R.TRAINING["weight_decay"])


def clip(torch, params):
    """Scales the gradients down to the plan's norm, and returns the norm they had."""
    return torch.nn.utils.clip_grad_norm_(params, R.TRAINING["clip"])


def train(torch, tok, items, args):
    """One training. The adapter goes to the scratch folder at the steps asked for, the record to the run's folder."""
    arm, seed, cuda = args.arm, args.seed, args.device == "cuda"
    rows = D.ordered(items["train"], seed)[:R.STEPS * R.ROWS_A_STEP]
    R.require(len(rows) == R.STEPS * R.ROWS_A_STEP, "too few training rows")
    data = encode(tok, rows)
    made = build(torch, args, R.setup(arm), seed)
    model, params = made.model, adapters(made.model)
    start, base = digest(torch, params), base_digest(torch, model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    opt, losses, step_s, positions, rates, norms = optimizer(list(params.values())), [], [], [], [], []
    touched = torch.zeros(len(params), dtype=torch.bool, device=args.device)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    for step in range(1, args.steps + 1):
        t0 = time.monotonic()
        ids, mask, labels = collate(torch, data[(step - 1) * R.ROWS_A_STEP:step * R.ROWS_A_STEP], pad, args.device)
        for group in opt.param_groups:
            group["lr"] = R.TRAINING["lr"] * R.rate(step)
        loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        loss.backward()
        if step <= 5:                                    # an adapter's first half gets its first gradient in the second step
            touched |= torch.stack([torch.zeros_like(touched[0]) if p.grad is None else p.grad.count_nonzero() > 0 for p in params.values()])
        norm = clip(torch, list(params.values()))
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        norms.append(float(norm))                        # before clipping
        rates.append(opt.param_groups[0]["lr"])
        if cuda:
            torch.cuda.synchronize()
        step_s.append(time.monotonic() - t0)
        positions.append(ids.numel())
        R.require(math.isfinite(losses[-1]) and math.isfinite(norms[-1]), f"step {step}: the loss is {losses[-1]}, the gradient's norm {norms[-1]}")
        if args.slow and step == 4 and statistics.median(step_s[1:]) > args.slow:
            write(args.out / f"slow-{arm}-{seed}.json", {"schema": R.SCHEMA, "step_s": step_s, "limit": args.slow, "positions": positions})
            print(f"SLOW {arm}-{seed}: {statistics.median(step_s[1:]):.1f} s a step, {args.slow:g} allowed", flush=True)
            raise SystemExit(SLOW)
        if step in args.read_at:
            keep(torch, params, args.scratch / f"{arm}-{seed}-{step}.pt")
    R.require(base_digest(torch, model) == base, "the frozen weights changed")
    kept = made.report.get("kept_layers") and model._e4b_kept_layers.report()
    write(args.out / f"train-{arm}-{seed}.json", {
        "schema": R.SCHEMA, "arm": arm, "seed": seed, "steps": args.steps, "setup": R.setup(arm), "training": R.TRAINING, "losses": losses, "step_s": step_s, "positions": positions, "lr": rates, "norms": norms,
        "text_tokens": sum(len(r) - n for r, n in data[:args.steps * R.ROWS_A_STEP]), "rows_sha256": D.digest(rows), "start_sha256": start, "end_sha256": digest(torch, params),
        "base_sha256": base, "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
        "path": {"stacks": len(stacks(model)), "fused": sum(hasattr(m, "_e4b_train_ref") for m in stacks(model)), "kept_passes": kept["layer_passes_kept"] if kept else 0,
                 "layer_passes": len(stacks(model)) * args.steps, "without_gradient": int((~touched).sum())},
        "engaged": {k: v for k, v in made.report.items() if isinstance(v, (str, int, float, bool, type(None)))}})
    print(f"TRAINED {arm}-{seed}: loss {losses[0]:.3f} to {statistics.fmean(losses[-10:]):.3f}, {statistics.median(step_s):.2f} s a step", flush=True)


def keep(torch, params, path):
    torch.save({n: p.detach().cpu().clone() for n, p in params.items()}, path)


# ---- reading --------------------------------------------------------------------------------------------------------
def complete(torch, model, tok, prompts, cap, device):
    """Greedy answers, longest prompts first, padded on the left. A batch ends once none of its scores can change."""
    from transformers import StoppingCriteria, StoppingCriteriaList
    ids = [tok(p, add_special_tokens=True)["input_ids"] for p in prompts]
    todo = sorted(range(len(ids)), key=lambda i: (-len(ids[i]), i))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ends, out = sorted({tok.eos_token_id, pad}), [None] * len(ids)

    class Done(StoppingCriteria):
        def __call__(self, seen, scores, **kw):
            return torch.tensor([D.finished(t) for t in tok.batch_decode(seen[:, width:], skip_special_tokens=True)], device=seen.device)
    for lo in range(0, len(todo), BATCH):
        rows = todo[lo:lo + BATCH]
        width = max(len(ids[i]) for i in rows)
        x = torch.tensor([[pad] * (width - len(ids[i])) + ids[i] for i in rows], device=device)
        m = torch.tensor([[0] * (width - len(ids[i])) + [1] * len(ids[i]) for i in rows], device=device)
        with torch.no_grad():
            y = model.generate(input_ids=x, attention_mask=m, max_new_tokens=cap, do_sample=False, num_beams=1, repetition_penalty=1.0, use_cache=True, pad_token_id=pad,
                               eos_token_id=ends, stopping_criteria=StoppingCriteriaList([Done()]))
        for i, seq in zip(rows, y[:, width:].tolist()):
            out[i] = tok.decode(seq[:next((j for j, t in enumerate(seq) if t in ends), len(seq))], skip_special_tokens=True)
    return out


def read(torch, tok, items, args):
    """One process reads every adapter named, on one model and one path, whichever way the adapter was trained."""
    made = build(torch, args, {k: v for k, v in R.setup("fast").items() if k != "keep_layers_under_gb"}, 0)
    model, part = made.model, items[args.part]
    model.config.use_cache = True
    params, base = adapters(model), base_digest(torch, model)
    cap = SPARE + max(len(tok(it["meaning"], add_special_tokens=False)["input_ids"]) for it in items["dev"] + items["test"])
    for who in args.who:
        form = who.split("-")[1] if who.startswith("untrained") else "short"
        with torch.no_grad():
            if who.startswith("untrained"):
                for n, p in params.items():
                    if n.endswith("lora_B"):
                        p.zero_()
            else:
                state = torch.load(args.scratch / f"{who}.pt", weights_only=True, map_location="cpu")
                R.require(set(state) == set(params) and all(state[n].shape == p.shape and state[n].dtype == p.dtype for n, p in params.items()), f"{who}: another model's adapter")
                for n, p in params.items():
                    p.copy_(state[n])
        t0 = time.monotonic()
        said = complete(torch, model, tok, [D.prompt(it, items["examples"] if form == "full" else None) for it in part], cap, args.device)
        rows = [{"id": it["id"], "text": text, **D.score(it, text)} for it, text in zip(part, said)]
        name = who.rsplit("-", 1)[0] if args.last_step and not who.startswith("untrained") else who
        write(args.out / f"read-{name}.json", {"schema": R.SCHEMA, "who": who, "part": args.part, "form": form, "cap": cap, "batch": BATCH, "wall_s": time.monotonic() - t0,
                                               "adapter_sha256": digest(torch, params), "base_sha256": base, "rows": rows})
        print(f"READ {who} on {args.part}: {R.percent(rows):.2f} % right, {R.percent(rows, 'strict'):.2f} % in order, {R.percent(rows, 'parsed'):.2f} % parsed", flush=True)


# ---- a run ----------------------------------------------------------------------------------------------------------
class Run:
    def __init__(self, args, items):
        self.args, self.items = args, items

    def left(self):
        return self.args.deadline - time.time()

    def child(self, name, *argv):
        """A process of this file. Its exit code; its output goes to the logs, its last line to the summary."""
        a, log = self.args, self.args.out / "logs" / f"{name}.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            p = subprocess.run([sys.executable, "-u", str(Path(a.worker or __file__).resolve()), *argv, "--model", a.model, "--revision", a.revision, "--items", str(a.items),
                                "--out", str(a.out), "--scratch", str(a.scratch), "--device", a.device], stdout=f, stderr=subprocess.STDOUT, timeout=max(1, self.left() - 60))
        print(f"{name} rc={p.returncode} {(log.read_text(encoding='utf-8').strip().splitlines() or [''])[-1][:300]}", flush=True)
        return p.returncode

    def train(self, arm, seed, steps=None, read_at=None, slow=0.0):
        steps = steps or R.STEPS
        return self.child(f"train-{arm}-{seed}", "train", "--arm", arm, "--seed", str(seed), "--steps", str(steps), "--read-at", *map(str, read_at or [R.STEPS]), "--slow", str(slow))

    def read(self, name, part, *who, last_step=False):
        return self.child(name, "read", "--part", part, "--who", *who, *(["--last-step"] if last_step else []))

    def pilot(self):
        """0 when the task serves or does not serve; SLOW or NO_ROOM when it ended before its training did; 1 when something broke."""
        out, seed = self.args.out, R.PILOT_SEED
        if self.read("read-untrained", "dev", "untrained-full"):
            return 1
        base = R.read(out / "read-untrained-full.json")["rows"]
        if R.percent(base) > 100 - R.GAIN:
            write(out / "pilot.json", {"schema": R.SCHEMA, "untrained": R.percent(base), "serves": False, "why": "the untrained model leaves no room for the gain that is asked for"})
            return NO_ROOM
        if (rc := self.train("plain", seed, read_at=R.READ_AT, slow=R.SLOW_STEP_S)):
            return SLOW if rc == SLOW else 1
        if self.train("fast", seed, steps=5):
            return 1
        fast = R.read(out / f"train-fast-{seed}.json")["path"]
        R.require(fast["fused"] == fast["stacks"] and fast["kept_passes"] > 0 and fast["without_gradient"] == 0, f"the arm with the speed settings is not on its path: {fast}")
        if self.read("read-plain", "dev", *(f"plain-{seed}-{s}" for s in R.READ_AT)):
            return 1
        said = R.pilot(base, R.read(out / f"read-plain-{seed}-{R.STEPS}.json")["rows"])
        said["by_step"] = {s: R.percent(R.read(out / f"read-plain-{seed}-{s}.json")["rows"]) for s in R.READ_AT}
        said["a_pair_s"] = self.price(out, seed)
        write(out / "pilot.json", {"schema": R.SCHEMA, **said})
        print(f"PILOT gain {said['gain']:.2f} points, {R.GAIN:g} needed: {'the task serves' if said['serves'] else 'the task does not serve'}", flush=True)
        return 0

    def price(self, out, seed):
        """What a pair would take by this machine's times, with loads: the projection that the whole run is priced by."""
        plain, fast = (R.read(out / f"train-{arm}-{seed}.json") for arm in R.ARMS)
        reading = max(R.read(out / f"read-plain-{seed}-{s}.json")["wall_s"] for s in R.READ_AT) * len(self.items["test"]) / len(self.items["dev"])
        return R.STEPS * (statistics.median(plain["step_s"]) + statistics.median(fast["step_s"])) + 2 * reading + 3 * 130

    def pairs(self):
        """0 when every pair asked for is there, 12 when the time ended first, 1 when something broke."""
        out, spent = self.args.out, []
        if R.SEEDS[0] in self.args.seeds and self.read("read-untrained", "test", *(f"untrained-{f}" for f in R.FORMS)):         # once, by the machine of the first pair
            return 1
        for seed in self.args.seeds:
            if not R.fits(self.left(), spent):
                print(f"CUT {self.left():.0f} s left: seed {seed} is not started", flush=True)
                return 12
            t0 = time.monotonic()
            arms = R.order(R.SEEDS.index(seed))
            for arm in arms:
                if (rc := self.train(arm, seed)) and (rc == REFUSED or self.again(arm, seed)):
                    return REFUSED if rc == REFUSED else 1
            R.a_pair(*(R.read(out / f"train-{arm}-{seed}.json") for arm in R.ARMS), seed)       # before a score exists
            if self.read(f"read-{seed}", "test", *(f"{arm}-{seed}-{R.STEPS}" for arm in arms), last_step=True):
                return 1
            for f in self.args.scratch.glob(f"*-{seed}-*.pt"):
                f.unlink()
            spent.append(time.monotonic() - t0)
        return 0

    def again(self, arm, seed):
        """A training that ended without its record is run once more, with the same seed. No score of the pair exists yet."""
        R.require(not (self.args.out / f"train-{arm}-{seed}.json").exists(), f"{arm}-{seed} failed after it had written its record")
        return self.train(arm, seed)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("pilot", "pairs", "train", "read"))
    for name in ("--items", "--out", "--scratch"):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--deadline", type=float, default=math.inf, help="seconds since 1970")
    p.add_argument("--seeds", type=int, nargs="+", choices=R.SEEDS, default=list(R.SEEDS))
    p.add_argument("--worker", help="the file whose processes train and read; this one unless a rehearsal says otherwise")
    p.add_argument("--arm", choices=R.ARMS)
    p.add_argument("--seed", type=int)
    p.add_argument("--steps", type=int, default=R.STEPS)
    p.add_argument("--read-at", type=int, nargs="+", default=[R.STEPS])
    p.add_argument("--slow", type=float, default=0.0)
    p.add_argument("--part", choices=("dev", "test"))
    p.add_argument("--who", nargs="+")
    p.add_argument("--last-step", action="store_true", help="name the reading without its step")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    items = R.read(args.items)
    try:
        if args.what in ("train", "read"):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            import torch
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
            (train if args.what == "train" else read)(torch, tok, items, args)
            return 0
        args.out.mkdir(parents=True, exist_ok=True)
        args.scratch.mkdir(parents=True, exist_ok=True)
        run = Run(args, items)
        return run.pilot() if args.what == "pilot" else run.pairs()
    except R.Void as e:
        print(f"REFUSED {e}", flush=True)
        return REFUSED
    except subprocess.TimeoutExpired:
        print("CUT the deadline ended a process", flush=True)
        return 12


if __name__ == "__main__":
    sys.exit(main())
