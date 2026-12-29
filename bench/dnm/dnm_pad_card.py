# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 5, on the card: the padding left out of the experts, by the clock of e4b's own trainer and against fp32.

    dnm_pad_card.py turns-one --out FOLDER            with dnm_pad_reduce.environment in the environment; turns-major is the layer-major loop
    dnm_pad_card.py pairs --out FOLDER --until SECOND

``turns-...``: ``experts4bit_qlora.train.main()`` as it is installed. Its stream hands out the same rows once for every arm, and between two steps the arm changes. Nothing in the
step is replaced: the trainer is started with E4B_TRAIN_PAD_EXPERTS=0, and in an arm that computes the padding its question for the real places is answered with none, as for a
micro-batch without padding; in an arm without the mask the forward is called without it, as the trainer does then; the kernels read their switch at every call. The learning rate
is 0 and the adapters begin with values, so every arm has the same weights and all of them work.
``pairs``: the experts alone, under the arms and in fp32, as dnm_card.pairs does it, on the trainer's own rows."""
import argparse
import contextlib
import json
import os
import signal
import statistics
import sys
import time
from pathlib import Path
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_card as K  # noqa: E402
import dnm_pad_reduce as red  # noqa: E402

W, R = K.W, red.red


def counters():
    """{name: (the counter it is in, its key there)}, of the kernels and of the padding switch."""
    import nf4_qlora
    import nf4_route
    from experts4bit_qlora.engines import pad_experts
    way = {"decoded_fwd": nf4_route.ROUTE_STATS, "decoded_dgrad": nf4_route.ROUTE_STATS, "kernel": nf4_qlora.DGRAD_STATS, "dense": nf4_qlora.DGRAD_STATS, "loop": nf4_qlora.DGRAD_STATS}
    return {**{k: (d, k) for k, d in way.items()}, "padded calls": (pad_experts.STATS, "calls"), "left out": (pad_experts.STATS, "left_out")}


def switched(arm):
    for k in {k for env, *_ in red.ARMS.values() for k in env}:
        os.environ.pop(k, None)
    os.environ.update(red.ARMS[arm][0])


# -- the trainer, by turns --------------------------------------------------------------------------------------------------------------------------------------
class Turns:
    def __init__(self, name, out):
        import nf4_qlora
        K.T.harness()                                      # its imports are made before the clock runs
        import grad_gate
        self.seed, self.name, self.out, self.plan = grad_gate._seed_values, name, out, red.plan(name)
        self.stats, self.path = counters(), nf4_qlora.LORA_PATH_STATS
        self.seen, self.steps, self.groups, self.lines, self.profiles = {"masked": 0, "unmasked": 0}, [], [], [], {}
        self.n, self.handed, self.arm, self.model, self.clock, self.prof, self.then, self.span, self.norm, self.empty = 0, 0, "A", None, None, None, None, None, None, None

    def now(self):
        return {**{k: d[key] for k, (d, key) in self.stats.items()}, **self.seen}, dict(self.path), K.host(), torch.cuda.memory_stats().get("num_alloc_retries", 0)

    def close(self):
        """What the step did that has just ended."""
        if self.then is not None:
            counts, path, host, retries = self.now()
            before = self.then
            self.steps.append({"arm": self.arm, "norm": self.norm, "counts": {k: v - before[0][k] for k, v in counts.items()}, "path": {k: v - before[1][k] for k, v in path.items()}, "foreign": K.foreign(before[2], host),
                               "peak": torch.cuda.max_memory_allocated(), "alloc_retries": retries - before[3]})
            self.then = self.norm = None

    def begin(self):
        """Between two steps: the next one's arm."""
        self.close()
        if self.model is not None and self.n == 0:
            with torch.no_grad():                          # B is zero in a new adapter, and then A has no gradient and the losses say nothing of either
                self.seed([(n, p) for n, p in self.model.named_parameters() if p.requires_grad], K.SEED)
            self.empty = [n for n, p in self.model.named_parameters() if p.requires_grad and not p.detach().any()]
        what = self.plan[self.n]
        self.profile(what)
        if what["phase"] == "timed":
            self.span = [self.span[0] if self.span else time.time(), 0]
        elif self.span and not self.span[1]:
            self.span[1] = time.time()
        self.n, self.arm = self.n + 1, what["arm"]
        switched(self.arm)
        torch.cuda.reset_peak_memory_stats()
        self.then = self.now()
        return what

    def profile(self, what):
        """The profiler is on for the two steps that the plan has for it."""
        if self.prof is not None and (what["phase"], what["arm"]) != ("profile", self.arm):
            torch.cuda.synchronize()
            took, prof, self.prof = time.perf_counter() - self.since, self.prof, None
            prof.__exit__(None, None, None)
            n, path = 2 * red.ACCUM, self.out / f"dnm-pad-profile-{self.arm}.json"
            said = sys.modules["tc1_arm"].summarize_profile(prof, took, n, str(path))
            top = json.loads(path.read_text(encoding="utf-8"))["top_device"]
            self.profiles[self.arm] = {"card_ms": round(said["device_ms"] / n, 1), "wall_ms": said["wall_ms_per_step"], "launches": said["launches_per_step"],
                                       "kernels": [{"name": r["name"], "ms": round(r["self_device_ms"] / n, 3), "count": round(r["count"] / n, 1)} for r in top]}
        if self.prof is None and what["phase"] == "profile":
            from torch.profiler import ProfilerActivity, profile
            self.prof = profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else []))
            self.prof.__enter__()
            self.since = time.perf_counter()

    def usual(self):
        """The timed group whose share of padding is nearest to the middle one."""
        share = [1 - red.tokens(g) / red.places(g) for g in self.sizes()]
        timed = range(red.WARM, red.WARM + red.GROUPS[self.name])
        middle = statistics.median(share[g] for g in timed)
        return min(timed, key=lambda g: abs(share[g] - middle))

    def sizes(self):
        return [[[*att.shape, int(att.sum())] for *_, att in g] for g in self.groups]

    def around(self, T):
        """The trainer with its stream, its loader and its questions wrapped."""
        from experts4bit_qlora import census
        from experts4bit_qlora.engines import layer_major, pad_experts
        turns, load, log, real, major, n = self, T.load_moe_4bit_streaming, T.log, pad_experts.real_places, layer_major.layer_major_step, red.WARM + red.GROUPS[self.name]

        class Stream(T._BatchStream):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                turns.groups = [[super(Stream, self).next() for _ in range(red.ACCUM)] for _ in range(n)]
                turns.middle = turns.usual()

            def next(self):
                if turns.handed % red.ACCUM == 0:
                    turns.at = turns.begin()["group"]
                turns.handed += 1
                return turns.groups[turns.middle if turns.at is None else turns.at][(turns.handed - 1) % red.ACCUM]

            def rewind(self, budget):
                raise SystemExit("a step ran out of memory, and the trainer would go on with smaller micro-batches")

        class Clock(census.PhaseClock):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                turns.clock = self

        def loaded(*a, **k):
            model, more = load(*a, **k)
            for layer in model.model.layers:
                layer.self_attn.register_forward_pre_hook(self.called, with_kwargs=True)
            model.register_forward_pre_hook(self.masked, with_kwargs=True)
            self.model = model
            return model, more

        def step(model, batches, *a, **k):
            return major(model, batches if red.ARMS[self.arm][2] else [{**b, "attention_mask": None} for b in batches], *a, **k)

        clip = torch.nn.utils.clip_grad_norm_

        def clipped(*a, **k):
            self.norm = clip(*a, **k)                      # it stays on the card until the run is over
            return self.norm

        def line(text):
            self.lines.append(str(text)[:500])
            return log(text)
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.multiple(T, load_moe_4bit_streaming=loaded, _BatchStream=Stream, log=line))
        stack.enter_context(mock.patch.object(census, "PhaseClock", Clock))
        stack.enter_context(mock.patch.object(torch.nn.utils, "clip_grad_norm_", clipped))
        stack.enter_context(mock.patch.object(layer_major, "layer_major_step", step))
        stack.enter_context(mock.patch.object(pad_experts, "real_places", lambda mask: real(mask) if red.left_out(self.arm) else None))
        return stack

    def called(self, module, args, kwargs):
        self.seen["unmasked" if kwargs.get("attention_mask") is None else "masked"] += module.training

    def masked(self, model, args, kwargs):
        if model.training and not red.ARMS[self.arm][2]:
            return args, {**kwargs, "attention_mask": None}


def turns(short, out, T):
    name, path = red.SHORT[short], out / f"turns-{short}.json"
    t = Turns(name, out)
    os.environ["TR1_CENSUS_OUT"] = str(out / f"turns-{short}-steps.json")
    doc = {"loop": name, "e4b": W.e4b_used(HERE.parents[1]), "torch": torch.__version__, "plan": t.plan, "started with": {k: os.environ.get(k) for k in ("LR", "STEPS", *red.OUT)}}
    try:
        with t.around(T):
            T.main()
    except BaseException as e:                             # SystemExit is how the trainer refuses, and how the box's time ends
        doc["failed"] = f"{type(e).__name__}: {str(e)[:600]}"
        raise
    finally:
        clock = t.clock.steps if t.clock else []           # a step without the trainer's own time did not end
        doc.update(empty=t.empty, steps=[{**s, **c, "norm": None if s["norm"] is None else float(s["norm"])} for s, c in zip(t.steps, clock)], groups=t.sizes() if t.groups else [], usual=getattr(t, "middle", None), span=t.span and [t.span[0], t.span[1] or time.time()], profiles=t.profiles, log=t.lines)
        K.write(doc, path)
    good, lost = red.cycles(name, doc)
    print(f"TURNS {name}: {len(good)} cycles count, {len(lost)} do not", flush=True)


# -- the experts against fp32 -----------------------------------------------------------------------------------------------------------------------------------------
class Replay(K.Replay):
    def at(self, n):
        """The places of the micro-batch that a module's call belongs to, as the trainer says them around its forward."""
        from experts4bit_qlora.engines import pad_experts
        return pad_experts.computing(None if pad_experts.experts_see_padding() else pad_experts.real_places(self.real[n].to(K.DEVICE)))


def own_pairs(T):
    """Pairs of full micro-batches from the trainer's own stream, behind those that the turns take."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(W.MODEL["e4b"])
    with mock.patch.object(T, "_pad_batch", lambda rows, *a: rows):
        stream = T._BatchStream(T.encode_alpaca(tok, "train[:2000]"), R.SETTINGS["micro_tokens"], tok.pad_token_id, K.DEVICE)
        used, some = red.ACCUM * (red.WARM + red.GROUPS[red.ONE]), []
        for i in range(used + 8 * red.PAIRS):
            batch = stream.next()
            if i >= used and K.padding(batch) and K.positions(batch) > R.SETTINGS["micro_tokens"] * 3 // 4:
                some.append((i, batch))
    W.require(len(some) >= 2 * red.PAIRS, f"{len(some)} full micro-batches with padding are left, {2 * red.PAIRS} are needed")
    return [some[2 * i:2 * i + 2] for i in range(red.PAIRS)]


def pairs(out, T, until=float("inf")):
    """The first of each two numbers that own_pairs gives is the micro-batch's place in the trainer's stream."""
    from experts4bit_qlora.engines import pad_experts
    with mock.patch.dict(R.ARMS, red.ARMS, clear=True):
        found, m = own_pairs(T), K.Model(seeded=True)
        some = [[b for _, b in p] for p in found]
        m.stats.update({k: v for k, v in counters().items() if k not in m.stats})
        W.require(pad_experts.leave_padding_out(m.model) == R.LAYERS, "not every layer's experts leave the padding out")
        stacks = {n: len(p) for n, p in m.named if ".mlp.experts." in n}
        layers = [i for i in range(R.LAYERS) if i % red.STEP == 0]
        names = tuple(f"{i}.mlp.experts" for i in layers)
        replays = [Replay(m, p, only=names) for p in some]
        W.require({c["name"] for r in replays for c in r.calls} == set(names), "other layers were taped than the plan's")
        stacks = {n: k for n, k in stacks.items() if int(n.split(".layers.")[1].split(".")[0]) in layers}
        tokens, counts = [R.X.tokens({"tape": r.tape}) for r in replays], {arm: {} for arm in red.PAIRED}
        print("the pairs are taped, now the arms", flush=True)

        def ran(i, arm):
            got = replays[i].run(arm, keep=i == 0)
            counts[arm] = {k: counts[arm].get(k, 0) + v for k, v in got["counts"].items()}
            return {**got, "grads": {n: got["grads"][n] for n in stacks}}
        arms = [{arm: ran(i, arm) for arm in red.PAIRED} for i in range(len(replays))]
        layer = layers[len(layers) // 2]
        expert = K.usual_expert([sum(n) if all(n) else 0 for n in zip(*(t[str(layer)] for t in tokens), strict=True)])
        strong = next(n for n in stacks if f".layers.{layer}." in n and n.endswith("gate_up_lora_B"))
        at, by = strong.replace("lora_B", "lora_A"), dict(m.named)
        with K.too_strong(by[strong].data[expert]):
            bad = [r.run("P", keep=False, within=f"{layer}.mlp.experts")["grads"][at][expert].clone() for r in replays]
        print("the arms are read, now the plain loop in fp32", flush=True)
        doc = {"pairs": [], "others": {}, "added": {}, "planted": {"at": f"{at}[{expert}]", "reads": []}, "counts": counts, "layer_passes": sum(len(r.calls) for r in replays), "layers": layers, "ended": "all are done", **m.about()}
        added, longest = {}, 0.0
        replays[0].plain()
        for i, p in enumerate(some):
            began = time.time()
            if began + 1.5 * longest > until:
                doc["ended"] = "the deadline"
                break
            exact = replays[i].run("A", fp32=True, keep=i == 0)
            if i == 0:
                doc["others"] = others(exact, arms[0], m.model.config.hidden_size)
            got, table = {"fp32": exact["grads"], **{a: g["grads"] for a, g in arms[i].items()}}, {}
            for n, each in stacks.items():
                columns = {arm: K.far(got[arm][n], got["fp32"][n], each) for arm in red.PAIRED}
                table[n] = {"size": columns["A"][0], **{arm: d for arm, (_, d) in columns.items()}}
                for who, of in got.items():
                    if of[n] is not None:
                        added[who, n] = added[who, n] + of[n].float() if (who, n) in added else of[n].float().clone()
            doc["pairs"].append({"places in the stream": [n for n, _ in found[i]], "batches": [{"rows": len(b), "positions": K.positions(b), "padding": K.padding(b)} for b in p], "tokens": tokens[i], "table": table})
            doc["planted"]["reads"].append(K.far(bad[i], got["fp32"][at][expert])[1])
            replays[i] = arms[i] = got = exact = None      # some GB each
            K.write(doc, out / "dnm-pad-pairs.json", None)
            longest = max(longest, time.time() - began)
        for n, each in stacks.items():
            columns = {arm: K.far(added.get((arm, n)), added.get(("fp32", n)), each) for arm in red.PAIRED}
            doc["added"][n] = {"size": columns["A"][0], **{arm: d for arm, (_, d) in columns.items()}}
        K.write(doc, out / "dnm-pad-pairs.json", None)
        print(f"PAIRS {len(doc['pairs'])}, {doc['ended']}: {'; '.join(red.pairs_unread(doc)) or 'READ'}", flush=True)


def others(exact, arms, hidden):
    """What the first pair's experts gave out and passed down, at the tokens and to them."""
    table = {g: {} for g in red.PASSED}
    for what, first in (("outputs", 0), ("passed down", 1)):
        for n, right in exact[what].items():
            second = what == "passed down" and int(n.rsplit(".", 1)[1])          # an expert module has two inputs with a gradient: the tokens, and the routing weights
            W.require((right.shape[-1] == hidden) == (not second), f"{n} is {tuple(right.shape)}")
            columns = {arm: K.far(g[what][n], right) for arm, g in arms.items()}
            table[red.PASSED[first + bool(second)]][n] = {"size": columns["A"][0], **{arm: d for arm, (_, d) in columns.items()}}
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=(*(f"turns-{s}" for s in red.SHORT), "pairs"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--until", type=float, default=float("inf"))
    o = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped from outside"))         # the box's time limit. Without this nothing would be written down
    W.kit_last(HERE.parents[1])                            # e4b is the installed one
    import experts4bit_qlora.train as T                    # it reads its variables here
    if o.what == "pairs":
        pairs(o.out, T, o.until)
    else:
        turns(o.what.split("-")[1], o.out, T)
    return 0


if __name__ == "__main__":
    sys.exit(main())
