# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM's three processes on the card (DNM-PREREG.md). Each loads the model as the whole runs' training script does, with the settings of their development box.

    dnm_card.py gradients --rows FILE --out FOLDER --until SECOND
    dnm_card.py times --rows FILE --training-rows FILE --out FOLDER --until SECOND
    dnm_card.py pairs --rows FILE --out FOLDER --until SECOND

``gradients``: arm A's own forward and backward of two micro-batches is taped once, with what every attention and every expert module was given and the gradient of its output.
Then each module runs again on just that under every arm, and last in fp32, by e4b's plain loop. So no arm sees the routing or the rounding of another module. Last (Amendment 1) the whole model in fp32 says the losses of the times' updates.
``pairs`` (Amendment 3): the experts of every layer alone, under A and B and in fp32, on nine other pairs of micro-batches.
``times``: the arms take turns in one process, on the same real micro-batches, with a learning rate of 0. An arm is a state: the packages' own switches, which the kernels and
the trainer read at every call."""
import argparse
import contextlib
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_reduce as red  # noqa: E402
import whole_exact as X  # noqa: E402
import whole_sides as W  # noqa: E402
import whole_train as T  # noqa: E402

DEVICE, SEED = "cuda", 0
AFTER_S = 360                                              # kept for the shorter sizes and the profiles


def told(e):
    return f"{type(e).__name__}: {str(e)[:300]}"


def write(doc, path, indent=1):
    new = Path(f"{path}.new")
    new.write_text(json.dumps(doc, indent=indent), encoding="utf-8")
    new.replace(path)


def shuffled(rows):
    """In the order in which the training script takes them."""
    return random.Random(red.ROWS_SEED).sample(rows, len(rows))


def width(batch):
    return max(len(r["input_ids"]) for r in batch)


def positions(batch):
    return len(batch) * width(batch)


def padding(batch):
    return positions(batch) - sum(len(r["input_ids"]) for r in batch)


def updates(rows):
    """(all micro-batches, all whole updates, the blocks that are timed), spread over the training, so that no block has one length."""
    accum, batches = red.SETTINGS["accum"], T.micro_batches(shuffled(rows), red.SETTINGS["micro_tokens"])
    full = [batches[i:i + accum] for i in range(0, len(batches) - accum + 1, accum)]
    W.require(len(full) >= red.UPDATES * red.BLOCKS, f"{len(full)} updates, {red.UPDATES * red.BLOCKS} are the least")
    return batches, full, [full[i::red.BLOCKS][:red.UPDATES] for i in range(red.BLOCKS)]


# -- the model and its arms ------------------------------------------------------------------------------------------------------------------------------
class Model:
    def __init__(self, seeded=False):
        T.harness()                                        # the shared tape, gate and profile summary; and e4b is the installed one, not a copy beside this file
        import grad_gate
        import nf4_qlora
        import nf4_route
        from experts4bit_qlora.recipe import prepare_qlora_training
        from transformers import AutoTokenizer
        self.pad = AutoTokenizer.from_pretrained(W.MODEL["e4b"]).pad_token_id
        self.setup = T.setup(red.SETTINGS)
        ready = prepare_qlora_training(W.MODEL["e4b"], self.setup, device=DEVICE)
        self.model, self.trained, self.report = ready.model.train(), ready.trainable, ready.report
        self.named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        if seeded:                                         # B starts at zero, under which A has no gradient
            with torch.no_grad():
                grad_gate._seed_values(self.named, SEED)
        self.stats = {"decoded_fwd": (nf4_route.ROUTE_STATS, "decoded_fwd"), "decoded_dgrad": (nf4_route.ROUTE_STATS, "decoded_dgrad"), "kernel": (nf4_qlora.DGRAD_STATS, "kernel"), "dense": (nf4_qlora.DGRAD_STATS, "dense"),
                      "loop": (nf4_qlora.DGRAD_STATS, "loop")}
        self.watch(nf4_route)
        self.prices()

    def watch(self, nf4_route):
        """An arm has to show that it was what its name says: count the chunks that the route decodes, and with what mask every attention module is called."""
        seen, decode = {"chunks": 0, "masked": 0, "unmasked": 0}, nf4_route.dequant_groups

        def chunk(*a):
            seen["chunks"] += 1
            return decode(*a)

        def called(module, a, kw):
            seen["unmasked" if kw.get("attention_mask") is None else "masked"] += 1
        nf4_route.dequant_groups = chunk
        for layer in self.model.model.layers:
            layer.self_attn.register_forward_pre_hook(called, with_kwargs=True)
        self.stats.update({k: (seen, k) for k in seen})

    def prices(self):
        """How many layers a micro-batch keeps under the limit is priced with the route that is set at that moment, and remembered. So each arm gets a memory of its own."""
        from experts4bit_qlora.engines.keep_layers import keep_layers_under
        first, self.choose = self.model._e4b_kept_layers.choose, {}
        for name in red.ARMS:
            self.variables(name)
            self.choose[name] = keep_layers_under(self.model, self.setup.keep_layers_under_gb, self.setup).choose
        self.arm("A")
        off = [n for n in (512, 1024, 2048, 3774, 4096) if self.choose["A"](n, n // 4, True) != first(n, n // 4, True)]
        W.require(not off, f"arm A keeps other layers than the training script would, at {off} positions")

    def variables(self, name):
        for k in {k for env, *_ in red.ARMS.values() for k in env}:
            os.environ.pop(k, None)
        os.environ.update(red.ARMS[name][0])

    def arm(self, name):
        from experts4bit_qlora.train import _wants_pad_mask
        self.variables(name)
        self.mask = _wants_pad_mask(self.model.config)     # the trainer's own answer to its switch
        W.require(self.mask == red.ARMS[name][2], f"the trainer {'wants' if self.mask else 'leaves out'} the mask in arm {name}")
        self.model._e4b_kept_layers.choose = self.choose[name]

    def counts(self, since=None):
        now = {k: d[key] for k, (d, key) in self.stats.items()}
        return now if since is None else {k: v - since[k] for k, v in now.items()}

    def loss(self, batch, share):
        """The training script's forward. An arm without the mask leaves it out of the call, and nothing else."""
        from experts4bit_qlora.train import _pad_batch
        ids, labels, mask = _pad_batch(batch, self.pad, DEVICE)
        return self.model(input_ids=ids, attention_mask=mask if self.mask else None, labels=labels).loss / share

    def about(self):
        return {"e4b": W.e4b_used(T.ROOT), "torch": torch.__version__, "threads": torch.get_num_threads(), "setup": {k: str(v)[:300] for k, v in self.report.items()}}


# -- the gradients ------------------------------------------------------------------------------------------------------------------------------------------
def two(batches):
    """The full micro-batch with the most padding, and the one with the most positions beside it."""
    full = [b for b in batches if positions(b) > red.SETTINGS["micro_tokens"] * 3 // 4] or batches
    first = max(full, key=padding)
    return [first, max((b for b in full if b is not first and padding(b)), key=positions)]


def to_fp32(module):
    for part in module.modules():
        if hasattr(part, "compute_dtype"):
            part.compute_dtype = torch.float32
            if hasattr(part, "compute_type_is_set"):
                part.compute_type_is_set = True
            if (state := getattr(getattr(part, "weight", None), "quant_state", None)) is not None:
                state.dtype = torch.float32                 # bitsandbytes decodes to this for the input's gradient, and it is the stored model's bf16
    for p in module.parameters():
        if p.is_floating_point():
            p.data = p.data.float()


class Replay:
    def __init__(self, m, batches, only=""):
        """``only``: how the names of the modules end that are taped, one end or several. All of them without it."""
        _, F = T.harness()
        self.m = m
        modules = [(f"{i}.{n}", layer.get_submodule(n)) for i, layer in enumerate(m.model.model.layers) for n in F.EVERY if f"{i}.{n}".endswith(only)]
        self.tape = F.Tape(torch, modules, [], DEVICE)
        m.arm("A")
        with self.tape.hooks():
            for b in batches:
                with self.tape.forward():
                    loss = m.loss(b, len(batches))
                loss.backward()
        m.model.zero_grad(set_to_none=True)
        self.real = [torch.tensor([[i < len(r["input_ids"]) for i in range(width(b))] for r in b]) for b in batches]
        self.calls = [c for c in self.tape.calls if any(g is not None for g in c["grads"])]
        W.require(len(self.calls) == len(self.tape.calls) == len(modules) * len(batches) > 0, f"{len(self.calls)} of {len(self.tape.calls)} calls have a gradient, {len(modules) * len(batches)} expected")
        W.require(all(c["kwargs"].get("attention_mask") is not None for c in self.calls if c["name"].endswith("self_attn")), "arm A's attention got no mask")
        for c in self.calls:                               # half of what the tape holds, and nothing here reads it: nine pairs would need 27 GB for it
            c["outs"] = c["passed"] = None

    def given(self, tree, fp32):
        """New leaves on the card, so that each gets its gradient."""
        def one(t):
            if not isinstance(t, torch.Tensor):
                return t
            new = t.detach().to(DEVICE, copy=True)
            return (new.float() if fp32 and new.is_floating_point() else new).requires_grad_(t.requires_grad)
        return torch.utils._pytree.tree_map(one, tree)

    def of_tokens(self, t, batch):
        """The part of an output that belongs to tokens. What the attention says at a padded place depends on the mask, and nothing reads it: its gradient is zero."""
        real = self.real[batch].to(t.device)
        whole = t.reshape(-1, t.shape[-1])
        W.require(len(whole) == real.numel(), f"an output of {tuple(t.shape)} for {tuple(real.shape)} places")
        return whole[real.flatten()]

    def at(self, n):
        """Around a module's call on the ``n``-th micro-batch: nothing here (dnm_pad_card.py says which places are real)."""
        return contextlib.nullcontext()

    def run(self, name, fp32=False, keep=True, within=None):
        """Every module once more on what the tape has: {"grads", "outputs", "passed down", "counts"}. ``within``: only the module of this name."""
        from experts4bit_qlora.engines.train_determinism import deterministic_backward
        if not fp32:
            self.m.arm(name)
        self.m.model.zero_grad(set_to_none=True)
        out, then, seen = {"outputs": {}, "passed down": {}}, self.m.counts(), {}
        for c in [c for c in self.calls if within in (None, c["name"])]:
            n = seen[c["name"]] = seen.get(c["name"], -1) + 1
            args, kwargs = self.given((c["args"], c["kwargs"]), fp32)
            if c["name"].endswith("self_attn") and not fp32 and not self.m.mask:
                kwargs = {**kwargs, "attention_mask": None}
            with self.at(n):
                outs = self.tape._live(c["module"](*args, **kwargs))
            W.require(not fp32 or all(t.dtype == torch.float32 for t in outs), f"{c['name']} is not in fp32")
            with deterministic_backward(fp32):             # the arms as they train; the reference repeats itself
                torch.autograd.backward(*zip(*[(t, g.to(DEVICE).to(t.dtype)) for t, g in zip(outs, c["grads"], strict=True) if g is not None], strict=True))
            if keep:
                for what, tensors in (("outputs", [self.of_tokens(t.detach(), n) for t in outs]), ("passed down", [t.grad for t in self.tape._live((args, kwargs))])):
                    out[what].update({f"{c['name']} {n}.{i}": None if t is None else t.detach().to("cpu", copy=True) for i, t in enumerate(tensors)})
        out["grads"] = {k: None if p.grad is None else p.grad.detach().to("cpu", copy=True) for k, p in self.m.named}
        self.m.model.zero_grad(set_to_none=True)
        return {**out, "counts": self.m.counts(then)}

    def plain(self):
        """From here on these modules take e4b's plain path, with every weight, adapter and token in fp32. The model is of no other use afterwards."""
        from experts4bit_qlora import disable_fast_train
        from experts4bit_qlora.engines.train_determinism import enable_training_determinism
        enable_training_determinism()                      # not before: it also changes how the arms gather their tokens
        self.m.arm("A")
        self.m.off = disable_fast_train(self.m.model)
        for module in {id(c["module"]): c["module"] for c in self.calls}.values():
            to_fp32(module)

    def in_fp32(self):
        self.plain()
        return self.run("A", fp32=True)

    def planted(self):
        """Arm E with one expert's adapter and one attention adapter applied a tenth too strongly, as a wrong kernel might."""
        by, layer = dict(self.m.named), len(self.m.model.model.layers) // 2
        expert = usual_expert(X.tokens({"tape": self.tape})[str(layer)])
        names = [next(n for n in by if f".layers.{layer}.{end}" in n) for end in ("mlp.experts.gate_up_lora_B", "self_attn.q_proj.lora_B")]
        with too_strong(by[names[0]].data[expert], by[names[1]].data):
            return self.run("E", keep=False)["grads"], names[0].replace("lora_B", "lora_A"), expert, names[1].replace("lora_B", "lora_A")


def usual_expert(got):
    """The one with the middle number of tokens."""
    return sorted(range(len(got)), key=lambda e: got[e])[len(got) // 2]


@contextlib.contextmanager
def too_strong(*parts):
    """These adapters are a tenth too strong, and afterwards what they were."""
    kept = [p.clone() for p in parts]
    for p in parts:
        p.mul_(1.1)
    try:
        yield
    finally:
        for p, was in zip(parts, kept, strict=True):
            p.copy_(was)


def far(got, exact, each=0):
    """(the size in fp32, how far ``got`` is from it, as a share of that size). ``each``: for every one of so many experts by itself. None where there is no gradient at all."""
    if exact is None or got is None:
        return ([None] * each, [None] * each) if each else (None, None)
    got, exact = (t.to(DEVICE).double().flatten(1) if each else t.to(DEVICE).double().flatten()[None] for t in (got, exact))
    size = exact.norm(dim=1)
    d = (got - exact).norm(dim=1) / size
    idle = (size == 0) & (got.norm(dim=1) == 0)
    size, d = ([None if none else float(f"{x:.4g}") for x, none in zip(v.tolist(), idle.tolist(), strict=True)] for v in (size, d))
    return (size, d) if each else (size[0], d[0])


def alike(a, b):
    return a is not None and b is not None and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(-1).view(torch.uint8), b.contiguous().view(-1).view(torch.uint8))


@torch.no_grad()
def losses(m, rows, out, until):
    """The loss of each update that is timed, by the whole model in fp32 on e4b's plain path, forward alone (Amendment 1). Only after Replay.in_fp32, which switched the fast
    path off. The adapters add nothing here, as in the times: their B is zero there and the learning rate too."""
    layers = m.model.model.layers
    W.require(getattr(m, "off", None) == len(layers), "the fast path is still on")
    to_fp32(m.model)                                       # the embedding, the norms, the routers and the head as well
    for name, p in m.named:
        W.require(("lora_A" in name) != ("lora_B" in name), f"{name} is no adapter of the plan's")
        if "lora_B" in name:
            p.zero_()
    gc.collect()
    torch.cuda.empty_cache()
    m.variables("A")
    m.mask = True                                          # as today
    seen = set()
    hooks = [x.register_forward_hook(lambda mod, a, y: seen.add((y[0] if isinstance(y, tuple) else y).dtype)) for x in [*layers, m.model.lm_head]]
    doc, longest = {"updates": [], "ended": "all are done"}, 0.0
    blocks = updates(rows)[2]
    try:
        for u in range(red.UPDATES):                       # one of every block first, so that a deadline leaves some of each
            for b, block in enumerate(blocks):
                began = time.time()
                if began + 1.5 * longest > until:
                    doc["ended"] = "the deadline"
                    return
                doc["updates"].append({"block": b, "update": u, "loss": sum(m.loss(x, len(block[u])).item() for x in block[u]), "positions": [positions(x) for x in block[u]]})
                W.require(seen == {torch.float32}, f"the reference ran in {seen}")
                longest = max(longest, time.time() - began)
    except Exception as e:
        doc["failed"] = told(e)
        raise
    finally:
        for h in hooks:
            h.remove()
        write(doc, out / "dnm-losses.json")
        print(f"LOSSES IN FP32 {len(doc['updates'])}: {doc.get('failed') or doc['ended']}", flush=True)


def gradients(rows, out, until=float("inf")):
    batches = two(T.micro_batches(shuffled(rows), red.SETTINGS["micro_tokens"]))
    m = Model(seeded=True)
    print("the model is loaded, now arm A's own step", flush=True)
    replay = Replay(m, batches)
    got = {name: replay.run(name) for name in red.ARMS}
    bad, expert_at, expert, attention_at = replay.planted()
    print("the arms are read, now the plain loop in fp32", flush=True)
    counts, exact = {k: v["counts"] for k, v in got.items()}, replay.in_fp32()
    stacks = {n: len(p) for n, p in m.named if ".mlp.experts." in n}
    table = {}
    for what, first in (("grads", 0), ("outputs", 2), ("passed down", 4)):
        for n, right in exact[what].items():
            if what == "passed down":                      # an expert module has two inputs with a gradient, and only the first one's comes from the frozen products' backward
                group = first + (2 if ".self_attn" in n else int(n.rsplit(".", 1)[1]))
                W.require((right.shape[-1] == m.model.config.hidden_size) == (group != first + 1), f"{n} is {tuple(right.shape)}")
            else:
                group = first + (n not in stacks if what == "grads" else ".self_attn" in n)
            columns = {arm: far(g[what][n], right, each=stacks.get(n, 0)) for arm, g in got.items()}
            table.setdefault(red.GROUPS[group], {})[n] = {"size": columns["A"][0], **{arm: d for arm, (_, d) in columns.items()}}
    doc = {"batches": [{"rows": len(b), "positions": positions(b), "padding": padding(b)} for b in batches], "tokens": X.tokens({"tape": replay.tape}), "table": table, "counts": counts, "layer_passes": len(replay.calls) // 2,
           "planted": {"expert": {"at": f"{expert_at}[{expert}]", "reads": far(bad[expert_at], exact["grads"][expert_at], each=stacks[expert_at])[1][expert]}, "attention": {"at": attention_at, "reads": far(bad[attention_at], exact["grads"][attention_at])[1]}},
           **{f"{x.lower()}_unlike_{y.lower()}": sum(not alike(got[x]["grads"][n], got[y]["grads"][n]) for n in stacks) for x, y in ("EA", "CB")}, "switched_off": m.off, **m.about()}
    write(doc, out / "dnm-gradients.json")
    print(f"GRADIENTS {'; '.join(red.unread(doc)) or 'READ'}", flush=True)
    del replay, got, exact, bad
    losses(m, rows, out, until)


# -- the experts' adapters over several pairs (Amendment 3) --------------------------------------------------------------------------------------------------------------
def unread_pairs(batches):
    """Pairs of full micro-batches that no box has read a gradient on: not the gradients' own, and not those of the third box, which took the next ones in order."""
    own = two(batches)
    rest = [b for b in batches if all(b is not x for x in own) and positions(b) > red.SETTINGS["micro_tokens"] * 3 // 4][red.USED:]
    W.require(len(rest) >= 2 * red.NEW, f"{len(rest)} micro-batches are left that nobody has read, {2 * red.NEW} are needed")
    return [rest[2 * i:2 * i + 2] for i in range(red.NEW)]


def pairs(rows, out, until=float("inf")):
    some = unread_pairs(T.micro_batches(shuffled(rows), red.SETTINGS["micro_tokens"]))
    m = Model(seeded=True)
    stacks = {n: len(p) for n, p in m.named if ".mlp.experts." in n}
    counts = {arm: {} for arm in red.PAIRED}

    def ran(replay, arm):
        got = replay.run(arm, keep=False)
        counts[arm] = {k: counts[arm].get(k, 0) + v for k, v in got["counts"].items()}
        return {n: got["grads"][n] for n in stacks}
    replays = [Replay(m, p, only="mlp.experts") for p in some]
    tokens = [X.tokens({"tape": r.tape}) for r in replays]
    print("the pairs are taped, now the arms", flush=True)
    arms = [{arm: ran(r, arm) for arm in red.PAIRED} for r in replays]
    layer = len(m.model.model.layers) // 2
    expert = usual_expert([sum(n) if all(n) else 0 for n in zip(*(t[str(layer)] for t in tokens), strict=True)])
    strong = next(n for n in stacks if f".layers.{layer}." in n and n.endswith("gate_up_lora_B"))
    at, by = strong.replace("lora_B", "lora_A"), dict(m.named)
    with too_strong(by[strong].data[expert]):
        bad = [r.run("B", keep=False, within=f"{layer}.mlp.experts")["grads"][at][expert].clone() for r in replays]
    print("the arms are read, now the plain loop in fp32", flush=True)
    doc = {"pairs": [], "added": {}, "planted": {"at": f"{at}[{expert}]", "reads": []}, "counts": counts, "layer_passes": sum(len(r.calls) for r in replays), "ended": "all are done", **m.about()}
    added, longest = {}, 0.0
    replays[0].plain()
    for i, p in enumerate(some):
        began = time.time()
        if began + 1.5 * longest > until:
            doc["ended"] = "the deadline"
            break
        got = {"fp32": replays[i].run("A", fp32=True, keep=False)["grads"], **arms[i]}
        table = {}
        for n, each in stacks.items():
            columns = {arm: far(got[arm][n], got["fp32"][n], each) for arm in red.PAIRED}
            table[n] = {"size": columns["A"][0], **{arm: d for arm, (_, d) in columns.items()}}
            for who, of in got.items():
                if of[n] is not None:
                    added[who, n] = added[who, n] + of[n].float() if (who, n) in added else of[n].float().clone()
        doc["pairs"].append({"batches": [{"rows": len(b), "positions": positions(b), "padding": padding(b)} for b in p], "tokens": tokens[i], "table": table})
        doc["planted"]["reads"].append(far(bad[i], got["fp32"][at][expert])[1])
        replays[i] = arms[i] = got = None                  # some GB each
        write(doc, out / "dnm-pairs.json", None)           # after every pair, so that what comes later can't take it away
        longest = max(longest, time.time() - began)
    for n, each in stacks.items():
        columns = {arm: far(added.get((arm, n)), added.get(("fp32", n)), each) for arm in red.PAIRED}
        doc["added"][n] = {"size": columns["A"][0], **{arm: d for arm, (_, d) in columns.items()}}
    write(doc, out / "dnm-pairs.json", None)
    print(f"PAIRS {len(doc['pairs'])}, {doc['ended']}: {'; '.join(red.pairs_unread(doc)) or 'READ'}", flush=True)


# -- the times ----------------------------------------------------------------------------------------------------------------------------------------------------
def host():
    """(the host's busy ticks, this process's, now). The first line of /proc/stat is the whole machine's, also in a container."""
    with open("/proc/stat") as f:
        user, nice, system, _, _, irq, soft, stolen = map(int, f.readline().split()[1:9])
    with open("/proc/self/stat") as f:
        own = f.read().rsplit(")", 1)[1].split()
    return user + nice + system + irq + soft + stolen, int(own[11]) + int(own[12]), time.perf_counter()


def foreign(before, now):
    """Cores that others kept busy in between."""
    return round(((now[0] - before[0]) - (now[1] - before[1])) / os.sysconf("SC_CLK_TCK") / (now[2] - before[2]), 2)


class Clock:
    def __init__(self, m, rows, out, until):
        self.m, self.out, self.until, self.longest, self.accum = m, out, until, 0.0, red.SETTINGS["accum"]
        batches, full, self.blocks = updates(rows)
        self.rows, middle = rows, sum(map(positions, batches)) / len(batches)
        self.usual = sorted(full, key=lambda u: abs(sum(map(positions, u)) / self.accum - middle))[:2]       # for the profiles
        self.optimizer = torch.optim.AdamW(m.trained, lr=0.0, weight_decay=T.R["weight_decay"])
        for name in red.ARMS:                              # a new length is priced inside the step, so all are priced before a clock runs
            m.arm(name)
            for b in batches:
                for first in (True, False):
                    m.choose[name](positions(b), width(b), first)
        self.doc = {"warm": [], "cycles": [], "sizes": {}, "profiles": {}, "ended": None, "positions": [[positions(b) for u in block for b in u] for block in self.blocks], "padding": [[padding(b) for u in block for b in u] for block in self.blocks]}

    def save(self):
        write(self.doc, self.out / "dnm-times.json")

    def update(self, part):
        """The training script's loop, one update of it: (loss, layers kept in each micro-batch)."""
        total, kept = 0.0, []
        for batch in part:
            loss = self.m.loss(batch, len(part))
            loss.backward()
            total += loss.item()
            kept.append((self.m.model._e4b_kept_layers.last or (0, None))[1])
        torch.nn.utils.clip_grad_norm_(self.m.trained, 1.0)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return total, kept

    def turn(self, name, block):
        self.m.arm(name)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        out, then, again = {"ms": [], "foreign": [], "loss": [], "kept": []}, self.m.counts(), torch.cuda.memory_stats().get("num_alloc_retries", 0)
        for part in block:
            before, t = host(), time.perf_counter()
            loss, kept = self.update(part)
            out["ms"].append(round((time.perf_counter() - t) * 1e3, 2))
            out["foreign"].append(foreign(before, host()))
            out["loss"].append(loss)
            out["kept"] += kept
        return {**out, "counts": self.m.counts(then), "peak": torch.cuda.max_memory_allocated(), "alloc_retries": torch.cuda.memory_stats().get("num_alloc_retries", 0) - again}

    def cycle(self, number):
        block, order = red.order_of(number)
        began = time.time()
        arms = {name: self.turn(name, self.blocks[block]) for name in order}
        self.longest = max(self.longest, time.time() - began)
        return {"number": number, "block": block, "span": [began, time.time()], "arms": arms}

    def shorter(self, size):
        """What the length rule does on the micro-batches nearest to ``size`` positions: A and B by turns, forward and backward alone."""
        some = sorted(T.micro_batches(shuffled(self.rows), size), key=lambda b: abs(positions(b) - size))[:red.EACH_SIZE]
        a, b = red.SHORT
        ms, counts = {a: [], b: []}, {}
        for i in range(-1, red.PAIRS):                     # the first pair is not counted
            for name in ((a, b), (b, a))[i % 2]:
                self.m.arm(name)
                gc.collect()                               # as before a long turn. On two boxes one turn of eight was 40 ms a micro-batch slower than the others
                torch.cuda.synchronize()
                then, t = self.m.counts(), time.perf_counter()
                for x in some:
                    self.m.loss(x, 1).backward()
                    self.m.model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                if i >= 0:
                    ms[name].append((time.perf_counter() - t) * 1e3 / len(some))
                    counts[name] = self.m.counts(then)
        return {"positions": [positions(x) for x in some], "padding": [padding(x) for x in some], "a_ms": sum(ms[a]) / len(ms[a]), "saved": [round(x - y, 3) for x, y in zip(ms[a], ms[b], strict=True)], "counts": counts}

    def profile(self, name):
        from torch.profiler import ProfilerActivity, profile
        self.m.arm(name)
        self.update(self.usual[0])
        t = time.perf_counter()
        with profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])) as prof:
            for part in self.usual:
                self.update(part)
        n = len(self.usual) * self.accum
        said = sys.modules["tc1_arm"].summarize_profile(prof, time.perf_counter() - t, n, str(self.out / f"dnm-profile-{name}.json"))
        top = json.loads((self.out / f"dnm-profile-{name}.json").read_text(encoding="utf-8"))["top_device"]
        return {"card_ms": round(said["device_ms"] / n, 1), "wall_ms": said["wall_ms_per_step"], "launches": said["launches_per_step"], "places": round(sum(positions(b) for u in self.usual for b in u) / n),
                "kernels": [{"name": r["name"], "ms": round(r["self_device_ms"] / n, 3), "count": round(r["count"] / n, 1)} for r in top]}

    def all(self):
        for i in range(red.WARM):
            self.doc["warm"].append(self.cycle(i))
        self.save()
        if red.noisy_from_the_start(self.doc["warm"]):
            self.doc["ended"] = "a busy host"
        while self.doc["ended"] is None:
            number = red.next_cycle(self.doc["cycles"])
            if number is None:
                self.doc["ended"] = "the plan's cycles are done"
            elif time.time() + 1.2 * self.longest > self.until - AFTER_S:
                self.doc["ended"] = "the deadline"
            else:
                self.doc["cycles"].append(self.cycle(number))
            self.save()
        if self.doc["ended"] != "a busy host":
            for into, names, run in (("sizes", red.SIZES, self.shorter), ("profiles", red.ARMS, self.profile)):          # the profiles last: a profiler may leave something of itself behind
                for name in names:
                    try:
                        W.require(time.time() + 60 < self.until, "no time was left for it")
                        self.doc[into][str(name)] = run(name)
                    except Exception as e:                 # the times stand without it, and the reading says what is missing
                        self.doc[into][str(name)] = {"failed": told(e)}
                        self.m.model.zero_grad(set_to_none=True)
                    self.save()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("gradients", "pairs", "times"))
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--training-rows", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--until", type=float, required=True)
    o = ap.parse_args(argv)
    rows = T.read(o.rows)
    if o.what == "gradients":
        gradients(rows, o.out, o.until)
        return 0
    if o.what == "pairs":
        pairs(rows, o.out, o.until)
        return 0
    clock = Clock(Model(), rows, o.out, o.until)
    clock.doc.update(training_positions=[positions(b) for b in T.micro_batches(shuffled(T.read(o.training_rows)), red.SETTINGS["micro_tokens"])], **clock.m.about())
    clock.all()
    print(f"TIMES {len(clock.doc['cycles'])} cycles, {len(red.counted(clock.doc['cycles']))} count: {clock.doc['ended']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
