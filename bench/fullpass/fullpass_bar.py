# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""How far e4b's fast path is from its own plain loop when nothing is wrong, and what four planted faults read (FULLPASS-PREREG.md, *Amendment 1*).

    fullpass_bar.py other   --rows FILE --out FOLDER        the full pass's own check, on the rows of step 189 instead of step 1
    fullpass_bar.py planted --rows FILE --out FOLDER        the same check on its own rows, with four faults planted
    fullpass_bar.py read FOLDER [--out FOLDER]              writes bar.json and BAR.md

The first clean reading is the full pass's own command, unchanged. This is a calibration: no speed, no quality and no comparison comes from it.
"""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.fullpass import fullpass_train as T  # noqa: E402

PINS = Path(__file__).with_name("fullpass_bar_pins.json")
OTHER_STEP = 189                                           # the middle one of 375
FACTOR, STEP = 1.5, 0.001                                  # a bar is FACTOR times the largest clean distance of its kind, rounded up to STEP
LEAST = {**dict.fromkeys(T.BARS, 0.03), "sums": 0.005}
MOST = {**dict.fromkeys(T.BARS, 0.05), "sums": 0.01}
LAYERS = {"experts": 9, "attention": 19, "norms": 29, "sums": 39}
SIZES = {"experts": 0.10, "attention": 0.10, "norms": 0.10, "sums": 0.02}
CLEAR = 1.5                                                # times its bar: what a planted fault has to read


# ---- the planted faults ------------------------------------------------------------------------------------------------------
def on_hidden(how, args, kwargs):
    """``how`` on a module's hidden states and on nothing else."""
    if "hidden_states" in kwargs:
        return args, {**kwargs, "hidden_states": how(kwargs["hidden_states"])}
    return (how(args[0]), *args[1:]), kwargs


def plant(torch, model, adapters):
    """Four faults, each in another kind of module and in another layer. Returns the places where the check has to name them, and what takes them out."""
    layer, more = {k: model.model.layers[i] for k, i in LAYERS.items()}, {k: 1 + v for k, v in SIZES.items()}

    class PassesMoreDown(torch.autograd.Function):
        """The value as it is. Its gradient is a tenth too large."""
        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return g * more["attention"]

    def in_place_of(module, forward):
        was = vars(module).get("forward")
        module.forward = forward
        return (lambda: delattr(module, "forward")) if was is None else (lambda: setattr(module, "forward", was))
    stack, param = next((n, p) for n, p in adapters if f"layers.{LAYERS['experts']}.mlp.experts." in n and p.dim() > 2)
    at = {"experts": {"gradient": [f"{stack}[unread]"]}, "attention": {"passed_down": [f"{LAYERS['attention']}.self_attn"]},
          "norms": {w: [f"{LAYERS['norms']}.post_attention_layernorm"] for w in ("output", "passed_down")},
          "sums": {"joint": [f"what the modules below gave back, against the input of {LAYERS['sums']}.self_attn",
                             f"what the modules above passed down, against the gradient given to {LAYERS['sums']}.input_layernorm"]}}
    chosen = []

    def one_expert(g):
        """The expert whose gradient is the middle one in size when this first runs, of those that have one."""
        if not chosen:
            size = g.flatten(1).norm(dim=1)
            some = size.nonzero().flatten()
            if len(some):
                chosen.append(int(some[size[some].argsort()[len(some) // 2]]))
                at["experts"]["gradient"] = [f"{stack}[{chosen[0]}]"]
        g = g.clone()
        g[chosen] *= more["experts"]
        return g
    attention, norm, summed = layer["attention"].self_attn, layer["norms"].post_attention_layernorm, layer["sums"].self_attn
    attend, normed = attention.forward, norm.forward

    def attention_forward(*args, **kwargs):
        args, kwargs = on_hidden(PassesMoreDown.apply, args, kwargs)
        return attend(*args, **kwargs)
    out = [param.register_hook(one_expert).remove, in_place_of(attention, attention_forward), in_place_of(norm, lambda *args, **kwargs: normed(*args, **kwargs) * more["norms"]),
           summed.register_forward_pre_hook(lambda module, args, kwargs: on_hidden(lambda x: x * more["sums"], args, kwargs), with_kwargs=True).remove]
    return at, out


def planted(check, plain=None):
    """``check`` with the faults in the fast path alone: they go in after the three steps, and out before anything runs in the plain loop."""
    at, out = {}, []

    def loop(A, a, model, rows, x, watch):
        import grad_gate
        got = T.LOOPS["e4b"](A, a, model, rows, x, watch)
        places, out[:] = plant(A.torch, model, grad_gate.installed_adapters(model))
        at.update(places)
        return got

    def to_plain(model):
        for take_out in out:
            take_out()
        if plain:
            return plain(model)
        from experts4bit_qlora import disable_fast_train
        return disable_fast_train(model)
    check(loop=loop, plain=to_plain)
    return at


# ---- the reading ---------------------------------------------------------------------------------------------------------------
def reading_why(R, first, record):
    """Why one process's receipts are no reading of the check. A distance is no reason, however large it is."""
    if not first or not isinstance(record, dict):
        return ["no receipts" if not first else f"the gate left no record. The check says: {'; '.join(first.get('wrong') or ['nothing'])}"]
    held, gate = R.P._as_dict(first.get("against_plain")), R.grad_gate
    says, why = gate.verdict(record)
    if says not in ("PASS", "DIFFER"):
        return why
    far = [f"against the plain loop: {w}" for w in held.get("too_far") or []]
    why = [w for w in first.get("wrong") or [] if w not in far]
    if first.get("holds") is not (first.get("wrong") == []) or first.get("framework") != "e4b" or first.get("steps") != T.GRADIENT_STEPS:
        why.append("it is not e4b's look at three steps, or its verdict is not its own")
    if {k: R.P._as_dict(record["tolerance"]).get(k) for k in T.GATE} != T.GATE or record["control"] is None or record["expected"] != R.GATED_TENSORS:
        why.append("another bound, no second reading of the plain loop, or not every adapter")
    if record["commits"] != {side: {k: R.P.SOURCE[k][1] for k in T.GATED} for side in ("reference", "arm")}:
        why.append("other commits than the pinned ones")
    if not record.get("slices") or (held.get("worst_gradient"), held.get("slices")) != (record.get("worst"), record["slices"]):
        why.append("its receipt and the gate's own record are not of the same reading")
    why += R.shown_why(held, {k: v for k, v in R.WHOLE.items() if k not in ("verdict", "why")})
    return why + [f"{R.KINDS[k]}: a distance is unread" for k in T.BARS if R.largest(held, k) is None]


def bar_of(kind, clean):
    """The rule. None: the check can't be used for this kind."""
    bar = max(LEAST[kind], math.ceil(round(clean * FACTOR / STEP, 6)) * STEP)
    return round(bar, 3) if bar <= MOST[kind] + 1e-9 else None


def seen(R, held, at, bars):
    """Each planted fault: what it read at its own place, and whether that is clear of the bar. Then everything else that is beyond a bar."""
    found, rest = {}, []
    for kind, whats in R.COMPARED.items():
        for what in whats:
            rows, places = held["furthest"][kind][what], at.get(kind, {}).get(what, [])
            for place in places:
                gap = next((r["relative"] for r in rows if r["name"] == place), None)
                found.setdefault(kind, []).append({"place": place, "what": what, "reads": gap, "clear": bars[kind] is not None and gap is not None and gap >= CLEAR * bars[kind]})
            if bars[kind] is not None:
                rest += [f"{r['name']} ({what.replace('_', ' ')}) {r['relative']:.4f}" for r in rows if r["name"] not in places and not r["relative"] <= bars[kind]]
    return found, rest


def read(d):
    from bench.fullpass import fullpass_read as R
    R.P.repin(PINS)
    facts, why = R.box_why(d)
    got = {name: (R.P._as_dict(R._json(d, f"{at}gradients-e4b")), R._json(d, f"{at}grad_gate-e4b")) for name, at in (("step 1", ""), (f"step {OTHER_STEP}", "other/"), ("planted", "planted/"))}
    for name, (first, record) in got.items():
        why += [f"{name}: {w}" for w in reading_why(R, first, record)]
    out = {"verdict": "NOT_READ", "why": why, "box": facts, "clean": None, "bars": None, "planted": None, "also_beyond": None}
    at = R._json(d, "planted/planted")
    if not why:
        one, other, faulty = (record for _, record in got.values())
        if len({first["start_sha_as_bf16"] for first, _ in got.values()}) != 1 or not one["adapters_sha256"] == other["adapters_sha256"] == faulty["adapters_sha256"]:
            why.append("the three did not start from the same values")
        if not one["batch_sha256"] == faulty["batch_sha256"] != other["batch_sha256"]:
            why.append("the rows are not step 1's twice and another step's once")
        if not isinstance(at, dict) or set(at) != set(SIZES):
            why.append("where the faults were planted is unread")
    if not why:
        held = {name: first["against_plain"] for name, (first, _) in got.items()}
        clean = {k: {name: R.largest(held[name], k) for name in list(held)[:2]} for k in T.BARS}
        bars = {k: bar_of(k, max(v.values())) for k, v in clean.items()}
        found, rest = seen(R, held["planted"], at, bars)
        out.update(clean=clean, bars=bars, planted=found, also_beyond=rest)
        blind = [f"{R.KINDS[k]}: {x['place']} read {x['reads']}" for k, places in found.items() if bars[k] is not None for x in places if not x["clear"]]
        out["verdict"], out["why"] = ("CANNOT_TELL", [*blind, *rest]) if blind or rest else ("READ", [])
    out["text"] = report(R, out)
    return out


def report(R, got):
    lines = ["# The distance of e4b's fast path from its plain loop, on one card", "", f"**{got['verdict']}**" + (": " + "; ".join(got["why"]) if got["why"] else ""), "",
             "A calibration of the full pass's gradient check. It says nothing about speed, quality or another library.", ""]
    if got["clean"]:
        names = list(next(iter(got["clean"].values())))
        lines += [f"| kind of module | clean, {names[0]} | clean, {names[1]} | bar | planted fault: size and reading |", "|---|---:|---:|---:|---|"]
        for k, v in got["clean"].items():
            read_at = ", ".join("not found" if x["reads"] is None else f"{x['reads']:.4f}" for x in got["planted"].get(k, []))
            lines.append(f"| {R.KINDS[k]} | {v[names[0]]:.4f} | {v[names[1]]:.4f} | {'none: not usable here' if got['bars'][k] is None else got['bars'][k]} | {f'{SIZES[k]}: {read_at}' if read_at else 'none planted'} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("other", "planted", "read"))
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--rows")
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    if o.what == "read":
        got, out = read(o.folder), Path(o.out or o.folder)
        (out / "bar.json").write_text(json.dumps({k: v for k, v in got.items() if k != "text"}, indent=1) + "\n")
        (out / "BAR.md").write_text(got["text"] + "\n")
        print(f"FULLPASS_BAR {got['verdict']}" + (": " + "; ".join(got["why"]) if got["why"] else "") + (f" {json.dumps(got['bars'])}" if got["bars"] else ""))
        return 0
    if o.what == "other":
        return 0 if T.look("e4b", o.rows, o.out, step=OTHER_STEP) else 1
    at = planted(lambda **how: T.look("e4b", o.rows, o.out, **how))
    (Path(o.out) / "planted.json").write_text(json.dumps(at, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
