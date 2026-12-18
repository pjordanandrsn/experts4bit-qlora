# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RLG's reducer (bench/rlg/RLG-PREREG.md and its Amendment 4, #2211): rlg-proc/1 receipts -> P1 .. P6 and what they
license.

Pure JSON in, JSON out: the standard library only (no torch, no numpy), so it runs anywhere and is tested on synthetic
receipts (tests/test_rlg_reduce.py) before a real one exists. The distances themselves are computed on the box, in fp64,
by bench/rlg/rlg_measure.py; this file applies the registered rule to them. Verdict words: HELD, FALSIFIED, UNTESTED,
VOID; a description reads REPORTED (or VOID, or UNTESTED when the processes it describes did not run).

    python bench/rlg/rlg_reduce.py <run dir>            # reads <run dir>/receipts/*.json, writes <run dir>/rlg_verdict.json
    python bench/rlg/rlg_reduce.py <run dir> --next     # one line for the box script: RLG_NEXT swaps=0|1 knobs=0|1

FAMILY (Amendment 4). A run directory holding rlg_family.env (staged by the manifest, copied back by the driver) is read as
that family's run: its layer, expert and top-k counts, its revision and router (rlg_family.py, beside this file), and its
statistic counts (1 + 7 N end to end and 7 N in the replay, for N layers). Every receipt must carry the staged family's block.
A file the table refuses VOIDs every prediction. Without the file the run is the registration's, read exactly as before.

THE RULE (P1). For every gated statistic s, with d(X, Y) = ||X - Y|| / ||R1|| in fp64:
    e = d(C1, R1)            the envelope: arm C, the same lock, the experts in fp32
    pass  iff  d(F, R1) <= ENVELOPE_K * e
    VOID for s when ||R1|| = 0 (a comparison of zeros is never agreement) or e = 0 (an empty envelope)
    rho = d(F, C1) / e, reported. By the triangle inequality d(F, R1) <= d(F, C1) + e, so every failure has rho > 1: a
    candidate no further from C than R is cannot fail. A failure reads FALSIFIED whatever rho is (RLG-PREREG.md, "rho").
"""
import json
import math
import re
import sys
from pathlib import Path

N_LAYERS, N_EXPERTS, TOP_K = 48, 128, 8
BATCH, SEQ = 2, 256
ENVELOPE_K = 2
DS_SHA256 = "5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb"   # tp4_alpaca.py's ds_alpaca.json
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
ARMS = ("R", "C", "F", "FS")
ARM_DTYPE = {"R": "torch.bfloat16", "C": "torch.float32", "F": "torch.bfloat16", "FS": "torch.bfloat16"}
KNOBS = {"ROPE": "E4B_FUSED_ROPE", "RMSNORM": "E4B_FUSED_RMSNORM", "QKV": "E4B_TRAIN_FUSE_QKV",
         "CHUNKED": "E4B_CHUNKED_LM_LOSS"}
FIXED_ENV = {"E4B_TRAIN_DETERMINISTIC": "1", "E4B_ABSMAX_DQ": "0"}
CUBLAS = (":4096:8", ":16:8")
UNSET_ENV = ("E4B_REFERENCE_EXPERT_ORDER", "E4B_CKPT_OFFLOAD", "E4B_MOE_KEEP_LAYERS", "E4B_GROUPING", "E4B_COMBINE_CHUNK")
LORA_NAMES = ("gate_up_lora_A", "gate_up_lora_B", "down_lora_A", "down_lora_B")
LAYER_STATS = ("moe_out", "moe_in_grad", "w_grad") + LORA_NAMES
GLOBAL_STATS = ("loss", "emb_grad")                  # recorded; the loss is reported beside the gate, not gated:
GATED_GLOBAL = ("emb_grad",)                         # a ratio of two scalars has no concentration (RLG-PREREG.md, "the loss")
REPLAY_STATS = ("out", "h_grad", "w_grad") + LORA_NAMES
LOCK_FILE = "lock_R0.pt"
SAVES = {("R", "A", 1): ["rec_R1.pt"], ("C", "A", 1): ["rec_C1.pt", "small_C1.pt", "rep_C1.pt"],
         ("F", "A", 1): ["small_F1.pt"], ("R", "B", 1): ["rec_RB.pt"], ("C", "B", 1): ["rec_CB.pt"]}
MAIN = [("step", "R", "A", 1, None), ("step", "C", "A", 1, None), ("step", "F", "A", 1, None),
        ("step", "R", "A", 2, None), ("step", "C", "A", 2, None), ("step", "F", "A", 2, None),
        ("step", "R", "B", 1, None), ("step", "C", "B", 1, None), ("step", "F", "B", 1, None),
        ("step", "FS", "A", 1, None)]
HASHED = ("moe_out", "moe_in", "moe_in_grad", "moe_out_grad", "w_grad") + LORA_NAMES
SHARED_EXTRA = ("experts_out", "experts_in_grad", "experts_out_grad")   # Amendment 4: a block with a shared expert
FAMILY_FILE = "rlg_family.env"


def _family_module():
    """rlg_family.py, beside this file (the standard library only)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("rlg_family", Path(__file__).resolve().parent / "rlg_family.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Spec:
    """What a run is read against: the registration's Qwen3-30B-A3B (``family`` None), or a family of Amendment 4."""

    def __init__(self, family=None):
        self.family = family
        if family is None:
            self.n_layers, self.n_experts, self.top_k, self.revision = N_LAYERS, N_EXPERTS, TOP_K, QWEN_REV
            self.model, self.norm_topk_prob, self.shared, self.weights_dtype = "Qwen/Qwen3-30B-A3B", True, False, None
            self.block, self.unrouted_evidence = None, True
            return
        fam = _family_module()
        row = fam.FAMILIES[family]
        self.n_layers, self.n_experts, self.top_k, self.revision = row["layers"], row["experts"], row["top_k"], row["revision"]
        self.model, self.norm_topk_prob, self.shared = row["model"], row["norm_topk_prob"], row["shared_expert"]
        self.weights_dtype, self.block = row["weights_dtype"], fam.expected_block(family)
        self.unrouted_evidence = row["unrouted_evidence"]

    @property
    def hashed(self):
        return HASHED + (SHARED_EXTRA if self.shared else ())


DEFAULT = Spec()


def tag(key):
    """A process key as the box script names its receipt: capture_R0, step_F_A_1, step_FS_A_1_offROPE, swaps_C."""
    if key[0] == "capture":
        return "capture_R0"
    if key[0] == "swaps":
        return f"swaps_{key[1]}"
    _s, arm, variant, draw, knob = key
    return f"step_{arm}_{variant}_{draw}" + (f"_off{knob}" if knob else "")


def key_of(rec):
    stage = rec.get("stage")
    if stage == "capture":
        return ("capture",)
    if stage == "swaps":
        return ("swaps", rec.get("arm"))
    return ("step", rec.get("arm"), rec.get("variant"), rec.get("draw"), rec.get("knob_off"))


# --------------------------------------------------------------------------- #
# the rule
# --------------------------------------------------------------------------- #

def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def judge(f, c):
    """One statistic: ``f`` is the candidate's distance record (d_R, d_C, ref_norm), ``c`` arm C's (its d_R is the
    envelope). Returns {"verdict": "pass"|"fail"|"void", "why", "d", "e", "rho"}."""
    f, c = f or {}, c or {}
    out = {"d": f.get("d_R"), "e": c.get("d_R"), "rho": None}
    if f.get("missing") or c.get("missing"):
        return dict(out, verdict="void", why="a tensor is missing")
    if not _num(f.get("ref_norm")) or not _num(c.get("ref_norm")) or f["ref_norm"] <= 0 or c["ref_norm"] <= 0:
        return dict(out, verdict="void", why="the reference's norm is zero: a comparison of zeros is never agreement")
    if not _num(out["d"]) or not _num(out["e"]):
        return dict(out, verdict="void", why="a distance is not a finite number")
    if out["e"] == 0:
        return dict(out, verdict="void", why="the envelope is empty: arm C equals the reference here")
    if _num(f.get("d_C")):
        out["rho"] = f["d_C"] / out["e"]
    ok = out["d"] <= ENVELOPE_K * out["e"]
    return dict(out, verdict="pass" if ok else "fail", why=None if ok else f"d {out['d']:.3e} > {ENVELOPE_K} x e {out['e']:.3e}")


def gate_e2e(f_stats, c_stats):
    """Clause (a): dL/d(embeddings), and per layer the MoE output, dL/d(MoE input), dL/d(weights) and the four
    adapter-gradient groups. Rows {"where", "stat", ...judge}. The loss is not among them (``loss_reported``)."""
    rows = [dict(judge(f_stats.get(s), c_stats.get(s)), where="model", stat=s) for s in GATED_GLOBAL]
    f_layers = f_stats.get("layers") or []
    for la, cl in enumerate(c_stats.get("layers") or []):
        fl = f_layers[la] if la < len(f_layers) else {}
        rows += [dict(judge(fl.get(s), cl.get(s)), where=la, stat=s) for s in LAYER_STATS]
    return rows


def loss_reported(f_stats, c_stats):
    """The loss against the same rule, REPORTED and never gated: d, e, d / e and rho, the verdict word ``reported``. The loss
    is one number, and the ratio of two scalar rounding errors does not concentrate the way a tensor's norm does: Stage 0's
    correct code reads 0.86 to 30 times the envelope on it across adapter draws (RLG-PREREG.md, "the loss")."""
    row = dict(judge(f_stats.get("loss"), c_stats.get("loss")), where="model", stat="loss")
    row["ratio"] = (row["d"] / row["e"]) if row["verdict"] in ("pass", "fail") else None
    row["verdict"] = "reported" if row["verdict"] in ("pass", "fail") else row["verdict"]
    return row


def gate_site(f_stats, c_stats, layer):
    """A single-site swap, judged on its own layer's seven statistics: F at that layer alone against C at that layer alone.
    The statistics of the other layers carry the site's perturbation only as propagated rounding, whose envelope can sit
    near zero, so they are reported and not judged."""
    fl = (f_stats.get("layers") or [])[layer] if layer < len(f_stats.get("layers") or []) else {}
    cl = (c_stats.get("layers") or [])[layer] if layer < len(c_stats.get("layers") or []) else {}
    return [dict(judge(fl.get(s), cl.get(s)), where=layer, stat=s) for s in LAYER_STATS]


def gate_replay(f_rep, c_rep):
    """Clause (b): each layer's local replay (its experts alone on R0's input, indices and weights, R1's upstream gradient)
    against the reference's values there, with arm C's replay as the envelope."""
    rows = []
    for la in range(len(c_rep or [])):
        fl = f_rep[la] if f_rep and la < len(f_rep) else {}
        rows += [dict(judge(fl.get(s), c_rep[la].get(s)), where=la, stat=s) for s in REPLAY_STATS]
    return rows


# --------------------------------------------------------------------------- #
# binding
# --------------------------------------------------------------------------- #

def evidence_problems(ev, arm, mode="locked", n_layers=N_LAYERS, site=None, spec=None):
    """What one step's evidence says against itself. ``arm`` is the arm at every layer, or at ``site`` only (a swap: arm R
    elsewhere). Returns (problems, F's unrouted failures by layer). ``spec``: a family's (Amendment 4), whose layer count
    replaces ``n_layers`` and whose routing weights' dtype and shared-expert captures are checked too."""
    if spec is not None and spec.family is not None:
        n_layers = spec.n_layers
    why, unrouted_fail = [], []
    layers = ev.get("layers") or []
    if len(layers) != n_layers:
        return [f"evidence for {len(layers)} layers, not {n_layers}"], []
    if ev.get("emb_fires") != 1 or ev.get("emb_requires_grad") is not True:
        why.append(f"dL/d(embeddings) captured {ev.get('emb_fires')} times")
    for la, e in enumerate(layers):
        a = arm if site is None or site == la else "R"
        fused = a in ("F", "FS")
        calls, done = e.get("experts_calls") or 0, e.get("experts_done") or 0
        if (e.get("router_calls") or 0) < 1 or calls < 1 or done < 1:
            why.append(f"L{la}: the router ran {e.get('router_calls')} times, the experts {calls} ({done} to the end)")
            continue
        if e.get("router_logits_dtype") != "torch.bfloat16":
            why.append(f"L{la}: router logits are {e.get('router_logits_dtype')}, not bf16")
        if e.get("forced_seen") != calls:
            why.append(f"L{la}: the experts were handed other bytes than the lock's in {calls - (e.get('forced_seen') or 0)} "
                       f"of {calls} calls")
        if e.get("rows_ok") != done:                 # counted over the calls that ran to the end
            why.append(f"L{la}: rows per expert are not bincount(the forced indices) in {done - (e.get('rows_ok') or 0)} "
                       f"of {done} calls")
        if fused:
            if e.get("project_calls") or e.get("kernel_calls") != 2 * done:
                why.append(f"L{la}: the fused path ran {e.get('kernel_calls')} kernel calls for {done} experts calls and "
                           f"{sum((e.get('project_calls') or {}).values())} reference projections")
        else:
            want = f"{ARM_DTYPE[a]}|{ARM_DTYPE[a]}"
            if e.get("kernel_calls") or set(e.get("project_calls") or {}) != {want}:
                why.append(f"L{la}: projections {e.get('project_calls')} and {e.get('kernel_calls')} kernel calls, not "
                           f"arm {a}'s {want} only")
        fires = e.get("fires") or {}
        want_fires = dict({n: 1 for n in LORA_NAMES}, **{"in": 1, "out": 1})
        if mode == "locked":
            want_fires["w"] = 1
        bad = {k: fires.get(k) for k, v in want_fires.items() if fires.get(k) != v}
        if bad:
            why.append(f"L{la}: leaf or capture gradients arrived {bad} times, not once each")
        if not fused and not (e.get("router_recompute_equal") and e.get("out_recompute_equal")):
            why.append(f"L{la}: the checkpoint's recompute differs from the forward")
        if spec is not None and spec.family is not None:
            why += _family_layer_problems(e, la, fused, spec)
        if e.get("unrouted_nonzero"):
            if fused:
                unrouted_fail.append(la)
            else:
                why.append(f"L{la}: {e['unrouted_nonzero']} adapter slices of unrouted experts have a gradient")
    return why, unrouted_fail


def _family_layer_problems(e, la, fused, spec):
    """Amendment 4: the weights the experts were handed carry the family's stock dtype in every call (Variant A's leaf, R0's
    router, Variant B's arithmetic); with a shared expert, the routed experts' own output gradient and input gradient
    arrived once each, and the reference's recompute of their output equals the forward."""
    why = []
    if e.get("weights_dtypes") != [spec.weights_dtype]:
        why.append(f"L{la}: the experts were handed weights in {e.get('weights_dtypes')}, not {spec.weights_dtype}")
    if spec.shared:
        fires = e.get("fires") or {}
        if (fires.get("xin"), fires.get("xout")) != (1, 1):
            why.append(f"L{la}: the routed experts' gradients arrived {fires.get('xin')} and {fires.get('xout')} times, "
                       "not once each")
        if not fused and e.get("experts_out_recompute_equal") is not True:
            why.append(f"L{la}: the checkpoint's recompute of the routed experts' output differs from the forward")
    return why


def _env_problems(rec):
    env, why = rec.get("env") or {}, []
    arm, knob = rec.get("arm"), rec.get("knob_off")
    if rec.get("stage") == "swaps":
        arm = "F" if arm == "F" else "R"
    for k, v in FIXED_ENV.items():
        if env.get(k) != v:
            why.append(f"{k} is {env.get(k)!r}, not {v!r}")
    if env.get("CUBLAS_WORKSPACE_CONFIG") not in CUBLAS:
        why.append(f"CUBLAS_WORKSPACE_CONFIG is {env.get('CUBLAS_WORKSPACE_CONFIG')!r}")
    if env.get("E4B_TRAIN_DET_GATHER_after") != "1":
        why.append("the deterministic token gather was not on")
    for k in UNSET_ENV:
        if env.get(k) not in (None, ""):
            why.append(f"{k} is set")
    for short, k in KNOBS.items():
        want = "0" if arm == "F" or (arm == "FS" and knob == short) else None
        if env.get(k) != want:
            why.append(f"{k} is {env.get(k)!r} in arm {arm}, not {want!r}")
    if (env.get("allow_tf32"), env.get("float32_matmul_precision")) != (False, "highest") or (
            env.get("allow_tf32_at_receipt"), env.get("float32_matmul_precision_at_receipt")) != (False, "highest"):
        why.append("fp32 matmuls were allowed to run below full precision (TF32)")
    if rec.get("reference_order_calls") != 0:
        why.append(f"the P67 order switch re-ordered {rec.get('reference_order_calls')} calls")
    return why


def binding(rec, r0, spec=DEFAULT):
    """Reasons this process's receipt VOIDs what it measured; empty when it binds. ``r0`` is R0's receipt (the lock, the
    adapters, the fixture and the versions every process must share); R0 is checked against itself. ``spec``: the run's
    model (Amendment 4: a family's numbers and its block)."""
    stage, arm, variant, draw = rec.get("stage"), rec.get("arm"), rec.get("variant"), rec.get("draw")
    n = spec.n_layers
    if rec.get("schema") != "rlg-proc/1" or stage not in ("capture", "step", "swaps") or arm not in ARMS:
        return [f"not an rlg-proc/1 receipt (stage {stage!r}, arm {arm!r})"]
    if stage == "step" and (variant not in ("A", "B") or draw not in (1, 2)):
        return [f"not a registered step (variant {variant!r}, draw {draw!r})"]
    why = _env_problems(rec)
    why += _family_binding(rec, spec)
    model = rec.get("model") or {}
    if (model.get("n_layers"), model.get("n_experts"), model.get("top_k")) != (n, spec.n_experts, spec.top_k):
        why.append(f"model shape {model.get('n_layers')}/{model.get('n_experts')}/{model.get('top_k')}")
    if model.get("snapshot") != spec.revision:
        why.append(f"snapshot {model.get('snapshot')!r} is not the pinned revision")
    if (model.get("norm_topk_prob"), model.get("output_router_logits"), model.get("router_weight_dtype")) != (
            spec.norm_topk_prob, False, "torch.bfloat16"):
        why.append("the router is not renormalising, bf16, with output_router_logits off" if spec.family is None else
                   f"the router's norm_topk_prob is {model.get('norm_topk_prob')!r}, not {spec.norm_topk_prob!r}, or it is "
                   "not bf16 with output_router_logits off")
    if (model.get("training"), model.get("gradient_checkpointing")) != (True, True):
        why.append("the model is not training with gradient checkpointing")
    if model.get("trainable") != sorted(LORA_NAMES):
        why.append(f"trainable parameters {model.get('trainable')}, not the expert adapters only")
    fx = rec.get("fixture") or {}
    if fx.get("ds_sha256") != DS_SHA256:
        why.append(f"dataset sha256 {fx.get('ds_sha256')!r} is not the registered one")
    if (fx.get("batch"), fx.get("seq")) != (BATCH, SEQ):
        why.append(f"fixture {fx.get('batch')} x {fx.get('seq')}, not {BATCH} x {SEQ}")
    prep = rec.get("prep") or {}
    base_arm = arm if stage == "step" else "R"
    if prep.get("compute_dtypes") != [ARM_DTYPE[base_arm]] * n:
        why.append(f"not every expert base held arm {base_arm}'s {ARM_DTYPE[base_arm]}")
    if prep.get("switched") != (n if base_arm == "C" else 0):
        why.append(f"{prep.get('switched')} expert bases switched")
    fts = prep.get("fast_train_stats") or {}
    if base_arm in ("F", "FS"):
        if (prep.get("patched_now"), fts.get("patched"), fts.get("skipped")) != (n, n, {}):
            why.append(f"enable_fast_train patched {prep.get('patched_now')} (stats {fts.get('patched')}, skipped "
                       f"{fts.get('skipped')}), not all {n}")
        if (fts.get("absmax_dq") or {}).get("compressed") != 0:
            why.append("the expert absmax was compressed (E4B_ABSMAX_DQ must match in every arm)")
        if (rec.get("ckpt_offload") or {}).get("layers") != n:
            why.append("enable_fast_train did not route the checkpointed layers")
    elif fts.get("patched") != 0 or prep.get("patched_now") != 0:
        why.append(f"the fused path is patched in arm {base_arm}")
    if not prep.get("adapters_sha256") or rec.get("adapters_sha256_now") != prep.get("adapters_sha256"):
        why.append("the adapters changed during the process")
    lock = rec.get("lock_file") or {}
    if sorted(lock) != [LOCK_FILE] or not all(isinstance(v, str) and len(v) == 64 for v in lock.values()):
        why.append("no hash for the lock")
    if rec is not r0:
        if lock != (r0.get("lock_file") or {}):
            why.append("the lock is not the one R0 wrote")
        if prep.get("adapters_sha256") != (r0.get("prep") or {}).get("adapters_sha256"):
            why.append("the adapters are not R0's bytes")
        if fx.get("token_ids_sha256") != (r0.get("fixture") or {}).get("token_ids_sha256"):
            why.append("its token ids are not R0's")
        if rec.get("versions") != r0.get("versions"):
            why.append("its versions block is not R0's")
    if stage == "capture":
        problems, _u = evidence_problems(rec.get("evidence") or {}, "R", mode="capture", spec=spec)
        why += problems
        if len(rec.get("lock_sets_sha256") or []) != n:
            why.append("R0 records no route sets")
        if spec.family is not None and rec.get("lock_weights_dtypes") != [spec.weights_dtype] * n:
            why.append(f"R0's lock holds weights in {sorted(set(rec.get('lock_weights_dtypes') or []))}, not the "
                       f"family's stock {spec.weights_dtype}")
        return why
    if stage == "swaps":
        return why + _swaps_binding(rec, spec)
    problems, _u = evidence_problems(rec.get("evidence") or {}, arm, spec=spec)
    why += problems
    if arm == "R" and draw == 1:                      # R locked reproduces R0's forward, under A and under B; for R2 a
        # difference is the reference not repeating itself (P2 FALSIFIED), never a binding failure
        mine, theirs = rec.get("hashes") or {}, r0.get("hashes") or {}
        if mine.get("loss") != theirs.get("loss") or [x.get("moe_out") for x in mine.get("layers") or []] != [
                x.get("moe_out") for x in theirs.get("layers") or []]:
            why.append(f"R under Variant {variant} does not reproduce R0's forward bytes")
    for name in SAVES.get((arm, variant, draw), []) if not rec.get("knob_off") else []:
        if not isinstance((rec.get("saved") or {}).get(name), str):
            why.append(f"{name} was not saved")
    if (arm, variant, draw) not in (("R", "A", 1), ("R", "B", 1)) and not isinstance(rec.get("stats"), dict):
        why.append("no statistics against the reference")
    return why


def _family_binding(rec, spec):
    """Amendment 4: a family run's receipt carries exactly the staged family's block (what the process loaded and what the
    probe of its stock routers read); a run with no staged family file carries none."""
    block = rec.get("family")
    if spec.family is None:
        return [] if block is None else [f"a family block ({(block or {}).get('name')!r}) in a run with no staged family file"]
    if block != spec.block:
        diff = sorted(k for k in set(spec.block) | set(block or {}) if (block or {}).get(k) != spec.block.get(k))
        return [f"its family block is not the staged family's ({spec.family}): {', '.join(diff) or 'missing'}"]
    if (rec.get("model") or {}).get("id") != spec.model:
        return [f"its model is {(rec.get('model') or {}).get('id')!r}, not {spec.model!r}"]
    return []


def _swaps_binding(rec, spec=DEFAULT):
    why = []
    sites = rec.get("sites") or []
    if [s.get("layer") for s in sites] != list(range(spec.n_layers)):
        return [f"swaps at {[s.get('layer') for s in sites][:6]}..., not one per layer"]
    for s in sites:
        if (s.get("switched_on"), s.get("switched_off")) != (1, 1):
            why.append(f"site L{s['layer']}: switched {s.get('switched_on')} on and {s.get('switched_off')} off")
        problems, _u = evidence_problems(s.get("evidence") or {}, rec.get("arm"), site=s["layer"],
                                         spec=spec if spec.family is not None else None)
        why += [f"site L{s['layer']}: {p}" for p in problems[:2]]
    return why


def replay_binding(rec, spec=DEFAULT):
    """Whether a step's local replay is readable: each layer's experts ran once on the lock's bytes, as the arm."""
    rep = rec.get("replay") or {}
    ev = rep.get("evidence") or []
    if len(ev) != spec.n_layers:
        return ["no replay for every layer"]
    why = []
    fused = rec.get("arm") in ("F", "FS")
    for la, e in enumerate(ev):
        if (e.get("experts_calls"), e.get("experts_done"), e.get("forced_seen"), e.get("rows_ok")) != (1, 1, 1, 1):
            why.append(f"replay L{la}: the experts did not run once on the lock's bytes")
        elif fused != bool(e.get("kernel_calls")):
            why.append(f"replay L{la}: arm {rec.get('arm')} ran {e.get('kernel_calls')} kernel calls")
    return why


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #

def _same_hashes(a, b, spec=DEFAULT):
    """The recorded tensors at which two steps differ (sha256), or [] when every one is byte-equal."""
    ha, hb = a.get("hashes") or {}, b.get("hashes") or {}
    diff = [k for k in ("loss", "emb_grad") if ha.get(k) != hb.get(k) or ha.get(k) is None]
    la_a, la_b = ha.get("layers") or [], hb.get("layers") or []
    if len(la_a) != spec.n_layers or len(la_b) != spec.n_layers:
        return diff + ["layers"]
    for la, (x, y) in enumerate(zip(la_a, la_b)):
        diff += [f"L{la}.{s}" for s in spec.hashed if x.get(s) != y.get(s) or x.get(s) is None]
    return diff


def _fails(rows):
    return [r for r in rows if r["verdict"] == "fail"]


def _voids(rows):
    return [r for r in rows if r["verdict"] == "void"]


def _brief(rows, n=12):
    return [{k: r.get(k) for k in ("where", "stat", "d", "e", "rho", "why")} for r in rows[:n]]


def _f_draw(fx, c1, reads_replay, spec=DEFAULT):
    """Clause (a), clause (b) and the unrouted-expert check for one candidate draw."""
    a_rows = gate_e2e(fx.get("stats") or {}, c1.get("stats") or {})
    b_rows = gate_replay(((fx.get("replay") or {}).get("stats")), ((c1.get("replay") or {}).get("stats"))) if reads_replay \
        else []
    _p, unrouted = evidence_problems(fx.get("evidence") or {}, fx.get("arm"), n_layers=spec.n_layers)
    return {"a": a_rows, "b": b_rows, "unrouted": unrouted}


def layers_named(reasons):
    """The layers a list of binding reasons names ("L7: ..." or "site L7: ...")."""
    return sorted({int(m) for w in reasons for m in re.findall(r"(?:^|: |site )L(\d+):", w)})


def _localise(draws, swaps, refused):
    """Where a failure sits: the layers whose local replay fails (clause b), the layers whose unrouted experts got a
    gradient, the layers a refusal names, the per-layer end-to-end statistics that fail (accumulated: a defect at L moves
    the forward above L and the backward below it), and, when the swaps ran, the sites whose single swap fails."""
    out = {"replay_layers": sorted({r["where"] for d in draws.values() for r in _fails(d["b"])}),
           "unrouted_layers": sorted({la for d in draws.values() for la in d["unrouted"]}),
           "refused_layers": layers_named(refused),
           "e2e_layers": sorted({r["where"] for d in draws.values() for r in _fails(d["a"]) if r["where"] != "model"})}
    if swaps is not None:
        out["swap_sites"] = swaps["failing_sites"]
        out["swaps"] = swaps
    return out


def _swaps_table(sw_c, sw_f, spec=DEFAULT):
    """Per site: arm F at that layer alone against arm C at that layer alone (the same rule), on that layer's statistics."""
    sites, failing = [], []
    for sc, sf in zip(sw_c["sites"], sw_f["sites"]):
        rows = gate_site(sf.get("stats") or {}, sc.get("stats") or {}, sf["layer"])
        f = _fails(rows)
        _p, unrouted = evidence_problems(sf.get("evidence") or {}, "F", site=sf["layer"], n_layers=spec.n_layers)
        sites.append({"layer": sf["layer"], "failing": _brief(f, 4), "n_failing": len(f), "n_void": len(_voids(rows)),
                      "unrouted": unrouted})
        if f or unrouted:
            failing.append(sf["layer"])
    return {"sites": sites, "failing_sites": failing,
            "additivity": {"C": sw_c.get("additivity"), "F": sw_f.get("additivity")}}


def _would_be(rec):
    ev = (rec.get("evidence") or {}).get("layers") or []
    out = []
    for e in ev:
        calls = e.get("would_be") or []
        out.append({"calls": len(calls), "flipped": [c.get("flipped") for c in calls],
                    "outside": [c.get("outside") for c in calls], "tokens": calls[0].get("tokens") if calls else None,
                    "recompute_same": len({c.get("own_sets_sha256") for c in calls}) <= 1})
    return out


LICENCE = {
    ("P1", "HELD"): "under the lock, the fused training path (enable_fast_train, the MoE fusion alone) is within twice the "
                    "fp32-expert envelope of the reference on every registered statistic, end to end and layer by layer: "
                    "it may be cited as matching the reference's gradients on Qwen3-30B-A3B to the reference's own precision "
                    "at this fixture, at step 0",
    ("P1", "FALSIFIED"): "the fused path is further from the reference than twice the fp32-expert envelope on the statistics "
                         "listed (numbers.P1); every such failure has rho > 1. It is not accepted as the reference's equal "
                         "here. It is not by itself a defect claim: the localisation names the layers, and a defect is "
                         "claimed only by a later pull request that reproduces the named layer's failure",
    ("P2", "HELD"): "the reference repeats itself byte for byte on this box under E4B_TRAIN_DETERMINISTIC=1, gradients "
                    "included: a repeat of it is a valid control",
    ("P2", "FALSIFIED"): "the lane is VOID: the reference's training step does not repeat itself on this box, and a parity "
                         "gate against it must first make it repeat",
    ("P3", "REPORTED"): "no licence: Variant B's distances describe router numerics and upstream drift, with no bar",
    ("P4", "REPORTED"): "no licence: the would-be log describes how often each arm's own router would have chosen "
                        "otherwise under drift alone",
    ("P5", "REPORTED"): "no licence: the additivity residual describes whether single-site swaps add up",
    ("P6", "REPORTED"): "no licence: the shipped defaults are described against the same envelope, not gated",
}


def reduce_run(procs, family=None, family_error=None):
    """procs: {key: receipt}. Returns the verdict document. ``family``: the staged family's name (Amendment 4), or None for
    the registration's model; ``family_error``: why a staged family file was refused (every prediction is then VOID)."""
    notes, verdicts, numbers = [], {}, {}
    if family_error is not None:
        notes.append(f"{FAMILY_FILE}: {family_error}: the run is VOID")
        return _doc({p: "VOID" for p in ("P1", "P2", "P3", "P4", "P5", "P6")}, numbers, notes)
    spec = Spec(family)
    r0 = procs.get(("capture",))
    why_r0 = ["R0's receipt is missing"] if r0 is None else binding(r0, r0, spec)
    if why_r0:
        notes += [f"R0: {w}" for w in why_r0]
        return _doc({p: "VOID" for p in ("P1", "P2", "P3", "P4", "P5", "P6")}, numbers, notes, spec)
    bind = {k: binding(v, r0, spec) for k, v in procs.items() if k != ("capture",)}
    for k in sorted(bind, key=lambda x: tag(x)):
        notes += [f"{tag(k)}: {w}" for w in bind[k]]

    def ok(key):
        return key in procs and not bind.get(key)

    def missing(key):
        if key not in procs:
            notes.append(f"{tag(key)}: the receipt is missing")
        return key not in procs

    r1k, r2k, c1k, c2k = MAIN[0], MAIN[3], MAIN[1], MAIN[4]
    f1k, f2k = MAIN[2], MAIN[5]
    for k in MAIN:
        missing(k)
    if not ok(r1k):
        notes.append("the reference R1 does not bind: everything is VOID")
        return _doc({p: "VOID" for p in ("P1", "P2", "P3", "P4", "P5", "P6")}, numbers, notes, spec)
    r1 = procs[r1k]

    # P2: R repeats itself, byte for byte
    if ok(r2k):
        diff = _same_hashes(procs[r2k], r1, spec)
        numbers["P2_differing"] = diff[:40]
        verdicts["P2"] = "FALSIFIED" if diff else "HELD"
    else:
        verdicts["P2"] = "VOID"
    c_repeat = None
    if ok(c1k) and ok(c2k):
        c_repeat = _same_hashes(procs[c2k], procs[c1k], spec)
        numbers["C_differing"] = c_repeat[:40]

    # P1: the gate
    replay_ok = not (r1.get("replay") or {}).get("equals_step") and not replay_binding(r1, spec)
    if not replay_ok:
        notes.append("R1's local replay is not byte-equal to its own step (or did not run): clause (b) is VOID")
    p1 = {"draws": {}}
    if verdicts["P2"] != "HELD":
        verdicts["P1"] = "VOID"
        notes.append(f"the lane is VOID: P2 is {verdicts['P2']}")
    elif not ok(c1k) or c_repeat is None:
        verdicts["P1"] = "VOID"
        notes.append("arm C (C1 and C2) does not bind: there is no envelope")
    elif c_repeat:
        verdicts["P1"] = "VOID"
        notes.append("arm C does not repeat itself: the envelope is not one function")
    else:
        c1 = procs[c1k]
        reads_b = replay_ok and not replay_binding(c1, spec)
        draws, refused, any_fail, any_void = {}, [], False, False
        for fk in (f1k, f2k):
            if fk not in procs:
                any_void = True
                continue
            if bind.get(fk):
                refused += [f"{tag(fk)}: {w}" for w in bind[fk]]
                continue
            fx = procs[fk]
            rb = reads_b and not replay_binding(fx, spec)
            d = _f_draw(fx, c1, rb, spec)
            draws[tag(fk)] = d
            any_fail = any_fail or bool(_fails(d["a"]) or _fails(d["b"]) or d["unrouted"])
            any_void = any_void or bool(_voids(d["a"]) or _voids(d["b"])) or not rb or (
                len(d["a"]) != len(GATED_GLOBAL) + len(LAYER_STATS) * spec.n_layers
                or len(d["b"]) != len(REPLAY_STATS) * spec.n_layers)
            p1["draws"][tag(fk)] = {"a_failing": _brief(_fails(d["a"])), "b_failing": _brief(_fails(d["b"])),
                                    "loss_reported": loss_reported(fx.get("stats") or {}, c1.get("stats") or {}),
                                    "a_void": _brief(_voids(d["a"])), "b_void": _brief(_voids(d["b"])),
                                    "unrouted_layers": d["unrouted"], "replay_read": rb,
                                    "n_a": len(d["a"]), "n_b": len(d["b"]),
                                    "worst_a": _worst(d["a"]), "worst_b": _worst(d["b"])}
            if spec.family is not None:          # Amendment 4: whether the unrouted-slice check had anything to read
                p1["draws"][tag(fk)]["unrouted_check"] = _unrouted_check(fx, spec)
        p1["refused"] = refused
        if any_fail:
            verdicts["P1"] = "FALSIFIED"
        elif refused or any_void:
            verdicts["P1"] = "VOID"
            notes.append("P1: a candidate draw was refused, missing, or a gated statistic could not be read")
        else:
            verdicts["P1"] = "HELD"
        sw = None
        if ok(("swaps", "C")) and ok(("swaps", "F")):
            sw = _swaps_table(procs[("swaps", "C")], procs[("swaps", "F")], spec)
        p1["localisation"] = _localise(draws, sw, refused)
        numbers["P1"] = p1

    # P3: Variant B, reported against its own envelope
    rb, cb, fb = ("step", "R", "B", 1, None), ("step", "C", "B", 1, None), ("step", "F", "B", 1, None)
    if all(ok(k) for k in (rb, cb, fb)):
        rows = gate_e2e(procs[fb].get("stats") or {}, procs[cb].get("stats") or {})
        numbers["P3"] = {"beyond": _brief(_fails(rows), 24), "n_beyond": len(_fails(rows)), "n": len(rows),
                         "worst": _worst(rows),
                         "loss_reported": loss_reported(procs[fb].get("stats") or {}, procs[cb].get("stats") or {})}
        verdicts["P3"] = "REPORTED"
    else:
        verdicts["P3"] = "VOID"

    # P4: the would-be log
    if all(ok(k) for k in (r1k, c1k, f1k)):
        numbers["P4"] = {tag(k): _would_be(procs[k]) for k in (r1k, c1k, f1k)}
        verdicts["P4"] = "REPORTED"
    else:
        verdicts["P4"] = "VOID"

    # P5: the swaps' additivity (they run only after a FAIL)
    sw_keys = (("swaps", "C"), ("swaps", "F"))
    if not any(k in procs for k in sw_keys):
        verdicts["P5"] = "UNTESTED"
    elif all(ok(k) for k in sw_keys):
        numbers["P5"] = {"C": procs[sw_keys[0]].get("additivity"), "F": procs[sw_keys[1]].get("additivity")}
        verdicts["P5"] = "REPORTED"
    else:
        verdicts["P5"] = "VOID"

    # P6: the shipped defaults, and the knob toggles when they ran
    fs = MAIN[9]
    if ok(fs) and ok(c1k):
        rows = gate_e2e(procs[fs].get("stats") or {}, procs[c1k].get("stats") or {})
        numbers["P6"] = {"beyond": _brief(_fails(rows), 24), "n_beyond": len(_fails(rows)), "worst": _worst(rows),
                         "loss_reported": loss_reported(procs[fs].get("stats") or {}, procs[c1k].get("stats") or {}),
                         "knobs": {}}
        if spec.family is not None:          # Amendment 4: the shipped fusions that engaged on this family, as FS counted them
            numbers["P6"]["fusions"] = _fusions(procs[fs])
        for short in KNOBS:
            kk = ("step", "FS", "A", 1, short)
            if ok(kk):
                kr = gate_e2e(procs[kk].get("stats") or {}, procs[c1k].get("stats") or {})
                numbers["P6"]["knobs"][short] = {"n_beyond": len(_fails(kr)), "worst": _worst(kr)}
        verdicts["P6"] = "REPORTED"
    else:
        verdicts["P6"] = "VOID"
    return _doc(verdicts, numbers, notes, spec)


def _fusions(fs):
    """Amendment 4: what each shipped fusion patched or refused in arm FS (its receipt's kernel_stats), a description."""
    ks = fs.get("kernel_stats") or {}
    pick = {"rope": ("ROPE_TRAIN_STATS", ("patched_modules",)), "rmsnorm": ("RMSNORM_TRAIN_STATS", ("patched",)),
            "qkv": ("TRAIN_QKV_STATS", ("fused", "refused")), "chunked_loss": ("CHUNKED_LM_LOSS_STATS", ("patched", "refused")),
            "experts": ("FAST_TRAIN_STATS", ("patched", "skipped", "recurrent_fallbacks"))}
    return {name: ({k: (ks.get(stat) or {}).get(k) for k in keys} if stat in ks else None) for name, (stat, keys) in pick.items()}


def _unrouted_check(fx, spec):
    """Amendment 4: the layers at which the candidate's step left some expert unrouted, so the zero-gradient check of the
    unrouted slices read something there. Where no expert is unrouted the check is vacuous (Mixtral at 512 tokens, two of
    eight experts per token, routes every expert): it is reported, and not counted as evidence."""
    layers = (fx.get("evidence") or {}).get("layers") or []
    read = [la for la, e in enumerate(layers) if (e.get("unrouted") or 0) > 0]
    return {"layers_read": read, "n_read": len(read), "of": spec.n_layers,
            "unrouted_experts": sum(int(e.get("unrouted") or 0) for e in layers), "vacuous": not read}


def _worst(rows):
    """The statistic with the largest d / e among those read, as (where, stat, d / e, rho)."""
    best = None
    for r in rows:
        if r["verdict"] in ("pass", "fail") and r["e"]:
            q = r["d"] / r["e"]
            if best is None or q > best[2]:
                best = (r["where"], r["stat"], q, r["rho"])
    return best


def _licence(spec):
    """The licence rows; for a family (Amendment 4) the model named is the family's, each box read alone."""
    if spec is None or spec.family is None:
        return LICENCE
    out = dict(LICENCE)
    out[("P1", "HELD")] = LICENCE[("P1", "HELD")].replace("on Qwen3-30B-A3B", f"on {spec.model}") + (
        " (RLG Amendment 4, this box alone; Qwen3-30B-A3B's readings stand on their own)")
    out[("P6", "REPORTED")] = LICENCE[("P6", "REPORTED")] + (
        "; on this family they are the fusions that engaged here, as numbers.P6.fusions lists them (RLG Amendment 4)")
    return out


def _doc(verdicts, numbers, notes, spec=None):
    order = ("P1", "P2", "P3", "P4", "P5", "P6")
    verdicts = {p: verdicts.get(p, "VOID") for p in order}
    lic = _licence(spec)
    licence = [lic[(p, verdicts[p])] for p in ("P2", "P1", "P3", "P4", "P5", "P6") if (p, verdicts[p]) in lic]
    if any(verdicts[p] in ("VOID", "UNTESTED") for p in ("P1", "P2")):
        licence.append("nothing is licensed by a prediction that is UNTESTED or VOID; one re-ask may be registered by "
                       "amendment, naming what made it so")
    doc = {"schema": "rlg-verdict/1", "verdicts": verdicts, "numbers": numbers, "run_void": notes, "licence": licence}
    if spec is not None and spec.family is not None:
        doc["family"] = spec.family
        checks = [d["unrouted_check"] for d in ((numbers.get("P1") or {}).get("draws") or {}).values() if "unrouted_check" in d]
        if verdicts["P1"] == "HELD" and checks:
            idle = max(c["of"] - c["n_read"] for c in checks)
            if not spec.unrouted_evidence:
                licence.append(f"the unrouted-slice check is not part of this family's evidence (RLG Amendment 4: every expert "
                               f"is expected to be routed at 512 tokens); it read nothing at {idle} of {spec.n_layers} layers")
            elif idle:
                licence.append(f"the unrouted-slice check read nothing at {idle} of {spec.n_layers} layers (every expert was "
                               "routed there): it is not evidence at those layers (RLG Amendment 4)")
    return doc


def next_steps(doc):
    """What the box runs after the main processes: the swaps after a P1 failure; the knob toggles when the shipped
    defaults are beyond the envelope somewhere."""
    swaps = doc["verdicts"]["P1"] == "FALSIFIED"
    knobs = doc["verdicts"]["P6"] == "REPORTED" and (doc["numbers"].get("P6") or {}).get("n_beyond", 0) > 0
    return {"swaps": int(swaps), "knobs": int(knobs)}


def load_family(run_dir):
    """(family, error) for the run directory's rlg_family.env (Amendment 4): (None, None) without one; (None, why) for a file
    the table refuses."""
    path = Path(run_dir) / FAMILY_FILE
    if not path.is_file():
        return None, None
    fam = _family_module()
    try:
        return fam.parse(fam.read(path)), None
    except ValueError as exc:
        return None, str(exc)


def load_run(run_dir):
    """{key: receipt}. Two receipts claiming one key leave a placeholder that binds nothing."""
    procs = {}
    for path in sorted((Path(run_dir) / "receipts").glob("*.json")):
        rec = json.loads(path.read_text())
        if rec.get("schema") != "rlg-proc/1":
            continue
        key = key_of(rec)
        procs[key] = {"schema": "duplicate", "stage": key[0]} if key in procs else rec
    return procs


def main(argv):
    if len(argv) not in (2, 3) or (len(argv) == 3 and argv[2] != "--next"):
        print(__doc__)
        return 2
    procs = load_run(argv[1])
    family, error = load_family(argv[1])
    doc = reduce_run(procs, family, error)
    if len(argv) == 3:
        nxt = next_steps(doc)
        print(f"RLG_NEXT swaps={nxt['swaps']} knobs={nxt['knobs']} P1={doc['verdicts']['P1']}")
        return 0
    (Path(argv[1]) / "rlg_verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    p1 = doc["numbers"].get("P1") or {}
    print("RLG_VERDICT " + json.dumps({"verdicts": doc["verdicts"], "localisation": p1.get("localisation"),
                                       "void": doc["run_void"][:6]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
