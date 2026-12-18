"""rpa_cpu_standin.py -- the CPU stand-in for grouped-nf4-gemm used by lane RPA's kit tests (bench/rpa/RPA-PREREG.md,
#2271). Never staged to a box and never a reading.

grouped-nf4-gemm's ``nf4_qlora.fused_grouped_lora`` needs CUDA and Triton. ``install()`` puts a CPU module of that name in
``sys.modules`` so that e4b's own ``enable_fast_train`` -> ``fused_experts_train_forward`` -> ``reentrant_checkpoint``
path runs on a CPU, plans and reuse included. It is ``tests/test_route_plan_reuse.py``'s stand-in, by named substitution
(the dequantization in plain torch), and keeps the kernel's contract: per expert group the NF4 expert dequantized and an
fp32 GEMM, the result
in the activation's dtype; its backward re-reads the weights through ``weights_fn`` and never holds them on its context;
the low-rank delta is added per group. Everything else is the package's own code.
"""
import sys
import types

#: The env the stand-in needs: e4b's Triton-only fusions off (a CPU has no Triton). Set by the caller.
CPU_ENV = {"E4B_FUSED_ROPE": "0", "E4B_FUSED_RMSNORM": "0", "E4B_TRAIN_FUSE_QKV": "0", "E4B_CHUNKED_LM_LOSS": "0"}


def _decode(packed_e, absmax_e, n, k):
    """NF4 dequantization in plain torch: bitsandbytes' code table, two indices per byte (high nibble first), one absmax
    per 64 elements. The same values as ``bitsandbytes.functional.dequantize_4bit`` (the kit's tests check it), without
    its native CPU kernel, which gave run-to-run different values on an arm64 host and crashed under x86 emulation."""
    import bitsandbytes.functional as F
    import torch
    code = F.get_4bit_type("nf4", device=packed_e.device).float()
    flat = packed_e.reshape(-1)
    q = torch.stack([flat >> 4, flat & 15], dim=1).reshape(-1).long()
    return (code[q] * absmax_e.reshape(-1).float().repeat_interleave(64)).reshape(n, k)


def _proj_class():
    import torch

    class _StandInProj(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn):
            n_exp, n, half = packed.shape
            assert a_cat.is_contiguous() and len(sizes) == len(expert_ids) and sum(sizes) == a_cat.shape[0]
            outs, row = [], 0
            for rows, e in zip(sizes, expert_ids):
                outs.append(a_cat[row:row + rows].float() @ _decode(packed[e], absmax[e], n, 2 * half).t())
                row += rows
            ctx.sizes, ctx.expert_ids, ctx.weights_fn = sizes, expert_ids, weights_fn
            ctx.held = None if weights_fn is not None else (packed, absmax)      # the kernel's contract: no weights on ctx
            return torch.cat(outs).to(a_cat.dtype)

        @staticmethod
        def backward(ctx, g):
            packed, absmax = ctx.weights_fn() if ctx.weights_fn is not None else ctx.held
            n_exp, n, half = packed.shape
            outs, row = [], 0
            for rows, e in zip(ctx.sizes, ctx.expert_ids):
                outs.append(g[row:row + rows].float() @ _decode(packed[e], absmax[e], n, 2 * half))
                row += rows
            return torch.cat(outs).to(g.dtype), None, None, None, None, None

    return _StandInProj


def make_module():
    import torch
    proj = _proj_class()

    def fused_grouped_lora(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None,
                           scaling=1.0, dgrad_kernel=True):
        out = proj.apply(a_cat, packed, absmax, sizes, expert_ids, weights_fn)
        if lora_A is None or lora_B is None:
            return out
        parts, row = [], 0
        for rows, e in zip(sizes, expert_ids):
            x = a_cat[row:row + rows].to(lora_A.dtype)
            parts.append((x @ lora_A[e].t()) @ lora_B[e].t() * scaling)
            row += rows
        return out + torch.cat(parts).to(out.dtype)

    mod = types.ModuleType("nf4_qlora")
    mod.fused_grouped_lora = fused_grouped_lora
    mod.RPA_CPU_STANDIN = True
    return mod


def install():
    """Put the stand-in in ``sys.modules`` as ``nf4_qlora`` (before e4b's fused path first imports it)."""
    sys.modules["nf4_qlora"] = make_module()
    return sys.modules["nf4_qlora"]
