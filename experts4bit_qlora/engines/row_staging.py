"""Opt-in bounded-range staging for the grouped NF4 training path."""
from contextlib import contextmanager

import torch

from .route_plan import reuse_requested
from .offload import _ExpertOffload, _in_backward, backward_prefetch_requested
from ..recipe import _pinned_cost


def _check_plain(module):
    handle = getattr(module, "_offload", None)
    if type(handle) is not _ExpertOffload or not hasattr(module, "_e4b_train_ref"):
        raise ValueError("requires the ordinary host-offloaded enable_fast_train path")
    if (handle._routed_only or handle._routed_in_train or handle._held or handle._prefetch_next is not None
            or handle.ready_event is not None or handle._spec_dev is not None or handle._bpf_pending or getattr(handle, "_superseded", False)
            or getattr(handle, "_pool", None) is not None or getattr(handle, "_keep_resident", False)
            or getattr(handle, "_profiled_rows", None) is not None):
        raise ValueError("incompatible offload or staging policy")
    if not handle.pinned or handle.device.type != "cuda":
        raise ValueError("requires pinned host memory and a CUDA device")
    return handle


class _Rows:
    def __init__(self, module, layout, spans, max_host_bytes):
        if type(max_host_bytes) is not int or max_host_bytes < 0:
            raise ValueError("max_host_bytes must be a nonnegative byte budget")
        self.module, self.layout, self.spans = module, layout, spans
        h = self.h = _check_plain(module)
        if not all(name in h.home and h.home[name].dtype == torch.float32
                   for name in ("gate_up_absmax", "down_absmax")):
            raise ValueError("profiled rows require uncompressed NF4 scales")
        self.E = int(h.base.num_experts)
        self._source = self._version()
        if self.E != len(layout.order):
            raise ValueError("profile width differs from expert count")
        layout.plan([], spans)
        self.owner = torch.cuda.current_stream(h.device)
        self.active = True
        self.covered = set()
        self.host = h.home
        self.stats = dict(bytes=0, copies=0, stages=0, host_bytes=0, issued=0, used=0,
                          unused=0, demand_rows=0, predicted_hits=0, missed_rows=0, wasted_rows=0)
        self.last_ids = ()
        self.pending = None
        self.side = None
        if layout.order != tuple(range(self.E)):
            # What the second copy takes: PyTorch's pinned allocator rounds each tensor up to a power of two.
            need = sum(_pinned_cost(t.numel() * t.element_size()) for t in h.home.values())
            if need > max_host_bytes:
                raise MemoryError(f"profiled staging needs {need} bytes of additional pinned memory, max_host_bytes is {max_host_bytes}")
            self.host = {}
            indices = torch.tensor(layout.order, dtype=torch.long)
            for name, src in h.home.items():
                target = torch.empty_like(src, device="cpu", pin_memory=True)
                torch.index_select(src.view(self.E, -1), 0, indices, out=target.view(self.E, -1))
                self.host[name] = target
            self.stats["host_bytes"] = need

    def _version(self):
        return tuple((id(t), t._version, t.data_ptr()) for t in self.h.home.values())

    def check(self):
        h = self.h
        if (not self.active or getattr(h, "_profiled_rows", None) is not self
                or not hasattr(self.module, "_e4b_train_ref") or h._held or h._prefetch_next is not None
                or h._routed_only or h._bpf_pending or backward_prefetch_requested() or reuse_requested()
                or self._source != self._version() or h._spec_dev is not None or h._pool is not None
                or torch.cuda.current_stream(h.device) != self.owner or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError("stale layout, incompatible staging or route reuse, graph capture or different stream")

    def _copy(self, dst, ids):
        bounds = self.layout.plan(ids, self.spans)
        for name, src in self.host.items():
            source, target = src.view(self.E, -1), dst[name].view(self.E, -1)
            for a, b in bounds:
                target[a:b].copy_(source[a:b], non_blocking=True)
                self.stats["bytes"] += (b-a) * source.size(1) * source.element_size()
                self.stats["copies"] += 1
        return {self.layout.order[i] for a, b in bounds for i in range(a, b)}

    def cancel(self):
        """Retire a speculative buffer in stream order, including on a failed step."""
        if self.pending is not None:
            _, ready, _ = self.pending
            self.owner.wait_event(ready)
            self.pending = None
            self.stats["unused"] += 1

    def prefetch(self, ids):
        """Issue a hint on the transfer stream. No hint can change the router's choices."""
        self.check()
        ids = tuple(ids)
        self.layout.slots(ids)
        self.cancel()
        if self.h.staged or not ids:
            return False
        if self.side is None:
            self.side = torch.cuda.Stream(device=self.h.device)
        dst = self.h._alloc_dest()
        # Allocate on the owner, order reuse before the producer writes, and
        # mark side use even if the subsequent copies raise midway through.
        self.side.wait_stream(self.owner)
        with torch.cuda.stream(self.side):
            for t in dst.values():
                t.record_stream(self.side)
            covered = self._copy(dst, ids)
            ready = self.side.record_event()
        self.pending = dst, ready, covered
        self.stats["issued"] += 1
        return True

    @contextmanager
    def prefetch_on_recompute(self, trigger, *, predict=None):
        """While a later block recomputes, predict this block from its last forward.

        The optional callable receives the last tuple of logical IDs. A stale or
        empty guess affects bandwidth only. An uncheckpointed step can issue no
        hints. Inspect stats['used'] before interpreting a timing.
        """
        if trigger is self.module:
            raise ValueError("prefetch trigger must be a distinct module")
        self.check()

        def issue(module, args):
            if _in_backward() and self.last_ids:
                self.prefetch(self.last_ids if predict is None else predict(self.last_ids))

        hook = trigger.register_forward_pre_hook(issue)
        try:
            yield self
        finally:
            hook.remove()
            self.cancel()

    def require(self, ids):
        self.check()
        h = self.h
        ids = tuple(ids)
        if not _in_backward():
            self.last_ids = ids
        if h.staged and _ExpertOffload._resident is h and self.covered.issuperset(ids):
            return
        if h.staged:
            h.evict()
        previous = _ExpertOffload._resident
        if previous is not None:
            previous.evict()
        demand = set(ids)
        self.stats["demand_rows"] += len(demand)
        if self.pending is None:
            dst = h._alloc_dest()
            self.covered = self._copy(dst, ids)
        else:
            dst, ready, predicted = self.pending
            self.pending = None
            self.owner.wait_event(ready)
            missing = demand - predicted
            self.stats["used"] += 1
            self.stats["predicted_hits"] += len(demand & predicted)
            self.stats["wasted_rows"] += len(predicted - demand)
            self.stats["missed_rows"] += len(missing)
            # Never consume guessed rows until every actual request is present.
            self.covered = predicted | (self._copy(dst, missing) if missing else set())
        if not self.covered.issuperset(demand):
            raise RuntimeError("requested an unstaged physical row")
        h._bind(dst)
        _ExpertOffload._resident = h
        self.stats["stages"] += 1


@contextmanager
def profiled_rows(module, order, *, spans=4, max_host_bytes):
    """Stage one offloaded ExpertsLoRA by physical order, keeping logical IDs for LoRA.

    Own the complete forward and backward inside this context. Combine layers with
    ExitStack. Disable backward prefetch, layer-major holds and other staging modes.
    The original host copy is retained for model saves and for restoring native order.

    ``max_host_bytes`` is this layer's budget for the second, reordered copy. It counts the
    pinned blocks PyTorch takes, each tensor rounded up to a power of two, not the rows' own
    bytes: 432 MiB for the 324 MiB of a Qwen3-30B-A3B layer. Several layers add up.
    """
    try:
        from nf4_qlora import ExpertRowOrder
    except ImportError as error:
        raise RuntimeError("profiled_rows needs a grouped-nf4-gemm build with ExpertRowOrder") from error
    layout = order if isinstance(order, ExpertRowOrder) else ExpertRowOrder(order)
    policy = _Rows(module, layout, spans, max_host_bytes)
    h = policy.h
    if h.staged:
        h.evict()
    h._profiled_rows = module._profiled_rows = policy
    try:
        policy.check()
        yield policy
    finally:
        policy.cancel()
        policy.active = False
        h.evict()
        del h._profiled_rows, module._profiled_rows
        policy.host = None
