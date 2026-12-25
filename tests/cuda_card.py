# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""A CUDA card for tests on a CPU, no kinder than the real one: ``torch.cuda``'s own Python runs, and only what lies under it is replaced
(``torch._C``, the CUDA runtime, the switch of the current card, and that this machine has one). So a device PyTorch refuses is refused here
with PyTorch's own error, and what does get through has to be the number of the card the test is about.

A stand-in of ``torch.cuda.get_per_process_memory_fraction`` that took any device once hid that the real one refuses ``"cuda"`` without a
number (lane CC12, the first run of Amendment 4). ``Stream``, ``Event`` and ``current_stream`` need objects a CPU build cannot make: they stay
stand-ins, and ask PyTorch about their device."""
import types

import torch


class Card(dict):
    """The card's figures in bytes: ``total``, ``free``, ``reserved``, ``allocated`` and the highest ``peak`` and ``requested``. ``did`` is what
    was done to it. ``gives_back`` is how much of ``reserved`` an emptied cache frees. ``number`` is the card's, and ``current`` that of the card
    PyTorch takes when none is named."""

    def __init__(self, number=0, current=None, **now):
        super().__init__({"total": 0, "free": 0, "reserved": 0, "allocated": 0, "gives_back": 0, "fraction": 1.0, "caps": [], "did": [], **now})
        self.number, self.current = number, number if current is None else current

    def mine(self, device):
        assert type(device) is int and device == self.number, f"asked about card {device!r}, not {self.number}"

    def info(self, device):
        self.mine(device)
        return self["free"], self["total"]

    def stats(self, device):
        self.mine(device)
        held, kept = self["allocated"], self["reserved"]
        peak = self.get("peak", held)
        return {"allocated_bytes": {"all": {"current": held, "peak": peak}},
                "reserved_bytes": {"all": {"current": kept, "peak": self.get("reserved_peak", kept)}},
                "requested_bytes": {"all": {"peak": self.get("requested", peak)}}}

    def limit(self, device):
        """PyTorch 2.8.0 also makes the card the current one here and in ``cap``, and leaves it so."""
        self.mine(device)
        self.current = device
        return self["fraction"]

    def cap(self, fraction, device):
        self.mine(device)
        self.current = device
        self["fraction"] = fraction
        self["caps"].append(fraction)
        self["did"].append("capped")

    def empty(self):
        self.update(reserved=self["reserved"] - self["gives_back"], free=self["free"] + self["gives_back"], gives_back=0)
        self["did"].append("emptied")

    def reset(self, device):
        self.mine(device)

    def properties(self, device):
        self.mine(device)
        return types.SimpleNamespace(name=self["name"], total_memory=self["total"])

    def wait(self):
        self.mine(self.current)
        self["did"].append("waited")

    def change_to(self, device):
        """PyTorch makes a card the current one for a call, and puts the one before back."""
        before, self.current = self.current, device
        return before


def put_under(monkeypatch, card, cpu_is=None):
    """Let ``torch.cuda`` run on ``card``. ``torch.cuda.is_available()`` stays as it is.

    ``cpu_is``: what the code under test calls its card, where a test has it run on the CPU. PyTorch is then asked about that name instead of
    the CPU, and still refuses it where it would on a card."""
    cuda = torch.cuda
    if cpu_is is not None:
        def named(device):
            return cpu_is if device is not None and not isinstance(device, int) and torch.device(device).type == "cpu" else device
        for module in (cuda, cuda.memory):
            monkeypatch.setattr(module, "_get_device_index", lambda device, *a, _ask=module._get_device_index, **k: _ask(named(device), *a, **k))
    monkeypatch.setattr(cuda, "_initialized", True)
    monkeypatch.setattr(cuda, "_cudart", types.SimpleNamespace(cudaMemGetInfo=lambda d: card.info(d)))
    monkeypatch.setattr(cuda, "_get_device_properties", lambda d: card.properties(d), raising=False)
    monkeypatch.setattr(cuda, "default_generators", tuple(torch.Generator() for _ in range(2)))      # an initialized CUDA is seeded with the CPU
    monkeypatch.setattr(torch._utils, "_get_available_device_type", lambda: "cuda")
    for name in ("_exchange_device", "_maybe_exchange_device"):
        monkeypatch.setattr(cuda, name, lambda d: card.change_to(d))
    for name, call in {"getDevice": lambda: card.current, "memoryStats": lambda d: card.stats(d), "getMemoryFraction": lambda d: card.limit(d),
                       "setMemoryFraction": lambda f, d: card.cap(f, d), "emptyCache": lambda: card.empty(), "synchronize": lambda: card.wait(),
                       "resetPeakMemoryStats": lambda d: card.reset(d)}.items():
        monkeypatch.setattr(torch._C, f"_cuda_{name}", call, raising=False)

    class Stream:                                                    # a class, as the real one: libraries name it in their annotations
        def __init__(self, device=None, priority=0):
            with cuda.device(device):                                # what the real one asks PyTorch first
                card["did"].append(f"stream on {cuda.current_device()}")

    class Event:
        def __init__(self, *a, **k):
            pass

        def record(self, *a):
            pass

        def elapsed_time(self, other):
            return 0.01

    def current_stream(device=None):
        with cuda.device(device):
            return None
    for name, made in (("Stream", Stream), ("Event", Event), ("current_stream", current_stream)):
        monkeypatch.setattr(cuda, name, made)
    return card
