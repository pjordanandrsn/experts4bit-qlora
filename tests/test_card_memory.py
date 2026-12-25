# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``engines/card_memory.py``: which errors count as the card being out of memory, and the margin kept for the driver.

CPU only, on stand-ins for the card's figures. What CUDA takes for itself on a real card, and what the cap costs in time, is not tested here."""
import pytest

torch = pytest.importorskip("torch")

from experts4bit_qlora.engines import card_memory, offload  # noqa: E402

GIB = 1 << 30
TEXT = "CUDA error: out of memory\nCUDA kernel errors might be asynchronously reported at some other API call"
Accelerator = getattr(torch, "AcceleratorError", None)


def accelerator(text, code=None):
    if Accelerator is None:
        pytest.skip("this PyTorch has no AcceleratorError")
    error = Accelerator(text)
    if code is not None:
        error.error_code = code
    return error


def test_pytorchs_own_error_counts():
    assert card_memory.is_out_of_memory(torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))


@pytest.mark.parametrize("code", [None, 2])
def test_cudas_own_error_counts(code):
    assert card_memory.is_out_of_memory(accelerator(TEXT, code))


@pytest.mark.parametrize("text, code", [
    (TEXT, 719), (TEXT, 0), ("CUDA error: device-side assert triggered", None), ("CUDA error: device-side assert triggered", 2),
    ("CUDA error: an illegal memory access was encountered", 700), ("HIP error: out of memory", 2), ("out of memory", 2), ("x CUDA error: out of memory", 2)])
def test_every_other_accelerator_error_does_not(text, code):
    assert not card_memory.is_out_of_memory(accelerator(text, code))


def test_the_same_words_in_another_class_do_not():
    kinds = [RuntimeError, ValueError, MemoryError]
    if Accelerator is not None:
        kinds.append(type("Sub", (Accelerator,), {}))
    assert not any(card_memory.is_out_of_memory(k(TEXT)) for k in kinds)


# ---------------------------------------------------------------------------------------------------------------- the margin

@pytest.mark.parametrize("total, want", [(12_386_893_824, 256), (12_489_916_416, 256), (16 * GIB, 256), (16 * GIB + 1, 0), (24 * GIB, 0), (32 * GIB, 0)])
def test_only_small_cards_get_a_margin_by_themselves(monkeypatch, total, want):
    monkeypatch.delenv(card_memory.MARGIN_ENV, raising=False)
    assert card_memory.margin_bytes(total) == want << 20
    monkeypatch.setenv(card_memory.MARGIN_ENV, "")
    assert card_memory.margin_bytes(total) == want << 20
    for asked in ("0", "100"):                                       # a number applies on any card
        monkeypatch.setenv(card_memory.MARGIN_ENV, asked)
        assert card_memory.margin_bytes(total) == int(asked) << 20


@pytest.mark.parametrize("bad", ["-1", "1.5", "auto", "256MiB"])
def test_another_value_is_refused(monkeypatch, bad):
    monkeypatch.setenv(card_memory.MARGIN_ENV, bad)
    with pytest.raises(ValueError, match=card_memory.MARGIN_ENV):
        card_memory.margin_bytes(12 * GIB)


CARD = "cuda:1"                                                       # not the default device: every question has to name it


@pytest.fixture
def card(monkeypatch):
    """A card's figures, and what was done to it. Asked about any other card, it fails."""
    monkeypatch.delenv(card_memory.MARGIN_ENV, raising=False)
    now = {"total": 12 * GIB, "free": 2 * GIB, "reserved": 9 * GIB, "allocated": 4 * GIB, "gives_back": 0, "caps": [], "did": [], "fraction": 1.0}

    def of(*names):
        def ask(d=None):
            assert d == torch.device(CARD), f"asked about {d}"
            return tuple(now[n] for n in names) if len(names) > 1 else now[names[0]]
        return ask

    def cap(f, d=None):
        assert d == torch.device(CARD), f"capped {d}"
        now["caps"].append(f)
        now["did"].append("capped")

    def empty():
        now.update(reserved=now["reserved"] - now["gives_back"], free=now["free"] + now["gives_back"])
        now["did"].append("emptied")
    monkeypatch.setattr(torch.cuda, "mem_get_info", of("free", "total"))
    monkeypatch.setattr(torch.cuda, "memory_reserved", of("reserved"))
    monkeypatch.setattr(torch.cuda, "memory_allocated", of("allocated"))
    monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", of("fraction"), raising=False)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", cap)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    return now


def test_the_cap_leaves_the_margin_and_what_is_outside_pytorch(card):
    got = card_memory.leave_room_for_the_driver(CARD)
    assert got == {"total": 12 * GIB, "outside": GIB, "margin": 256 << 20, "cap": 11 * GIB - (256 << 20), "free": 2 * GIB}
    (fraction,) = card["caps"]
    assert int(fraction * got["total"]) == got["cap"] and card["did"] == ["capped"]                  # there is room: the cache is left alone
    assert got["cap"] + got["outside"] + got["margin"] == got["total"]


def test_a_card_pytorch_already_fills_is_emptied_before_the_cap(card):
    """The cap is only a number until PyTorch next asks for memory: with 60 MiB free it would leave 60, and say 256."""
    card.update(free=60 << 20, reserved=11 * GIB, gives_back=6 * GIB)
    got = card_memory.leave_room_for_the_driver(CARD)
    assert card["did"] == ["emptied", "capped"]
    assert got == {"total": 12 * GIB, "outside": GIB - (60 << 20), "margin": 256 << 20, "cap": 11 * GIB - (196 << 20), "free": 6 * GIB + (60 << 20)}
    assert card["reserved"] <= got["cap"]


@pytest.mark.parametrize("free, did", [(256, ["capped"]), (255, ["emptied", "capped"])])
def test_the_cache_is_emptied_only_where_the_margin_is_not_free(card, free, did):
    card.update(free=free << 20)
    card_memory.leave_room_for_the_driver(CARD)
    assert card["did"] == did


def test_a_card_that_stays_full_is_not_said_to_have_the_margin(card):
    card.update(free=60 << 20, reserved=11 * GIB)                    # what PyTorch keeps is in use in part everywhere: nothing comes back
    got = card_memory.leave_room_for_the_driver(CARD)
    assert card["did"] == ["emptied", "capped"] and got["free"] == 60 << 20 and got["cap"] == 11 * GIB - (196 << 20)


def test_a_lower_cap_pytorch_is_already_over_empties_the_cache_too(card):
    card.update(fraction=8 / 12, gives_back=3 * GIB)
    got = card_memory.leave_room_for_the_driver(CARD)
    assert card["did"] == ["emptied", "capped"] and abs(got["cap"] - 8 * GIB) <= 1 and got["free"] == 5 * GIB


@pytest.mark.parametrize("already, want", [(9.5, 9.5), (10.75, 10.75), (11.5, 10.75)])
def test_a_lower_cap_that_is_already_set_stays(card, already, want):
    card["fraction"] = already / 12
    got = card_memory.leave_room_for_the_driver(CARD)
    assert abs(got["cap"] - want * GIB) <= 1 and abs(card["caps"][0] * 12 - want) < 1e-6
    assert got["margin"] == 256 << 20


def test_a_pytorch_that_cannot_say_its_cap_gets_the_margins(card, monkeypatch):
    monkeypatch.delattr(torch.cuda.memory, "get_per_process_memory_fraction")
    assert card_memory.leave_room_for_the_driver(CARD)["cap"] == 11 * GIB - (256 << 20)


def test_nothing_is_capped_on_a_larger_card_when_turned_off_or_without_a_card(card, monkeypatch):
    assert card_memory.leave_room_for_the_driver("cpu") is None
    monkeypatch.setenv(card_memory.MARGIN_ENV, "0")
    assert card_memory.leave_room_for_the_driver(CARD) is None
    monkeypatch.delenv(card_memory.MARGIN_ENV)
    card.update(total=24 * GIB, free=14 * GIB)
    assert card_memory.leave_room_for_the_driver(CARD) is None and card["caps"] == []


def test_a_margin_the_model_does_not_leave_is_refused(card, monkeypatch):
    monkeypatch.setenv(card_memory.MARGIN_ENV, str(7 << 10))         # 12 less 1 outside less 7 is the 4 GiB in use
    with pytest.raises(ValueError, match="less than it already uses"):
        card_memory.leave_room_for_the_driver(CARD)
    assert card["caps"] == []


# ------------------------------------------------------------------------------------------------------- the stream, early

@pytest.mark.parametrize("device, want", [("cuda", ["cuda"]), ("cuda:1", ["cuda:1"]), ("cpu", [])])
def test_offloading_makes_the_copy_stream_when_it_is_set_up(monkeypatch, device, want):
    made = []
    monkeypatch.setattr(offload, "_PREFETCH_STREAMS", {})

    class Stream:                                                    # a class, as the real one: libraries name it in their annotations
        def __init__(self, device=None):
            made.append(str(device))
    monkeypatch.setattr(torch.cuda, "Stream", Stream)

    class Handle:
        def __init__(self, base, device, pin):
            self.device = torch.device(device)

    class Experts(torch.nn.Module):
        pass

    for _ in range(3):                                               # three layers, one stream
        layer = Experts()
        for n in offload._ExpertOffload._names():
            setattr(layer, n, torch.zeros(1))
        offload.enable_expert_offload(layer, device, handle_cls=Handle)
    assert made == want
    if want:                                                         # and it is the one a backward asks for
        assert offload._bpf_copy_stream(torch.device(device)) is offload._PREFETCH_STREAMS[torch.device(device)] and made == want


def test_the_release_waits_for_the_card_before_it_drops_a_copy(monkeypatch):
    """A prefetch may still be writing into what is dropped."""
    did = []

    class Handle:
        staged, _bpf_pending, device = True, False, torch.device(CARD)

        def __init__(self):
            self._bpf_dst = {"a": 1}

        def evict(self):
            did.append("dropped")
    monkeypatch.setattr(offload, "offload_handles", lambda model: [Handle(), Handle()])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: did.append(f"waited for {device}"))
    assert offload.release_staged_experts(None) == 2 and did == [f"waited for {CARD}", "dropped", "dropped"]
