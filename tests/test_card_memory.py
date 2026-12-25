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


@pytest.fixture
def card(monkeypatch):
    """A card's figures, and the caps asked of it."""
    monkeypatch.delenv(card_memory.MARGIN_ENV, raising=False)
    now = {"total": 12 * GIB, "free": 2 * GIB, "reserved": 9 * GIB, "allocated": 4 * GIB, "caps": [], "fraction": 1.0}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (now["free"], now["total"]))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: now["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: now["allocated"])
    monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda d=None: now["fraction"], raising=False)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, d=None: now["caps"].append((f, d)))
    return now


def test_the_cap_leaves_the_margin_and_what_is_outside_pytorch(card):
    got = card_memory.leave_room_for_the_driver("cuda")
    assert got == {"total": 12 * GIB, "outside": GIB, "margin": 256 << 20, "cap": 11 * GIB - (256 << 20)}
    ((fraction, device),) = card["caps"]
    assert int(fraction * got["total"]) == got["cap"] and device == torch.device("cuda")
    assert got["cap"] + got["outside"] + got["margin"] == got["total"]


@pytest.mark.parametrize("already, want", [(9.5, 9.5), (10.75, 10.75), (11.5, 10.75)])
def test_a_lower_cap_that_is_already_set_stays(card, already, want):
    card["fraction"] = already / 12
    got = card_memory.leave_room_for_the_driver("cuda")
    assert abs(got["cap"] - want * GIB) <= 1 and abs(card["caps"][0][0] * 12 - want) < 1e-6
    assert got["margin"] == 256 << 20


def test_a_pytorch_that_cannot_say_its_cap_gets_the_margins(card, monkeypatch):
    monkeypatch.delattr(torch.cuda.memory, "get_per_process_memory_fraction")
    assert card_memory.leave_room_for_the_driver("cuda")["cap"] == 11 * GIB - (256 << 20)


def test_nothing_is_capped_on_a_larger_card_when_turned_off_or_without_a_card(card, monkeypatch):
    assert card_memory.leave_room_for_the_driver("cpu") is None
    monkeypatch.setenv(card_memory.MARGIN_ENV, "0")
    assert card_memory.leave_room_for_the_driver("cuda") is None
    monkeypatch.delenv(card_memory.MARGIN_ENV)
    card.update(total=24 * GIB, free=14 * GIB)
    assert card_memory.leave_room_for_the_driver("cuda") is None and card["caps"] == []


def test_a_margin_the_model_does_not_leave_is_refused(card, monkeypatch):
    monkeypatch.setenv(card_memory.MARGIN_ENV, str(7 << 10))         # 12 less 1 outside less 7 is the 4 GiB in use
    with pytest.raises(ValueError, match="less than it already uses"):
        card_memory.leave_room_for_the_driver("cuda")
    assert card["caps"] == []


# ------------------------------------------------------------------------------------------------------- the stream, early

@pytest.mark.parametrize("device, want", [("cuda", ["cuda"]), ("cuda:1", ["cuda:1"]), ("cpu", [])])
def test_offloading_makes_the_copy_stream_when_it_is_set_up(monkeypatch, device, want):
    made = []
    monkeypatch.setattr(offload, "_PREFETCH_STREAMS", {})
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: made.append(str(device)) or object())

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
