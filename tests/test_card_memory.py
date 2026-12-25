# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``engines/card_memory.py``: which errors count as the card being out of memory, and the margin kept for the driver.

CPU only, on stand-ins for the card's figures. What CUDA takes for itself on a real card, and what the cap costs in time, is not tested here."""
import pytest

torch = pytest.importorskip("torch")

from cuda_card import Card, put_under  # noqa: E402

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

def test_there_is_a_margin_only_where_one_is_asked_for(monkeypatch):
    monkeypatch.delenv(card_memory.MARGIN_ENV, raising=False)
    assert card_memory.margin_bytes() == 0
    for asked, want in (("", 0), (" ", 0), ("0", 0), ("100", 100), ("256", 256)):
        monkeypatch.setenv(card_memory.MARGIN_ENV, asked)
        assert card_memory.margin_bytes() == want << 20


@pytest.mark.parametrize("total", [12, 16, 24, 32])
def test_no_card_is_capped_unasked_and_every_card_is_when_asked(monkeypatch, total):
    card = put_under(monkeypatch, Card(total=total * GIB, free=60 << 20, reserved=(total - 1) * GIB, allocated=4 * GIB, gives_back=6 * GIB))
    for unasked in (None, "", "0"):
        if unasked is None:
            monkeypatch.delenv(card_memory.MARGIN_ENV, raising=False)
        else:
            monkeypatch.setenv(card_memory.MARGIN_ENV, unasked)
        assert card_memory.leave_room_for_the_driver("cuda") is None and card["did"] == [] == card["caps"]          # nor is its cache touched
    monkeypatch.setenv(card_memory.MARGIN_ENV, "256")
    assert card_memory.leave_room_for_the_driver("cuda")["margin"] == 256 << 20 and card["did"] == ["emptied", "capped"]


@pytest.mark.parametrize("bad", ["-1", "1.5", "auto", "256MiB"])
def test_another_value_is_refused(monkeypatch, bad):
    monkeypatch.setenv(card_memory.MARGIN_ENV, bad)
    with pytest.raises(ValueError, match=card_memory.MARGIN_ENV):
        card_memory.margin_bytes()


CARD = "cuda:1"                                                       # and card 0 is the current one: every question has to name this one


@pytest.fixture
def card(monkeypatch):
    monkeypatch.setenv(card_memory.MARGIN_ENV, "256")
    return put_under(monkeypatch, Card(1, current=0, total=12 * GIB, free=2 * GIB, reserved=9 * GIB, allocated=4 * GIB))


@pytest.mark.parametrize("device, number, current", [
    ("cuda", 1, 1), ("cuda", 0, 0), (torch.device("cuda"), 1, 1), ("cuda:0", 0, 1), (torch.device("cuda:0"), 0, 1), (0, 0, 1), ("cuda:1", 1, 0), (1, 1, 0)])
def test_however_the_card_is_named_its_limit_is_read_and_set(monkeypatch, device, number, current):
    """PyTorch takes ``cuda`` without a number everywhere but where this limit is read and set. The trainer says ``cuda``."""
    monkeypatch.setenv(card_memory.MARGIN_ENV, "256")
    card = put_under(monkeypatch, Card(number, current, total=12 * GIB, free=2 * GIB, reserved=9 * GIB, allocated=4 * GIB, fraction=8 / 12))
    got = card_memory.leave_room_for_the_driver(device)
    assert abs(got["cap"] - 8 * GIB) <= 1 and [round(f * 12, 6) for f in card["caps"]] == [8.0]
    assert card.current == number                                     # PyTorch's doing: 2.8.0 leaves the card it was asked about the current one


def test_code_that_runs_on_the_cpu_is_refused_what_its_card_would_be(monkeypatch):
    card = put_under(monkeypatch, Card(), cpu_is="cuda")
    assert torch.cuda.memory_allocated("cpu") == card["allocated"] and torch.cuda.current_stream(torch.device("cpu")) is None
    with pytest.raises(ValueError, match="specified index"):
        torch.cuda.set_per_process_memory_fraction(0.5, torch.device("cpu"))


def test_the_cards_questions_go_through_pytorchs_own_functions(card):
    for name in ("mem_get_info", "memory_reserved", "memory_allocated", "get_per_process_memory_fraction", "set_per_process_memory_fraction", "empty_cache"):
        f = getattr(torch.cuda.memory, name)
        assert f.__code__.co_filename.replace("\\", "/").endswith("torch/cuda/memory.py") and getattr(torch.cuda, name, f) is f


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


def test_nothing_is_capped_without_a_card(card):
    assert card_memory.leave_room_for_the_driver("cpu") is None and card["caps"] == []


def test_a_margin_the_model_does_not_leave_is_refused(card, monkeypatch):
    monkeypatch.setenv(card_memory.MARGIN_ENV, str(7 << 10))         # 12 less 1 outside less 7 is the 4 GiB in use
    with pytest.raises(ValueError, match="less than it already uses"):
        card_memory.leave_room_for_the_driver(CARD)
    assert card["caps"] == []


# ------------------------------------------------------------------------------------------------------- the stream, early

@pytest.mark.parametrize("device, want", [("cuda", ["stream on 0"]), ("cuda:1", ["stream on 1"]), ("cpu", [])])
def test_offloading_makes_the_copy_stream_when_it_is_set_up(monkeypatch, device, want):
    made = put_under(monkeypatch, Card())["did"]
    monkeypatch.setattr(offload, "_PREFETCH_STREAMS", {})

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


def test_the_release_waits_for_the_card_before_it_drops_a_copy(card, monkeypatch):
    """A prefetch may still be writing into what is dropped."""
    did = card["did"]

    class Handle:
        staged, _bpf_pending, device = True, False, torch.device(CARD)

        def __init__(self):
            self._bpf_dst = {"a": 1}

        def evict(self):
            did.append("dropped")
    monkeypatch.setattr(offload, "offload_handles", lambda model: [Handle(), Handle()])
    assert offload.release_staged_experts(None) == 2 and did == ["waited", "dropped", "dropped"]
