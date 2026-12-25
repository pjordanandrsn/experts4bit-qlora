"""``E4B_CHUNKED_LM_LOSS=auto`` in a layer-major step: one backward holds every micro-batch's fp32 logits, so their sum is held against the card.

The rule alone (:func:`auto_chunks_update`) needs neither a model nor a card. The steps below run a tiny Qwen3-MoE on the CPU with the rows of
the update that ended lane CC12's run on a 12 GB card out of memory: four micro-batches of 1,548 to 1,722 positions, each under the 1 GiB gate,
3.66 GiB together at Qwen3's vocabulary. Only the card's size and the vocabulary the rule counts with are set by hand.
"""
import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")

from experts4bit_qlora.engines import chunked_lm_loss as C  # noqa: E402
from experts4bit_qlora.engines import layer_major as L  # noqa: E402

QWEN3_VOCAB = 151_936
STEP_43 = ((3, 516), (3, 525), (3, 540), (3, 574))          # rows x width: 1,548 / 1,575 / 1,620 / 1,722 positions
POSITIONS = [r * w for r, w in STEP_43]
#: ``total_memory`` as cards report it (bytes): under the size they are sold by, which the rule rounds up to
CARDS = {12: 12_488_000_000, 16: 16_700_000_000, 24: 25_300_000_000, 32: 33_700_000_000}
VOCAB = 97


@pytest.mark.parametrize("tokens, chunked_on", [
    (POSITIONS, (12, 16)),                                  # 3.66 GiB
    ([1766] * 4, (12, 16)),                                 # 4.00: the most four micro-batches under the gate can hold
    ([1766] * 8, (12, 16, 24, 32)),                         # 8.00
    ([1050] * 8, (12, 16)),                                 # 4.75, just under a fifth of 24 GiB
    ([1070] * 8, (12, 16, 24)),                             # 4.84, just over it
    ([800] * 16, (12, 16, 24, 32)),                         # 7.24: short rows, many micro-batches
    ([1000] * 4, (12,)),                                    # 2.26: under a fifth of 12 GiB, but the card has only 1 GiB beyond 11
    ([2048] * 4, ()),                                       # chunked for their own size: they hold nothing
    ([2048, 2048, 1766, 1766], (12,)),                      # two hold 2.00
    ([1605, 1761, 1992, 2013], (12,)),                      # CC12's step 91: two hold 1.91, and it ran out of memory on 12 GB with them whole
    ([1765, 1970, 1828, 2020], ()),                         # its step 78: one holds 1.00, and it ran
    ([883, 883, 2048, 2048], ()),                           # 1,766 positions together: the most that stays whole on 12 GB
    ([883, 884, 2048, 2048], (12,)),                        # one more
    ([800, 800, 2048, 2048], ()),                           # two short ones may both stay whole: the limit is on bytes, not on how many
    ([1766], ()), ([1000], ()), ([], ()),                   # one alone is as in the stock loop
])
def test_the_rule_on_cards_of_four_sizes(tokens, chunked_on):
    assert tuple(g for g, size in CARDS.items() if C.auto_chunks_update(tokens, QWEN3_VOCAB, size)) == chunked_on


def test_one_micro_batch_alone_is_decided_by_its_own_size_on_any_card():
    for gib in (1, 2, 4, 12):
        assert not C.auto_chunks_update([1766], QWEN3_VOCAB, gib << 30)


def test_two_cards_of_one_kind_choose_alike():
    """What a card reports moves with its driver and error correction; the rule counts whole GiB. 1,766 positions are just under 1 GiB."""
    for size in (11.1 * 2**30, 11.63 * 2**30, 12 * 2**30):
        assert C.auto_chunks_update([883, 884], QWEN3_VOCAB, size) and not C.auto_chunks_update([883, 883], QWEN3_VOCAB, size)


def test_the_limit_by_card_size():
    """A fifth of the card from 14 GB on; below that what it has beyond 11 GiB; never under one micro-batch's own gate."""
    got = {g: C._update_limit(g << 30, C.AUTO_MIN_LOGITS_BYTES) for g in (4, 8, 11, 12, 13, 14, 16, 24, 32)}
    assert {g: card for g, (_, card) in got.items()} == {g: g for g in got}
    assert {g: limit / 2**30 for g, (limit, _) in got.items()} == pytest.approx(
        {4: 1, 8: 1, 11: 1, 12: 1, 13: 2, 14: 2.8, 16: 3.2, 24: 4.8, 32: 6.4})


def _model(setting="auto", seed=0, gate_vocab=QWEN3_VOCAB):
    cfg = tr.Qwen3MoeConfig(hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2,
                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=16, vocab_size=VOCAB,
                            max_position_embeddings=1024, decoder_sparse_step=1)
    torch.manual_seed(seed)
    m = tr.Qwen3MoeForCausalLM(cfg)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.config.use_cache = False
    m.train()
    if setting != "0":
        C.enable_chunked_lm_loss(m, C.DEFAULT_CHUNK, min_logits_bytes=C.AUTO_MIN_LOGITS_BYTES if setting == "auto" else None)
        m._e4b_chunked_lm_loss.vocab = gate_vocab
    return m


def _batches(shapes=STEP_43):
    g = torch.Generator().manual_seed(7)
    ids = [torch.randint(1, VOCAB, s, generator=g) for s in shapes]
    return [{"input_ids": i, "labels": i.clone()} for i in ids]


@pytest.fixture
def card(monkeypatch):
    def size(gib):
        monkeypatch.setattr(C, "_card_bytes", lambda device: None if gib is None else CARDS[gib])
    size(None)
    return size


def _step(m, batches=None, **kw):
    """One step: its losses, its gradients, and how many of its losses were chunked / whole (the guard's not counted)."""
    batches = _batches() if batches is None else batches
    before, seen = dict(C.CHUNKED_LM_LOSS_STATS), {}
    forward = L._forward

    def last(*a, **k):
        seen.update(C.CHUNKED_LM_LOSS_STATS)
        return forward(*a, **k)
    L._forward = last
    try:
        losses = L.layer_major_step(m, batches, [1 / len(batches)] * len(batches), handles=[], **kw)
    finally:
        L._forward = forward
    now = C.CHUNKED_LM_LOSS_STATS
    grads = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    return losses, grads, tuple(now[k] - seen[k] for k in ("chunked_calls", "small_calls")), \
        tuple(now[k] - before[k] for k in ("updates_chunked", "updates_whole"))


@pytest.fixture
def marked(monkeypatch):
    """A loss in pieces reads a thousandth higher. Its real difference is in the last digits, and whether it shows depends on the rows."""
    pieces = C.chunked_causal_lm_loss
    monkeypatch.setattr(C, "chunked_causal_lm_loss", lambda *a, **k: pieces(*a, **k) * 1.001)


@pytest.mark.parametrize("gib, chunked", [(12, True), (16, True), (24, False), (32, False), (None, False)])
@pytest.mark.parametrize("moe_group", [1, 2])
def test_a_first_step_takes_one_loss_for_its_guard_and_itself(card, marked, gib, chunked, moe_group):
    """The first step of a model compares its losses with the stock forward's. Each micro-batch alone is under the gate, so a guard that did
    not follow the step's choice would hold pieces against whole logits."""
    m = _model()
    card(gib)
    _, _, losses, updates = _step(m, moe_group=moe_group)
    assert losses == ((4, 0) if chunked else (0, 4))
    assert updates == ((0, 0) if gib is None else (1, 0) if chunked else (0, 1))
    assert m._e4b_chunked_lm_loss.min_bytes == C.AUTO_MIN_LOGITS_BYTES      # the gate is back after the step
    if moe_group > 1:                                                       # its guard records the grouped losses' distance
        assert L.XMB_STATS["guard"]["max_rel_diff"] < 1e-5


@pytest.mark.parametrize("moe_group", [1, 2])
def test_a_guard_with_a_choice_of_its_own_would_stop_a_sound_run(card, marked, monkeypatch, moe_group):
    """The mistake the test above is for: the guard's stock forwards by each micro-batch's own size, the step by the sum."""
    m, guard = _model(), L._guard_forwards
    card(12)

    def alone(model, *a):
        st, model._e4b_chunked_lm_loss.min_bytes = model._e4b_chunked_lm_loss, C.AUTO_MIN_LOGITS_BYTES
        try:
            return guard(model, *a)
        finally:
            st.min_bytes = None
    monkeypatch.setattr(L, "_guard_forwards", alone)
    if moe_group == 1:
        with pytest.raises(L.LayerMajorDriftError):
            _step(m)
    else:                                                                   # grouped losses are recorded, not refused
        _step(m, moe_group=2)
        assert L.XMB_STATS["guard"]["max_rel_diff"] > 5e-4


def test_the_loss_and_the_gradients_are_the_same_either_way(card):
    card(12)
    pieces, g12, n, _ = _step(_model())
    card(24)
    whole, g24, k, _ = _step(_model())
    assert (n, k) == ((4, 0), (0, 4))
    for a, b in zip(pieces, whole):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=0)
    assert g12.keys() == g24.keys() and len(g12) > 5
    for name in g24:
        torch.testing.assert_close(g12[name], g24[name], rtol=1e-4, atol=1e-7, msg=name)


@pytest.mark.parametrize("setting, losses", [("1", (4, 0)), ("0", (0, 0))])
@pytest.mark.parametrize("gib", [12, 32])
def test_an_explicit_setting_is_obeyed_on_any_card(card, setting, losses, gib):
    card(gib)
    _, _, n, updates = _step(_model(setting))
    assert n == losses and updates == (0, 0)


def test_one_micro_batch_and_the_stock_loop_are_as_before(card):
    card(12)
    m = _model()
    assert _step(m, _batches(STEP_43[3:]))[2] == (0, 1)     # under the gate: whole
    assert _step(m, _batches(((4, 512),)))[2] == (1, 0)     # 2,048 positions: chunked for its own size
    small = C.CHUNKED_LM_LOSS_STATS["small_calls"]
    for b in _batches():                                    # each backward frees its logits before the next forward
        m(**b).loss.backward()
    assert C.CHUNKED_LM_LOSS_STATS["small_calls"] == small + 4


@pytest.mark.parametrize("gib, held", [(24, 4), (12, 0)])
def test_what_is_alive_when_the_backward_starts(card, monkeypatch, gib, held):
    """The reason for the rule, counted: whole logits of every micro-batch are alive as the one backward starts, and none in pieces."""
    from torch.utils._python_dispatch import TorchDispatchMode

    m = _model()
    card(gib)
    _step(m)                                                # the guard's own forwards are over
    refs, alive = [], []

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dim() == 2 and out.shape[1] == VOCAB and out.shape[0] in POSITIONS:
                s = out.untyped_storage()
                refs.append((s._cdata, torch.multiprocessing.reductions.StorageWeakRef(s)))
            return out
    backward = torch.Tensor.backward

    def count(self, *a, **k):
        alive.append(len({p for p, r in refs if not r.expired()}))
        return backward(self, *a, **k)
    monkeypatch.setattr(torch.Tensor, "backward", count)
    with Watch():
        L.layer_major_step(m, _batches(), [0.25] * 4, handles=[])
    assert alive == [held]


def test_the_limit_a_snapshot_records(card):
    for gib, want in ((None, None), (12, 12 * 2**30 // 5), (24, 24 * 2**30 // 5)):
        card(gib)
        assert C.update_logits_limit(_model()) == want
        assert C.update_logits_limit(_model("1")) is None and C.update_logits_limit(_model("0")) is None


def test_the_gate_comes_back_when_a_step_fails(card):
    card(12)
    m = _model()
    with pytest.raises(RuntimeError, match="in the middle"):
        with C.update_loss(m, _batches()):
            assert m._e4b_chunked_lm_loss.min_bytes is None
            raise RuntimeError("in the middle")
    assert m._e4b_chunked_lm_loss.min_bytes == C.AUTO_MIN_LOGITS_BYTES


def test_one_line_says_which_loss_and_why(card, capsys):
    m = _model()
    C.enable_chunked_lm_loss(m, C.DEFAULT_CHUNK, verbose=True, min_logits_bytes=C.AUTO_MIN_LOGITS_BYTES)     # as the trainer does
    m._e4b_chunked_lm_loss.vocab = QWEN3_VOCAB
    card(12)
    for _ in range(2):
        _step(m)
    card(24)
    _step(m, _batches(((4, 512),) + STEP_43[1:]))
    said = [x.removeprefix("[e4b.chunked_lm_loss] ") for x in capsys.readouterr().out.splitlines() if "this update" in x]
    assert said == [
        "E4B_CHUNKED_LM_LOSS=auto: this update takes its losses in chunks, since its one backward would hold 3.66 GiB of fp32 logits, over "
        "the limit of 2.40 GiB on a 12 GiB card",
        "E4B_CHUNKED_LM_LOSS=auto: this update takes whole logits, since its one backward holds 2.78 GiB of fp32 logits, within the limit of "
        "4.80 GiB on a 24 GiB card; 1 of 4 micro-batches in chunks for their own size"]


def test_the_size_read_is_that_of_the_card_the_head_is_on(monkeypatch):
    asked = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: asked.append(d) or type("Card", (), {"total_memory": 5})())
    assert C._card_bytes(torch.device("cuda:1")) == 5 and asked == [torch.device("cuda:1")]
    assert C._card_bytes(torch.device("cpu")) is None
