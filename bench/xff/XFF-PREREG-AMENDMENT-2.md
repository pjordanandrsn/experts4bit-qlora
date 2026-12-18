# XFF, Amendment 2 (2026-12-18): the controller's token check reads the Hub's new flag; `xff-mixtral-5090-1` refused before its install

Dated amendment to `bench/xff/XFF-PREREG.md`, pushed alone on `registration/xff` before the run it affects. The predictions,
the bars, the arms, the order of the processes, the box and the guards do not move.

## What happened to `xff-mixtral-5090-1`

`xff-mixtral-5090-1` was launched on 2026-12-18 from `registration/xff` with `main` at `40fe40169f7f5a3dd93bbef988fd74c5e4de6bfd`
(the 0.59.0 release) merged in. On the controller, `bench/common/token_scope.py` called the Hugging Face token
unverified, so the driver staged none ("token unverified, staging none"), and the box refused before its paid install
because Mixtral's repository is gated ("no hf token staged"). The launcher recorded HARNESS_ERROR at 0.022 USD. Nothing was
installed or measured.

The cause is on the Hub's side: its `whoami-v2` answer now carries a boolean `canReadGatedRepos` inside a fine-grained
token's `fineGrained` block, beside `global` and `scoped`, and the check required exactly those two keys. The same
token was staged on 2026-12-17.

## The change

`bench/common/token_scope.py` accepts that one flag when it is a boolean; every permission check is unchanged, and any
other new key or a non-boolean value stays unverified (`tests/test_token_scope.py`). This is the same commit as the
fix proposed for `main` (experts4bit-qlora#2285). Against the live Hub, with the controller's token, the check now
reads the token as read-only.

## The run id

The registration's flicker rule: an id refused by the box before any measurement is consumed and is not an attempt.
`xff-mixtral-5090-1` is consumed, does not count toward the stop rule, and the reading moves to the spare `xff-mixtral-5090-2`.
