# XMF, Amendment 1 (2026-12-18): the controller's token check reads the Hub's new flag; `xmf-mixtral-5090-1` refused before its install

Dated amendment to `bench/xmf/XMF-PREREG.md`, pushed alone on `registration/xmf` before the run it affects. The predictions,
the bars, the arms, the order of the processes, the box and the guards do not move.

## What happened to `xmf-mixtral-5090-1`

`xmf-mixtral-5090-1` was launched on 2026-12-18 from `registration/xmf` with `main` at `40fe40169f7f5a3dd93bbef988fd74c5e4de6bfd`
(the 0.59.0 release) merged in. On the controller, `bench/common/token_scope.py` called the Hugging Face token
unverified, so the driver staged none ("token unverified, staging none"), and the box refused before its paid install
because Mixtral's repository is gated ("no hf token staged"). The launcher recorded HARNESS_ERROR at 0.055 USD. Nothing was
installed or measured.

The cause is on the Hub's side: its `whoami-v2` answer now carries a boolean `canReadGatedRepos` inside a fine-grained
token's `fineGrained` block, beside `global` and `scoped`, and the check required exactly those two keys. The same
token was staged on 2026-12-17.

## The change

`bench/common/token_scope.py` accepts that one flag when it is a boolean; every permission check is unchanged, and any
other new key or a non-boolean value stays unverified (`tests/test_token_scope.py`). This is the same commit as the
fix proposed for `main` (experts4bit-qlora#2285). Against the live Hub, with the controller's token, the check now
reads the token as read-only.

## The run id, the caps and the pre-run note

- **The outcome class** (Runs, cost and the guards, 3): "no Hugging Face token staged, rc 27" is a box that did not
  start. It is not a started box, so it is no strike against Mixtral (Runs 4).
- **The next Mixtral box is the retry id `xmf-mixtral-5090-r1`** (Runs 2: retry ids are for a box after one that was
  created but did not start). `xmf-mixtral-5090-1` is consumed.
- **The caps:** the lane's spend so far (0.055 USD, with `xmf-olmoe-5090-1` still running, worst case 2.90 USD) plus
  `xmf-mixtral-5090-r1`'s worst case (5.95 USD) is at most 8.91 USD, within the lane's 10 USD; no box exceeds 6 USD.
- **The pre-run note** (Runs 1): `xmf-mixtral-5090-r1` launches from a later head than `xmf-olmoe-5090-1`. Since that
  head, nothing on the measured path changed (`engines/layer_major.py`, `fast.py`, `ckpt_offload.py`, `offload.py`, the
  loader and the kit's box and runner): the commits are this amendment and `bench/common/token_scope.py` with its test,
  both on the controller only. The note says so on #2277 before the launch.
