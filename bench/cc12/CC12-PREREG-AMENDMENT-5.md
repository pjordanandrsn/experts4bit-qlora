# CC12 amendment 5 (2026-12-25): the one repeat of both boxes, on the corrected package

Work item: #2352. It is registered when this file is on `registration/cc12`, before its boxes run. It changes the package and the run ids of
[amendment 4](CC12-PREREG-AMENDMENT-4.md), and nothing else.

## Why

Both boxes, `cc12-5070m-1` and `cc12-3060m-1`, ended before their first step, by one fault in the package: VOID, and no reading of the steps or
of the margin. Neither ran out of memory. The function that keeps the margin asked PyTorch what limit was already set, and named the card
`cuda`, as the trainer does. PyTorch takes that name everywhere else in this package, but reads and sets this limit only for a card named by its
number, and raised a `ValueError`.

The rehearsals did not show it: on a CPU they had replaced those PyTorch functions, and the replacements took any name.

## What changes

- **The package** gives PyTorch the card's number in every one of these calls. It is package tree
  `226ab88a00e64c8c873bcb52abac182c9e5d36cf`, that of `main` at `5c98c9d4a` with this change.
- **`main` has moved** since the first boxes, by #2382. It mends fused attention's cache and rotary embedding with newer versions of transformers.
  By its source, training with 5.18.0, which the boxes use, takes the same path as before.
- **The run ids** are `cc12-5070m-2` and `cc12-3060m-2`. They are the one repeat that amendment 4 allows each card. There is no other.
- **The tests** now run PyTorch's own functions and replace only what lies under them. The old package fails there with the box's own error.

The 19 steps, the watch, the bars, the readings, what each outcome allows and what is expected are amendment 4's, word for word.

## Seen before this was written

Both boxes loaded the model and ran the first evaluation. No step ran, so nothing was seen of what the bars are about, and no bar moves.

| when the margin was to be set | RTX 5070 | RTX 3060 |
|---|---|---|
| free on the card | 727 MiB | 1,006 MiB |
| reserved by PyTorch | 10,746 MiB | 10,746 MiB |
| outside PyTorch | 340 MiB | 211 MiB |
| of it, what making the copy stream took | 68 MiB | 20 MiB |

So on both there was room for the margin before the first step. The watch took 9.0 and 8.5 samples a second. On the RTX 3060 it twice had none for
over 5 s, 8.0 and 5.6 s, both in the first evaluation, which comes before the stretch that is read. A gap like that after the cap reads UNREAD, as
registered.

## Budget

At most $0.60 for the RTX 5070 and $0.53 for the RTX 3060, inside the plan's $3, of which $1.81 is used: at most $2.94 in all.
