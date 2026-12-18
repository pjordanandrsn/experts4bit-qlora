# XN3 pre-registration, Amendment 1: the first box is void; the spare runs on main's new package tree

Lane XN3 (#2253). Written on 2026-12-17, after `xn3-5090-1` finished and before `xn3-5090-2` exists. Pushed alone on
`registration/xn3`. `XN3-PREREG.md` is not edited.

## What happened

`XN3-PREREG.md`, "Runs, cost and the guards", reads: "if the lane head's package tree is not `47e45d01`, or `main`'s
package tree when the kit merges is not the one the box installed, the run is void."

`xn3-5090-1` installed package tree `47e45d01`. It launched at 15:55Z. While it ran, #2261 merged into `main` at
16:53Z. That change adds `engines/down_skip.py` behind `E4B_DOWN_SKIP=1`. It also adds hooks in `engines/fast.py` and
`engines/ckpt_offload.py`, which are no-ops with the flag unset. Since then, `main`'s package tree has been `5a782e95`.
`47e45d01` can no longer be `main`'s tree when this kit merges.

**`xn3-5090-1` is therefore VOID**, by the clause above. Its numbers are reported beside the spare's, never in their
place, and they are not read.

## The change

- **The pinned tree for the spare is `5a782e95`**, `main`'s tree after #2261. The launch clause reads with `5a782e95` in
  place of `47e45d01`:
  - if `xn3-5090-2`'s lane head's package tree is not `5a782e95`, the run is void;
  - if `main`'s package tree when the kit merges is not the one the box installed, the run is void.
- **Run ids:** `xn3-5090-2`, the registered spare, is the reading. The lane head is this branch with `main` merged in.
- **Nothing else changes.** The recipe, the arms, K = 12, the planning sigma, every reading's rule and bar, the
  predictions, the gross checks, the deterministic pair, the box, the exclusions and the cost are as registered.
  `E4B_DOWN_SKIP` is unset on the box, as every flag the kit does not name is.
- **This attributes nothing.** `xn3-5090-1`'s reading is not used to set or move any bar, and this amendment is not
  written because of what that reading said.
