### DSK results (#2241): the down-projection skip keeps the bytes it should (P1, P4 and P5 HELD), but does not speed up P140's step by the bar (P2 NO_GAIN)

- **`bench/dsk/RESULTS-dsk.md` reads lane DSK's one RTX 5090 box, `dsk-5090-1`.** It ran P140's configuration
  (Qwen3-30B-A3B under expert offload, `enable_fast_train(dgrad=True)`, P140's recipe) with `E4B_DOWN_SKIP` off and on,
  under `layer_major_step` and the stock loop. It installed `main`'s package tree at #2261's merge, and its reading is
  VALID.
  - **P2 NO_GAIN:** S_L 0.9959 against the licence bar of 1.0204, with both self-pairs inside [0.99, 1.01] (0.9971 and
    1.0008). The design study's expected ratio of about 0.94 did not appear: the `on` medians were 1.1 and 10.9 ms above
    the `off` ones on a 2.67 s step. No mechanism is offered.
  - **P1 HELD in both loops:** under e4b's deterministic mode every step-0 loss and the last decoder layer's four
    expert-adapter gradients are the flag-off arms' bytes, and each mode reproduces itself. The other 188 adapter
    gradients differ by up to 2.15 % normwise at step 0, as registered (reported, no bar).
  - **P4 HELD:** the layer-major peak is 15.81 MiB lower with the skip on; the stock loop's is unchanged.
  - **P5 HELD:** no probe or zero-weight check fired, and the skip engaged on all 192 recomputes of every flag-on step.
  - **Reported:** S_A 0.9979 (stock); the census 0 and -4 flagged syncs against the registered -1 and -4; held-out
    deltas 0.0109 (layer-major) and 0.0064 (stock).
- **No claim row and no STATUS clause.** The registration grants them only to P2 LICENSED with P1 and P5 HELD; for P2
  NO_GAIN it grants a note in `RESULTS-dsk.md`. `E4B_DOWN_SKIP` stays opt-in, default off.
- **The box's directory, byte-identical to the receipt store** with no links, is under `bench/dsk/receipts/dsk-5090-1/`.
  Its store-only files are listed in `STORE-ONLY.sha256`.
- **`tests/test_dsk_results.py` re-derives the verdict** byte for byte from the committed receipts. It also checks the
  licence quotes against the registration, and the staged kit copies against the tree and the receipt.
- **This pull request also carries the lane's registration and kit**, byte-identical to `registration/dsk`, under
  AGENTS.md §10's one pull request for a lane on code already on `main`.
- **The kit's driver and runner take the cross-lane rules** that CI applies to a new kit, after the box ran, in the forms
  lane RPR's copy of the kit took:
  - `dsk_drive.sh` exits through `bench/common/drive_tail.sh`, decides a dead lane by launch identity
    (`bench/common/lane_liveness.sh`), and fetches with `--no-links` and a link refusal;
  - `dsk_run.sh` carries the pre-install guard fit (rc 41).

  No arm, count, bar or reducer changes. The runner and the pin the box ran are committed in its receipt directory, and
  the results test checks them there.
