### BPF results (#2273): the backward prefetch keeps every byte (P1, P1x, P1g, P1s, P3 and P4 HELD), but does not speed up P140's step by the bar (P2 NO_GAIN)

- **`bench/bpf/RESULTS-bpf.md` reads lane BPF's one RTX 5090 reading, `bpf-5090-4`.** It ran P140's configuration
  (Qwen3-30B-A3B under expert offload, `enable_fast_train(dgrad=True)`, P140's recipe, `layer_major_step` at
  `moe_group=1`, route-plan reuse on) with `E4B_BACKWARD_PREFETCH` off and on. It installed the lane head, whose package
  tree is `main`'s at the 0.59.0 release plus this change, and its reading is VALID.
  - **P2 NO_GAIN:** S 0.9946 and 0.9959 against the licence bar of 1.05, with both self-pairs inside [0.98, 1.02] (1.0012
    and 1.0019). The design's band of [1.10, 1.40] did not appear. The prefetch did run: every timed flag-on step issued
    and consumed all 47 prefetches, the device waited on none of them (median stall 0.0 ms), and the hidden fraction read
    -0.0231 and -0.0176 against the box's own 0.5755 s of staging.
  - **Reported:** a prefetched copy took as long as a synchronous one (about 12.25 ms), about 577 ms of copy per step
    left the compute stream with a median of 608.3 ms of slack, and the wall did not move (2.4478 s off, 2.4629 s on).
    On this host the step reads as host-bound, an outcome the registration's design named. No other host was measured.
  - **P1, P1x and P4 HELD:** under e4b's deterministic mode the losses, adapter gradients, adapters and held-out loss are
    the flag-off arms' bytes, at `moe_group=1` and at `moe_group=4`.
  - **P1g and P1s HELD:** outside it, the speed run's step-0 gradients show no gross difference (0.0211 against the bar
    0.0617), and every speed-run loss is the flag-off arm's bits.
  - **P3 HELD:** the timed-step peak is 274,143,232 B higher with the flag on, under the bar of one staging plus 16 MiB
    (356,515,840 B).
- **Three earlier ids measured nothing** (`bpf-5090-1` refused at its premise, fixed by Amendment 1; `bpf-5090-2` and
  `bpf-5090-3` never started on their hosts, Amendments 2 and 3). The lane spent USD 1.32.
- **No claim row and no STATUS clause.** The registration grants them only to P2 LICENSED; for P2 NO_GAIN it grants a
  RESULTS note, and the change may merge opt-in with it. `E4B_BACKWARD_PREFETCH` stays opt-in, default off.
- **The box's directory, byte-identical to the receipt store** with no links, is under `bench/bpf/receipts/bpf-5090-4/`.
  Its store-only files are listed in `STORE-ONLY.sha256`. `tests/test_bpf_results.py` re-derives the verdict byte for
  byte from the committed receipts, and checks the licence quotes against the registration and the staged kit copies
  against the tree.
