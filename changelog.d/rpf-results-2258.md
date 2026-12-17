### RPF results (#2258): route-plan reuse speeds up the layer-major step on OLMoE and on Mixtral (P2 LICENSED for each), with the same bytes (P1, P4 and P5 HELD)

- **`bench/rpf/RESULTS-rpf.md` reads lane RPF per family, under Amendment 2's rule.** Each box ran P140's configuration
  (expert offload, `enable_fast_train(dgrad=True)`, `layer_major_step`, P140's recipe, one RTX 5090) with
  `E4B_ROUTE_PLAN_REUSE` off and on.
  - **OLMoE-1B-7B-Instruct: P2 LICENSED** (`rpf-olmoe-5090-2`): S 1.1713, 149.61 ms saved per step against a 2.50 ms
    bar, clearing the box's own drift (d 0.0170). The first reading, `rpf-olmoe-5090-1`, read P2 UNTESTED (an `off`
    self-pair of 1.0573, outside [0.97, 1.03]); its numbers stand beside the spare's.
  - **Mixtral-8x7B-Instruct: P2 LICENSED** (`rpf-mixtral-5090-r1`): S 1.0038, 12.11 ms saved per step against a 5.06 ms
    bar, clearing d 0.0028. The box first created as `rpf-mixtral-5090-1` ended NOT_RUN at the launcher's pre-flight
    (Hugging Face bandwidth 12.5 MB/s) and counts toward no cap.
  - **On every box P1, P4 and P5 held:** under e4b's deterministic mode the reuse arms' losses, gradients and final
    adapters are the flag-off arms' bytes; the peak rises by 5.53 MiB at most, against 16 MiB; no recompute routed
    differently.
- **An observation, not attributed:** OLMoE's saving (about 150 ms on a step of about 1.0 s) is about 15 times the sync
  arithmetic's high end, as RPR's Qwen3 readings were far above theirs; Mixtral's (12 ms on a step of about 3.2 s) is
  inside its band.
- **No claim row and no STATUS clause.** The registration allows one claim row per family for this reading and grants no
  STATUS clause; the change-impact contract requires `docs/STATUS.md` to move with any new row, so both rows are
  withheld, as lane RPX's was. The flag stays opt-in.
- **The boxes' directories, byte-identical to the receipt store** with `rpf/` flattened and no links, are under
  `bench/rpf/receipts/`. Their store-only files are listed in each `STORE-ONLY.sha256`. The NOT_RUN box and the
  refused-at-create attempt wrote no box files and are reported in the RESULTS file only.
- **`tests/test_rpf_results.py` re-derives all three verdicts** byte for byte from the committed receipts, checks the
  licence quotes against the registration and its amendments, the kit and the staged copies against the tree, and the
  lane's pins at its frozen commit.
- **This pull request also carries the lane's registration, Amendments 1 and 2 and kit**, byte-identical to
  `registration/rpf` at `d46bf20c`.
