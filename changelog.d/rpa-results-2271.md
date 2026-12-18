### RPA results (#2271): route-plan reuse's gain is the host read of the plan's sizes, not the plan build (P2 and P3 FALSIFIED, P1, P4 and P5 HELD; bench and tests only)

- **`bench/rpa/RESULTS-rpa.md` reads lane RPA's one box, `rpa-5090-1`** (one RTX 5090). On P140's configuration
  (Qwen3-30B-A3B under expert offload, `enable_fast_train(dgrad=True)`, `layer_major_step` at `moe_group=1`), it split
  RPR's step-time saving (`E4B_ROUTE_PLAN_REUSE=1`, #2248; S 1.234 on this box) between the two things reuse removes
  from each checkpoint recompute, with four arms interleaved inside every training step.
  - **Removing only the host read** of the plan's group sizes recovered 96.8% and 95.7% of the saving (P3 FALSIFIED).
  - **Removing only the argsort and the division** recovered none of it (-1.0% and -0.1%; P2 FALSIFIED).
  - **The two add up** (95.7% and 95.6%; P4 HELD); the rest, about 4%, is in neither single removal.
  - Every arm, reuse included, left the losses and adapter gradients byte-identical under the deterministic mode (P1
    HELD), and the route check stayed silent (P5 HELD).
  - Reported only: on an idle device the read alone costs about 31 us of device time, against about 3.3 ms saved per
    recompute pass by removing it, which fits the registration's stall model. The registration does not license that
    mechanism, only the share.
- **No claim row, no STATUS clause and no default move:** the registration grants none (RPA says where RPR's gain comes
  from on this box; RPR's lane owns its speed). `E4B_ROUTE_PLAN_REUSE` stays opt-in. The follow-up the registration names
  for this outcome, a read of the sizes that does not stall the host, is #2287.
- **The box's directory**, byte-identical to the receipt store, is under `bench/rpa/receipts/rpa-5090-1/`. Its
  store-only files are listed in `STORE-ONLY.sha256`.
- **`tests/test_rpa_results.py` re-derives the verdict** from the committed receipts byte for byte on any platform, and
  checks the licence rows and every quotation against the registration, the kit and the staged copies against the tree,
  and that no claim row or STATUS clause names RPA.
- **This pull request also carries the lane's registration, Amendment 1 and kit**, byte-identical to `registration/rpa`
  at `0fd9fd7c`.
