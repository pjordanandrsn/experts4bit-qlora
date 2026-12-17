### RFM's reducer: at Amendment 5's fixture, P1 is a description, as registered (bench and tests only; #2199)

- `bench/rfm/rfm_reduce.py` now follows Amendment 5's rule that P1 at the 4,096-token fixture is "reported, not a
  verdict". A P1 that the rule reads HELD or FALSIFIED there is written REPORTED. Its numbers stay in `numbers.P1`, and P1's
  licence line is not added. The family's licence is scoped to the run's own token count, not a fixed 2,048, and it says
  that P1 is a description which neither confirms nor replaces the 2,048-token reading. Without a staged fixture nothing
  changes: twelve of the thirteen stored RFM boxes re-derive byte for byte. `rfm-mixtral-l40s-2`, the one box Amendment 5
  governs, re-derives with P1 REPORTED and those licence lines. Its P2 and every number are unchanged.
