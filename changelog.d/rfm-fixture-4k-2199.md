### RFM Amendment 5 (#2199): Mixtral's P2 re-asked once at a 4,096-token fixture (bench and tests only)

- `bench/rfm/RFM-PREREG-AMENDMENT-5.md`, pushed alone before its box, re-asks Mixtral's P2. Amendment 4's box read it
  UNTESTED, with 153 local flips under the 200 floor. The re-ask uses the first 4,096 ids of the same text (16 x 256), whose
  first 2,048 are Amendment 4's fixture. No bar moves, D10 becomes 410, and the new box's P1 is reported only.
- The kit reads a staged `bench/rfm/fixture-4k/rfm_fixture.env`, which must hold exactly `RFM_BATCH=16`. `rfm_measure.py`
  then records the hash of the 2,048-id prefix, and `rfm_reduce.py` takes the run's token count from the file and binds every
  receipt to it. Without the file the fixture and every receipt byte are Amendment 4's. The box's manifest is
  `bench/rfm/fixture-4k/rfm_manifest.json` (`rfm-mixtral-l40s-2`, L40S, worst case 4.00 USD).
