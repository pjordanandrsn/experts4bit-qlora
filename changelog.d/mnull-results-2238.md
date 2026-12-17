### MNULL results (#2238): Mixtral's gather-order loss gap is no more than a valid re-rounding of the same gradient makes (P1 and P2 HELD)

- **`bench/mnull/RESULTS-mnull.md` reads lane MNULL's one L40S box, `mnull-step-mixtral-l40s-1`.** It ran on Mixtral-8x7B
  over 8 steps on 1,024 random token ids, three seeds.
  - The token gather moved the losses from the expert gather's by a median largest gap of 0.0819, FRL's number.
  - The null moved them by 0.1151. The null is the expert gather with the MoE input gradient's fold rounded once.
  - P1 (`G_N >= G_B / 3`) reads HELD, and P2 (`G_N > 0.01`) reads HELD. All four gates pass: arm A and arm B repeat
    FRL's L40S arms exactly, every arm repeats itself, both changes are backward-only, and the null has the gather
    order's size.
- **The box's directory, byte-identical to the receipt store** with no links, is under `bench/mnull/receipts/`. Its
  store-only files are listed in `STORE-ONLY.sha256`.
- **`tests/test_mnull_results.py` re-derives the verdict.** It is byte for byte under Python 3.11. From Python 3.12, 15
  descriptive floats move in their last digit, because `sum()` over floats is compensated there.
- **Two claim rows and a STATUS paragraph**, within the registration's licences. No gate, default or code moves.
- **This pull request also carries the lane's registration, Amendment 1 and kit**, byte-identical to `registration/mnull`.
