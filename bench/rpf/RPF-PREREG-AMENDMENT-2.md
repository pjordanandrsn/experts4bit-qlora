# RPF Amendment 2 — the self-pair band, from the RTX 5090 boxes of 2026-12-17 (before any data)

Lane RPF (experts4bit-qlora#2258). Written before any RPF box or dry run exists. `RPF-PREREG.md` and Amendment 1 are not
edited; where this differs from them, this governs. It changes P2's self-pair band and how P2 reads a box's own drift,
and excludes one more host. Arms, order, steps, predictions P1 and P4–P7, the arithmetic and its band are unchanged.

## The evidence

The registration took RPR's self-pair band, [0.997, 1.003]. On the same card class the same day, it held on one box of
three. XMB's [0.97, 1.03] held on every host but one.

| run | machine | self-pairs (`off`, `on`) | band registered | S_L | `off` medians, s/step |
|---|---|---|---|---|---|
| `rpr-5090-1` | 34018 | 0.9984, 1.0012 | [0.997, 1.003] | 1.259 | 2.82 |
| `rpr-5090-2` | 34917 | 0.9517, 0.9419 | [0.997, 1.003] | 1.233 | 2.93, 3.08 |
| `rpr-5090-3` | 153193 | 1.0030, 1.0089 | [0.997, 1.003] | 1.081 | 1.69 |
| `xmb-5090-1` | 34917 | 1.0456, 0.9065, 0.9860 | [0.97, 1.03] | | |
| `xmb-5090-2` | 130223 | 0.9903, 0.9997, 1.0020 | [0.97, 1.03] | | |

(Sources: the self-pairs of `rpr-5090-1`, `rpr-5090-2` and both XMB boxes are RPR's Amendment 1
(`bench/rpr/RPR-PREREG-AMENDMENT-1.md` on `registration/rpr`). `rpr-5090-3`'s self-pairs, the three S_L and the `off`
medians are as RPR's maintainer session reported them to this lane; RPR's receipts are the record. `rpr-5090-1` is void
for citation under AGENTS.md §10. None of these numbers is cited here as a result. They set only how much a box drifts
between arms.)

What the table says:
- **Between-arm drift.** On the hosts that behaved it was up to about 1 % (153193: 0.89 %; 130223: 0.97 %). On 34917 it
  was 5–9 %.
- **RPR's band.** ±0.3 % would make P2 UNTESTED on most boxes. Widening the band alone would let a 1 % drift pass for a
  gain, since the arithmetic bars here are 0.1–0.3 % of a step.
- **S and host speed.** S was largest where the `off` step was slowest. This lane cannot claim that. It is recorded as an
  observation (below).

## The change

1. **Self-pair band: [0.97, 1.03]**, XMB's. A box outside it reads P2 UNTESTED, as before. Of the five boxes above, it
   admits every one except those on 34917.
2. **A box's own drift is its resolution.**
   - d = max(|1 − `L_off_a`/`L_off_b`|, |1 − `L_on_a`/`L_on_b`|), the larger self-pair deviation of the reading.
   - With D the mean of the two `off` medians, b = bar / D is the licence bar as a fraction of the step.
   - P2 reads, first rule that applies:
     1. **UNTESTED** when a self-pair is outside [0.97, 1.03];
     2. **LICENSED** when Δ ≥ the bar (2.50 ms OLMoE, 5.06 ms Mixtral, unchanged) **and** S − 1 ≥ d: the gain clears
        both the arithmetic's low end and the box's own drift;
     3. **NO_GAIN** when Δ < the bar **and** d ≤ b: the box resolves the bar, and the gain is under it;
     4. **UNTESTED** otherwise: the box drifted as much as the difference it read.
   - S stays min(`L_off_a`/`L_on_a`, `L_off_b`/`L_on_b`), and the REPORTING band is unchanged.
   - Against the table, this rule would read `rpr-5090-1` LICENSED (d 0.0016 against S 1.259), `rpr-5090-3` LICENSED
     (d 0.0089 against S 1.081), and `rpr-5090-2` UNTESTED (outside the band).
3. **Arm order: ABBA, unchanged** (`L_off_a`, `L_on_a`, `L_on_b`, `L_off_b`).
   - The drifts in the table run one way through a box: later arms faster on 153193, slower on 34917. Under such a
     drift, `min()` over the two ABBA pairs reads S low, never high.
   - The new rule 2 covers a drift that is not monotone: it asks the gain to clear the drift the box itself showed.
   - A second ABBA block would cost Mixtral's box about 12 more minutes. It would not rescue a host like 34917, where a
     spare is the better use of the money.
4. **Steps: 2 warm and 32 timed per arm, unchanged.**
   - The drift above is between arms, minutes apart, not within an arm's median.
   - More steps per arm would widen the span each arm covers, and so the drift between arms.
   - Every arm must run the same steps, since the steps' token counts differ (322–1,854 per step). So the steps cannot be
     split across modes to interleave more finely.
5. **Hosts.** Vast machine **34917** is excluded, beside 56838, as RPR's Amendment 1 does for its last spare. This
   attributes nothing to that host's hardware.
6. **Observation, not a claim.** Each RESULTS row reports S beside the box's `off` medians, its `lscpu` model and CPU
   count (`forensics.txt`), and the launcher's host facts. Whether the gain grows on slower, host-bound machines is
   stated as seen, across RPF's boxes and RPR's, with no verdict.
