# BEX: in a whole model, are the buckets farther from the exact gradient than the per-expert loop is? (grouped-nf4-gemm#609)

**Status: REGISTERED before any data.** Lane BEX, one feature with
[grouped-nf4-gemm#618](https://github.com/pjordanandrsn/grouped-nf4-gemm/pull/618). The kit is that repository's `bench/bucket-admission/` at
`127a01f241c5c2f4c2bf60ec5cf2f060b26be00a`, and its `PREREG-exact.md` is the draft of this text. This copy, on experts4bit-qlora's protected
branch `registration/bex`, is the registration; the results go to that pull request. Issue numbers and file names below are that repository's.

## Question

Lane BKA read that bucket-aware admission makes skewed steps 7 to 10 % faster and raises no peak. It stays off by default because its gradients agree
with the per-expert loop's only to a cosine of 0.9982, under the registered 0.999. That bar compared the two paths with each other. It cannot say
which one is off, if either is. **Measured against the same calls done in float64, are the buckets any farther off than the loop that ships today?**

## Run

- **Box, model, data and shapes:** lane BKA's. One RTX 5090, torch 2.8.0+cu128. Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, experts
  resident, `enable_fast_train(dgrad=True)`, gradient checkpointing. Rank 16 on the experts only, with BKA's starting weights. The same eight rows of
  4,096 tokens, each as 1 x 4,096 (`packed`) and as 32 x 128 (`short`).
- **Pins:** experts4bit-qlora `99e470bf7cbd5f3462516efa9c3db7183d432d5b`, transformers 5.18.0, bitsandbytes 0.50.2. grouped-nf4-gemm
  `127a01f241c5c2f4c2bf60ec5cf2f060b26be00a`. Every other switch is at its default.
- **First, on the card:** `test_bucket_admission.py` and `test_exact.py` must pass, or the run ends before the checkpoint is fetched. The second
  checks there that `exact` is the float64 delta to one rounding.
- **Then one load per adapter dtype,** bf16 and fp32. Each of the 16 rows runs forward and backward five times, once per arm: 160 presentations in
  all. No optimizer step, so all arms of a row start from the same weights. Nothing is timed.

**The arms differ only in the calls the byte limit refuses,** 4 to 10 of a step's 192 in BKA. All other calls run the same code.

| arm | what those calls do |
|---|---|
| `exact` | the loop's own code with rows and adapters in float64, so the delta and its gradients are rounded once, to the dtype each is stored in |
| `loop` | the per-expert loop, as today |
| `buckets` | admitted: the bucketed delta |
| `jitter` | the loop, then every output value that is not 0 moved to the next number up or down in its dtype, by a fixed random pattern |
| `loop2` | the loop again |

**Distance** of an arm: over all adapter gradients of the model, the length of its difference from `exact`, over the length of `exact`.

## Bar

**N, no farther from exact.** For each row, the ratio: the distance of `buckets` over the mean distance of `loop` and `loop2`. For each adapter dtype
the median of the 16 ratios must be at most **1.25**, and at most **12** of the 16 may be above **1.05**.

- **HELD:** both hold with both adapter dtypes. **FALSIFIED:** anything else that is whole.
- **Why 1.05 and not 1:** two sound paths are not a fair coin. In the CPU rehearsal, with nothing planted, the buckets came out farther in 12 of 16 rows
  with one torch version and in 15 of 16 with another, by 0.2 and 0.6 % at the median. Without a margin a difference of that size would read as FALSIFIED.
- **Were each row a fair coin even so,** 13 or more of 16 would come up about 1 time in 100 per adapter dtype. The rows are not independent: each token
  row is used in both shapes, and with both adapter dtypes.
- **Two outcomes to read with care.** FALSIFIED with a median near 1.05 means a small excess on nearly every row, not a broken path. HELD with a median
  just under 1.25 means up to a quarter farther. The result says which it is and gives how many rows are above 1.

**Not whole, so N is UNTESTED,** if for either adapter dtype:

- the file is missing, or the presentations are not the registered rows and arms in the registered order;
- a loss, a distance or a length is missing or not finite, or there are not 48 layers;
- the adapters are not stored in the dtype named, or the four adapter tensors are not the same in every layer;
- a presentation refused no call, or its refused calls did not all go where its arm sends them;
- presentations made different numbers of delta calls; or
- `exact` cannot serve as the reference:
  - `loop` or `loop2` has the same gradients as `exact` on a row, or `loop` has the same loss as `exact` on every row: `exact` did not run;
  - the median distance of `loop` is above **0.15**. In BKA the loop and the buckets were about 0.06 apart at the worst, so both cannot be that far from
    a sound reference; or
  - the losses of `loop` and `loop2` differ by more than **0.1 %** on a row. In BKA every arm repeated its loss to the last bit.

A crash ends the run with a non-zero code and no success marker.

## Reported, no bar

- **What the distances mean:** `loop2` from `loop` is the run's own noise. `jitter` from `loop` is how far a change of one place in every output value
  of the refused calls moves the gradient. If that is at least as far as `buckets` is from `loop`, BKA's gap needs no error in either path to explain
  it. That does not show there is none. `jitter` leaves the rounding of the calls' own backward alone.
- **Routing:** for every arm and layer, how many tokens chose other experts than under `exact`, and the first layer where any did.
- **Layer by layer and tensor by tensor,** every distance. Also every loss, and for every arm but `buckets` the layer and group sizes of each refused
  call of the forward. BKA did not record those.

## What each outcome licenses

| outcome | what follows |
|---|---|
| N HELD | A pull request may propose bucket-aware admission as the default. It rests on BKA's time and peak bars and on this. BKA's gradient bar stays FALSIFIED, and the pull request says so. |
| N FALSIFIED | It stays opt-in. The distances by layer and the routing record show where the paths part. They do not show why: every layer's gradient also carries what later layers send back. |
| N UNTESTED | Nothing. |

## What it cannot show

- **The exact gradient of the model.** `exact` is exact only in the calls it replaces. The frozen kernel and everything else still round. That is the
  right reference for this switch and no reference for the rest.
- **An error in the loop's own algebra.** `exact` runs the loop's code. `acc.py` compares both paths with a delta written out separately, on a CPU.
- **An error in `lora_A`'s gradient.** At these starting weights, with B near zero, `lora_A` holds about 0.03 % of the squared gradient (CPU rehearsal), so
  N hardly sees it. It is reported by itself. Adapters far from their starting weights are not covered either.
- Held-out loss or training quality, another card, model, rank or batch shape, or a run with attention adapters.

## Rehearsed on a CPU

- `test_exact.py` (in CI): `exact` equals a float64 delta written out separately, to one rounding; `jitter` moves every value one place and leaves its
  gradient rule alone; the bar at and past each edge; and each way a file can fail to be whole, a broken `exact` included.
- `exact_rehearse.py`: the model stage and the reducer's arithmetic on a tiny random Qwen3-MoE through experts4bit-qlora's loader and
  `enable_fast_train`, with a stand-in for the frozen projection. As it is, N holds with both adapter dtypes. With a 5 % error planted in the buckets
  it fails with both.
- `test_exact_run.py` (in CI): `exact_run.sh` with stand-ins for every command it calls.
- **Not rehearsed:** anything that needs CUDA, the memory the float64 arm takes on the card, the real install and the real fetch.

## Limits and ids

- **It launches only after the CPU check has reported** (`acc.py`, grouped-nf4-gemm#616), and not at all if that check finds an error.
- **At most $2 in total**, set-up and transfer included, over all ids below. The owner line on grouped-nf4-gemm#609 authorizes it.
- **Reading id `bex-5090-1`**, one started box at most. A box has started once the driver has read the runner's first file, its nonce.
- **Retry ids `bex-5090-1-r1` to `-r8`** are only for a box that was created and did not start. An id names one box at most, and a launch that
  could pass what is left of the ceiling is refused.
- **Once a box has started there is no second run**, whatever it read, without an amendment pushed alone to `registration/bex` before it.
- The scripts that rent, guard and fetch are not in either repository.
