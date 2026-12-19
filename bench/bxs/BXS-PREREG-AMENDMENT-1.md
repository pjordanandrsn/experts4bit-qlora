# BXS amendment 1 (2026-12-19): the memory citation in full, out-of-memory forensics, the post-run CPU loop, the gate's inputs, two licence rows, coherent predictions, the deadline

Pushed alone on `registration/bxs` before any BXS box exists and before the kit change it describes. It follows an
independent review of the registration and the kit (head `26d5438c0`). No data exists; nothing here is chosen from data.

## A1.1 Host RAM: the citation in full, and what was not tested

"The host" cited one segment of lane RDF. In full (`bench/rdf/RESULTS-rdf.md`, "Host resident memory"): across RDF's
eight segments the sampled peak was **77.6 to 83.3 GB** resident, of it **2.3 to 3.5 GB anonymous**, **54.8 to 58.4 GB
file-backed** and **20.0 to 21.4 GB shared**; every segment's `VmHWM` read **86.9 to 87.8 GB**. BIX's 6.05 GB anonymous
(`bix-5090-1`) was read at the run's end, not at its peak, so it does not split the peak. What the process cannot give
back (anonymous plus shared) is about **23 to 27 GB**; the 60 GiB floor stays, with room for the page cache.

**Not tested:** no P140 step has run on a host with less memory than its peak (about 87 GB). A host near the floor relies
on the kernel reclaiming the memory-mapped checkpoint.

**Forensics, registered now.** Around BIX's box script the runner records, as REPORTING, in `mem_forensics.json`:

- the box's memory-cgroup events (`memory.events`, cgroup v2: `oom` and `oom_kill`; on cgroup v1 the `oom_kill` field of
  `memory.oom_control` where the kernel has it), read before and after, and their deltas;
- the major page faults (`/proc/vmstat` `pgmajfault`), read before and after, and the delta.

**VOID rule:** an `oom_kill` delta above 0 makes the BXS reading **VOID**, with that reason, whatever BIX's verdict says;
the gate then reads UNTESTED and a spare id is used. Unreadable events are recorded as unreadable and do not void.

## A1.2 The post-run CPU loop

"The rule" lists the CPU loop after the run as REPORTING; the kit did not measure it. The runner now repeats the same
three-call probe after the gate and before it finishes, and writes `CPU_LOOP_POST` to `summary.txt`. A failure there is
recorded only.

## A1.3 The gate's inputs

G reads a number only if it is a finite number above 0 (not a boolean): every S draw and every self-pair. Q1's verdict
must be one of LICENSED, NO_GAIN or SLOWER for G to read it; anything else makes G UNTESTED. The off1 and bpfx1
self-pairs (BIX's Q1 record) are checked against [0.98, 1.02] directly, as the off4 and bpfx4 ones are. An input that
fails any of these makes G UNTESTED.

## A1.4 Two licence rows

| reading | licenses | does not license |
|---|---|---|
| Q1 LICENSED with G STAY_OPT_IN | "the pair speeds up P140's layer-major step at `moe_group=1` by S as measured on this host", and the finding that it slows `moe_group=4` or fails a check here, as stated; no default; no claim row | a default |
| Q1 LICENSED with G UNTESTED | nothing beyond BIX's rows on this host; a spare id | a default; a claim row |
| BIX's verdict REFUSED_MEMORY | nothing; G UNTESTED; a spare id | |

## A1.5 Predictions, made coherent

The registration's rows did not add up: min(S4) >= 1.00 at 85 % alone leaves STAY_OPT_IN at no less than about 13 %
before any falsified check. Recomputed, before any data:

- G is read (not UNTESTED) with probability 0.85;
- given it is read: both min(S1) and min(S4) at least 1.00 with probability 0.82 (S4 0.85, S1 about 0.97 given S4); every
  check HELD with probability 0.95;
- so DEFAULT_ON = 0.85 x 0.82 x 0.95 = 0.66; STAY_OPT_IN = 0.85 - 0.66 = 0.19; UNTESTED 0.15.

| reading | probability (replaces the registration's row) |
|---|---|
| G DEFAULT_ON / STAY_OPT_IN / UNTESTED | 66 % / 19 % / 15 % |

The other rows stand.

## A1.6 What "named substitution only" means

"What is measured" said BXS's runner is BIX's "by named substitution only". It is BIX's by named substitution (the CPU
band in place of the floor, the 60 GiB floor, BXS's names) **plus four additions**: the staged-hash check (rc 9), the
gate's self-test (rc 21), the gate's run after BIX's reducer (rc 22), and, by this amendment, the memory forensics around
the box script and the post-run CPU loop (both REPORTING). The kit's tests pin the exact set of lines that differ.

## A1.7 The deadline and the cost

BIX's box script ran about 34 minutes on its host. Lane RDH's slow host (CPU loop 18.41) ran P140's steps about 1.9 times
as long as lane RDF's fast host (40.49), a 2.2 times slower CPU. At three times BIX's box script, a host at the band's
floor (12.00) needs about 100 minutes for the box script and about 2.0 hours for the box. The cap rises from 2.5 h to
**3.0 h**: the worst case per box is 3.0 h x 1.05 USD/h + 65 GB x 0.02 USD/GB = **4.45 USD**; two boxes that reach their
install, **8.9 USD**, stay within the lane's **10 USD** ceiling. (The issue's owner line will state 4.45 USD a box.)

## A1.8 Run ids

Unchanged: no BXS box has been created.
