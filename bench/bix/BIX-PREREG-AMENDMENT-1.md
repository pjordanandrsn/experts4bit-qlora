# BIX, Amendment 1 (2026-12-18, before any measurement): the host RAM floor is 96 GiB; the box reports its anonymous and file-backed resident memory

Dated amendment to `bench/bix/BIX-PREREG.md`, pushed alone on `registration/bix` before the kit and before any box. No BIX
measurement has run, so nothing here is fitted to BIX data. Nothing else moves: the question, the arms, the order, the
bars, the predictions, the licences, the CPU floor, the caps and the worst cases.

## What happened

The registration took BPH's host RAM floor as BPH's Amendment 6 left it: 56 GiB of `MemTotal`. That floor was set from a
reading of the loader (the pinned experts are 16.3 GB) before any BPH box had measured the process. BPH's box
`bph-5090-r4`, on P140's step (the same model, load and recipe as BIX), then reported its own peak resident set
(`VmHWM`, BPH's Amendment 6, A6.2, REPORTING) at **87,700,074,496 B (81.7 GiB)**, after the speed run and again after the
probe. That is above 56 GiB. Part of it may be file-backed (the checkpoint's shards mapped into memory, which the kernel
can reclaim), but nothing measured how much, so the floor cannot be set below the peak on that ground.

## A1.1 The host RAM floor: 96 GiB

- **The floor is 96 GiB** of `MemTotal` (it was 56), refusing with **rc 16** before any install, as before. It is the
  measured peak, 81.7 GiB, with about 17 % of room.
- **Superseded:** the registration's "The host" sentence that the runner refuses under 56 GiB now reads 96 GiB.

## A1.2 REPORTING: anonymous and file-backed resident memory

- Wherever the box records its peak resident set (after the speed run and after the probe, as BPH does), it also
  records `RssAnon` and `RssFile` from `/proc/self/status` (bytes; `None` where the file or the line is absent), and
  prints them to the summary with the peak.
- They are REPORTING only and gate nothing. They are there so that a later floor can be set from data: the anonymous
  part is what the host must hold; the file-backed part can be dropped and read again.

## A1.3 Run ids

Unchanged: no BIX box has been created.
