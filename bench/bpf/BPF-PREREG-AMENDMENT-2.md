# BPF amendment 2 (2026-12-18): `bpf-5090-2` never started; a rented host excluded for the last spare

An amendment to `bench/bpf/BPF-PREREG.md`, after Amendment 1, pushed alone on `registration/bpf` before the run it
affects (`bpf-5090-3`). The arms, the design, the rule, every bar and band, the predictions and their licences, the box
class, the ceiling and the worst case (USD 3.80) do not move.

## What happened to `bpf-5090-2`

`bpf-5090-2` was launched at 14:02Z on 2026-12-18 from launch commit `219702f68ef8a08d4ec21871dd4e3f79c858bad3`
(`registration/bpf` with `main` at `40fe40169f7f5a3dd93bbef988fd74c5e4de6bfd`, the 0.59.0 release, merged in). The
rented host stayed `loading` for 600 s while the provider's API was answering slowly (HTTP 429
on the guard's instance listings), and the launcher's pre-flight tore it down: NOT_RUN, USD 0.006, "command not run".
Nothing was staged, installed or measured.

## The spare rule, applied

The registration's rule ("an id refused before the create, or refused by the box before any measurement, is consumed and
is not an attempt") covers a box whose command never ran.

- **`bpf-5090-2` is consumed and is not an attempt.** It does not count toward "two consecutive VOID or HARNESS_ERROR
  results".
- **`bpf-5090-3` is the reading,** and the last id. If it too does not run, a further amendment adds an id before any
  other box.
- **A rented host is excluded** for `bpf-5090-3`, beside two hosts. It held no data and is excluded only so
  the last id does not return to a host that did not come up.

2026-12-18: infrastructure detail (hosting provider, machine ids) removed from this public copy; the record is kept privately.
