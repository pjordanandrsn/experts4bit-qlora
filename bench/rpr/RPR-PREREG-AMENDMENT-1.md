# RPR pre-registration, Amendment 1: a second excluded host, for the last spare

Lane RPR (#2247). Dated 2026-12-17, written after `rpr-5090-2` and before `rpr-5090-3` exists. It is pushed alone on
`registration/rpr`. `RPR-PREREG.md` is not edited.

## What happened

`rpr-5090-1` read P2 LICENSED, but it is void for citation under AGENTS.md §10: its box installed a package tree that
`main` never held. Its spare `rpr-5090-2` ran from a lane head whose package tree is `main`'s. It read P1, P4 and P5
HELD, and **P2 UNTESTED**: the self-pairs read 0.9517 (`off`) and 0.9419 (`on`), against the band [0.997, 1.003].

`rpr-5090-2` ran on a rented host. Lane XMB's `xmb-5090-1` ran on the same machine earlier the same day, and
went VOID on its self-pairs too (1.0456 and 0.9065 against [0.97, 1.03]). The other two RTX 5090 boxes that day kept
every self-pair inside its band:

| run | machine | self-pairs | band |
|---|---|---|---|
| `rpr-5090-1` | A host | 0.9984, 1.0012 | [0.997, 1.003] |
| `rpr-5090-2` | A host | 0.9517, 0.9419 | [0.997, 1.003] |
| `xmb-5090-1` | A host | 1.0456, 0.9065, 0.9860 | [0.97, 1.03] |
| `xmb-5090-2` | A host | 0.9903, 0.9997, 1.0020 | [0.97, 1.03] |

This attributes nothing to that host's hardware: two runs are not a measurement. It only says that this host has not
held a self-pair band today.

## The change

- **Box:** in addition to a rented host, a rented host is excluded for `rpr-5090-3`. Nothing else
  changes: the card class, the rate, the disk, the kit, the bars, the band, the predictions and the reading's rules
  stay as `RPR-PREREG.md` registered them.
- **Run ids:** `rpr-5090-3` is the last spare. If it also reads VOID or P2 UNTESTED, the lane reports P2 UNTESTED,
  with all three readings side by side, and stops. Any further box needs a new amendment.
- **Reporting:** the RESULTS file reports `rpr-5090-1`'s and `rpr-5090-2`'s numbers beside `rpr-5090-3`'s, never in
  place of them, as registered.

2026-12-18: infrastructure detail (hosting provider, machine ids) removed from this public copy; the record is kept privately.
