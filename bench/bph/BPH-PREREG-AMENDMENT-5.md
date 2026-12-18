# BPH, Amendment 5 (2026-12-18): two more Arrakis nodes; the order's real RAM and disk terms

Dated amendment to `bench/bph/BPH-PREREG.md`, after Amendments 1-4, pushed alone on `registration/bph` before any box that
uses it. Nothing else moves: the question, arms, order, bars, predictions, licences, the CPU floor (rc 33 below 30.00),
the 1.05 USD/h cap, the wallclock cap, the run ids and the ceilings.

## What happened since Amendment 4

- `nd_f378492fa4` (A1) was refused at create: the launcher's Arrakis order asks at least 98 GB of host RAM and 320 GB of
  disk per GPU (the kit's own floors), and that node's share was 83 GB.
- `bph-5090-1` rented `nd_56a6e5ac00` (A2); the instance stayed PENDING without ssh for 600 s and was torn down before
  any command (teardown proven; the provider reported no billed hours). Created but not started: no strike.
- `bph-5090-r1` pinned to `nd_35b987586c` (A3) was refused at create: the node was gone from the search.

## The change

Amendment 4's table is read against the order's real terms (at least 98 GB RAM and 320 GB disk per GPU), and the order
continues with the two other single-GPU RTX 5090 nodes that met those terms and the 1.05 USD/h cap at about 17:56Z:

| order | node | CPU, as listed | RAM per GPU | disk per GPU | listed price |
|---|---|---|---|---|---|
| A4 | `nd_442f5c0a85` | Intel Core i7-14700 | 99 GB | 687 GB | 0.87 USD/h |
| A5 | `nd_fa36350f85` | Intel Core i9 (11th gen) | 111 GB | 710 GB | 0.87 USD/h |

`nd_56a6e5ac00` is not retried after it failed to start. As before, the listing only picks candidates; the box's measured
CPU floor decides.
