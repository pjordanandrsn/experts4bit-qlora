# BPH, Amendment 4 (2026-12-18): the box may be rented from Arrakis, pinned to three fast-core nodes

Dated amendment to `bench/bph/BPH-PREREG.md`, after Amendments 1-3, pushed alone on `registration/bph` before any box
that uses it. The question, the arms, the order, every bar, the predictions, the licence rows, the CPU floor (the box's own
`cpu_loop_mops`, at least 30.00, else rc 33 before any install), the box class (one RTX 5090), the host RAM floor (64 GB),
the hourly cap (1.05 USD/h), the wallclock cap and the run ids do not move.

## Why

Every Vast machine in Amendment 3's order was refused at the provider's search on 2026-12-18 (17:30-17:40Z; no instance,
no cost, no run id). The Vast offers with desktop CPUs failed the lane's existing terms (verified secure hosting, or host
RAM under 64 GB). The owner asked the session to try other providers.

## The change

The launcher's `arrakis:ondemand` provider rents single machines ("nodes") that can be pinned. Its listing, read at about
17:45Z, showed these single-GPU RTX 5090 nodes with a desktop CPU, at least 64 GB of host RAM per GPU, at least 200 GB of
disk per GPU, and a price under the 1.05 USD/h cap. They are tried in this order, each pinned (a pinned node that is
absent, left out by the search, over the cap or taken is a refusal, and no other node is tried):

| order | node | CPU, as listed | RAM per GPU | listed price |
|---|---|---|---|---|
| A1 | `nd_f378492fa4` | AMD Ryzen 9 9950X3D | 83 GB | 0.75 USD/h |
| A2 | `nd_56a6e5ac00` | Intel Core i7-14700 | 99 GB | 0.87 USD/h |
| A3 | `nd_35b987586c` | AMD Ryzen 5 7600X | 112 GB | 0.92 USD/h |

- **The CPU floor still decides.** The listing is how the candidates were chosen; none has a recorded `cpu_loop_mops`.
  An rc 33 moves to the next node with a retry id (Amendment 2).
- **Cost.** Arrakis bills no data transfer and bills at least one hour per rental. A box's worst case is therefore
  2.5 h x 1.05 USD/h = 2.63 USD, below the registered 3.93 USD; the lane's worst case and its 10 USD ceiling are unchanged.
- **The Vast pins stay registered** and may be tried again first at any later attempt; the order then is Amendment 3's,
  then this one's.
