# BPH, Amendment 3 (2026-12-18): the six pinned machines were off the market; five more fast-core machines, in order

Dated amendment to `bench/bph/BPH-PREREG.md`, after Amendments 1 and 2, pushed alone on `registration/bph` before any box
that uses it. The question, the arms, the order, every bar, the predictions, the licence rows, the CPU floor (the box's
own `cpu_loop_mops`, at least 30.00, else rc 33 before any install), the caps and the worst cases do not move.

## What happened

At 17:30-17:34Z on 2026-12-18 the launcher tried `bph-5090-1` pinned to each registered machine in order (151350, 55756,
147099, 153193, 34707, 59007). Each was refused at the provider before any instance existed: the pinned machine was not
among the RTX 5090 offers passing the search. No instance, no cost, no run id used (the launcher's refusal receipts).

## The change

The ordered pin list continues with five RTX 5090 machines that the provider's public offer listing showed at 17:36Z,
each with a desktop CPU of high single-core clock, PCIe 5.0 to the card, and an hourly price under the 1.05 USD cap:

| order | machine | CPU, as listed | listed boost | listed price |
|---|---|---|---|---|
| 7 | 143802 | AMD Ryzen 9 9950X | 5.76 GHz | 0.54 USD/h |
| 8 | 100671 | AMD Ryzen 7 7800X3D | 5.05 GHz | 0.50 USD/h |
| 9 | 149017 | AMD Ryzen 7 7800X3D | 5.05 GHz | 0.50 USD/h |
| 10 | 150136 | Intel Core Ultra 7 270K Plus | 6.9 GHz (listed) | 0.67 USD/h |
| 11 | 158797 | Intel Core Ultra 9 285K | 7.2 GHz (listed) | 0.87 USD/h |

None of these was rented by this project before, so none has a recorded `cpu_loop_mops`. The listing is only how the
candidates were chosen: **the box's measured floor still decides** whether a host runs (Amendment 2's rc 33 rule moves to
the next machine with a retry id). The six registered machines stay first in the order for any later attempt.
