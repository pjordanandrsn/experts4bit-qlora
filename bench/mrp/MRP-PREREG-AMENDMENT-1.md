# MRP, Amendment 1 (2026-12-20, before any measurement): the profiled pass decides nothing

Dated amendment to `bench/mrp/MRP-PREREG.md`, pushed alone on `registration/mrp` before the kit and before any box. No MRP
measurement has run, so nothing here is fitted to MRP data. Nothing else moves: the question, the arms, the cases, the
schedule, the validation, the bars, the predictions, the licences, the floors, the caps and the worst cases.

## What happened

The independent review of the kit found two sentences of the registration in conflict. Section 9a makes the profiled
pass REPORTING ("a profiler or trace that raises is recorded and changes nothing above"). Section 9b stops the box at the
first out-of-memory error "at an enable or in a request", and rule 1 reads that error first, on the ground that "a run
with one is always incomplete". The profiled pass runs after every validation and every timed request. Read literally,
an out-of-memory error in a staged arm's profiled request, where the profiler itself holds memory, would turn a complete
reading into **REFUSED_MEMORY** ("the staged slots do not fit"), which the 120 staged requests of that block, run
without the profiler, would contradict; one in `stock`'s profiled request would turn it into **VOID**. Section 5's
binding checks, which apply "before every request", would do the same for a profiled request. Neither is what 9a
registers.

## A1.1 The profiled pass is REPORTING throughout

- **Rule 1 (out of memory) reads the validation (section 8) and the timed rounds (section 9) only.** An out-of-memory
  error of either kind in 9b at a profiled request's enable or in the request ends the profiled pass. It is recorded
  where it happened (the arm, enable or request, the message) and decides nothing. The box then writes its host record
  (section 10) and the reducer reads the run as usual.
- **Section 5's binding checks on a profiled request**, and any other raise there, are recorded with that request and
  decide nothing.
- The reducer reports all of these under the profiled pass.
- **Superseded:** 9b's "at an enable or in a request" now reads "at an enable or in a request of the validation or the
  timed rounds; in the profiled pass, A1.1 applies". Section 5's "before every request" and "after every request" now
  read "of the validation and the timed rounds".

## A1.2 Run ids

Unchanged: no MRP box has been created.
