# LIN50 Amendment 1 — one replacement following a setup failure

2026-12-21, before any training or evaluation for [#2316](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2316).
The [original protocol](LIN50-PREREG.md) remains in force except for the operational limits below.

## What happened

The first rental, `lin50-h100nvl-1`, ended with HARNESS_ERROR. The shared driver had already created
the logs directory. A second mkdir failed before the first install or any measurement. Zero of twelve
processes ran. Teardown was verified. The provider's updated invoice was $0.065, including storage.
That creation consumed the original authorization. There are no results to select or replace.

## One prospective exception

The owner approved a single replacement on 2026-12-21. This amendment enables only the reserved
`lin50-h100nvl-1-r1` identifier for the replacement rental. The scientific reading ID in the frozen
instrument stays `lin50-h100nvl-1`. Bind both IDs, the one accepted instance, the launch commit and
the returned evidence hashes in the launch record. Do not combine evidence from different attempts.
Keep the failed rental's receipt separate. The limit across both authorizations is two creations,
at most one installation and at most one set of twelve measurement processes. No further retry,
spare, automatic restart or paid preflight. Stop at the first failure or missed time gate.

Use one verified H100 NVL excluding machine 34917. Cap GPU plus storage at $3.20/hour, time at
7,200 seconds from creation with the original 600-second reserve, and transfer at 80 GB at no more
than $0.005/GB in either direction. The replacement ceiling is **$6.80 including all charges**.
Combined with the initial $0.065 the ceiling is $6.865. Refuse any offer or plan that could exceed it.
Recheck authorization, limits, main, registration, availability and the absence of a prior replacement
before renting. Verify teardown, reconcile the invoice and keep partial evidence even on failure.

## Frozen measurement

Use the commit adding this amendment alone to `f351c2efeedfbfe95eac18933f52035ccc64718e` on
`registration/lin50`. Verify that the only changed path is this document and that main is still
`6103c00bdee14c4b21c62f6adb70a76d8628478e`. Record the exact launch SHA before creation.
There are no changes to the measured code, package, model, kernel, training path, data, seeds,
order, schedule, checkpoint selection, decision thresholds or interpretation.

The external setup must accept the driver's empty logs directory, reject links or stale content,
and preserve the original failure if final network counters cannot be read. Exercise the corrected
handoff end to end in a CPU rehearsal before the rental. Verify the guard, staging, exit handling,
receipt retrieval and decision checks with isolated fixtures. Rehearsals never count as data.
The approval permits no change to a package default.
