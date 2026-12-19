# RDF, Amendment 2 (2026-12-18): the memory split near its peak; no token, enforced; the CPU floor's own failures

Dated amendment to `bench/rdf/RDF-PREREG.md` and its Amendment 1, pushed alone on `registration/rdf` before any box of
this lane (no RDF run id has been used). The arms, the order, the bands, Q5, the predictions, the floors, the run ids and
the spend do not move. All three changes come from an independent review of the kit before any box.

## 1. The resident memory split, sampled near its peak (REPORTING)

Amendment 1's record, `seg<k>_rss.json`, is read in the segment's own process after RDH's box has returned, so its
`RssAnon`, `RssFile` and `RssShmem` are the values at teardown. Only its `VmHWM` is a peak, and `VmHWM` is not split, so
the record cannot say how much of the peak was anonymous memory, which was its purpose. It stays, read as teardown values.

Added: for each segment the runner starts a sampler, `bench/rdf/rdf_rss_sampler.py`, as a **separate process** beside
the segment's process (never inside it). Every 5 s it reads the segment process's `/proc/<pid>/status` and keeps the
sample with the largest `VmRSS`, with that sample's `RssAnon`, `RssFile` and `RssShmem` (bytes), its time, the number of
samples, and the `VmHWM` of the last sample. It checks the process's start time in `/proc/<pid>/stat` on every read, so
a reused process id ends the sampling. When the segment's process is gone it writes `seg<k>_rss_peak.json`.
`rdf_reduce.py` copies the eight records into the verdict under `rss_peak`. No rule reads them, and a missing one is
reported as missing.

Because the sampler reads only every 5 s, the largest sample can miss the true peak by whatever the process held for less
than 5 s. `VmHWM` is the exact peak, so the two together bound the split. The sampler reads two small files every 5 s,
on the host but outside the measured process; that host work is reported here and is not corrected for.

## 2. No Hugging Face token: enforced

The registration says no token is staged and relies on the manifest's `HF_TOKEN_FILE=/dev/null`. Nothing in the kit
enforced it: the driver defaulted to a token file and staged it when it was not empty. Now `rdf_drive.sh` refuses
(exit 78, on the controller, before anything is staged) unless `HF_TOKEN_FILE` is exactly `/dev/null`. The driver's
token-staging branch is removed. Every pull is anonymous; the checkpoint is ungated.

## 3. The CPU floor: a host's refusal and the kit's own failure are told apart

As registered, every failure of the floor's step was exit 33, a host refusal. That includes a failure of the kit
itself, for example a staged `host_facts.py` that does not import, which would have been read as a host refusal and
spent a retry id on the next host. Now:

1. The runner reads the image's Python version first. Not 3.11, or no Python at all: **exit 33** (the host).
2. Then it runs the loop. If that step fails (its error goes to `logs/cpu_loop.log`): **exit 9**, the kit's own failure.
   That is not a host refusal. It is a strike, and it calls for a fix before the next id.
3. Then the reading against 30.00: under it, **exit 33** (the host).

The second reading after the segments goes to `logs/cpu_loop_post.log` and stays REPORTING; its failure is recorded,
never a refusal.

## Kit corrections that follow the registration as written

Not changes to the registration, listed so the kit's history reads clearly:
- The second CPU reading now runs before the closing proofs, where the registration places it. The first kit ran it
  after them.
- The segment wrapper of Amendment 1 now imports RDH's box inside its `try`, so a failed import still leaves a record.
  It names the program `rdh_box.py` in the box's own argument errors.
- More kit tests. RDF's path gets a CPU rehearsal: the real box on a tiny model through `rdf_seg.py`, eight segments,
  then RDF's reducer reading VALID. Without `cpu_loop.json` it must read VOID.
