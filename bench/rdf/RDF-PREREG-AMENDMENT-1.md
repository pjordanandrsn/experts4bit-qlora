# RDF, Amendment 1 (2026-12-18): host RAM floor 96 GiB; each segment's resident memory reported

Dated amendment to `bench/rdf/RDF-PREREG.md`, pushed alone on `registration/rdf` before any box of this lane (no RDF
run id has been used). The arms, the order, the bands, Q5, the predictions, the CPU floor, the run ids and the spend do
not move.

## Why

The registration kept RDH's host RAM floor of 64 GiB. A reading taken since on the same configuration says that is not
safe: lane BPH's box `bph-5090-r4` (P140's Qwen3-30B-A3B layer-major step, experts offloaded to pinned host memory, one
RTX 5090) reported a peak resident set of **87,700,074,496 B (81.7 GiB)** for its process (`BPH_RSS`, after its speed
run; BPH's receipts are not yet committed, so this is `evidence_private` until they are). A resident set counts
file-backed pages (the memory-mapped checkpoint) as well as anonymous ones, and nobody has measured the split, so how
much of it a 64 GiB host could reclaim is unknown. One RDF segment runs the same load and step. Until the split is
measured, the floor is set above the whole reading.

## The changes

1. **Host RAM floor: 96 GiB** (was 64). The check is RDH's, unchanged in form: `MemTotal` from `/proc/meminfo`, in
   whole GiB, against the floor, before anything is installed or fetched, exit 16. `MemTotal` is what the kernel
   reports, a little under the installed memory, so a host sold as 96 GB reads under 96 and is refused; in practice the
   floor admits hosts of about 100 GiB and more. A refusal here is a refusal before the first install (a retry id, never
   a strike), as the registration's run-id rule already says for the RAM floor.
2. **REPORTING: each segment's resident memory.** RDH's box script is staged byte for byte and is not edited. Each
   segment now starts through a new wrapper, `bench/rdf/rdf_seg.py`, which imports `rdh_box` from the same directory,
   calls its `main()` with the segment's arguments (what `python rdh_box.py ...` runs), and, when `main()` returns or
   raises, reads its own `/proc/self/status` and writes `seg<k>_rss.json` beside `seg<k>.json`: `VmHWM` (the peak
   resident set), `VmRSS`, `RssAnon`, `RssFile` and `RssShmem` at the end of the segment, in bytes, and the process's
   `ru_maxrss`. The wrapper returns `main()`'s exit code, or re-raises what it raised; a failure to read or write the
   memory record never changes the segment's outcome. `rdf_reduce.py` copies the eight records into the verdict under
   `rss`. No rule reads them; a missing record is reported as missing. They are there so that a later floor can rest on
   the anonymous part rather than on the whole resident set.
3. The kit's files, checksums, tests and the private launch manifest change to match (the manifest's RAM request to 96).

## What does not change

Everything else in the registration, including the box's other floors (120 GB free disk, the CPU loop at 30.00, the
RTX 5090 class at 12.0, the torch pin), the guard fit and the worst case per box.
