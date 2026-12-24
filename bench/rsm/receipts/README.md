# Lane RSM's receipts

One directory, `rsm-5090-1`: the only box.

It holds the box's own files as they were fetched: `events/` (one line per thing each process read of itself), `processes.jsonl`
(exit codes and seconds), `measure.json` (the distances of the final adapters, tensor by tensor), `pins.json` (what was
installed), `verdict.json` (the reducer's output, written on the box), the logs, and `registration.json` (the launcher's record of what the
box installed). `SHA256SUMS` lists every file the run left; `STORE-ONLY.sha256` lists those not committed here: copies of
scripts, end markers, and two logs whose progress bars hold carriage returns.

`python bench/rsm/rsm_reduce.py bench/rsm/receipts/rsm-5090-1` prints the committed `verdict.json` byte for byte.
`tests/test_rsm_results.py` checks that.
