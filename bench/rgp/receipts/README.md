# Lane RGP's receipts

One directory for each box that reported, named by its run id: `rgp-5090-1`, the only one.

Each holds the box's own files as they were fetched: `reading.json` (the box script's record), `verdict.json` (the reducer's
output, written on the box), `summary.txt`, `forensics.txt`, `constraints.txt`, the logs, and `registration.json` (the launcher's record of what
the box installed). `SHA256SUMS` lists every file the run left; `STORE-ONLY.sha256` lists those not committed here, among them the data
slice, whose licence keeps it out of this repository, and the download log, whose progress bars hold carriage returns.

To check a verdict: `python bench/rgp/rgp_reduce.py --dir <run directory> --out <elsewhere>/verdict.json` must write the committed
`verdict.json` byte for byte. `tests/test_rgp_results.py` does this for every run directory.
