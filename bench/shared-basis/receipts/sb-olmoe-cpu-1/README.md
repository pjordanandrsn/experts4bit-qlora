# `sb-olmoe-cpu-1`: lane SB's read of five OLMoE expert adapters, P1 FALSIFIED, no licence

The registered Level 2 read ([`SHARED-BASIS-PREREG.md`](../../SHARED-BASIS-PREREG.md) and
[Amendment 1](../../SHARED-BASIS-PREREG-AMENDMENT-1.md)), run on 2026-12-16 on one CPU (torch 2.14.1, CPU capability
DEFAULT, Python 3.14.8). No box was rented.

- **Code:** `bench/shared-basis/sb_analyze.py` at `530edd47` (sha256 `db4ab753478e3b2dd20c38db04c84e581723c845bcbce02b60cfffa27f4f9ece`,
  Amendment 1's `RUN_MODULES`) ran one `run` process per adapter. `reduce` at `817727f8` wrote `reading/verdicts.json`.
- **Inputs:** the five adapters of the registration's table, each read in place and matched to its registered sha256.
  QA was read from a local copy whose sha256 equalled the lab NAS file's.
- **Reading:** `reading` true; P1 FALSIFIED, P2 HELD, P3 UNTESTED, P4 HELD, P5 HELD, P6 HELD. Outcomes: `dn_out`
  NULL_RESULT and `gu_in_delta` NONE, no licence. The numbers are in [`../../RESULTS-sb-olmoe.md`](../../RESULTS-sb-olmoe.md).

## What is here

- `reading/`: the five per-adapter outputs (`S3N.json` … `QA.json`) and `verdicts.json`.
  - Each output's `argv` had its home-directory, receipt-store and scratch paths replaced by `<receipt store>/`,
    `<a local copy of the lab NAS file>/`, `<scratch>/` or a repository-relative path. Nothing else changed.
  - The redaction re-serialized each file the way `sb_analyze.py` writes it (`json.dumps(indent=1, sort_keys=True)`).
    It first checked that doing so reproduces the original bytes, and that every key other than `argv` is equal.
  - `verdicts.json` carries no path and is byte-identical to the original.
- `logs/`: each `run` process's output, and `reduce.log`, from re-running `reduce` on a copy of `reading/` at `817727f8`.
- `descriptive/`: two checks the registration did not ask for, with the scripts that made them:
  - `a_identity_S3N_S4N.json`: the bit-identical share of each factor between S3N and S4N;
  - `qa_best_vs_last.json`: QA's two saved files hold the same tensors.
- `SHA256SUMS`: every committed file. `UNREDACTED.sha256`: the five outputs as written, before the redaction.

## Checking the verdict

Copy `reading/` to an empty directory, delete `verdicts.json` from the copy, and run
`python bench/shared-basis/sb_analyze.py reduce --out <that directory>`. It writes `verdicts.json` byte for byte as
committed: the redaction touched only `argv`, which `reduce` does not read.

## What is not here

- **The adapters.** They are in the receipt store (runs `p224-shake-3` and `p224-shake-4`) and on the lab NAS, by the
  registration's sha256.
- **The unredacted outputs.** They are kept with the session's working files, not in the receipt store. Their sha256 are
  in `UNREDACTED.sha256`.
- **No identifiers:** no file here names an instance, a machine, a host name or an address.
