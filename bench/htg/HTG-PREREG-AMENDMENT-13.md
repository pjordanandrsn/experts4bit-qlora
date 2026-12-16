# HTG, Amendment 13 (2026-12-16, before its box starts): the kit's model download fixed, and Mixtral at 4,096 tokens on `htg4k-mixtral-h100nvl-5`

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves. Committed alone, before
the kit change it describes.

## What happened

- Boxes `htg4k-mixtral-h100nvl-1` (Amendment 7) and `htg4k-mixtral-h100nvl-3` (Amendment 12), on two different H100 NVL
  hosts, stopped in the model download at the same point: 14 of the 26 files of `mistralai/Mixtral-8x7B-Instruct-v0.1`
  at `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` had arrived when the download raised
  `TypeError: process() takes no keyword arguments`. Each exited 10 (`FETCH FAILED`) before the bake and measured
  nothing. Their launcher receipts read `HARNESS_ERROR` at 0.845 and 0.759 USD. Neither reads or licenses anything.
- By Amendment 11's rule, which Amendment 12 kept, the second download failure stopped the reading until the kit was
  fixed to retry the download.

## The cause, read in the installed sources

- huggingface_hub 2.7.0 downloads through httpx2 2.18.1 (`file_download.py:460`, `response.iter_bytes`). httpx2's
  default `Accept-Encoding` lists every decoder it can load (`_client.py:108`, `_decoders.py:464-476`). With a `brotli`
  module importable that is `gzip, deflate, br`. On Python 3.11 httpx2 loads zstd only from `backports.zstd`, which the
  image lacks, so the image's `zstandard` 0.23.0 plays no part.
- httpx2's `BrotliDecoder.decode` calls `Decompressor.process(data, output_buffer_limit=...)` (`_decoders.py:192`).
  Brotli's `process` takes that argument only from 1.2.0, and httpx2's own `brotli` extra asks for `brotli>=1.2.0`.
  The image's conda `Brotli` is a build of 2025-06-06, older than 1.2.0 (published 2025-11-05), whose `process` takes
  no keyword arguments.
- The CDN answers some of the repository's JSON files with `Content-Encoding: br` when `br` is offered. On 2026-12-16
  `model.safetensors.index.json` and `tokenizer.json` came back `br` and `tokenizer_config.json` came back `gzip` at
  this revision, and an edge's choice varies. So box `htg-mixtral-l40s-1` fetched the same revision on the same image
  without error, and the two H100 NVL boxes did not.
- Reproduced on a Mac with the image's versions (httpx2 2.18.1, huggingface_hub 2.7.0, Brotli 1.1.0). huggingface_hub's
  `http_get` against a local server that answers `br`, and `snapshot_download` of this revision's JSON files from the
  Hub, both raise the same `TypeError` at `_decoders.py:192`. With brotli 1.2.0 or 1.2.1 installed, the same calls
  return the bodies intact (the Hub's JSON files match their git blob hashes). The repository's shared harness fixed the same failure for TC1 in #835 (`brotli>=1.2.0`).
  HTG's own box script never had that line.

## The kit change: `bench/htg/htg_run.sh`'s model download, nothing else

- **The decoder.** After the tripwire and before the fetch, the box installs `brotli>=1.2.0` (1.2.1 today). It then
  decodes a 2 MiB `br` body through httpx2 and writes the versions it found to `summary.txt`
  (`fetch decoder OK: brotli ... httpx2 ... huggingface_hub ...`). `versions.txt` is written after that install, so it
  records the brotli that ran. If the install or the check fails, the box stops before the fetch with exit 10
  (`FETCH DEPS FAILED`).
- **The retry.** The fetch makes up to 3 attempts, 30 s apart, in one process under the existing 3,600 s alarm. An
  attempt does not fetch again the files an earlier one finished. Each failed attempt is a line in the fetch log, and
  the summary's `fetched` line says which attempt fetched. Three failed attempts, or the alarm, end the box with exit
  10 (`FETCH FAILED`) as before.
- **Nothing else moves.** The change is one marked block that replaces lines 93-100 of Amendment 7's `htg_run.sh`
  (`pip freeze` and the download). Outside it the script is byte-identical to Amendment 7's. The install line, the tripwire, the bake,
  the ten processes with their flags and order, `htg_measure.py`, `htg_reduce.py`, `htg_family.py`, the staged files,
  the predictions, the bars and the P4 bar are unchanged. brotli only decodes HTTP responses; the bake and the
  processes read the downloaded files from disk.
- `tests/test_htg_measure_smoke.py` rehearses the change on a CPU. It covers the install and the check running before
  the fetch, a fetch that fails once and is retried, three failed attempts, and the image's old Brotli stopping the box
  at the check. It also checks that the default box (Qwen3-30B-A3B, no family file) makes Amendment 7's calls outside
  the download.

## The reading

- `htg4k-mixtral-h100nvl-5` takes the reading on the same terms as Amendment 7's `htg4k-mixtral-h100nvl-1`: family
  `mixtral`, the 4,096-token fixture, one H100 NVL, the same predictions, bars and P4 bar of 117,440,512 B. Its kit is
  the commit of `registration/htg-a13` that holds this amendment and the change above, and it runs on a host other
  than those of `-1`, `-2` and `-3`.
- `htg4k-mixtral-h100nvl-4` is unused. Amendment 12 reserved it only for a pre-flight refusal of `-3`, which did not
  happen: `-3` ran and failed in the download.
- If `-5` fails in the download again (exit 10), the reading stops. No box past `-5` is rented without a further
  amendment.
- **Cost.** Worst case 10.75 USD (2.5 h at 3.50 USD/h plus 100 GB at 0.02 USD/GB). The owner line goes on #2191.
