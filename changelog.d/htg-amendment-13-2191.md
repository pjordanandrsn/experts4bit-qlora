### HTG Amendment 13 and its kit: the box's model download installs brotli>=1.2.0 and retries (bench only; #2191)

Two Mixtral boxes at 4,096 tokens, `htg4k-mixtral-h100nvl-1` and `-3`, stopped in the model download with
`TypeError: process() takes no keyword arguments` and measured nothing. huggingface_hub 2.x downloads through
httpx2, which offers `br` whenever a brotli module imports and decodes it with
`Decompressor.process(data, output_buffer_limit=...)`. Only brotli 1.2.0 and later take that argument; the image's
conda Brotli is older, and the CDN sends some of a repository's JSON files br-encoded. The shared harness fixed this
for TC1 in #835; HTG's own box script never had the line.

- `bench/htg/HTG-PREREG-AMENDMENT-13.md`, committed alone first: the two boxes read nothing,
  `htg4k-mixtral-h100nvl-5` takes Mixtral's 4,096-token reading on Amendment 7's terms, and `-4` is unused.
- `bench/htg/htg_run.sh`, the download only: after the tripwire the box installs `brotli>=1.2.0`, decodes a 2 MiB br
  body through httpx2 and writes the versions to `summary.txt`, then fetches with up to 3 attempts, 30 s apart, under
  the existing 3,600 s alarm. A failed check or three failed attempts end the box with 10, as a failed fetch did.
  Outside that marked block the script is byte-identical to Amendment 7's, so no process, bar or prediction moves.
- `tests/test_htg_measure_smoke.py` rehearses the check, a retried fetch, three failed attempts, the image's old
  Brotli stopping the box before the fetch, and the default box's calls outside the download.
