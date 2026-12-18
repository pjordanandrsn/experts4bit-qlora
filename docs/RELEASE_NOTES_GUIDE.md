# Writing release notes

The first paragraph of a release note is for the person deciding whether to
upgrade. It says, in ordinary language and in this order:

1. **which problem changed** — what a user can now do, or what stopped being
   wrong (not which function was added);
2. **who is affected** — the model families, hardware and environments the
   change reaches, and the ones it does not;
3. **whether to upgrade** — "upgrade if …", "no action if …", and any floor
   on the related package.

Everything the project already does well follows unchanged after that
paragraph: the mechanism, the measurements with their receipts and tiers,
the corrections and retractions, the caveats and refused arms. A number in a
release note is a quote of an entry in `docs/claims.json`; the entry, not the
note, decides whether it is still current.

Historical release notes are not rewritten to this shape. Releases are cut
from `main` by the maintainer; do not tag or publish from a branch.

The README is written against `main` and links only `main`; the one place
it names a release is the generated block between
`<!-- release-block:start -->` and `<!-- release-block:end -->`. The release
recipe is therefore: bump `[project] version` in `pyproject.toml`, the only
place the version is written (from 0.59.0 `experts4bit_qlora.__version__` reads
it, so a release changes no file under `experts4bit_qlora/` and voids no lane box
in flight), then run
`python scripts/changelog_fragments.py --release "## <version> — <date> — <title>" --intro-file <opening>`.
It writes the section below `CHANGELOG.md`'s `## Unreleased` pointer from the
`changelog.d/` fragments (newest first, by the commit that added each) and
deletes them; edit the section by hand in the release pull request if it needs
it. Then run `python scripts/check_readme_claims.py --write-release-block`
— the block's version is derived from that heading and cross-checked
against `pyproject.toml`, never typed; `scripts/check_readme_claims.py` in CI
fails a README whose block is stale or hand-edited, and
`scripts/check_readme_links.py` holds the tag it pins to the same version.
Between releases nobody edits `## Unreleased`: each change adds
`changelog.d/<pr-or-slug>.md` ([`changelog.d/README.md`](../changelog.d/README.md)).
A fragment still in `changelog.d/` at the commit you tag merged during the
release pull request's CI, so it shipped in this tag: fold it into the
section before tagging.

Example opening:

> **0.34.0.** Single-stream decode of Qwen3-30B-A3B on the calibrated int4
> stack is faster because the round-2 norm+rotary fold now engages on the
> separate-projection attention that stack actually runs; nothing changes for
> the fused-qkv path or for training. Affects serving on Qwen3-MoE-shaped
> attention (q/k/v/o with per-head norms) on sm_80+ NVIDIA GPUs under Linux;
> Granite and Mixtral get the norm-less variant of the same fold. Upgrade if
> you serve with `E4B_FUSE_T1_GLUE_R2=1`; requires grouped-nf4-gemm ≥ 0.28.0.

**The tagged commit needs its own green CI run.** CI collapses pending runs on `main` (ci.yml's `concurrency`
block), so a commit that merged while another main run was going may never get a run of its own. After pushing
the tag and before publishing the GitHub release (which publishes to PyPI), run CI at the tag and wait for green:
`gh workflow run CI --ref vX.Y.Z`, then `gh run watch`. A dispatched run has its own concurrency group, so it is
never collapsed or cancelled. The release workflow refuses to publish without a successful CI run at the tag's
commit: if it stops there, dispatch CI at the tag and re-run the release job.
