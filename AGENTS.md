# AGENTS.md — working in experts4bit-qlora

## 1. Router

- Starting from a model, training, serving, or fit problem? → experts4bit-qlora (this repository).
- Starting from a packed layout, kernel, GEMM/GEMV, attention, or arena primitive? → grouped-nf4-gemm.
- Need a current number? → docs/claims.json.
- Need current support/status? → docs/STATUS.md + docs/capabilities.json.
- Changing public behaviour? → AGENTS.md: 'When you change something'.

## 2. Purpose and ownership boundary

`experts4bit-qlora` (import `experts4bit_qlora`) trains and serves fused
Mixture-of-Experts models in 4-bit on hardware that cannot hold them in
bf16: model loading, quantisation orchestration (`Experts4bit` / `ExpertsNbit`
over the fused 3-D expert stacks bitsandbytes' walker skips), per-expert LoRA
(`ExpertsLoRA`), training, residency (host RAM, NVMe arena) and the paged
serving engine. The kernels (GEMMs, decode GEMV, FP8 paged
attention, decode glue, host/NVMe primitives) come from
[`grouped-nf4-gemm`](https://github.com/pjordanandrsn/grouped-nf4-gemm)
through the `[fast]` extra; a kernel lands there first and this package
floors on the release that ships it. The machine-readable boundary — what
each package owns, which version of this package needs which kernel release
and why (`compatibility`), the evidence vocabulary, the invariants — is
[`docs/system-manifest.json`](docs/system-manifest.json), byte-identical in
both repositories and validated by `scripts/check_system_manifest.py`.

## 3. Repository map

| path | what |
|---|---|
| `experts4bit_qlora/` | the package: `loader.py` (streaming quantising loader), `lora.py`, `verify.py`, `k8_gate.py` (the registered quality gate), `arch/` (per-family conventions and load plans), `engines/` (fast, batched, offload, dense_offload, hot/pipelined/nvme residency, paged serving, int4 lanes, capture), `formats/`, `_vendor/experts.py` (vendored bitsandbytes class) |
| `tests/` | CPU-runnable suites (`pytest tests/ -q`); GPU-only tests skip with a reason |
| `docs/` | `STATUS.md` (+ `STATUS-RECORD.md`, its frozen dated narrative), `claims.json` + `claims-schema.md`, `capabilities.json`, `system-manifest.json`, `change-impact.json`, `discovery-queries.json`, `CHOOSING.md`, `SOLUTIONS.md` + `solutions/`, `INDEX.md` (which documents are current), anchored research records |
| `bench/` | harnesses and receipts (`bench/hybrid-g9/step_decomp.py` is the serving lane harness) |
| `scripts/`, `tools/` | the checks in section 6, wheel smoke, link checker, analysis tools |
| `audits/` | falsification work |

## 4. Sources of truth

- **Numbers: `docs/claims.json` wins** over CHANGELOG prose, README
  sentences and release notes; a `retired` or `superseded` claim is never
  repeated as current and never deleted.
- **Position: `docs/STATUS.md` wins.** When a position moves, replace its entry: the new position in a few lines
  with its claim id, the detail in the lane's RESULTS file. `docs/STATUS-RECORD.md` is the frozen dated narrative
  to 0.50.0 and is not appended to.
- **Historical and anchored records are never rewritten.** `docs/INDEX.md`
  says which documents are current; a sibling `.ots` or an
  `<!-- ots-attestation-footer -->` line means corrections go in a sibling file.
- **A green skipped test is not evidence** that a path was exercised.
- **A private measurement is not publicly reproducible**: `measured-private`
  is real, labelled, and not checkable from this repository.
- **A noise floor is not a budget**: the registered gate is applied in its
  own units, with a verdict column per arm.
- **Failed gates stay failed**; a gate is never retuned to fit a result.
- **Dependency floors: `pyproject.toml` wins**; the manifest's `compatibility`
  records say which version needs which kernel release and why, and
  `scripts/check_dependency_floor.py` holds every current document to it.
- **README = current `main`**: its links point at `main`, every number in
  its results table is the current value of the claim the row names
  (`scripts/check_readme_claims.py` fails on drift, a superseded or retired
  id, or a private receipt presented as public), and the release block at
  its top is generated from `CHANGELOG.md`'s latest release heading
  (`--write-release-block`), never typed.

Evidence words: the manifest's `evidence_vocabulary`; these rules: its `invariants`. Point there.

## 5. Public API and capability map

`__all__` in `__init__.py` is the export list (a leading underscore means
internal; `scripts/check_change_impact.py` warns when a name enters or leaves
it). Of the exports, the ones [`docs/capabilities.json`](docs/capabilities.json)
names as entry points are `load_moe_4bit_streaming` (lazy; needs `[train]`),
`verify_moe_4bit`, `Experts4bit`, `ExpertsNbit`, `ExpertsLoRA`, `enable_fast`,
`enable_fast_train`, `enable_batched_train`, `enable_expert_offload`,
`enable_dense_offload`, `enable_nvme_residency`, `enable_mxfp4_nvme_residency`,
`enable_nvme_train_residency`, `enable_pipelined_residency`,
`hot_sets_from_profile` and `capture_decode` (its probe is `probe_capture`).
The serving lanes
(`engines/int4_experts.py`, `int4_attn_calib.py`, `glue_fuse.py`, `glue_r2.py`,
`router_epilogue.py`), the `E4B_*` flag each reads and which surfaces consult
it are the lever table in [`docs/solutions/serve-large-moe-on-a-consumer-gpu.md`](docs/solutions/serve-large-moe-on-a-consumer-gpu.md).
CLIs are module mains configured by environment variables
(`python -m experts4bit_qlora.{train,infer,serve}`; `verify --manifest` checks
a placement manifest, not a model — `verify_moe_4bit` does that). The
capability map — six ids, each with entry points, environment, limitations,
claim IDs and its solution page — is [`docs/capabilities.json`](docs/capabilities.json),
validated by `scripts/check_capabilities.py`; the human index is [`docs/SOLUTIONS.md`](docs/SOLUTIONS.md).

## 6. Build and test

```bash
pip install -e ".[test]"                         # CPU torch is enough for tests/
ruff check experts4bit_qlora tests scripts tools
pytest tests/ -q                                 # GPU tests skip with a reason
python -m build && python -m twine check dist/*
python scripts/wheel_smoke.py                    # from outside the tree, against the wheel
python scripts/check_readme_links.py             # README links are absolute; self-refs = v<version> or main
python scripts/check_claims_register.py          # docs/claims.json against docs/claims-schema.md (one schema, the same file in both repositories); --sibling <kernel checkout>
python scripts/check_readme_claims.py            # README = current main: table numbers vs docs/claims.json; release block generated; position docs cite only ids that exist
python scripts/check_capabilities.py             # docs/capabilities.json vs schema, pyproject, source, claims
python scripts/check_system_manifest.py          # docs/system-manifest.json vs pyproject, claims, capabilities; kernel-pinning extras >= the floor; the CI kernel pin is a release-tag commit; --sibling <kernel checkout>
python scripts/check_dependency_floor.py         # every current document states pyproject's [fast] floor
python scripts/check_change_impact.py --base origin/main    # docs/change-impact.json: what must move together
python scripts/changelog_fragments.py --check --base origin/main   # changelog.d/ fragments; Unreleased untouched; released history append-only
python scripts/check_discovery_contract.py --bm25 --bm25-min-top1 30   # queries -> pages; the BM25 floor is a local proxy
python scripts/check_docs_examples.py --root .   # doc code blocks parse; local links resolve
python scripts/build_llms_bundle.py --check      # llms-full.txt is current
python scripts/check_shared_tooling.py --sibling ../grouped-nf4-gemm   # the shared scripts are byte-identical to the kernel repository's
python scripts/check_premerge_receipts.py       # merge before citation: each receipt's registration.json names a registration and a package tree that were both on main
python scripts/ci_scope.py --base origin/main --base-ref main   # which CI path this change takes: fast (bench-only, into main) or full, and why
python bench/support/census_cross_check.py --census ../grouped-nf4-gemm/census/shape_census.json --check   # no claimed family lost the kernel census's coverage (CI: the installed kernel commit's census)
```

Anything that needs a GPU, the network, a model download or a large disk runs
on a rented lane (`bench/`) with a receipt; CI is CPU-only, pins
`grouped-nf4-gemm` by commit before `.[test]` and has an import tripwire so the
int4 suites cannot silently skip (a suite that can skip gets one). A BM25
regression, or gain, is never evidence of LLM discoverability; the floor only
catches a corpus that stopped routing its own queries.

## 7. Rules that have bitten

- Examples must not silently fall back: every `enable_*` returns a count or a
  non-empty handle list, or raises, and a documented example asserts it (`0`
  and "still on the per-expert loop" look identical otherwise).
  `verify_moe_4bit(model, strict=True)` is the load-time assertion.
- Fusion and licensing decisions are made on module STRUCTURE (exact
  children, nothing of the module's own), never on class names.
- A K8 quality gate is applied in its registered units (perplexity budget
  from `experts4bit_qlora.k8_gate`), with a verdict column per arm; a
  calibrated pack needs the same sign on two texts before it is licensed.
- Do not publish a number before its receipt exists; if the receipt is
  private, the claim says `evidence_private`.

## 8. When you change something

**Changelog:** add `changelog.d/<pr-or-slug>.md` (your `### Title` and body); never edit `CHANGELOG.md`'s `## Unreleased` by hand.
CI refuses entries there, and any edit to a released section without the `changelog-history-edit` label ([`changelog.d/README.md`](changelog.d/README.md)).

The contract is [`docs/change-impact.json`](docs/change-impact.json);
`scripts/check_change_impact.py --base <ref>` reads the diff, detects the
mechanical triggers and names the missing companions (CI runs it on pull
requests). **public-api-change** (a symbol enters or leaves `__all__`; a
signature, return or refusal condition moves): docstring,
`docs/capabilities.json` or the solution page, and a `changelog.d/` fragment
(it stands in for `CHANGELOG.md`) — warns, `--strict` fails. **new-kernel-capability** (this package starts using
something the kernel package released): the version guard, and whether the
`[fast]` floor must rise. **measured-result** (a claim added, or its
`status`/value moved): `docs/STATUS.md` in the same diff, then prose that
quotes the claim ID. **dependency-floor** (`pyproject.toml`'s `[fast]`
floor moved): `docs/system-manifest.json`, `docs/capabilities.json`, the CI
`--requires` assertion and every current solution document in the same
diff; the pyproject comment ladder says why. Regenerate `llms-full.txt`
(`python scripts/build_llms_bundle.py`) when a bundled document changed.
Releases are cut from `main` by the maintainer ([`docs/RELEASE_NOTES_GUIDE.md`](docs/RELEASE_NOTES_GUIDE.md)).

**Shared tooling is one file in both repositories.** The files listed in `SHARED` in `scripts/check_shared_tooling.py` are byte-identical here and in the sibling repository — the check scripts, and `docs/claims-schema.md` with its checker, so both claims registers follow ONE schema; grouped-nf4-gemm is their upstream (kernel-first, as for the manifest). Change one there first, then copy it byte-for-byte into experts4bit-qlora, whose CI compares its copies with grouped-nf4-gemm's `main`. A shared script that must behave differently per repository reads the difference from data (`pyproject.toml`, the manifest), never from two copies. The same-named scripts not yet in `SHARED` are forks still to reconcile; `--sibling` lists them.

## 9. Platform caveats

Linux + CUDA is the tested environment; CI runs Python 3.11 (pyproject's
`>=3.10` floor is not exercised). The kernels need Triton on sm_80+; the
fp8 paged kernel's f32 compute modes fail on triton 3.4 (fp8 modes are the
default). Gemma-4 fails to load on some rented hosts (#344) and has no
quality instrument at 512-token resolution (#359); gpt-oss's raw-text
perplexity cannot rank an exact arm against a noisy one. B=1 decode is
host-bound: absolutes do not travel between hosts, ratios do.

## 10. Contributing

- A change starts from an issue and ends as a pull request that cites it. The
  maintainer reviews every pull request — including the maintainer's own — and
  squash-merges it when the required checks are green. The `CI` workflow
  (lint-and-test, wheel-smoke, discoverability) runs on `main` and on a pull
  request once it carries the `ready-to-merge` label (or leaves draft), never on
  every push. `private-marker-guard` and `conflict-marker-guard` run on every
  push and pull-request event (not on a label), and both are required checks
  alongside the three CI jobs and `maintainer-hold`, which fails while the pull
  request carries the `hold` label (it re-runs on every label change and push);
  push-scan runs report as "(push scan)" and are not required. A label event on a pull request that does not carry `ready-to-merge`
  fails the required CI jobs instead of skipping them; on one that does, any label
  re-runs CI on its head. A head with no `CI` run is not green, and re-running a
  failed job replays the old event, so re-apply the label to test a head,
  including after a new push.
- CI has a fast path for a pull request into `main` that cannot change the
  package: every changed path is under `bench/` or `changelog.d/`, or is a
  `tests/test_*.py` file. A rename counts on both sides and a deletion counts.
  For such a pull request `lint-and-test` still runs every check it runs today,
  but in place of the whole suite it runs the changed tests, the tests that
  mention a changed file, and the tests that scan the tree. `bench/common/`,
  `bench/support/` and `bench/routing/` are not fast: the suite or the sdist
  depends on them. Anything else gets the full suite. So does a pull request
  into any other branch, and every push to `main`. `wheel-smoke` and
  `discoverability` run whole on every change. `scripts/ci_scope.py` decides,
  and when it cannot tell it says full; each job's log says in one line which
  path it took and why.
- The fast path also lints the changed Python files. That is stricter than the
  full path, which lints only the bench files its own steps name: a new bench
  file must pass ruff. One exception: a bench file that already had findings at
  the base is left as it was.
- A bench-only change whose picked tests would run longer than one shard of the
  full suite takes the full path. Its changed Python files are still linted as
  above.
- Public text never names the private control plane, its repositories or its
  store. Say what the tool does instead: "the launcher", "the launcher's host
  probe", "the receipt store", "the message bus". `.github/private-markers.txt`
  refuses new lines that name them (its `#added-only` rules, also applied to
  commit messages and the pull request's title and body); lines already merged
  keep theirs. Append `guard-allow` to a line only for a deliberate mention.
- No claim of faster training without a gradient check. A lane registered from
  2026-12-25 on runs `bench/common/grad_gate.py` once per timed arm, outside the
  timed window: one step from the same start, batch and objective as a reference
  arm, every installed adapter's gradient compared, the same bytes unless the
  registration gives a tolerance and its reason. Its reducer reads a speed
  through `speed_reading`, which is VOID without a record that passes, and its
  claim row lists the `grad_gate*.json` in `evidence`.
  `scripts/check_gradient_records.py` refuses a training row without one. The
  exceptions: rows measured before that date stay as they are, and an entry in
  `docs/claims-without-gradient-record.json` says that a row is not a training
  speed, or that its lane was registered before the rule, naming the file.
- A task pull request never moves a gate, a threshold, the `[fast]` floor or a
  registered claim. If the task needs one, stop and say so on the issue.
- Sections 2–9 bind every contributor equally: structure not names, counts or
  raise, measured means a receipt in the repository, `llms-full.txt` regenerated
  when a bundled document changed.
- One feature, one pull request. A new feature's change and every lane that
  measures it ship together: the change, then each lane's pre-registration,
  amendments and harness as ordered commits, then each lane's receipts, RESULTS
  file and any claim rows the registration grants. The pull request opens as a
  draft when the change is written and merges once, when the lanes planned for
  the feature have reported. A lane on code already on `main` (or with no code
  change) is its own feature: one pull request, opened after its run, carrying
  its registration, harness, receipts and results. There is no separate lane
  pull request and no separate results pull request. A pull request too large
  to review in one read is a finding, not a pass.
- Precedence comes from the branch, not the pull request. Before any data
  exists, a lane's registration is pushed alone in its commit on a protected
  `registration/<lane>` branch, and each amendment is pushed alone after it.
  The box installs the lane head on that branch: the registration, the change
  and the harness, with current `main` merged in. A squash-merge keeps no
  order, so `main` does not show precedence; the branch does.
- A result is cited only once it is on `main` with green CI, which in one pull
  request is the moment the change and its results land together. If the
  change fails CI or review after its run, or merges with different package
  code than the box installed, the run is void and is re-run. So a feature pull
  request whose boxes have run merges before any other change to the package
  lands on `main`; when one has landed first, merge `main` into the lane head
  and run the lane's spare.
- A lane whose pull request changes no file under `experts4bit_qlora/` is read
  for one package tree. Its registration names that tree by id before any data
  exists, and it is `main`'s own when the registration is pushed. Every box of
  the lane installs it; a `main` with another package tree is not merged into
  the lane head before the last run. A package change that lands on `main`
  before the pull request merges then does not void the run. RESULTS names the
  installed tree and `main`'s tree at the merge, and lists the package changes
  between them. A changed file that the lane imports or runs touches the
  measured path unless RESULTS says why it does not. RESULTS and any claim row
  name the installed tree and claim nothing about a newer one; if a change
  touches the measured path, no claim row or document speaks of current `main`
  from this read. This holds for registrations that say so and are pushed after
  this rule is on `main`. An earlier registration keeps the rule it was written
  under.
- The launcher writes what the box installed into the run's
  `registration.json`. `scripts/check_premerge_receipts.py` requires two things
  of `main`'s first-parent history for it: a commit that had the registration
  file with the bytes the box read, and a commit that had the package tree the
  box installed. A registration amended in place after it merged still passes.
  Before the feature's pull request merges, an amendment is a sibling file: a
  squash keeps only the final bytes, so an in-place edit voids every earlier
  run. The check shows that package tree was on `main`. It does not show the
  tree held the lane's change; where a lane has binding checks, they do that.
- Docs favour brevity and readability over exhaustive exactness. Say what a
  reader needs in plain sentences; give a number once, with its claim id, and
  leave conditions and caveats to the register and the bench README. A
  correction replaces the wrong sentence rather than adding a qualifier.
  Pre-registrations are contracts and stay exact.
- Documents carrying an OpenTimestamps footer are never edited in place: a
  sibling file with errata, never the original.
- Nothing is filed upstream without the maintainer's explicit say-so: no issues,
  pull requests, discussions or bug reports on any repository outside
  `pjordanandrsn/*`. Findings about other projects stay as notes in this
  repository's receipts and issues until the maintainer decides.
- Never invent an identifier, URL, hash, timestamp, title or number. If you do
  not have it, write UNKNOWN and say what would produce it. A placeholder is a
  fabrication.
