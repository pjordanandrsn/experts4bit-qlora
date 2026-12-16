### CI: a fast path for bench-only pull requests, one pull request per lane, and merge before citation

`lint-and-test` took about 40 minutes for every pull request, almost all of it the whole test suite. A pull request
that only adds a pre-registration or a bench harness cannot change the package, so it no longer waits for that.

- **The fast path.** When every changed path is under `bench/` or `changelog.d/`, or is a `tests/test_*.py` file
  (both sides of a rename, and deletions), `lint-and-test` runs every check it ran before, lints the changed Python
  files, and in place of the whole suite runs the changed tests, the tests that mention a changed file, and the tests
  that scan the tree. `bench/common/`, `bench/support/` and `bench/routing/` are not fast. Anything else, and every
  push to `main`, gets the full suite. `wheel-smoke` and `discoverability` run whole on every change. No job was
  renamed and none skips; each job's log says in one line which path it took and why. `scripts/ci_scope.py` decides
  and fails closed to the full path.
- **One lane, one pull request.** A lane's pre-registration, its change and its harness go in one pull request as
  ordered commits, the registration first and alone in its commit. Receipts still ship separately, after the run.
- **A lane may run before its pull request merges**, from a pushed registration commit on a `registration/<lane>`
  branch. Its result is not cited until the registration and the change it ran are on `main` with green CI, and the
  run is void if the change fails CI or review, or merges with different package code than the box installed.
- **`scripts/check_premerge_receipts.py`** enforces that: for a receipt whose `registration.json` says `pushed`, the
  registration file must be in the tree with the recorded sha256 and the recorded `experts4bit_qlora/` tree must be
  one of the last 2,000 first-parent commits. It runs in `lint-and-test` on both paths.

The rules are AGENTS.md section 10. Nothing in the package changed.
