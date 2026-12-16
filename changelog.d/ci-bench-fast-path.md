### CI: a fast path for bench-only pull requests, one pull request per lane, and merge before citation

`lint-and-test` took about 40 minutes for every pull request, almost all of it the whole test suite. A pull request
that only adds a pre-registration or a bench harness cannot change the package, so it no longer waits for that.

- **The fast path.** When a pull request into `main` changes only paths under `bench/` or `changelog.d/`, or
  `tests/test_*.py` files (both sides of a rename, and deletions), `lint-and-test` runs every check it ran before and,
  in place of the whole suite, the changed tests, the tests that mention a changed file, and the tests that scan the
  tree. `bench/common/`, `bench/support/` and `bench/routing/` are not fast. Anything else, a pull request into
  another branch, and every push to `main` get the full suite. `wheel-smoke` and `discoverability` run whole on every
  change. No job was renamed and none skips; each job's log says in one line which path it took and why.
  `scripts/ci_scope.py` decides and fails closed to the full path.
- **The fast path lints the changed Python files**, which the full path does not do under `bench/`. A bench file that
  already had ruff findings at the base is left as it was.
- **One lane, one pull request.** A lane's pre-registration, its change and its harness go in one pull request as
  ordered commits on a `registration/<lane>` branch, the registration first and alone in its commit. Receipts still
  ship separately, after the run.
- **A lane may run before its pull request merges**, once the registration's commit is pushed. The box installs the
  lane head. Its result is not cited until the registration and the change it ran are on `main` with green CI, and
  the run is void if the change fails CI or review, or merges with different package code than the box installed.
- **`scripts/check_premerge_receipts.py`** enforces that. For each receipt's `registration.json`, `pushed` or
  `merged`, some commit of `main`'s first-parent history must have had the registration file with the recorded
  sha256, and some commit must have had the recorded `experts4bit_qlora/` tree. The whole history is read, so a
  receipt that passed keeps passing, and a registration amended in place later still passes. It runs in
  `lint-and-test` on both paths.

The rules are AGENTS.md section 10. Nothing in the package changed.
