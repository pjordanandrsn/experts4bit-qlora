### The pre-merge receipt check refuses a control character in a registration path; the lane rules say when an amendment voids a run

- `scripts/check_premerge_receipts.py` refuses a `registration.json` whose `path` holds a control character. A line break
  there split git's batch question and could name any object in the store (review of #2195).
- AGENTS.md §10: before a lane's pull request merges, an amendment is a sibling file, because a squash keeps only the final
  bytes and an in-place edit voids every earlier run. Three sentences on the fast lint and binding checks are made exact.
