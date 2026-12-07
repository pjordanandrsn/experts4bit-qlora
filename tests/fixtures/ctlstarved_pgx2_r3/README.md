# Fixtures: the controller-starvation record (`pgx2-4090-r3-2-2`)

`pgx2-4090-r3-2-2` was PGX2's box 2 on its first retry id, launched from the lane's controller at e4b commit `b146e2e9` on
2026-11-30. Its guard was armed at 15:55:12Z and fired on `heartbeat-loss` at 16:05:15Z, while the box was still installing.
The guard's destroy and its listing were both answered, and nothing was fetched. The launcher was still running: it kept
writing its heartbeat until 16:14:55Z, took an abort request then, and wrote the receipt at 16:15:00Z. These files are that
receipt directory's guard, abort and heartbeat record, redacted. They are the record `bench/common/controller_starved.py` is
drawn from (PGX2 Amendment 3).

| file | from the receipt's | redaction |
|---|---|---|
| `guard-armed.json` | `guard-armed.json` | the provider instance id -> `INSTANCE` (1 place) |
| `guard-firing.json` | `guard-firing.json` | the provider instance id -> `INSTANCE` (1 place) |
| `teardown-proof.json` | `teardown-proof.json` (the guard's proof, and the only one) | the provider instance id -> `INSTANCE` (2 places) |
| `abort-request.json` | `abort-request.json` | the requester's label -> `OPERATOR` (1 place) |
| `heartbeat` | `heartbeat` | none |
| `receipt_fields.json` | `receipt.json` | the six fields the classifier reads, alone (below); the provider instance id -> `INSTANCE` (2 places), the requester's label -> `OPERATOR` (2 places) |

`receipt_fields.json` holds `status`, `experiment_id`, `finished_at`, `notes`, `teardown_proof` and, from `environment`,
`abort_fetch`, `abort_request` and `guard_exited_early`. It is written as `json.dumps(fields, indent=1, sort_keys=True)` and
one line feed. The rest of the receipt (the approvals, the provider's machine and offer ids, the controller's paths) stays in
the private receipt store.

Every other byte is the receipt's own. A reviewer with store access re-derives these files byte for byte by applying exactly
the substitutions above to the raw bytes, and for `receipt_fields.json` by projecting the substituted receipt. The record
holds no `teardown-proof.guard.json` and no lane directory, and the classifier requires both to be absent. Its `guard.log` is
not here: the classifier does not read it.
