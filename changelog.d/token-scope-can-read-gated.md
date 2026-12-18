### The controller's token check reads the Hub's new `canReadGatedRepos` flag

- **Hugging Face's `whoami-v2` now lists a boolean `canReadGatedRepos`** beside `global` and `scoped` in a fine-grained
  token's metadata. `bench/common/token_scope.py` required exactly those two keys, so it called every fine-grained read
  token unverified and the drivers staged none: on 2026-12-18 the gated Mixtral boxes `xmf-mixtral-5090-1` and
  `xff-mixtral-5090-1` refused before their paid installs (no measurement, a few cents each).
- The flag may now be present when it is a boolean; it widens nothing beyond reading, and the permission checks are
  unchanged (a write permission beside it is still unsafe). Any other new key, or a non-boolean value, stays unverified,
  so the check still fails closed on a shape it does not know (`tests/test_token_scope.py`).
