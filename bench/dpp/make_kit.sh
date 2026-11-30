#!/usr/bin/env bash
# make_kit.sh REPO SHA KIT_DIR -- the dpp box kit, from the COMMITTED tree of REPO at SHA (git archive, never the working
# tree), into KIT_DIR, with staged.sha256. KIT_DIR must be a relative path or an absolute one under the current
# directory's tree; it is refused if it exists.
set -eu
REPO=${1:?repo}; SHA=${2:?sha}; KIT=${3:?kit dir}
case "$SHA" in *[!0-9a-f]*) echo "refusing: sha is not hex"; exit 2;; esac
[ ${#SHA} = 40 ] || { echo "refusing: sha is not 40 characters"; exit 2; }
case "$KIT" in *..*) echo "refusing: '..' in the kit dir"; exit 2;; esac
[ -e "$KIT" ] && { echo "refusing: $KIT exists"; exit 2; }
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
git -C "$REPO" -c core.autocrlf=false archive "$SHA" bench/dpp bench/pgx/pgx_drive.py bench/pgx/fit_profile.jsonl \
  bench/pgx/prompts/warm_c1.json bench/p39/k8_bake.py | tar -x -C "$TMP"
mkdir -p "$KIT/hook"
cp "$TMP/bench/dpp/dpp_run.sh" "$TMP/bench/dpp/dpp_reduce.py" "$TMP/bench/dpp/dry_server.py" "$TMP/bench/dpp/prestated.json" "$KIT/"
cp "$TMP/bench/dpp/hook/sitecustomize.py" "$KIT/hook/"
cp "$TMP/bench/pgx/pgx_drive.py" "$TMP/bench/pgx/fit_profile.jsonl" "$TMP/bench/p39/k8_bake.py" "$KIT/"
cp "$TMP/bench/pgx/prompts/warm_c1.json" "$KIT/prompts_warm_c1.json"
echo "$SHA" > "$KIT/E4B_SHA"
if command -v sha256sum > /dev/null; then H="sha256sum"; else H="shasum -a 256"; fi
(cd "$KIT" && $H dpp_run.sh dpp_reduce.py dry_server.py prestated.json hook/sitecustomize.py pgx_drive.py fit_profile.jsonl \
  k8_bake.py prompts_warm_c1.json E4B_SHA > staged.sha256)
echo "kit $KIT from $SHA: $(wc -l < "$KIT/staged.sha256") files"
