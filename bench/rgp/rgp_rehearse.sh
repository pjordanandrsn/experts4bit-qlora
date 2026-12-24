#!/bin/bash
# rgp_rehearse.sh <data.json> <out dir, or - to keep nothing> [scene ...] -- runs bench/rgp/rgp_rehearse.py on the COMMITTED tree in one offline container.
# IMAGE is e4b's CPU CI image; DOCKER the command that runs it (e.g. "sudo docker"). The repository's own
# history is the "GitHub" the box clones and installs from. With "-" the container mounts one folder, read-only, and a red scene's
# logs are printed. GNF4_REPO is a local clone of the kernel repository: its registered commit is installed in the container, offline.
# Without it the image must hold that commit already, or the runner's tripwire refuses, as it should.
set -euo pipefail
DATA=$1; OUT=$2; shift 2; IMAGE=${IMAGE:-e4b-ci-cpu:latest}; REPO=$(cd "$(dirname "$0")/../.." && pwd)
if [ "$OUT" = - ]; then TMP=$(mktemp -d "$PWD/lab.XXXXXX"); KEEP=(); else mkdir -p "$OUT"; TMP=$(mktemp -d "$OUT/lab.XXXXXX"); KEEP=(-v "$OUT:/out"); fi
trap 'rm -rf "$TMP"' EXIT
git clone -q --bare --depth 1 "file://$REPO" "$TMP/offline.git"      # its HEAD, on a branch or detached
cp "$DATA" "$TMP/data.json"
PIN=$(sed -n 's/^GNF4_PIN=\([0-9a-f]\{40\}\).*/\1/p' "$REPO/bench/rgp/rgp_run.sh")
if [ -n "${GNF4_REPO:-}" ]; then
  git init -q --bare "$TMP/gnf4.git"; git -C "$TMP/gnf4.git" fetch -q --depth 1 "file://$GNF4_REPO" "${PIN}:refs/heads/pin"
  git -C "$TMP/gnf4.git" symbolic-ref HEAD refs/heads/pin
fi
${DOCKER:-docker} run --rm --name "${NAME:-rgp-rehearse}" --network none --cpus 2 --memory 5g -v "$TMP:/in:ro" ${KEEP[@]+"${KEEP[@]}"} -e PIN="$PIN" --entrypoint bash "$IMAGE" -euc '
  mkdir /lab; cp -r /in/offline.git /in/data.json /lab/
  git config --global url.file:///lab/offline.git.insteadOf https://github.com/pjordanandrsn/experts4bit-qlora.git
  git config --global --add safe.directory "*"
  git clone -q file:///lab/offline.git /lab/repo
  if [ -d /in/gnf4.git ]; then
    cp -r /in/gnf4.git /lab/
    pip install -q --no-input --root-user-action=ignore --no-index --no-deps --no-build-isolation "git+file:///lab/gnf4.git@$PIN"
  fi
  export PYTHONDONTWRITEBYTECODE=1; exec python /lab/repo/bench/rgp/rgp_rehearse.py "$@"' rehearse "$@"
