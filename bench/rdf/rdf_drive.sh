#!/bin/bash
# bench/rdf/rdf_drive.sh -- lane RDF, CONTROLLER side: the launcher's --command (bench/rdf/RDF-PREREG.md; #2302).
# Lane RDH's driver (bench/rdh/rdh_drive.sh, with its Amendment 1 tag lookup) by named substitutions:
#   * it stages RDF's runner, reducer, segment wrapper (Amendment 1) and checksums (bench/rdf/), RDH's venv builder, box, reducer, provenance check and
#     release proof (bench/rdh/, byte-identical), P140's box (the fixture functions), e4b's bench/common/host_facts.py (the
#     CPU floor's loop, byte-identical to the launcher's probe) and P140's data slice;
#   * E4B_SHA is the launch tree's HEAD, derived here and refused when the tree is dirty, never a literal; the box records
#     it and installs NOTHING from it (the measured code is the two released wheels);
#   * the new release's launch parameters keep RDH's names, since RDH's staged pieces read them: RDH_NEW_VERSION,
#     RDH_NEW_WHEEL_SHA256 (64 hex) and RDH_NEW_TAG_COMMIT (40 hex); a reading's run id refuses any version but 0.59.0;
#   * the run id must be one the registration declares: rdf-5090-1..3 (the reading and its two spares) or a retry id
#     rdf-5090-r1..r8 (in place of an id whose box did not start or was refused before its first install); any other is
#     refused. There is no dry mode on a box (no GPU pre-flight is registered);
#   * the box's exit 33 (the CPU floor) is passed through, with RDH's codes;
#   * it stages no Hugging Face token: it refuses unless HF_TOKEN_FILE is /dev/null (Amendment 2, 2).
# It starts the lane detached under a fresh nonce, polls TP_DONE.<nonce> with a heartbeat and the shared launch-identity
# liveness check (bench/common/lane_liveness.sh), fetches the receipts with links refused (rule 8 of
# bench/common/README.md) -- never the checkpoint or the venvs -- and exits through bench/common/drive_tail.sh.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
say(){ echo "[$(date -u +%FT%TZ)] [rdf_drive] $*"; }
for v in E4B_RENT_SSH_HOST E4B_RENT_SSH_PORT E4B_RENT_SSH_OPTS E4B_RENT_RUN_DIR E4B_RENT_RUN_ID E4B_RENT_DEADLINE_EPOCH E4B_RENT_INSTANCE_ID; do
  [ -n "${!v:-}" ] || { say "refusing: $v is not set -- run as rent.py --command after a live pre-flight"; exit 78; }
done
# ---- the declared run ids: the reading, its two spares, and the retry ids that take an unstarted id's place
RUN_ID=$E4B_RENT_RUN_ID
case "$RUN_ID" in
  rdf-5090-[1-3]|rdf-5090-r[1-8]) ;;
  *) say "refusing: run id $RUN_ID is not declared (rdf-5090-1..3, rdf-5090-r1..r8)"; exit 78;;
esac
# ---- no Hugging Face token (Amendment 2, 2): the checkpoint is ungated and every pull is anonymous
[ "${HF_TOKEN_FILE:-}" = /dev/null ] || { say "refusing: HF_TOKEN_FILE is '${HF_TOKEN_FILE:-unset}'; RDF stages no token, it must be /dev/null (Amendment 2)"; exit 78; }
# ---- the new release's launch parameters (RDH-PREREG.md, "The release pins")
RDH_NEW_VERSION=${RDH_NEW_VERSION:-}; RDH_NEW_WHEEL_SHA256=${RDH_NEW_WHEEL_SHA256:-}; RDH_NEW_TAG_COMMIT=${RDH_NEW_TAG_COMMIT:-}
[ "$RDH_NEW_VERSION" = 0.59.0 ] || { say "refusing: RDH_NEW_VERSION='$RDH_NEW_VERSION'; a reading of RDF reads 0.59.0"; exit 78; }
case "$RDH_NEW_WHEEL_SHA256" in *[!0-9a-f]*|"") say "refusing: RDH_NEW_WHEEL_SHA256 is not lowercase hex"; exit 78;; esac
[ ${#RDH_NEW_WHEEL_SHA256} -eq 64 ] || { say "refusing: RDH_NEW_WHEEL_SHA256 is not 64 characters"; exit 78; }
case "$RDH_NEW_TAG_COMMIT" in *[!0-9a-f]*|"") say "refusing: RDH_NEW_TAG_COMMIT is not lowercase hex"; exit 78;; esac
[ ${#RDH_NEW_TAG_COMMIT} -eq 40 ] || { say "refusing: RDH_NEW_TAG_COMMIT is not 40 characters"; exit 78; }
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd); RDH="$REPO/bench/rdh"
# Lane liveness by launch identity (PID + /proc identity, host uptime), never a self-matching pgrep; and the shared tail.
LANE_HELPER="$REPO/bench/common/lane_liveness.sh"
source "$LANE_HELPER" || { say "refusing: missing lane liveness helper"; exit 78; }
source "$REPO/bench/common/drive_tail.sh" || { say "refusing: missing bench/common/drive_tail.sh"; exit 78; }
# P140's data slice travels from the controller (alpaca train[:400] as data.json, outside the repo), checked here and again
# on the box against the registered sha256 -- the box downloads no dataset.
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5
RDF_DATA=${RDF_DATA:-$HOME/p140-data/data.json}
[ "$(basename "$RDF_DATA")" = data.json ] || { say "refusing: RDF_DATA must be a file named data.json"; exit 78; }
STAGE="$HERE/rdf_run.sh $HERE/rdf_reduce.py $HERE/rdf_seg.py $HERE/rdf_rss_sampler.py $RDH/rdh_venv.sh $RDH/rdh_box.py $RDH/rdh_reduce.py $RDH/provenance.py $RDH/release_proof.py $REPO/bench/p140/p140_box.py $REPO/bench/common/host_facts.py $HERE/staged.sha256 $RDF_DATA"
for f in $STAGE; do [ -s "$f" ] || { say "refusing: staged piece missing: $f"; exit 78; }; done
# staged.sha256 names the files as the BOX will see them (flat); resolve each name to its source and compare hashes
# (the same case as tests/test_rdf_kit.py, which runs this check in CI where it costs nothing).
sha_of(){ (sha256sum "$1" 2>/dev/null || shasum -a 256 "$1") | cut -d" " -f1; }
while read -r want name; do
  case "$want" in \#*|"") continue;; esac
  case "$name" in
    rdf_run.sh|rdf_reduce.py|rdf_seg.py|rdf_rss_sampler.py) src="$HERE/$name";;
    rdh_venv.sh|rdh_box.py|rdh_reduce.py|provenance.py|release_proof.py) src="$RDH/$name";;
    p140_box.py) src="$REPO/bench/p140/p140_box.py";;
    host_facts.py) src="$REPO/bench/common/host_facts.py";;
    *) say "refusing: staged.sha256 names $name, which this driver does not stage"; exit 78;;
  esac
  got=$(sha_of "$src")
  [ "$got" = "$want" ] || { say "refusing: $src is $got, staged.sha256 says $want"; exit 78; }
done < "$HERE/staged.sha256"
# The kit commit is this checkout's HEAD (the launcher proves it is the manifest's heads.e4b), never a literal and never a
# caller's value; refused when the tree is dirty, so the commit describes the tree that was checked.
[ -z "${E4B_SHA:-}" ] || { say "refusing: E4B_SHA is derived from the launch tree here, not taken from the caller"; exit 78; }
E4B_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null) || { say "refusing: cannot read HEAD of $REPO"; exit 78; }
[ -z "$(git -C "$REPO" status --porcelain 2>/dev/null)" ] || { say "refusing: $REPO is dirty -- the recorded kit commit would not describe this tree"; exit 78; }
RUN_DIR=$E4B_RENT_RUN_DIR; DEADLINE=$E4B_RENT_DEADLINE_EPOCH
POLL=${RDF_POLL_S:-60}; W=/root/rdf
HOST=$E4B_RENT_SSH_HOST; PORT=$E4B_RENT_SSH_PORT; WHERE="$HOST:$PORT"
SSH="ssh -o BatchMode=yes $E4B_RENT_SSH_OPTS -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
SCP="scp -q -o BatchMode=yes $E4B_RENT_SSH_OPTS -P $PORT"
box(){ $SSH "$1"; }
box_stage(){ $SCP $STAGE "root@$HOST:$W/"; }
# The checkpoint stays on the box (the hub cache, outside $W), and so do the two venvs and the bytecode prefix; records,
# proofs, logs, the data slice and the verdict travel.
box_fetch(){ rsync -az --no-links -e "ssh -o BatchMode=yes $E4B_RENT_SSH_OPTS -p $PORT" --exclude '__pycache__' --exclude '.cache' \
  --exclude 'hf' --exclude 'venv-A' --exclude 'venv-N' --exclude 'pycache-*' "root@$HOST:$W/" "$1/"; }
NONCE=$(python3 -c 'import secrets; print(secrets.token_hex(32))') || { say "refusing: no nonce"; exit 78; }
PASS="RDF_RUN_ID=$RUN_ID RDF_RUN_NONCE=$NONCE RDF_DEADLINE_EPOCH=$DEADLINE RDF_INSTANCE_ID=$E4B_RENT_INSTANCE_ID E4B_SHA=$E4B_SHA RDH_NEW_VERSION=$RDH_NEW_VERSION RDH_NEW_WHEEL_SHA256=$RDH_NEW_WHEEL_SHA256 RDH_NEW_TAG_COMMIT=$RDH_NEW_TAG_COMMIT"
if [ "${RDF_DRIVE_DRYRUN:-0}" = "1" ]; then echo "DRYRUN stage -> $WHERE:$W ; start: env $PASS bash rdf_run.sh ; poll TP_DONE.$NONCE until $DEADLINE ; fetch -> $RUN_DIR/rdf"; exit 0; fi
# The launch parameters against their sources, on the controller, before anything is staged (the box checks them again):
# the tag's peeled commit from the repository and the wheel's sha256 from PyPI's JSON. A typo fails here, at no cost.
# A release tag may be annotated (ls-remote lists its peeled "^{}" commit) or lightweight (the ref names the commit
# itself, as a GitHub release creates it): take the peeled line when there is one, else the ref's own. Exact names only
# (Amendment 1: v0.59.0 is lightweight, and asking for "^{}" alone read nothing).
tag_commit(){ git ls-remote https://github.com/pjordanandrsn/experts4bit-qlora.git "refs/tags/v$1" "refs/tags/v$1^{}" 2>/dev/null \
  | awk -v r="refs/tags/v$1" '$2 == r "^{}" {peeled = $1} $2 == r {own = $1} END {print (peeled != "" ? peeled : own)}'; }
got=$(tag_commit "$RDH_NEW_VERSION")
[ "$got" = "$RDH_NEW_TAG_COMMIT" ] || { say "refusing: v$RDH_NEW_VERSION peels to '${got:-nothing}', RDH_NEW_TAG_COMMIT is $RDH_NEW_TAG_COMMIT"; exit 78; }
got=$(python3 -c 'import json, sys, urllib.request
d = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/experts4bit-qlora/{sys.argv[1]}/json", timeout=60))
print(" ".join(u["digests"]["sha256"] for u in d["urls"] if u["filename"] == f"experts4bit_qlora-{sys.argv[1]}-py3-none-any.whl"))' "$RDH_NEW_VERSION" 2>/dev/null)
[ "$got" = "$RDH_NEW_WHEEL_SHA256" ] || { say "refusing: PyPI's experts4bit_qlora-$RDH_NEW_VERSION-py3-none-any.whl is '${got:-not found}', RDH_NEW_WHEEL_SHA256 is $RDH_NEW_WHEEL_SHA256"; exit 78; }
# The data slice's sha256, on the controller, before anything is staged (the box checks it again)
got=$(sha_of "$RDF_DATA")
[ "$got" = "$DATA_SHA" ] || { say "refusing: $RDF_DATA is $got, the registered data slice is $DATA_SHA"; exit 78; }
say "run $RUN_ID nonce=$NONCE -> $WHERE; kit $E4B_SHA (the launch tree, never installed); releases 0.58.1 and $RDH_NEW_VERSION (wheel $RDH_NEW_WHEEL_SHA256, tag commit $RDH_NEW_TAG_COMMIT); receipts -> $RUN_DIR/rdf; deadline $DEADLINE"
box "rm -rf -- $W && mkdir -p $W/logs /root/.cache/huggingface" || { say "stage failed: remote cleanup"; exit 20; }
box_stage || { say "stage failed: copy"; exit 20; }
say "no hf token staged (Amendment 2): pulls run unauthenticated (the checkpoint is ungated)"
LANE_STARTED_AT=$(date +%s)
# The launch streams the shared liveness helper ahead of the start, so the child's PID and /proc identity are recorded in
# the same shell that started it (bench/common/README.md, "Rental lane liveness"); the helper is never staged.
LAUNCH_REPLY=$({ cat "$LANE_HELPER"; printf '%s\n' "cd $W || exit 20; nohup env $PASS bash rdf_run.sh > outer.log 2>&1 < /dev/null & child=\$!; identity=\$(lane_proc_snapshot \$child); end=\$((\$(date +%s)+30)); while [ \$(date +%s) -lt \$end ]; do [ \"\$(cat RDF_RUN_NONCE 2>/dev/null)\" = '$NONCE' ] && { echo started:\$child; echo identity:\$identity; exit 0; }; kill -0 \$child 2>/dev/null || { wait \$child; echo child-exited-early:rc=\$? >&2; exit 125; }; sleep 1; done; echo nonce-handshake-timeout >&2; exit 124"; } | box "bash -s") || { say "start failed: child did not bind the nonce"; exit 21; }
printf '%s\n' "$LAUNCH_REPLY"
LANE_PID=$(printf '%s\n' "$LAUNCH_REPLY" | sed -n 's/^started:\([0-9][0-9]*\)$/\1/p')
[[ "$LANE_PID" =~ ^[1-9][0-9]*$ ]] || { say "start failed: malformed child PID"; exit 21; }
LANE_INITIAL=$(printf '%s\n' "$LAUNCH_REPLY" | sed -n 's/^identity://p')
say "lane identity: pid=$LANE_PID snapshot=${LANE_INITIAL:-unknown}"
say "lane started; polling TP_DONE every ${POLL}s (the launch PID gone or reused for two polls, or a host reboot, ends the wait)"
LAST=""; LAST_LIVE=""; UNKNOWN_PROBES=0; LANE_DEAD=0
while :; do
  now=$(date +%s)
  box "test -f $W/TP_DONE.$NONCE" 2>/dev/null < /dev/null && { say "TP_DONE seen"; break; }
  [ "$now" -ge $((DEADLINE - POLL)) ] && { say "deadline reached without TP_DONE -- fetching what exists"; break; }
  hb=$(box "echo \"\$(grep -v '^[[:space:]]*$' $W/summary.txt 2>/dev/null | tail -n 1 | cut -c1-160) | gpu \$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ') | du \$(du -sm $W 2>/dev/null | cut -f1)M | disk \$(df -h $W | tail -1 | awk '{print \$4}')\"" 2>/dev/null < /dev/null)
  line=${hb%% | gpu*}
  snapshot=$(box "bash -s -- --probe $LANE_PID" < "$LANE_HELPER" 2>/dev/null) || snapshot=""
  live=$(lane_snapshot_verdict "$snapshot" "$LANE_INITIAL" "$((now - LANE_STARTED_AT))")
  UNKNOWN_PROBES=$(lane_unknown_streak "$live" "$UNKNOWN_PROBES")
  hb="$hb | live ${live:-unknown} | pid $LANE_PID | unknown_probes $UNKNOWN_PROBES"
  if [ "$live" = reboot ]; then
    say "LANE DEAD: host rebooted (boot identity changed or uptime below lane age/baseline); fetching what exists"
    lane_write_host_fault "$RUN_DIR" reboot "$(lane_reboot_evidence "$snapshot" "$LANE_INITIAL" "$((now - LANE_STARTED_AT))")" \
      && say "host-fault.json written (kind reboot) for the receipt"
    LANE_DEAD=1; break
  fi
  if [ "$line" != "$LAST" ]; then [ -n "$line" ] && say "box: $line"; LAST=$line; fi
  if [ -n "$(lane_two_missing "$live" "$LAST_LIVE")" ]; then
    say "LANE DEAD: launch PID $LANE_PID gone/reused on the box for two consecutive polls and no TP_DONE"; LANE_DEAD=1; break
  fi
  LAST_LIVE=$live
  say "hb: ${hb:-<no answer>} | left $((DEADLINE - now))s"
  sleep "$POLL"
done
OUT="$RUN_DIR/rdf"
rm -rf "$OUT" && mkdir -p "$OUT" || { say "fetch failed: local dir"; exit 22; }
box_fetch "$OUT" < /dev/null || { say "fetch failed"; exit 22; }
# links are never imported (bench/common/README.md, rule 8): refused before anything reads the tree
find "$OUT" -type l | grep -q . && { say "fetch refused: a link reached the run directory"; exit 22; }
say "fetched $(find "$OUT" -type f | wc -l | tr -d ' ') files"
[ "$(cat "$OUT/RDF_RUN_NONCE" 2>/dev/null)" = "$NONCE" ] || { say "stale or foreign nonce in fetched artifacts"; exit 24; }
[ -f "$OUT/TP_DONE.$NONCE" ] || {
  [ "$LANE_DEAD" = 1 ] && { say "lane DIED on the box: artifacts fetched, nothing measured"; exit 25; }
  say "lane did not finish (no TP_DONE for this run)"; exit 23; }
# The box's own exit code, handed to the launcher (bench/common/drive_tail.sh): 0 only with this nonce's success marker;
# the host codes (13, 14, 17, 18) and the runner's registered codes pass through; anything else is 26.
drive_finish "$OUT" "$NONCE" RDF "9 10 11 15 16 19 21 22 28 33 40 41 78 130"
