#!/bin/bash
# bench/rpr/rpr_drive.sh -- lane RPR, CONTROLLER side: the launcher's --command (bench/rpr/RPR-PREREG.md).
# Derived from bench/p140/p140_drive.sh by named substitutions:
#   * it stages RPR's runner, reducer, box and dry fixture at staged.sha256 (no borrowed pieces), plus P140's data slice;
#   * the e4b the box installs is the launch tree's HEAD (the lane head: the registration, the change and this kit),
#     derived here and refused when the tree is dirty, never a literal; the DRY box gets that commit's tree (git archive)
#     as e4bsrc/, since the dry box installs nothing;
#   * the run id must be one the registration declares: rpr-5090-1..3, the reading and its two spares (bench/rpr/RPR-PREREG.md);
#     any other is refused;
#   * RPR_DRY=1 is the USD 0 dry run: run ids rpr-dry-<n>, the box reached through RPR_BOX_EXEC (a local command that runs
#     one shell command on the dry box, stdin passed through) with tar for staging and fetching, and RPR_HOME naming the
#     dry box's lane directory. Everything else -- staging, the nonce handshake, the heartbeat, the fetch and the exit
#     codes -- is the paid path's.
# It starts the lane detached under a fresh nonce, polls TP_DONE.<nonce> with a heartbeat and the shared launch-identity
# liveness check (bench/common/lane_liveness.sh), fetches the receipts with links refused (rule 8 of
# bench/common/README.md) -- never the checkpoint or the e4b tree -- and exits through bench/common/drive_tail.sh.
# Those three (and the runner's guard fit) are the cross-lane rules, brought in after the three boxes ran (#2247's
# results; lane RPF's 728ec770 made the same changes to its copy of this kit). The driver the boxes ran is in git at
# a791c444; the staged runner they ran is in each receipt's STORE-ONLY.sha256.
# Nothing here creates, destroys or approves compute.
set -uo pipefail
say(){ echo "[$(date -u +%FT%TZ)] [rpr_drive] $*"; }
DRY=${RPR_DRY:-0}
if [ "$DRY" = 1 ]; then
  for v in E4B_RENT_RUN_DIR E4B_RENT_RUN_ID E4B_RENT_DEADLINE_EPOCH E4B_RENT_INSTANCE_ID RPR_BOX_EXEC; do
    [ -n "${!v:-}" ] || { say "refusing: $v is not set -- RPR_DRY=1 needs it"; exit 78; }
  done
else
for v in E4B_RENT_SSH_HOST E4B_RENT_SSH_PORT E4B_RENT_SSH_OPTS E4B_RENT_RUN_DIR E4B_RENT_RUN_ID E4B_RENT_DEADLINE_EPOCH E4B_RENT_INSTANCE_ID; do
  [ -n "${!v:-}" ] || { say "refusing: $v is not set -- run as rent.py --command after a live pre-flight"; exit 78; }
done
fi
# ---- the declared run ids: the reading and its two spares; the dry run's own
RUN_ID=$E4B_RENT_RUN_ID
case "$RUN_ID" in
  rpr-5090-[1-3]) [ "$DRY" != 1 ] || { say "refusing: $RUN_ID is a reading's id"; exit 78; };;
  rpr-dry-[0-9]|rpr-dry-[0-9][0-9]) [ "$DRY" = 1 ] || { say "refusing: $RUN_ID is a dry run's id (RPR_DRY=1 only)"; exit 78; };;
  *) say "refusing: run id $RUN_ID is not declared (rpr-5090-1..3; rpr-dry-<n> dry)"; exit 78;;
esac
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
# Lane liveness by launch identity (PID + /proc identity, host uptime), never a self-matching pgrep; and the shared tail.
LANE_HELPER="$REPO/bench/common/lane_liveness.sh"
source "$LANE_HELPER" || { say "refusing: missing lane liveness helper"; exit 78; }
source "$REPO/bench/common/drive_tail.sh" || { say "refusing: missing bench/common/drive_tail.sh"; exit 78; }
# P140's data slice travels from the controller (alpaca train[:400] as data.json, outside the repo), checked here and again
# on the box against the registered sha256 -- the box downloads no dataset.
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5
RPR_DATA=${RPR_DATA:-$HOME/p140-data/data.json}
[ "$(basename "$RPR_DATA")" = data.json ] || { say "refusing: RPR_DATA must be a file named data.json"; exit 78; }
STAGE="$HERE/rpr_run.sh $HERE/rpr_reduce.py $HERE/rpr_box.py $HERE/rpr_tiny.py $HERE/staged.sha256 $RPR_DATA"
for f in $STAGE; do [ -s "$f" ] || { say "refusing: staged piece missing: $f"; exit 78; }; done
# staged.sha256 names the files as the BOX will see them; resolve each name to its source and compare hashes
# (the same case as tests/test_rpr_kit.py, which runs this check in CI where it costs nothing).
sha_of(){ (sha256sum "$1" 2>/dev/null || shasum -a 256 "$1") | cut -d" " -f1; }
while read -r want name; do
  case "$want" in \#*|"") continue;; esac
  case "$name" in
    rpr_run.sh|rpr_reduce.py|rpr_box.py|rpr_tiny.py) src="$HERE/$name";;
    *) say "refusing: staged.sha256 names $name, which this driver does not stage"; exit 78;;
  esac
  got=$(sha_of "$src")
  [ "$got" = "$want" ] || { say "refusing: $src is $got, staged.sha256 says $want"; exit 78; }
done < "$HERE/staged.sha256"
# The e4b the box installs is this checkout's HEAD (the launcher proves it is the manifest's heads.e4b), never a literal and
# never a caller's value; refused when the tree is dirty, so the commit describes the tree that was checked.
[ -z "${E4B_SHA:-}" ] || { say "refusing: E4B_SHA is derived from the launch tree here, not taken from the caller"; exit 78; }
E4B_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null) || { say "refusing: cannot read HEAD of $REPO"; exit 78; }
[ -z "$(git -C "$REPO" status --porcelain 2>/dev/null)" ] || { say "refusing: $REPO is dirty -- the box would install a commit that does not describe this tree"; exit 78; }
RUN_DIR=$E4B_RENT_RUN_DIR; DEADLINE=$E4B_RENT_DEADLINE_EPOCH
POLL=${RPR_POLL_S:-60}; W=${RPR_HOME:-/root/rpr}
HF_TOKEN_FILE=${HF_TOKEN_FILE:-$HOME/.config/hf/token}
# ---- the transport: ssh/scp/rsync to the rented box, or RPR_BOX_EXEC + tar to the dry box
if [ "$DRY" = 1 ]; then
  WHERE="dry box via $RPR_BOX_EXEC"
  box(){ "$RPR_BOX_EXEC" "$1"; }
  box_stage(){ local args=() f; for f in $STAGE; do args+=(-C "$(dirname "$f")" "$(basename "$f")"); done
    tar -cf - "${args[@]}" | box "tar -C $W -xf -" || return 1
    git -C "$REPO" archive --format=tar --prefix=e4bsrc/ "$E4B_SHA" | box "tar -C $W -xf -"; }
  box_fetch(){ box "cd $W && tar -cf - --exclude=./e4bsrc --exclude=./rpr-tiny --exclude=__pycache__ --exclude=./.cache --exclude=./hf ."       | tar -C "$1" -xf -; }
else
  HOST=$E4B_RENT_SSH_HOST; PORT=$E4B_RENT_SSH_PORT; WHERE="$HOST:$PORT"
  SSH="ssh -o BatchMode=yes $E4B_RENT_SSH_OPTS -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
  SCP="scp -q -o BatchMode=yes $E4B_RENT_SSH_OPTS -P $PORT"
  box(){ $SSH "$1"; }
  box_stage(){ $SCP $STAGE "root@$HOST:$W/"; }
  # The checkpoint stays on the box (the hub cache, outside $W), and so do the e4b clone and the fixture; records, logs,
  # the data slice and the verdict travel.
  box_fetch(){ rsync -az --no-links -e "ssh -o BatchMode=yes $E4B_RENT_SSH_OPTS -p $PORT"       --exclude '__pycache__' --exclude '.cache' --exclude 'hf' --exclude 'e4bsrc' --exclude 'rpr-tiny'       "root@$HOST:$W/" "$1/"; }
fi
NONCE=$(python3 -c 'import secrets; print(secrets.token_hex(32))') || { say "refusing: no nonce"; exit 78; }
PASS="RPR_RUN_ID=$RUN_ID RPR_RUN_NONCE=$NONCE RPR_DEADLINE_EPOCH=$DEADLINE RPR_INSTANCE_ID=$E4B_RENT_INSTANCE_ID E4B_SHA=$E4B_SHA"
# Only the dry-run switch and its lane directory travel: a rental is the registered run, so the knobs that change WHAT is
# measured are not forwarded -- a rehearsal sets them on its own box and the runner marks it REHEARSAL.
for v in RPR_DRY RPR_HOME; do [ -n "${!v:-}" ] && PASS="$PASS $v=$(printf %q "${!v}")"; done
if [ "${RPR_DRIVE_DRYRUN:-0}" = "1" ]; then echo "DRYRUN stage -> $WHERE:$W ; start: env $PASS bash rpr_run.sh ; poll TP_DONE.$NONCE until $DEADLINE ; fetch -> $RUN_DIR/rpr"; exit 0; fi
# The data slice's sha256, on the controller, before anything is staged (the box checks it again)
got=$(sha_of "$RPR_DATA")
[ "$got" = "$DATA_SHA" ] || { say "refusing: $RPR_DATA is $got, the registered data slice is $DATA_SHA"; exit 78; }
say "run $RUN_ID nonce=$NONCE -> $WHERE; e4b $E4B_SHA (the launch tree); stacks are the runner's constants; receipts -> $RUN_DIR/rpr; deadline $DEADLINE"
box "rm -rf -- $W && mkdir -p $W/logs /root/.cache/huggingface" || { say "stage failed: remote cleanup"; exit 20; }
box_stage || { say "stage failed: copy"; exit 20; }
if [ "$DRY" = 1 ]; then
  say "dry box: no hf token staged (the fixture's tokenizer and the texts are ungated)"
elif [ -s "$HF_TOKEN_FILE" ]; then   # authenticated pulls (unauthenticated shards throttle); the token never appears on a command line
  $SCP "$HF_TOKEN_FILE" "root@$HOST:/root/.cache/huggingface/token" && $SSH "chmod 600 /root/.cache/huggingface/token" || { say "stage failed: hf token"; exit 20; }
  say "hf token staged"
else
  say "no hf token file at $HF_TOKEN_FILE -- pulls run unauthenticated (both checkpoints are ungated)"
fi
LANE_STARTED_AT=$(date +%s)
# The launch streams the shared liveness helper ahead of the start, so the child's PID and /proc identity are recorded in
# the same shell that started it (bench/common/README.md, "Rental lane liveness"); the helper is never staged.
LAUNCH_REPLY=$({ cat "$LANE_HELPER"; printf '%s\n' "cd $W || exit 20; nohup env $PASS bash rpr_run.sh > outer.log 2>&1 < /dev/null & child=\$!; identity=\$(lane_proc_snapshot \$child); end=\$((\$(date +%s)+30)); while [ \$(date +%s) -lt \$end ]; do [ \"\$(cat RPR_RUN_NONCE 2>/dev/null)\" = '$NONCE' ] && { echo started:\$child; echo identity:\$identity; exit 0; }; kill -0 \$child 2>/dev/null || { wait \$child; echo child-exited-early:rc=\$? >&2; exit 125; }; sleep 1; done; echo nonce-handshake-timeout >&2; exit 124"; } | box "bash -s") || { say "start failed: child did not bind the nonce"; exit 21; }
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
OUT="$RUN_DIR/rpr"
rm -rf "$OUT" && mkdir -p "$OUT" || { say "fetch failed: local dir"; exit 22; }
box_fetch "$OUT" < /dev/null || { say "fetch failed"; exit 22; }
# links are never imported (bench/common/README.md, rule 8): refused before anything reads the tree
find "$OUT" -type l | grep -q . && { say "fetch refused: a link reached the run directory"; exit 22; }
say "fetched $(find "$OUT" -type f | wc -l | tr -d ' ') files"
[ "$(cat "$OUT/RPR_RUN_NONCE" 2>/dev/null)" = "$NONCE" ] || { say "stale or foreign nonce in fetched artifacts"; exit 24; }
[ -f "$OUT/TP_DONE.$NONCE" ] || {
  [ "$LANE_DEAD" = 1 ] && { say "lane DIED on the box: artifacts fetched, nothing measured"; exit 25; }
  say "lane did not finish (no TP_DONE for this run)"; exit 23; }
# The box's own exit code, handed to the launcher (bench/common/drive_tail.sh): 0 only with this nonce's success marker;
# the host codes (13, 14, 17, 18) and the runner's registered codes pass through; anything else is 26.
drive_finish "$OUT" "$NONCE" RPR "9 10 11 15 16 19 21 22 25 28 40 41 78 130"
