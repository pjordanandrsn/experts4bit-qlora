#!/bin/bash
# bench/rpf/rpf_drive.sh -- lane RPF, CONTROLLER side: the launcher's --command (bench/rpf/RPF-PREREG.md).
# Lane RPR's driver (bench/rpr/rpr_drive.sh) by named substitutions:
#   * it stages RPF's runner, reducer, box and dry fixture at staged.sha256 (no borrowed pieces), plus P140's data slice;
#   * the family comes from the run id and travels to the box as RPF_FAMILY;
#   * the e4b the box installs is the launch tree's HEAD (the lane head: the registration and this kit), derived here and
#     refused when the tree is dirty, never a literal; the DRY box gets that commit's tree (git archive) as e4bsrc/,
#     which its runner installs non-editable and tests;
#   * a Mixtral reading is refused without an hf token file: the repository is gated, and the fetch would fail only
#     after the paid install and premise;
#   * the run id must be one the registration declares: rpf-olmoe-5090-1..3 and rpf-mixtral-5090-1..3, each family's
#     reading and its two spares (bench/rpf/RPF-PREREG.md); any other is refused;
#   * RPF_DRY=1 is the USD 0 dry run: run ids rpf-<family>-dry-<n>, the box reached through RPF_BOX_EXEC (a local command
#     that runs one shell command on the dry box, stdin passed through) with tar for staging and fetching, and RPF_HOME
#     naming the dry box's lane directory. Everything else -- staging, the nonce handshake, the heartbeat, the fetch and
#     the exit codes -- is the paid path's.
# It starts the lane detached under a fresh nonce, polls TP_DONE.<nonce> with the tp4-style heartbeat/liveness check and
# fetches receipts -- never the checkpoint or the e4b tree. Nothing here creates, destroys or approves compute.
set -uo pipefail
say(){ echo "[$(date -u +%FT%TZ)] [rpf_drive] $*"; }
DRY=${RPF_DRY:-0}
if [ "$DRY" = 1 ]; then
  for v in E4B_RENT_RUN_DIR E4B_RENT_RUN_ID E4B_RENT_DEADLINE_EPOCH E4B_RENT_INSTANCE_ID RPF_BOX_EXEC; do
    [ -n "${!v:-}" ] || { say "refusing: $v is not set -- RPF_DRY=1 needs it"; exit 78; }
  done
else
for v in E4B_RENT_SSH_HOST E4B_RENT_SSH_PORT E4B_RENT_SSH_OPTS E4B_RENT_RUN_DIR E4B_RENT_RUN_ID E4B_RENT_DEADLINE_EPOCH E4B_RENT_INSTANCE_ID; do
  [ -n "${!v:-}" ] || { say "refusing: $v is not set -- run as rent.py --command after a live pre-flight"; exit 78; }
done
fi
# ---- the declared run ids: each family's reading and its two spares; the dry runs' own. The family is the id's.
RUN_ID=$E4B_RENT_RUN_ID
case "$RUN_ID" in
  rpf-olmoe-5090-[1-3]|rpf-mixtral-5090-[1-3]) [ "$DRY" != 1 ] || { say "refusing: $RUN_ID is a reading's id"; exit 78; };;
  rpf-olmoe-dry-[0-9]|rpf-olmoe-dry-[0-9][0-9]|rpf-mixtral-dry-[0-9]|rpf-mixtral-dry-[0-9][0-9])
    [ "$DRY" = 1 ] || { say "refusing: $RUN_ID is a dry run's id (RPF_DRY=1 only)"; exit 78; };;
  *) say "refusing: run id $RUN_ID is not declared (rpf-{olmoe,mixtral}-5090-1..3; rpf-{olmoe,mixtral}-dry-<n> dry)"; exit 78;;
esac
FAMILY=${RUN_ID#rpf-}; FAMILY=${FAMILY%%-*}
[ -z "${RPF_FAMILY:-}" ] || [ "$RPF_FAMILY" = "$FAMILY" ] || { say "refusing: RPF_FAMILY=$RPF_FAMILY, but $RUN_ID is a $FAMILY run"; exit 78; }
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
# P140's data slice travels from the controller (alpaca train[:400] as data.json, outside the repo), checked here and again
# on the box against the registered sha256 -- the box downloads no dataset.
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5
RPF_DATA=${RPF_DATA:-$HOME/p140-data/data.json}
[ "$(basename "$RPF_DATA")" = data.json ] || { say "refusing: RPF_DATA must be a file named data.json"; exit 78; }
STAGE="$HERE/rpf_run.sh $HERE/rpf_reduce.py $HERE/rpf_box.py $HERE/rpf_tiny.py $HERE/staged.sha256 $RPF_DATA"
for f in $STAGE; do [ -s "$f" ] || { say "refusing: staged piece missing: $f"; exit 78; }; done
# staged.sha256 names the files as the BOX will see them; resolve each name to its source and compare hashes
# (the same case as tests/test_rpf_kit.py, which runs this check in CI where it costs nothing).
sha_of(){ (sha256sum "$1" 2>/dev/null || shasum -a 256 "$1") | cut -d" " -f1; }
while read -r want name; do
  case "$want" in \#*|"") continue;; esac
  case "$name" in
    rpf_run.sh|rpf_reduce.py|rpf_box.py|rpf_tiny.py) src="$HERE/$name";;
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
POLL=${RPF_POLL_S:-60}; W=${RPF_HOME:-/root/rpf}
HF_TOKEN_FILE=${HF_TOKEN_FILE:-$HOME/.config/hf/token}
# ---- the transport: ssh/scp/rsync to the rented box, or RPF_BOX_EXEC + tar to the dry box
if [ "$DRY" = 1 ]; then
  WHERE="dry box via $RPF_BOX_EXEC"
  box(){ "$RPF_BOX_EXEC" "$1"; }
  box_stage(){ local args=() f; for f in $STAGE; do args+=(-C "$(dirname "$f")" "$(basename "$f")"); done
    tar -cf - "${args[@]}" | box "tar -C $W -xf -" || return 1
    git -C "$REPO" archive --format=tar --prefix=e4bsrc/ "$E4B_SHA" | box "tar -C $W -xf -" || return 1
    # A gated family's configuration and tokenizer at the pinned revision, fetched on the controller (RPF_TINY_SOURCE).
    [ -z "${RPF_TINY_SOURCE:-}" ] || tar -C "$RPF_TINY_SOURCE" -cf - . | box "mkdir -p $W/tiny-source-$FAMILY && tar -C $W/tiny-source-$FAMILY -xf -"; }
  box_fetch(){ box "cd $W && tar -cf - --exclude=./e4bsrc --exclude='./rpf-tiny-*' --exclude='./tiny-source-*' --exclude=__pycache__ --exclude=./.cache --exclude=./hf ."       | tar -C "$1" -xf -; }
else
  HOST=$E4B_RENT_SSH_HOST; PORT=$E4B_RENT_SSH_PORT; WHERE="$HOST:$PORT"
  SSH="ssh -o BatchMode=yes $E4B_RENT_SSH_OPTS -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
  SCP="scp -q -o BatchMode=yes $E4B_RENT_SSH_OPTS -P $PORT"
  box(){ $SSH "$1"; }
  box_stage(){ $SCP $STAGE "root@$HOST:$W/"; }
  # The checkpoint stays on the box (the hub cache, outside $W), and so do the e4b clone and the fixture; records, logs,
  # the data slice and the verdict travel.
  box_fetch(){ rsync -az -e "ssh -o BatchMode=yes $E4B_RENT_SSH_OPTS -p $PORT"       --exclude '__pycache__' --exclude '.cache' --exclude 'hf' --exclude 'e4bsrc' --exclude 'rpf-tiny-*'       "root@$HOST:$W/" "$1/"; }
fi
NONCE=$(python3 -c 'import secrets; print(secrets.token_hex(32))') || { say "refusing: no nonce"; exit 78; }
PASS="RPF_RUN_ID=$RUN_ID RPF_FAMILY=$FAMILY RPF_RUN_NONCE=$NONCE RPF_DEADLINE_EPOCH=$DEADLINE RPF_INSTANCE_ID=$E4B_RENT_INSTANCE_ID E4B_SHA=$E4B_SHA"
# Only the dry-run switch and its lane directory travel: a rental is the registered run, so the knobs that change WHAT is
# measured are not forwarded -- a rehearsal sets them on its own box and the runner marks it REHEARSAL.
for v in RPF_DRY RPF_HOME; do [ -n "${!v:-}" ] && PASS="$PASS $v=$(printf %q "${!v}")"; done
if [ "${RPF_DRIVE_DRYRUN:-0}" = "1" ]; then echo "DRYRUN stage -> $WHERE:$W ; start: env $PASS bash rpf_run.sh ; poll TP_DONE.$NONCE until $DEADLINE ; fetch -> $RUN_DIR/rpf"; exit 0; fi
# The data slice's sha256, on the controller, before anything is staged (the box checks it again)
got=$(sha_of "$RPF_DATA")
[ "$got" = "$DATA_SHA" ] || { say "refusing: $RPF_DATA is $got, the registered data slice is $DATA_SHA"; exit 78; }
if [ "$DRY" != 1 ] && [ "$FAMILY" = mixtral ] && [ ! -s "$HF_TOKEN_FILE" ]; then
  say "refusing: no hf token file at $HF_TOKEN_FILE -- Mixtral's repository is gated"; exit 78
fi
say "run $RUN_ID ($FAMILY) nonce=$NONCE -> $WHERE; e4b $E4B_SHA (the launch tree); stacks are the runner's constants; receipts -> $RUN_DIR/rpf; deadline $DEADLINE"
box "rm -rf -- $W && mkdir -p $W/logs /root/.cache/huggingface" || { say "stage failed: remote cleanup"; exit 20; }
box_stage || { say "stage failed: copy"; exit 20; }
if [ "$DRY" = 1 ]; then
  say "dry box: no hf token staged (a gated family's configuration and tokenizer travel as tiny-source-<family>/)"
elif [ -s "$HF_TOKEN_FILE" ]; then   # authenticated pulls (unauthenticated shards throttle); the token never appears on a command line
  $SCP "$HF_TOKEN_FILE" "root@$HOST:/root/.cache/huggingface/token" && $SSH "chmod 600 /root/.cache/huggingface/token" || { say "stage failed: hf token"; exit 20; }
  say "hf token staged"
else
  say "no hf token file at $HF_TOKEN_FILE -- pulls run unauthenticated (Mixtral's repository is gated: its fetch will fail)"
fi
box "cd $W || exit 20; nohup env $PASS bash rpf_run.sh > outer.log 2>&1 < /dev/null & child=\$!; end=\$((\$(date +%s)+30)); while [ \$(date +%s) -lt \$end ]; do [ \"\$(cat RPF_RUN_NONCE 2>/dev/null)\" = '$NONCE' ] && { echo started:\$child; exit 0; }; kill -0 \$child 2>/dev/null || { wait \$child; echo child-exited-early:rc=\$? >&2; exit 125; }; sleep 1; done; echo nonce-handshake-timeout >&2; exit 124" || { say "start failed: child did not bind the nonce"; exit 21; }
# ---- heartbeat + liveness (e4b#641, tp4_drive.sh's): a stall is REPORTED, never acted on; two consecutive definite
# zeros for the lane's own process with no TP_DONE end the wait with their own code (25).
STALL_S=${RPF_STALL_S:-900}; RPF_MIN_PROGRESS_MB=${RPF_MIN_PROGRESS_MB:-16}
progress_verdict() {  # idle_s stall_s util dfk_now dfk_prev du_now du_prev -> "" | "fetching:<delta>" | "stall:<idle_s>"
  idle_s=$1; stall_s=$2; util=$3; dfk_now=$4; dfk_prev=$5; du_now=$6; du_prev=$7; min_mb=$RPF_MIN_PROGRESS_MB
  consumed=0; grew=0
  if [ -n "$dfk_now" ] && [ -n "$dfk_prev" ] && [ "$dfk_now" -lt "$dfk_prev" ] 2>/dev/null; then consumed=$(( (dfk_prev - dfk_now) / 1024 )); fi
  if [ -n "$du_now" ] && [ -n "$du_prev" ] && [ "$du_now" -gt "$du_prev" ] 2>/dev/null; then grew=$((du_now - du_prev)); fi
  if [ "$consumed" -ge "$min_mb" ] || [ "$grew" -ge "$min_mb" ]; then
    if [ "$consumed" -ge "$grew" ]; then echo "fetching:-${consumed}M on disk"; else echo "fetching:+${grew}M in tree"; fi
    return 0
  fi
  if [ "$idle_s" -ge "$stall_s" ] && [ "${util:-0}" -eq 0 ] 2>/dev/null; then echo "stall:$idle_s"; fi
}
lane_dead() { [ "${1:-}" = "0" ] && [ "${2:-}" = "0" ] && echo dead; }
say "lane started; polling TP_DONE every ${POLL}s with a heartbeat (stall reported after ${STALL_S}s; never acted on; a lane whose process is gone for two polls ends the wait)"
LAST=""; LAST_CHANGE=$(date +%s); LAST_DFK=""; LAST_DU=""; LAST_LIVE=""; LANE_DEAD=0
while :; do
  now=$(date +%s)
  box "test -f $W/TP_DONE.$NONCE" 2>/dev/null < /dev/null && { say "TP_DONE seen"; break; }
  [ "$now" -ge $((DEADLINE - POLL)) ] && { say "deadline reached without TP_DONE -- fetching what exists"; break; }
  hb=$(box "echo \"\$(grep -v '^[[:space:]]*$' $W/summary.txt 2>/dev/null | tail -n 1 | cut -c1-160) | gpu \$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ') | du \$(du -sm $W 2>/dev/null | cut -f1)M | disk \$(df -h /root | tail -1 | awk '{print \$4}') | dfk \$(df -k /root | tail -1 | awk '{print \$4}') | live \$(pgrep -f 'bash rpf_run.sh' | wc -l | tr -d ' ')\"" 2>/dev/null < /dev/null)
  line=${hb%% | gpu*}; util=$(echo "$hb" | sed -n 's/.*| gpu \([0-9]*\),.*/\1/p')
  dfk=$(echo "$hb" | sed -n 's/.*| dfk \([0-9]*\).*/\1/p'); duM=$(echo "$hb" | sed -n 's/.*| du \([0-9]*\)M.*/\1/p')
  live=$(echo "$hb" | sed -n 's/.*| live \([0-9]*\).*/\1/p')
  if [ "$line" != "$LAST" ]; then [ -n "$line" ] && say "box: $line"; LAST=$line; LAST_CHANGE=$now; fi
  if [ -n "$(lane_dead "$live" "$LAST_LIVE")" ]; then
    say "LANE DEAD: no 'bash rpf_run.sh' on the box for two consecutive polls and no TP_DONE -- not waiting out the deadline"
    LANE_DEAD=1; break
  fi
  LAST_LIVE=$live
  verdict=$(progress_verdict "$((now - LAST_CHANGE))" "$STALL_S" "${util:-0}" "$dfk" "$LAST_DFK" "$duM" "$LAST_DU")
  LAST_DFK=$dfk; LAST_DU=$duM
  case "$verdict" in
    fetching:*) stall=" fetching (${verdict#fetching:} since last hb)" ;;
    stall:*)    stall=" STALL? (no summary change for ${verdict#stall:}s, GPU idle and no disk movement -- LOOK, do not kill)" ;;
    *)          stall="" ;;
  esac
  say "hb: ${hb:-<no answer>} | left $((DEADLINE - now))s$stall"
  sleep "$POLL"
done
rm -rf "$RUN_DIR/rpf" && mkdir -p "$RUN_DIR/rpf" || { say "fetch failed: local dir"; exit 22; }
box_fetch "$RUN_DIR/rpf" < /dev/null || { say "fetch failed"; exit 22; }
say "fetched $(ls "$RUN_DIR/rpf" | wc -l | tr -d ' ') entries"
[ "$(cat "$RUN_DIR/rpf/RPF_RUN_NONCE" 2>/dev/null)" = "$NONCE" ] || { say "stale or foreign nonce in fetched artifacts"; exit 24; }
[ -f "$RUN_DIR/rpf/TP_DONE.$NONCE" ] || {
  [ "${LANE_DEAD:-0}" = 1 ] && { say "lane DIED on the box: its process was gone with no RPF_EXIT_CODE and no TP_DONE -- artifacts fetched, nothing measured"; exit 25; }
  say "lane did not finish (no TP_DONE for this run)"; exit 23; }
RC=$(cat "$RUN_DIR/rpf/RPF_EXIT_CODE.$NONCE" 2>/dev/null); case "$RC" in ''|*[!0-9]*) say "malformed exit code"; exit 24;; esac
[ -f "$RUN_DIR/rpf/RPF_SUCCESS.$NONCE" ] && [ "$RC" = 0 ] || { say "lane exit rc=$RC without success marker"; exit "$RC"; }
say "lane complete rc=0"; exit 0
