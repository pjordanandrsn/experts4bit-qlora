#!/bin/bash
# bench/tc1/tc1_drive.sh -- lane TC1, CONTROLLER side: the launcher's --command (adertha-agents tools/pod-launch.sh ->
# adertha.compute.rent). Reads the box from the launcher's environment (E4B_RENT_SSH_HOST/_PORT, _RUN_DIR, _RUN_ID,
# _DEADLINE_EPOCH, _INSTANCE_ID), stages the tc1 pieces + tp4's Alpaca builder + the HF token, starts tc1_run.sh detached
# under a fresh nonce, polls TP_DONE.<nonce> with a per-poll HEARTBEAT line (box summary tail + GPU util/mem + workdir size;
# a stall is REPORTED, never acted on), fetches receipts (never the venvs, caches or adapters).
# PROVENANCE: copied from bench/tp4/tp4_drive.sh @ e4b main 10ce711d with TC1 names; the forwarded-knob list below covers
# EVERY TC1_* the box script and the arm read from the environment (tests/test_tc1_arm.py asserts it against tc1_run.sh).
# TC1b (TC1_FAMILIES=qwen3curve) stages the same pieces plus bench/flagship-matrix's n9_datasets.py + ds_manifest.json (the anchor pair's text).
# TC2 (TC1_FAMILIES=tc2small on TC1_BOX=A; TC1_BOX=B defaults to tc2big) stages the same pieces and forwards the TC1_SMALL_* instrument knobs.
# TC1_BOX=A (required; TC1's only registered box) or B (lane TC2's box B).   Nothing here creates, destroys or approves compute.
set -uo pipefail
LAST_SAY=""
say(){ LAST_SAY="$*"; echo "[$(date -u +%FT%TZ)] [tc1_drive] $*"; }
# On any non-zero exit the receipt names a reason (adertha-agents#209): the drive's last message and, once the box's artifacts are
# fetched, the box's last error line. Reporting only: it never changes the exit code.
drive_exit_note(){ local rc=$? d=${E4B_RENT_RUN_DIR:-}; [ "$rc" = 0 ] && return 0; [ -n "$d" ] && [ -d "$d" ] || return 0
  if declare -F lane_write_command_error >/dev/null; then lane_write_command_error "$d" "$rc" "$LAST_SAY" "$(lane_box_error_line "$d/tc1")" || true
  else printf 'rc=%s; drive: %s\n' "$rc" "$LAST_SAY" | tr -d '\000-\010\013-\037' > "$d/command-error.txt" || true; fi; return 0; }   # helper not yet sourced
trap drive_exit_note EXIT
for v in E4B_RENT_SSH_HOST E4B_RENT_SSH_PORT E4B_RENT_SSH_OPTS E4B_RENT_RUN_DIR E4B_RENT_RUN_ID E4B_RENT_DEADLINE_EPOCH E4B_RENT_INSTANCE_ID TC1_BOX; do
  [ -n "${!v:-}" ] || { say "refusing: $v is not set -- run as rent.py --command after a live pre-flight"; exit 78; }
done
case "$TC1_BOX" in A|B) ;; *) say "refusing: TC1_BOX must be A (TC1's one RTX 5090) or B (lane TC2's box B, tc2big)"; exit 78;; esac
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
LANE_HELPER="$REPO/bench/common/lane_liveness.sh"
source "$LANE_HELPER" || { say "refusing: missing lane liveness helper"; exit 78; }
# TC1b (the qwen3curve token): + the clinical builder and its manifest, referenced where tp4_drive.sh references them (never copied into bench/tc1)
STAGE="$HERE/tc1_run.sh $HERE/tc1_arm.py $HERE/tc1_reduce.py $REPO/bench/tp4/tp4_alpaca.py $REPO/bench/flagship-matrix/drivers/n9_datasets.py $REPO/bench/flagship-matrix/ds_manifest.json"
# A lane that governs its own draw through tp4's machinery (P67: bench/p67/p67_drive.sh) stages its box-side
# guard beside these and has the box start THAT, which checks its pins and registered knobs and then execs
# tc1_run.sh. Both default to tp4's own behaviour; the runner must be one of the staged files.
# HP1 (the qwen3hp1 token; bench/hp1/HP1-PREREG.md): the evaluator, its library, the reducer and the shakedown cut, beside tc1_arm.py
case " ${TC1_FAMILIES:-} " in *" qwen3hp2 "*) STAGE="$STAGE $REPO/bench/hp2/hp2_reduce.py";; esac   # HP2 + the hp1 pieces below
case " ${TC1_FAMILIES:-} " in *" qwen3hp1 "*|*" qwen3hp1k "*|*" qwen3hp1p "*|*" qwen3hp1cal "*|*" qwen3hp2 "*) STAGE="$STAGE $REPO/bench/hp1/hp1_lib.py $REPO/bench/hp1/hp1_eval.py $REPO/bench/hp1/hp1_calib.py $REPO/bench/hp1/hp1_caltokens.py $REPO/bench/hp1/hp1_reduce.py $REPO/bench/hp1/hp1_trunc.py";; esac
# #1767 (the qwen3axo1767 token; bench/tc1/AXO1767-PREREG.md): the HP1 evaluator, its library and the cut, plus the four-score reducer
case " ${TC1_FAMILIES:-} " in *" qwen3axo1767 "*|*" qwen3axo1767b "*) STAGE="$STAGE $REPO/bench/hp1/hp1_lib.py $REPO/bench/hp1/hp1_eval.py $REPO/bench/hp1/hp1_trunc.py $REPO/bench/tc1/axo1767_reduce.py $REPO/bench/tc1/pypi_probe.py";; esac
# HBD (the qwen3hbd token; bench/hbd/PREREG-hbd.md): the cut, the calibration tokens and HP1's library, the sibling probe and the reducer
case " ${TC1_FAMILIES:-} " in *" qwen3hbd "*) STAGE="$STAGE $REPO/bench/hp1/hp1_lib.py $REPO/bench/hp1/hp1_trunc.py $REPO/bench/hp1/hp1_caltokens.py $REPO/bench/hbd/hbd_probe.py $REPO/bench/hbd/hbd_reduce.py";; esac
# HP3 (the qwen3hp3 / qwen3hp3shake tokens; bench/hp3/HP3-PREREG.md): HP1's library, cut, tokens, evaluator and reducer (hp3_reduce reuses
# it), AXO1767's reducer (the engagement check), the build probe and HP3's reducer
case " ${TC1_FAMILIES:-} " in *" qwen3hp3 "*|*" qwen3hp3shake "*|*" qwen3hp3r "*|*" qwen3hp3rshake "*) STAGE="$STAGE $REPO/bench/hp1/hp1_lib.py $REPO/bench/hp1/hp1_eval.py $REPO/bench/hp1/hp1_trunc.py $REPO/bench/hp1/hp1_caltokens.py $REPO/bench/hp1/hp1_reduce.py $REPO/bench/tc1/axo1767_reduce.py $REPO/bench/hp3/hp3_build.py $REPO/bench/hp3/hp3_reduce.py";; esac
# TC1 amendment 79: the release proof (bench/tc1/release_proof.py, byte-identical to loggetta's, its sha256 pinned in the PREREG and the tests)
case " ${TC1_FAMILIES:-} " in *" qwen3pos79 "*) STAGE="$STAGE $HERE/release_proof.py";; esac
# TC1 amendment 80: the release proof, the version-aware engagement check and the shared card-clock screen
case " ${TC1_FAMILIES:-} " in *" qwen3pos80 "*) STAGE="$STAGE $HERE/release_proof.py $HERE/f15v2.py $REPO/bench/common/card_clock.py";; esac
# TC1 amendment 85: its pins, gate and rule in one file, the release proof, and the timed-step card clock with the helper it reads
case " ${TC1_FAMILIES:-} " in *" qwen3pos85 "*) STAGE="$STAGE $HERE/pos85.py $HERE/tc1_trainer_arm.py $HERE/source_proof.py $HERE/release_proof.py $REPO/bench/common/card_clock.py $REPO/bench/common/card_clock_timed.py";; esac
STAGE="$STAGE ${TC1_EXTRA_STAGE:-}"; RUNNER=${TC1_RUNNER:-tc1_run.sh}
case " $STAGE " in *"/$RUNNER "*) ;; *) say "refusing: TC1_RUNNER=$RUNNER is not a staged file"; exit 78;; esac
for f in $STAGE; do [ -s "$f" ] || { say "refusing: staged piece missing: $f"; exit 78; }; done
# another experiment on amendment 85's box (tc1_run.sh, TC1_POS85_BODY): its script has to be among the staged files
case "${TC1_POS85_BODY:-}:${TC1_FAMILIES:-}:$STAGE " in :*|*:qwen3pos85:*"/${TC1_POS85_BODY:-} "*) ;; *) say "refusing: TC1_POS85_BODY=$TC1_POS85_BODY is not a staged file, or the family is not qwen3pos85"; exit 78;; esac
# HP1 split box 2 (qwen3hp1p, HP1-PREREG Amendment 2): box 1's carries are checked HERE, before anything is rented, so a mis-pin is a
# $0 refusal and never a paid box that spends the run id. Three 64-hex pins, and TC1_EXTRA_STAGE files named eval_K.json, select.json and
# bulk_manifest.json whose sha256 equal them.
case " ${TC1_FAMILIES:-} " in *" qwen3hp1p "*)
  for pv in "eval_K.json:${TC1_HP1_K_EVAL_SHA256:-}" "select.json:${TC1_HP1_K_SELECT_SHA256:-}" "bulk_manifest.json:${TC1_HP1_K_MANIFEST_SHA256:-}"; do
    pf=${pv%%:*}; pw=${pv#*:}
    case "$pw" in *[!0-9a-f]*|"") say "refusing: the $pf pin is not a 64-hex sha256 ('$pw')"; exit 78;; esac
    [ ${#pw} -eq 64 ] || { say "refusing: the $pf pin is not a 64-hex sha256 ('$pw')"; exit 78; }
    pp=""; for f in ${TC1_EXTRA_STAGE:-}; do [ "$(basename "$f")" = "$pf" ] && pp=$f; done
    [ -n "$pp" ] || { say "refusing: box 1's $pf is not in TC1_EXTRA_STAGE"; exit 78; }
    pg=$(python3 -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$pp") || { say "refusing: cannot hash $pp"; exit 78; }
    [ "$pg" = "$pw" ] || { say "refusing: $pp hashes to $pg, not box 1's pinned $pw"; exit 78; }
  done;;
esac
# end HP1 split box 2 pins
# The e4b the BOX installs is the e4b this driver ships from: the launcher has proven this checkout is the manifest's heads.e4b
# (pod-launch.sh check_tree). Derived, never a literal; refused if the tree is dirty (p39-box1b-3's lesson).
if [ -z "${E4B_SHA:-}" ]; then
  E4B_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null) || { say "refusing: cannot read HEAD of $REPO"; exit 78; }
  [ -z "$(git -C "$REPO" status --porcelain 2>/dev/null)" ] || { say "refusing: $REPO is dirty -- the box would install a commit that does not describe this tree"; exit 78; }
fi
case "$E4B_SHA" in *[!0-9a-f]*|"") say "refusing: E4B_SHA is not a 40-char hex sha ($E4B_SHA)"; exit 78;; esac
[ ${#E4B_SHA} -eq 40 ] || { say "refusing: E4B_SHA is not a 40-char hex sha ($E4B_SHA)"; exit 78; }
# grouped-nf4-gemm at the v0.34.0 release (TC1-PREREG "Environments"). This is the COMMIT the tag points to (`git rev-parse
# v0.34.0^{commit}` in the sibling checkout, 2026-10-01; also CI's pin): the draft names bdcd6ad3d1d21ecaa56d339dbf554650dcd4c33b,
# which is the annotated TAG OBJECT, not the commit -- the box tripwire compares pip's recorded commit_id with this value and
# would fail against the tag object's id.
GNF4_SHA=${GNF4_SHA:-846b512b905468c08f5748943d08769b572affa2}
[ ${#GNF4_SHA} -eq 40 ] || { say "refusing: GNF4_SHA is not a 40-char hex sha ($GNF4_SHA)"; exit 78; }
# TC1 amendment 79: the qwen3pos79 token runs only at its kit's pins, which tc1_run.sh holds (POS79_*); a mismatch refuses HERE, before any
# box is rented, rather than on a booted one (the box's own gate refuses the same, rc 78)
case " ${TC1_FAMILIES:-} " in *" qwen3pos79 "*)
  p79(){ sed -n "s/^$1=\([0-9a-f.]*\).*/\1/p; s/.*; $1=\([0-9a-f.]*\).*/\1/p" "$HERE/tc1_run.sh" | head -1; }
  P79_WHY=""
  [ "$E4B_SHA" = "$(p79 POS79_E4B_SHA)" ] || P79_WHY="E4B_SHA $E4B_SHA is not the kit's $(p79 POS79_E4B_SHA)"
  [ "$GNF4_SHA" = "$(p79 POS79_GNF4_SHA)" ] || P79_WHY="${P79_WHY:+$P79_WHY; }GNF4_SHA $GNF4_SHA is not the kit's $(p79 POS79_GNF4_SHA)"
  [ "${TC1_UNSLOTH_VERSION:-}" = "$(p79 POS79_UNSLOTH)" ] || P79_WHY="${P79_WHY:+$P79_WHY; }TC1_UNSLOTH_VERSION ${TC1_UNSLOTH_VERSION:-unset} is not $(p79 POS79_UNSLOTH)"
  [ "${TC1_UNSLOTH_ZOO_VERSION:-}" = "$(p79 POS79_UNSLOTH_ZOO)" ] || P79_WHY="${P79_WHY:+$P79_WHY; }TC1_UNSLOTH_ZOO_VERSION ${TC1_UNSLOTH_ZOO_VERSION:-unset} is not $(p79 POS79_UNSLOTH_ZOO)"
  [ -z "${TC1_E4B_ENV:-}" ] && [ -z "${TC1_ARM_EXTRA_ENV:-}" ] || P79_WHY="${P79_WHY:+$P79_WHY; }TC1_E4B_ENV / TC1_ARM_EXTRA_ENV must be empty"
  [ -z "$P79_WHY" ] || { say "refusing (amendment 79 pins): $P79_WHY"; exit 78; };;
esac
# TC1 amendment 80: the same, at its kit's pins (tc1_run.sh's POS80_*), before any box is rented
case " ${TC1_FAMILIES:-} " in *" qwen3pos80 "*)
  p80(){ sed -n "s/^$1=\([0-9a-f.]*\).*/\1/p; s/.*; $1=\([0-9a-f.]*\).*/\1/p" "$HERE/tc1_run.sh" | head -1; }
  P80_WHY=""
  [ "$E4B_SHA" = "$(p80 POS80_E4B_SHA)" ] || P80_WHY="E4B_SHA $E4B_SHA is not the kit's $(p80 POS80_E4B_SHA)"
  [ "$GNF4_SHA" = "$(p80 POS80_GNF4_SHA)" ] || P80_WHY="${P80_WHY:+$P80_WHY; }GNF4_SHA $GNF4_SHA is not the kit's $(p80 POS80_GNF4_SHA)"
  [ "${TC1_UNSLOTH_VERSION:-}" = "$(p80 POS80_UNSLOTH)" ] || P80_WHY="${P80_WHY:+$P80_WHY; }TC1_UNSLOTH_VERSION ${TC1_UNSLOTH_VERSION:-unset} is not $(p80 POS80_UNSLOTH)"
  [ "${TC1_UNSLOTH_ZOO_VERSION:-}" = "$(p80 POS80_UNSLOTH_ZOO)" ] || P80_WHY="${P80_WHY:+$P80_WHY; }TC1_UNSLOTH_ZOO_VERSION ${TC1_UNSLOTH_ZOO_VERSION:-unset} is not $(p80 POS80_UNSLOTH_ZOO)"
  [ -z "${TC1_E4B_ENV:-}" ] && [ -z "${TC1_ARM_EXTRA_ENV:-}" ] || P80_WHY="${P80_WHY:+$P80_WHY; }TC1_E4B_ENV / TC1_ARM_EXTRA_ENV must be empty"
  [ -z "$P80_WHY" ] || { say "refusing (amendment 80 pins): $P80_WHY"; exit 78; };;
esac
# TC1 amendment 85: the box's own question (pos85.py check-pins), asked here before any box is rented
case " ${TC1_FAMILIES:-} " in *" qwen3pos85 "*)
  P85_WHY=$(python3 "$HERE/pos85.py" check-pins --families "$TC1_FAMILIES" --e4b-sha "$E4B_SHA" --gnf4-sha "$GNF4_SHA" --unsloth "${TC1_UNSLOTH_VERSION:-}" \
    --zoo "${TC1_UNSLOTH_ZOO_VERSION:-}" --e4b-env "${TC1_E4B_ENV:-}" --extra-env "${TC1_ARM_EXTRA_ENV:-}" 2>&1) \
    || { say "refusing (amendment 85 pins): $P85_WHY"; exit 78; };;
esac
HOST=$E4B_RENT_SSH_HOST; PORT=$E4B_RENT_SSH_PORT; RUN_DIR=$E4B_RENT_RUN_DIR; RUN_ID=$E4B_RENT_RUN_ID; DEADLINE=$E4B_RENT_DEADLINE_EPOCH
SSH="ssh -o BatchMode=yes $E4B_RENT_SSH_OPTS -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
SCP="scp -q -o BatchMode=yes $E4B_RENT_SSH_OPTS -P $PORT"
POLL=${TC1_POLL_S:-60}; STALL_S=${TC1_STALL_S:-900}; W=/root/tc1
HF_TOKEN_FILE=${HF_TOKEN_FILE:-$HOME/.config/hf/token}
NONCE=$(python3 -c 'import secrets; print(secrets.token_hex(32))') || { say "refusing: no nonce"; exit 78; }
# TC1 amendment 76: a second grouped-nf4-gemm commit the family switches to on the box; a full 40-char sha or unset
case "${GNF4_SHA_B:-}" in "") ;; *[!0-9a-f]*) say "refusing: GNF4_SHA_B is not a 40-char hex sha ($GNF4_SHA_B)"; exit 78;; *) [ ${#GNF4_SHA_B} -eq 40 ] || { say "refusing: GNF4_SHA_B is not a 40-char hex sha ($GNF4_SHA_B)"; exit 78; };; esac
PASS="TC1_BOX=$TC1_BOX TC1_RUN_ID=$RUN_ID TC1_RUN_NONCE=$NONCE TC1_DEADLINE_EPOCH=$DEADLINE TC1_INSTANCE_ID=$E4B_RENT_INSTANCE_ID E4B_SHA=$E4B_SHA GNF4_SHA=$GNF4_SHA ${GNF4_SHA_B:+GNF4_SHA_B=$GNF4_SHA_B }${TC1_PROF_ALARM:+TC1_PROF_ALARM=$TC1_PROF_ALARM }${TC1_PROFILE_STEPS:+TC1_PROFILE_STEPS=$TC1_PROFILE_STEPS }${TC1_PROFILE_WARM:+TC1_PROFILE_WARM=$TC1_PROFILE_WARM }"
# Every knob the box-side script reads from the environment must be forwardable, or an amendment that changes one
# of them silently does not reach the box: tp4's lesson: TP4-PREREG amendment 2 cut the eval instrument for the large families
# and TC1_EVAL_N / TC1_EVAL_EVERY were absent from this list, so box C would have run the pre-amendment eval.
for v in TC1_FAMILIES TC1_SKIP TC1_UNSLOTH_VERSION TC1_UNSLOTH_ZOO_VERSION TC1_PIN_FALLBACK TC1_STEPS TC1_LOAD_GATE TC1_LOAD_RETRIES \
         TC1_EVAL_N TC1_EVAL_EVERY TC1_SEQ TC1_MB TC1_ACCUM TC1_R TC1_ALPHA TC1_LR TC1_WD TC1_OPTIM TC1_SCHED TC1_WARMUP TC1_SEED \
         TC1_MATCHED_SEED TC1_AUTOCAST TC1_DS_ALPACA_SHA TC1_TRANSFORMERS_VER TC1_BNB_VER TC1_PEFT_VER TC1_GPU_CLASS TC1_MIN_DISK_GB TC1_PYPI_MIN_MBPS \
         TC1_PREREG TC1_BATCHED_PAD_WASTE_LIMIT TC1_PHASE_BUDGET_S TC1_ANCHOR_JSON TC1_AXOLOTL_VERSION \
         TC1_CURVE_STEPS TC1_CURVE_EVAL_EVERY TC1_CURVE_EVAL_N TC1_T1_MB TC1_T1_ACCUM TC1_R64_R TC1_R64_ALPHA \
         TC1_SMALL_STEPS TC1_SMALL_EVAL_N TC1_SMALL_EVAL_EVERY TC1_E4B_ENV TC1_PACK TC1_FREE_OUTPUTS TC1_PAD_CENSUS \
         TC1_HP1_EVAL_N TC1_HP1_EVAL_EVERY TC1_HP1_SEL_SEEDS TC1_HP1_CONF_SEEDS TC1_HP1_SHAKE_LAYERS TC1_HP1_SHAKE_STEPS TC1_HP1_DROP_AXOLOTL TC1_HP1_ZERO_TOL \
         TC1_HP1_K_EVAL_SHA256 TC1_HP1_K_SELECT_SHA256 TC1_HP1_K_MANIFEST_SHA256 TC1_STEP_MEM TC1_POS85_BODY \
         MG1_FAMILIES MG1_STEPS MG1_PROVE MG1_LADDER_ONLY MG1_LADDER_ARGS MG1_P2_ARM RD1_PROVE DQ11_REQUIRED_DRIVER; do   # TC1b (tc1_run.sh's curve / t1 / r64 knobs); TC2 (the small families' instrument); TC1 amendment 39 (TC1_PACK: the packed regime; TC1_FREE_OUTPUTS: each micro-batch's output released); MG1 (bench/moegen/mg1_run.sh; never MG1_REHEARSAL)
  # Quoted: run tp4-b-p46cut-3 passed TC1_FAMILIES='qwen3 qwen3_5' and the remote `env ... bash tc1_run.sh` saw the second
  # word as the COMMAND -- rc=127 before the nonce was bound, a HARNESS_ERROR row. %q survives the remote shell's re-parse.
  [ -n "${!v:-}" ] && PASS="$PASS $v=$(printf %q "${!v}")"
done
if [ "${TC1_DRIVE_DRYRUN:-0}" = "1" ]; then echo "DRYRUN stage [$(for f in $STAGE; do printf '%s ' "${f##*/}"; done)] -> root@$HOST:$W ; start: env $PASS bash $RUNNER ; poll TP_DONE.$NONCE until $DEADLINE ; fetch -> $RUN_DIR/tc1"; exit 0; fi
say "run $RUN_ID box $TC1_BOX nonce=$NONCE -> $HOST:$PORT; e4b $E4B_SHA (from $REPO); gnf4 $GNF4_SHA; receipts -> $RUN_DIR/tc1; deadline $DEADLINE"
$SSH "rm -rf -- $W && mkdir -p $W/logs $W/data /root/.cache/huggingface" || { say "stage failed: remote cleanup"; exit 20; }
if [ "${TC1_L_CENSUS:-0}" = 1 ]; then
  python3 "${TC1_CENSUS_STAGE_HELPER:?}" stage --scp "$SCP" --ssh "$SSH" --remote "root@$HOST:$W/" $STAGE || { say "stage failed: direct rate gate"; exit 20; }
else
  $SCP $STAGE "root@$HOST:$W/" || { say "stage failed: scp"; exit 20; }
fi
if [ -s "$HF_TOKEN_FILE" ]; then
  if python3 "$REPO/bench/common/token_scope.py" --token-file "$HF_TOKEN_FILE"; then
    $SCP "$HF_TOKEN_FILE" "root@$HOST:/root/.cache/huggingface/token" && $SSH "chmod 600 /root/.cache/huggingface/token" || { say "stage failed: hf token"; exit 20; }
    say "hf token staged"
  else
    token_rc=$?
    [ "$token_rc" != 78 ] || { say "refusing: token read-only: no"; exit 78; }
    # Ignore cached box credentials too when verification is unavailable.
    PASS="$PASS HF_HUB_DISABLE_IMPLICIT_TOKEN=1"
    say "token unverified, staging none"
  fi
else
  PASS="$PASS HF_HUB_DISABLE_IMPLICIT_TOKEN=1"
  say "no token file, staging none"
fi
LANE_STARTED_AT=$(date +%s)
LAUNCH_REPLY=$({ cat "$LANE_HELPER"; printf '%s\n' "cd $W || exit 20; nohup env $PASS bash $RUNNER > outer.log 2>&1 < /dev/null & child=\$!; identity=\$(lane_proc_snapshot \$child); end=\$((\$(date +%s)+30)); while [ \$(date +%s) -lt \$end ]; do [ \"\$(cat TC1_RUN_NONCE 2>/dev/null)\" = '$NONCE' ] && { echo started:\$child; echo identity:\$identity; exit 0; }; kill -0 \$child 2>/dev/null || { wait \$child; echo child-exited-early:rc=\$? >&2; exit 125; }; sleep 1; done; echo nonce-handshake-timeout >&2; exit 124"; } | $SSH bash -s) || { say "start failed: child did not bind the nonce"; exit 21; }
printf '%s\n' "$LAUNCH_REPLY"
LANE_PID=$(printf '%s\n' "$LAUNCH_REPLY" | sed -n 's/^started:\([0-9][0-9]*\)$/\1/p')
[[ "$LANE_PID" =~ ^[1-9][0-9]*$ ]] || { say "start failed: malformed child PID"; exit 21; }
LANE_INITIAL=$(printf '%s\n' "$LAUNCH_REPLY" | sed -n 's/^identity://p')
say "lane identity: pid=$LANE_PID snapshot=${LANE_INITIAL:-unknown}"
# Pure decision function, extracted so it can be tested without renting a box.
# Args: idle_s stall_s util dfk_now dfk_prev du_now du_prev
# Echoes "" (healthy) | "fetching:<delta>" | "stall:<idle_s>".
# A lane fetching a checkpoint has an idle GPU and an unchanged summary BY
# DEFINITION, so those two conditions alone cannot tell a fetch from a hang.
# The HF cache lives OUTSIDE $W, so `du` stays flat through a model fetch and
# only free-disk movement sees it; `du` still catches in-tree writes.
# Progress must be BIG ENOUGH to be work, not just nonzero (e4b#634).
# tp4-c-parity-1 died on the box at ~20:36 and the controller polled it for 53
# more minutes, because the heartbeat kept logging `fetching (-0M on disk)`: a
# sub-megabyte write -- a log line -- read as a fetch and silenced a stall alarm
# that had correctly fired six times. A threshold of "any byte" is not a
# threshold. A checkpoint shard moves hundreds of MB per minute; nothing real
# moves 200 KB and stops.
TC1_MIN_PROGRESS_MB=${TC1_MIN_PROGRESS_MB:-16}
tc1_progress_verdict() {
  idle_s=$1; stall_s=$2; util=$3; dfk_now=$4; dfk_prev=$5; du_now=$6; du_prev=$7
  min_mb=${8:-$TC1_MIN_PROGRESS_MB}
  consumed=0; grew=0
  if [ -n "$dfk_now" ] && [ -n "$dfk_prev" ] && [ "$dfk_now" -lt "$dfk_prev" ] 2>/dev/null; then consumed=$(( (dfk_prev - dfk_now) / 1024 )); fi
  if [ -n "$du_now" ] && [ -n "$du_prev" ] && [ "$du_now" -gt "$du_prev" ] 2>/dev/null; then grew=$((du_now - du_prev)); fi
  if [ "$consumed" -ge "$min_mb" ] || [ "$grew" -ge "$min_mb" ]; then
    if [ "$consumed" -ge "$grew" ]; then echo "fetching:-${consumed}M on disk"
    else echo "fetching:+${grew}M in tree"; fi
    return 0
  fi
  if [ "$idle_s" -ge "$stall_s" ] && [ "${util:-0}" -eq 0 ] 2>/dev/null; then echo "stall:$idle_s"; fi
}

# A lane that DIED is not a lane that is slow (e4b#634). tp4-c-parity-1's remote
# process was killed without writing TC1_EXIT_CODE or TP_DONE -- no OOM, 123 GB
# free -- so every marker the controller polls for was simply absent forever,
# which is indistinguishable from "still working" to a poller. The box itself
# answers the question: is the lane's own process still there?
# Two consecutive absences, so one flaky SSH probe does not end a good run.
tc1_lane_dead() { lane_two_missing "$@"; }

# e4b#835, box B (tc1-5090-22): the host stopped the container 4 h 40 min into the run and every finished arm's receipt
# died with its disk, because receipts were fetched once, at the end. Each time the box's summary line changes (an arm
# finished), copy what exists into $RUN_DIR/tc1.partial. Best-effort and bounded (rsync's own I/O timeout): a failure
# here is said and never stops the poll. The final fetch below falls back to this copy and removes it when it succeeds.
# gnf4-src: TC1 amendment 46's gate checkout (tc1_run.sh deletes it after the gate). Never fetch it: a source tree is not evidence, and its
# docs/receipts-ab/receipt.json, pulled into a live run's tc1.partial/, failed adertha's reconciler and refused every launch on the account
# (tc1dec-5090-4, 2026-10-06).
# HP1: the base exports (~17 GB each), the canonical adapters (~2.6 GB each) and the shakedown cut stay on the box; the receipts carry their sha256s.
# The shakedown's own canonical adapters (hp1/shake/canonical_*, ~107 MB each) come back (the include before the canonical exclude;
# rsync's first matching rule wins), so an evaluator VOID on the shakedown can be re-scored off the box (#1767).
# A trainer's own checkpoint (checkpoint-N/): its adapter and the state it would go on from stay on the box, 2.6 GB an arm in tc1-5090-pos85.
# Its small files come back. A plan that needs one of the large ones puts an include before these.
TC1_RSYNC_EXCLUDES=(--exclude 'venv*' --exclude '.cache' --exclude 'adapters' --exclude 'data/alpaca_data_cleaned.json' --exclude 'unsloth_compiled_cache' --exclude 'hf-cache' --exclude 'gnf4-src' --exclude 'hp1/**/base_*/' --exclude 'hp1/base_*/' --include 'hp1/shake/canonical_*.safetensors' --exclude 'canonical_*.safetensors' --exclude 'shake-cache' --exclude 'checkpoint-*/adapter_model.safetensors' --exclude 'checkpoint-*/optimizer.pt' --exclude 'checkpoint-*/scheduler.pt' --exclude 'checkpoint-*/rng_state*')
if [ "${TC1_L_CENSUS:-}" = 1 ]; then
  # The census's two raw profiler traces and normalized events may approach
  # 2 GiB. Partial polls retain small failure evidence but never transfer the
  # bulk data before the box-side size gate. The final fetch includes it once.
  TC1_PARTIAL_EXCLUDES=(--exclude 'receipts/proof-trace.json' --exclude 'receipts/capture-trace.json' --exclude 'receipts/normalized.json')
else
  TC1_PARTIAL_EXCLUDES=()
fi
tc1_partial_fetch() {  # dest_dir -> rc of rsync; never exits the caller
  mkdir -p "$1" || return 1
  # /bin/bash 3.2 on the controller treats an empty array's [@] as unbound under set -u.
  rsync -az --no-links --timeout=120 -e "ssh -o BatchMode=yes $E4B_RENT_SSH_OPTS -o ConnectTimeout=30 -p $PORT" "${TC1_RSYNC_EXCLUDES[@]}" ${TC1_PARTIAL_EXCLUDES[@]+"${TC1_PARTIAL_EXCLUDES[@]}"} "root@$HOST:$W/" "$1/" >/dev/null 2>&1
}

say "lane started; polling TP_DONE every ${POLL}s with a heartbeat (stall reported after ${STALL_S}s of no change, idle GPU AND no disk movement; never acted on)"
LAST=""; LAST_CHANGE=$(date +%s); LAST_DFK=""; LAST_DU=""; LAST_LIVE=""; UNKNOWN_PROBES=0; LANE_DEAD=0; PARTIAL_AT=""
while :; do
  now=$(date +%s)
  $SSH "test -f $W/TP_DONE.$NONCE" 2>/dev/null && { say "TP_DONE seen"; break; }
  [ "$now" -ge $((DEADLINE - POLL)) ] && { say "deadline reached without TP_DONE -- fetching what exists"; break; }
  hb=$($SSH "echo \"\$(grep -v '^[[:space:]]*$' $W/summary.txt 2>/dev/null | tail -n 1 | cut -c1-160) | gpu \$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ') | du \$(du -sm $W 2>/dev/null | cut -f1)M | disk \$(df -h /root | tail -1 | awk '{print \$4}') | dfk \$(df -k /root | tail -1 | awk '{print \$4}')\"" 2>/dev/null)
  line=${hb%% | gpu*}; util=$(echo "$hb" | sed -n 's/.*| gpu \([0-9]*\),.*/\1/p')
  dfk=$(echo "$hb" | sed -n 's/.*| dfk \([0-9]*\).*/\1/p'); duM=$(echo "$hb" | sed -n 's/.*| du \([0-9]*\)M.*/\1/p')
  snapshot=$($SSH "bash -s -- --probe $LANE_PID" < "$LANE_HELPER" 2>/dev/null) || snapshot=""
  live=$(lane_snapshot_verdict "$snapshot" "$LANE_INITIAL" "$((now - LANE_STARTED_AT))")
  UNKNOWN_PROBES=$(lane_unknown_streak "$live" "$UNKNOWN_PROBES")
  hb="$hb | live ${live:-unknown} | pid $LANE_PID | unknown_probes $UNKNOWN_PROBES"
  if [ "$live" = reboot ]; then
    say "LANE DEAD: host rebooted (boot identity changed or uptime below lane age/baseline); fetching what exists"
    if lane_write_host_fault "${E4B_RENT_RUN_DIR:-}" reboot "$(lane_reboot_evidence "$snapshot" "$LANE_INITIAL" "$((now - LANE_STARTED_AT))")"; then
      say "host-fault.json written (kind reboot) for the receipt"
    else
      say "host-fault.json NOT written (no run directory)"
    fi
    LANE_DEAD=1; break
  fi
  if [ "$line" != "$LAST" ]; then
    LAST=$line; LAST_CHANGE=$now
    if [ -n "$line" ]; then
      if tc1_partial_fetch "$RUN_DIR/tc1.partial"; then PARTIAL_AT=$(date -u +%FT%TZ)
      else say "partial fetch failed (rc $?) -- the poll goes on; the last good copy is from ${PARTIAL_AT:-never}"; fi
    fi
  fi
  if [ -n "$(tc1_lane_dead "$live" "$LAST_LIVE")" ]; then
    say "LANE DEAD: launch PID $LANE_PID gone/reused on the box for two consecutive polls and no TP_DONE -- the remote process exited without writing its markers; not waiting out the deadline"
    LANE_DEAD=1; break
  fi
  LAST_LIVE=$live
  verdict=$(tc1_progress_verdict "$((now - LAST_CHANGE))" "$STALL_S" "${util:-0}" "$dfk" "$LAST_DFK" "$duM" "$LAST_DU")
  LAST_DFK=$dfk; LAST_DU=$duM
  case "$verdict" in
    fetching:*) stall=" fetching (${verdict#fetching:} since last hb)" ;;
    stall:*)    stall=" STALL? (no summary change for ${verdict#stall:}s, GPU idle and no disk movement -- LOOK, do not kill)" ;;
    *)          stall="" ;;
  esac
  say "hb: ${hb:-<no answer>} | left $((DEADLINE - now))s$stall"
  sleep "$POLL"
done
if [ "${TC1_L_CENSUS:-}" = 1 ]; then
  # This command only reads files and writes its hash list OUTSIDE the transfer
  # tree. A failed cap never falls through to the uncapped final rsync.
  if ! $SSH "python3 $W/dq11_l_census_launch.py size --packet $W --out /root/dq11-l-census-final-size-$NONCE.json"; then
    say 'CENSUS_REFUSAL: final evidence exceeds 2 GiB or contains unsafe files; raw transfer withheld'
    tc1_partial_fetch "$RUN_DIR/tc1.partial" || true
    exit 22
  fi
  $SCP "root@$HOST:/root/dq11-l-census-final-size-$NONCE.json" "$RUN_DIR/dq11-l-census-final-size.json" || {
    say 'CENSUS_REFUSAL: could not fetch final size/hash record; raw transfer withheld'; exit 22;
  }
fi
rm -rf "$RUN_DIR/tc1" && mkdir -p "$RUN_DIR/tc1" || { say "fetch failed: local dir"; exit 22; }
if ! rsync -az --no-links -e "ssh -o BatchMode=yes $E4B_RENT_SSH_OPTS -p $PORT" "${TC1_RSYNC_EXCLUDES[@]}" "root@$HOST:$W/" "$RUN_DIR/tc1/"; then
  if [ -n "$(ls -A "$RUN_DIR/tc1.partial" 2>/dev/null)" ]; then
    # keep whatever the final rsync did bring, and add the partial copy's files it did not (-n never overwrites). cp -n's
    # exit status on a skipped file differs between BSD and GNU cp, so the merge is checked file by file instead.
    cp -R -n "$RUN_DIR/tc1.partial/." "$RUN_DIR/tc1/" 2>/dev/null
    unmerged=$(cd "$RUN_DIR/tc1.partial" && find . -type f | while IFS= read -r f; do [ -e "$RUN_DIR/tc1/$f" ] || echo "$f"; done | wc -l | tr -d ' ')
    if [ "$unmerged" = 0 ]; then rm -rf "$RUN_DIR/tc1.partial"; keep=""; else keep="; $unmerged file(s) could not be merged, tc1.partial/ kept beside it"; fi
    say "fetch failed: rsync -- kept the incremental copy from $PARTIAL_AT as tc1/ ($(ls "$RUN_DIR/tc1" | wc -l | tr -d ' ') entries$keep); the run did not finish here"
  else
    say "fetch failed: rsync (no incremental copy to keep)"
  fi
  exit 22
fi
rm -rf "$RUN_DIR/tc1.partial"
say "fetched $(ls "$RUN_DIR/tc1" | wc -l | tr -d ' ') entries"
if [ "${TC1_L_CENSUS:-}" = 1 ]; then
  python3 "$REPO/bench/dq11/dq11_l_census_launch.py" size --packet "$RUN_DIR/tc1" --out "$RUN_DIR/dq11-l-census-local-size.json" || {
    say 'CENSUS_REFUSAL: fetched packet fails local size/hash validation'; exit 22;
  }
  python3 - "$RUN_DIR/dq11-l-census-final-size.json" "$RUN_DIR/dq11-l-census-local-size.json" <<'PY' || {
import json, sys
remote, local = (json.load(open(path)) for path in sys.argv[1:])
if remote['bytes'] != local['bytes'] or remote['files'] != local['files']:
    raise SystemExit('CENSUS_REFUSAL: transfer differs from box-side SHA-256 manifest')
PY
    say 'CENSUS_REFUSAL: transferred packet differs from box-side manifest'; exit 22;
  }
fi
[ "$(cat "$RUN_DIR/tc1/TC1_RUN_NONCE" 2>/dev/null)" = "$NONCE" ] || { say "stale or foreign nonce in fetched artifacts"; exit 24; }
[ -f "$RUN_DIR/tc1/TP_DONE.$NONCE" ] || {
  # A lane the box killed is a different fact from a lane that ran out of clock,
  # and the receipt should not flatten them (e4b#634).
  [ "${LANE_DEAD:-0}" = 1 ] && { say "lane DIED on the box: its process was gone with no TC1_EXIT_CODE and no TP_DONE -- artifacts fetched, nothing measured"; exit 25; }
  say "lane did not finish (no TP_DONE for this run)"; exit 23; }
# The box's own exit code, by the shared rule (bench/common/drive_tail.sh, e4b#2141): 0 only with this nonce's success marker (else
# 24); 23 for a missing or unreadable exit file; the launcher's host codes (13 14 17 18) and TC1's registered box codes (tc1_run.sh's
# finish: 9 12 15 19 29 78 130) passed through; anything else 26, never acted on.
say "box $TC1_BOX fetched: its exit code goes to the launcher by drive_tail"
. "$REPO/bench/common/drive_tail.sh"
drive_finish "$RUN_DIR/tc1" "$NONCE" TC1 "9 12 15 19 29 78 130"
