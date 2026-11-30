#!/usr/bin/env bash
# Restore a trained run saved by cfr/release_save.sh into $SIXMAX_HOME.
#
#   cfr/release_restore.sh TAG [--checkpoints]
#   e.g. cfr/release_restore.sh strategy-v1
#
# Downloads the card groups and the strategy (and, with --checkpoints, the
# solver checkpoints), unpacks them into $SIXMAX_HOME/{data,strategies,runs},
# and verifies every file against the release's SHA256SUMS. Existing
# directories are never overwritten. Set SIXMAX_HOME to restore elsewhere.
# Afterwards: echo RUN > $SIXMAX_HOME/current_run && pm2 restart sixmax-engine
set -euo pipefail
TAG=$1
CKPTS=0
[ "${2:-}" = "--checkpoints" ] && CKPTS=1
REPO=${SIXMAX_REPO:-johnnyodonnell/6-max-poker-ai-engine}
SIXMAX_HOME=${SIXMAX_HOME:-$HOME/Workspace/6-max-poker-ai-engine}
DL=$SIXMAX_HOME/tmp/restore-$TAG
log() { echo "[$(date +%T)] $*"; }

mkdir -p "$DL"
log "downloading $TAG metadata"
gh release download "$TAG" --repo "$REPO" -D "$DL" --clobber -p release.env -p SHA256SUMS
# shellcheck disable=SC1091
source "$DL/release.env"
for d in "data/$ABS" "strategies/$RUN"; do
  [ -e "$SIXMAX_HOME/$d" ] && { echo "$SIXMAX_HOME/$d already exists; not overwriting" >&2; exit 1; }
done
if [ $CKPTS = 1 ] && [ -e "$SIXMAX_HOME/runs/$RUN" ]; then
  echo "$SIXMAX_HOME/runs/$RUN already exists; not overwriting" >&2
  exit 1
fi

mkdir -p "$SIXMAX_HOME/data" "$SIXMAX_HOME/strategies" "$SIXMAX_HOME/runs"
for a in "abstraction-$ABS" "strategy-$RUN"; do
  log "downloading and unpacking $a"
  # One file, or .partNN pieces when it was over GitHub's asset limit.
  gh release download "$TAG" --repo "$REPO" -D "$DL" --clobber -p "$a.tar.zst*"
  cat "$DL/$a.tar.zst"* | zstd -q -d -c | tar -xf - -C "$SIXMAX_HOME"
  rm -f "$DL/$a.tar.zst"*
done

if [ $CKPTS = 1 ]; then
  for d in $(grep -o "runs/$RUN/[^/]*/solver.ckpt" "$DL/SHA256SUMS" | cut -d/ -f3); do
    log "downloading checkpoint $d"
    gh release download "$TAG" --repo "$REPO" -D "$DL" --clobber -p "checkpoint-$RUN-$d.ckpt.part*"
    mkdir -p "$SIXMAX_HOME/runs/$RUN/$d"
    cat "$DL/checkpoint-$RUN-$d.ckpt.part"* > "$SIXMAX_HOME/runs/$RUN/$d/solver.ckpt"
    rm -f "$DL/checkpoint-$RUN-$d.ckpt.part"*
  done
fi

log "verifying checksums"
WANT="^[0-9a-f]+  (data/$ABS/|strategies/$RUN/"
[ $CKPTS = 1 ] && WANT="$WANT|runs/$RUN/"
grep -E "$WANT)" "$DL/SHA256SUMS" > "$DL/want.sha256"
(cd "$SIXMAX_HOME" && sha256sum --quiet -c "$DL/want.sha256")
rm -rf "$DL"
log "restored $RUN ($ABS) into $SIXMAX_HOME"
log "serve it with: echo $RUN > \$SIXMAX_HOME/current_run && pm2 restart sixmax-engine"
