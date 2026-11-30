#!/usr/bin/env bash
# Save a trained run to a GitHub Release (on the box), so it can be restored
# with cfr/release_restore.sh without retraining.
#
#   cfr/release_save.sh RUN ABSTRACTION COMMIT [--no-checkpoints]
#   e.g. cfr/box_bg.sh release-v1 ./release_save.sh v1 g200 <commit-sha> --no-checkpoints
#
# Release "strategy-RUN" at COMMIT (the pushed code that reads these files):
#   abstraction-ABS.tar.zst          data/ABS/          card-group tables
#   strategy-RUN.tar.zst             strategies/RUN/    what the engine serves
#   checkpoint-RUN-DEPTH.ckpt.partNN runs/RUN/DEPTH/    solver state, to resume training
#   SHA256SUMS                       of every original file
#   release.env                      RUN= and ABS= for the restore script
# Assets go up in that order; each is kept under GitHub's 2 GiB asset limit
# (a bigger file goes up as NAME.partNN pieces). Checkpoints are already
# zstd streams, so they are split as they are.
set -euo pipefail
cd "$(dirname "$0")"
source ./box_env.sh
RUN=$1
ABS=$2
COMMIT=$3
CKPTS=1
[ "${4:-}" = "--no-checkpoints" ] && CKPTS=0
REPO=${SIXMAX_REPO:-johnnyodonnell/6-max-poker-ai-engine}
TAG=strategy-$RUN
OUT=$SIXMAX_HOME/tmp/release-$TAG
PART=1900M

cd "$SIXMAX_HOME"
for d in "data/$ABS" "strategies/$RUN"; do
  [ -d "$d" ] || { echo "missing $SIXMAX_HOME/$d" >&2; exit 1; }
done
rm -rf "$OUT"
mkdir -p "$OUT"
log() { echo "[$(date +%T)] $*"; }

log "checksums"
FILES="data/$ABS/* strategies/$RUN/*/*"
[ $CKPTS = 1 ] && FILES="$FILES runs/$RUN/*/solver.ckpt"
# shellcheck disable=SC2086
sha256sum $FILES > "$OUT/SHA256SUMS"
printf 'RUN=%s\nABS=%s\n' "$RUN" "$ABS" > "$OUT/release.env"

log "compressing abstraction and strategy"
tar -cf - "data/$ABS" | zstd -q -T0 -10 -o "$OUT/abstraction-$ABS.tar.zst"
tar -cf - "strategies/$RUN" | zstd -q -T0 -10 -o "$OUT/strategy-$RUN.tar.zst"
for f in "$OUT"/*.tar.zst; do
  if [ "$(stat -c%s "$f")" -ge 2000000000 ]; then
    split -b $PART -d -a 2 "$f" "$f.part"
    rm -f "$f"
  fi
done
(cd "$OUT" && sha256sum ./*.tar.zst* > parts.sha256)
log "$(du -ch "$OUT"/*.tar.zst* | tail -n 1 | cut -f1) to upload"

NOTES=$OUT/notes.md
CK_RESTORE=
CK_ROW=
if [ $CKPTS = 1 ]; then
  CK_RESTORE=$'\n'"    cfr/release_restore.sh $TAG --checkpoints   # also the solver checkpoints, to keep training"
  CK_ROW=$'\n'"| checkpoint-$RUN-DEPTH.ckpt.partNN | \`runs/$RUN/DEPTH/solver.ckpt\` (concatenate the parts) |"
fi
cat > "$NOTES" <<EOF
Trained strategy **$RUN** (card groups **$ABS**), built from commit $COMMIT.
What it is and how it plays: \`cfr/README.md\`, section Results.

Restore it on the box (or any machine with \`gh\`, \`zstd\` and this repo):

    cfr/release_restore.sh $TAG                 # card groups + strategy (what serving needs)$CK_RESTORE

then serve it: \`echo $RUN > \$SIXMAX_HOME/current_run && pm2 restart sixmax-engine\`.

| Asset | Restores to |
|---|---|
| abstraction-$ABS.tar.zst | \`data/$ABS/\` |
| strategy-$RUN.tar.zst | \`strategies/$RUN/\` |$CK_ROW
| SHA256SUMS | checksums of the original files |

A file over GitHub's 2 GiB asset limit is split into \`.partNN\` pieces:
concatenate them in order (then \`zstd -d\` for a \`.tar.zst\`).
EOF

if gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  log "release $TAG exists; uploading into it"
else
  gh release create "$TAG" --repo "$REPO" --target "$COMMIT" --title "Strategy $RUN ($ABS)" --notes-file "$NOTES"
fi
log "uploading abstraction and strategy"
gh release upload "$TAG" --repo "$REPO" --clobber "$OUT/release.env" "$OUT/SHA256SUMS" "$OUT"/abstraction-"$ABS".tar.zst* "$OUT"/strategy-"$RUN".tar.zst*
rm -f "$OUT"/*.tar.zst*

if [ $CKPTS = 1 ]; then
  for c in runs/"$RUN"/*/solver.ckpt; do
    d=$(basename "$(dirname "$c")")
    split -b $PART -d -a 2 "$c" "$OUT/checkpoint-$RUN-$d.ckpt.part"
    log "checkpoint $d: uploading $(ls "$OUT"/checkpoint-* | wc -l) part(s)"
    (cd "$OUT" && sha256sum checkpoint-* >> parts.sha256)
    gh release upload "$TAG" --repo "$REPO" --clobber "$OUT"/checkpoint-*
    rm -f "$OUT"/checkpoint-*
  done
fi
log "done: https://github.com/$REPO/releases/tag/$TAG"
