#!/usr/bin/env bash
# Restart the engine service each time a training run exports a new depth,
# so it serves every depth as soon as it's trained (on the box; start it
# with box_bg.sh next to train_all.sh). It stops after the run's last depth.
#
#   cfr/box_bg.sh restart-v1 ./restart_on_export.sh train-v1
#
# The argument is the training log's name ($SIXMAX_HOME/logs/NAME.log).
set -uo pipefail
cd "$(dirname "$0")"
source ./box_env.sh
LOG=$SIXMAX_HOME/logs/$1.log
exports() { grep -c '\] exported ' "$LOG"; }
seen=$(exports)
echo "[$(date -u +%T)] watching $LOG ($seen exports so far)"
while true; do
  sleep 300
  n=$(exports)
  if [ "$n" -gt "$seen" ]; then
    echo "[$(date -u +%T)] $(grep '\] exported ' "$LOG" | tail -n 1)"
    pm2 restart sixmax-engine > /dev/null && echo "[$(date -u +%T)] restarted sixmax-engine"
    seen=$n
  fi
  if grep -q 'all depths done' "$LOG"; then
    echo "[$(date -u +%T)] training finished; stopping"
    break
  fi
done
