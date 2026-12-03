# Box archive (2026-12-03)

`box-2026-12-03.tar.xz` holds everything worth keeping from
`asus-nvidia:~/Workspace/6-max-poker-ai-engine` before that workspace was deleted.
Unpack it with `tar -xJf box-2026-12-03.tar.xz`. Paths in `cfr/README.md` such as
`evals/release/release-v1.tsv` point into this archive.

- `evals/release/`: per-hand TSVs from the live-solving release run (`release-v1.tsv`,
  400k hands), the calibration run, and the report battery (scripted bots, v1@0.6/1.35, dev).
- `evals/lbr/`: LBR runs (`report-lbr.tsv` is the 40,000-deal report).
- `logs/`: training logs (`train-v1*.log`, `abs-g200.log`), the release-test log, the engine log,
  and the app's logged hands and bot decisions (`hands.jsonl`, `decisions.jsonl`).
- `pilot-live/`: live-solving pilot and report scripts and their logs.
- `tmp/live-home/logs/`: the logs of the local live-engine smoke test.
- `current_run`: the name of the last training run (`v1`).

Not archived:
- The v1 strategy and the g200 card groups are in the `strategy-v1` GitHub release.
  Restore them with `cfr/release_restore.sh strategy-v1`.
- Training checkpoints (`runs/v1`, `runs/dev`) and the dev strategies were deleted. They were
  needed only to resume training.
- `cfr/fixtures` can be regenerated with `cfr/scripts/dump_fixtures.ts`.
