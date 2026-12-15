# Runbook: split the combined DB into elite / non-elite partitions

Status: implemented and scheduled to run after the combined OTB+Chessmont
ingest completes (2026-12-15). Prefixes on `patrickfrank1/test`:

- `position-db-elite/` — games where **both** players have `white_elo >= 2400`
  AND `black_elo >= 2400` (inclusive; ratings are the stored `uint16` values).
- `position-db-nonelite/` — all remaining games, i.e.
  `NOT (white_elo >= 2400 AND black_elo >= 2400)`.

The old `position-db-otb/` artifact is deleted only after both split artifacts
are uploaded and verified. The pod is destroyed only after that.

## Partition contents

Each destination is a complete database layout:

```
position-db-{elite,nonelite}/
  db/             LanceDB games/positions/game_windows/game_content/game_aliases
                  + build_summary.json
  book_db/        opening tree + indexes, with occurrences/stats/yearly/moves
                  rebuilt from that partition's games only
  openings_db/    copied unchanged
  models/         copied unchanged
  ops/            scripts + code for this runbook
  work/chessmont/ ingest, split, rebuild, finalize and validation logs
```

`db_split.py` splits `games`, `positions`, and `game_windows` directly on their
rating columns; `game_content` and `game_aliases` follow
`canonical_game_id` membership in the partition's `games` table. There is no
row duplication in the core tables; only book tree/reference structures and
small fixed tables are repeated in both artifacts.

## Pipeline stages (`/workspace/postprocess_split.py`)

After the ingest driver prints `all sources complete`, the watchdog runs:

1. **cleanup** — delete Chessmont PGN/chunk files to free disk.
2. **split** — copy shared trees (`book_db`, `openings_db`, `models`, `ops`,
   `work`) into both roots, then run
   `python -m src.run.split_position_db --source-db .../position-db-otb/db
   --elite-db .../position-db-elite/db --nonelite-db .../position-db-nonelite/db
   --min-elo 2400 --batch-size 1000000`.
   After verifying every table's `elite + nonelite == source` counts, the old
   local `/workspace/position-db-otb/{db,book_db}` (no longer needed) is
   removed to free ~400 GB for indexing.
3. **opening rebuild** — `python -m src.run.rebuild_openings` for elite and
   non-elite separately (copied opening tree retained; occurrences/stats/
   yearly/moves recomputed from that partition's games table).
4. **finalize** — `finalize_split_partition.py --partition elite|nonelite
   --min-elo 2400`: prune old versions, compact all tables, build IVF_PQ +
   scalar indexes for positions/windows, book scalar indexes, and write
   `build_summary.json` with partition metadata.
5. **upload** — clear remote `position-db-elite/*` and
   `position-db-nonelite/*` on first attempt, upload both complete local
   directories with `hf upload --repo-type dataset`.
6. **verify** — every local file exists remotely; download each
   `db/build_summary.json` and verify:
   - counts match the split stage for `positions`, `games`, `windows`,
     `content`, `aliases`
   - `IvfPq` exists in both position and window indices
   - `partition` matches and book opening occurrences > 0
7. **delete old remote DB** — delete all files under `position-db-otb/*` and
   verify the prefix is empty.
8. **destroy** — watchdog sets stage `destroy` and destroys instance
   `65900928`.

## Resumability / recovery

Stage markers live in `/workspace/logs/split_markers/*.done` and live state in
`/workspace/logs/split_state.json` (also logged to
`/workspace/logs/postprocess_split.log` and
`/workspace/logs/postprocess_split_console.log`). On a re-run, completed stages
are skipped; a failed split retries once from clean split roots. If a later
stage fails, the watchdog state becomes `failed-*` and the pod is left alive;
resume with `python3 /workspace/postprocess_split.py`, inspect the stage log,
then destroy manually once verified.

## Expected size

Measured at ~10.3M games during ingest: elite share was 37.8% of games,
40.4% of positions, 38.7% of windows, 36.3% of opening occurrences. Final
projected split total is ~1.69B positions / ~72.9M windows / ~22.9M games,
with elite ≈ 680M positions / 28M windows / 8.7M games. Compacted split
artifacts total ~430–470 GB plus ~5–10 GB duplicated book/reference overhead
(versus ~180–200 GB extra if keeping combined + elite copy).
