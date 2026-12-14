# Full OTB Position Database Build Report

Final report for the complete OTB build published to
`https://huggingface.co/datasets/patrickfrank1/test` under
`position-db-otb/` (Dec 10–14, 2026). Design and schema are in
[`plan_position_search_database.md`](plan_position_search_database.md).

## 1. Result

Source: `LumbrasGigabase_OTB_Complete.pgn` (2.5 GB `.7z`, 12 GB PGN,
**13,479,096 games**, processed in 135 chunks of 100,000 games).

| Quantity | Value |
|---|---:|
| Games seen | 13,479,096 |
| Games accepted | 12,867,476 (95.5%) |
| Content rows / aliases | 12,867,476 / 603,858 |
| Positions | **816,130,451** |
| Game windows | **37,718,937** |
| Opening positions / stats rows | 215,064 / 215,059 |
| Opening occurrences | 181,127,253 |
| Opening codes | 242,401 |
| Final DB on disk | 193 GB (positions 183 GB incl. indexes, windows 4.9 GB, games 2.8 GB, content 0.3 GB) |
| Uploaded artifact | 872 `db/` files, ~193 GB in ~26 min (~75–120 MB/s) |

### Published layout (`patrickfrank1/test`)

```
position-db-otb/
  db/             LanceDB tables + build_summary.json + manifest.json
  book_db/        opening book and statistics tables (466 files)
  openings_db/    ECO/opening name tables (18 files)
  models/         best_step16000.pt + meta (frozen encoder)
  ops/            run_full_ingest.py, watchdog.py, supervise_watchdog.sh,
                  finalize_db.py, wd_selftest.py
  work/           progress.json, run.log, full_otb.log, finalize.log,
                  watchdog.log
```

### Indexes

Built by `finalize_db.py`, recorded in `db/build_summary.json`:

- `positions`: `IvfPq` on `vector` (64-d float16) plus BTree on
  `game_id, position_hash, ply, utc_date, white_elo, black_elo` and Bitmap on
  `year, result, split, n_pieces` (11 indexes).
- `game_windows`: `IvfPq` on `vector` plus BTree on
  `game_id, year, white_elo, black_elo` and Bitmap on
  `result, split, window_index` (8 indexes).
- Compacted layouts: `positions` 765 data files (1 transaction, 2 versions),
  `game_windows` 35 data files — far below HF's 10,000 files-per-directory cap.

## 2. Hardware, software, cost

| | |
|---|---|
| GPU | RTX 4070 12 GB (60467079, vast.ai instance 65182577) |
| CPU / RAM / disk | 13.44 effective cores, 31.8 GB cgroup, 500 GB |
| Price | $0.189/h |
| Stack | Python 3.11, torch 2.8.0+cu128, flash-attn 2.8.3, numpy 1.26.4, pyarrow 16.1.0, lancedb 0.41.0, pylance 15.0.0 |
| Wall time | Dec 10 23:30 → Dec 14 12:42 UTC (~85 h incl. a 4.5 h host outage and ~6 h finalize/upload) |
| Cost | **~$16** for this instance (85 h × $0.189); ~$19 including earlier benchmark pods |

Note: the stock torch 2.2.1+cu121 + flash-attn wheel from the previous host
bus-faulted on this driver (615); torch 2.8.0+cu128 with the cu12torch2.8
flash-attn 2.8.3 wheel was stable.

## 3. Build configuration and throughput

| Parameter | Value |
|---|---|
| Chunk size | 100,000 games (10 × 10,000 sub-chunk PGNs) |
| Scan workers / tokenizer workers | 12 / 12 |
| `--embed-batch` | 768 (rung 1 of ladder 1024→768→512→384→256) |
| `--window-embed-batch` | 96 |
| `--window-write-chunk` | 20,000 |
| `--write-chunk` (positions) | 50,000 |

Measured throughput: **27.4 min/chunk** average over the last 10 chunks
(25.4–30.5 range), **~3,500–4,000 positions/s**, ~6M positions and ~280k
windows per chunk. Build phase (first chunk 23:46 Dec 10 → `all sources
complete` 07:35 Dec 14) was 79.8 h wall clock, of which ~62 h was active
ingest.

## 4. Finalize timings

| Step | Duration |
|---|---:|
| `prune_before_optimize` + book prune | <1 min |
| `positions.optimize` (compaction, 158 GB) | ~30 min |
| `game_windows`/`games`/`game_content`/`game_aliases`/`book` optimize | ~3 min |
| `prune_after_optimize` (reclaimed 148 GB) | 0.1 min |
| `positions.create_index` (IVF_PQ, 816M rows) | 83.4 min |
| `positions.create_scalar_indexes` (10 indexes) | 56.4 min |
| `windows.create_index` + scalar indexes | ~51 min |
| Clear stale remote `db/`, upload ~193 GB, verify, prune, destroy | ~27 min |
| Dead time from the first finalize failure to the successful start | ~37 min |

Finalize total: 07:35 → 12:42 UTC (5.1 h).

## 5. Issues found and fixed during the build

All code fixes are committed with BDD tests (1724 passing at completion).

| Issue | Symptom | Fix |
|---|---|---|
| Opening-stats per-hash Lance lookups/merges | 5k-game book A/B took >7 min, GPU idle | Batch-load stats/yearly/moves once per chunk, merge in memory, one upsert per table (`337e122`); 5k book run 68.5 s on 4070 |
| Window appends flushed per embed batch (192 rows) | `game_windows` stored 9.1 KB per 154 B row, 35,078 files, 61 GB at 22 chunks; projected ~530 GB DB vs 500 GB disk | `--window-write-chunk` 20,000 (15 files/chunk); compaction reclaimed 148 GB at finalize (`d6e0913`) |
| Tournament tags protected old versions | `cleanup_old_versions` failed: "27 tagged versions marked for cleanup" | Drop `batch-N` tags (provenance only, never read back) before prune with `error_if_tagged_old_versions=False`, `delete_unverified=True` |
| HF 10,000 files per directory cap | Mid-build snapshots rejected (`game_windows/_transactions` at 10k); remote DB inconsistent | Snapshot guard skips uploads past 9k files; finalize compacts `positions` too; publish deletes remote `db/*` (wildcard) then uploads compacted tree |
| `game_id` omitted `Result` | Identical moves + headers + different result collided on one key; games merge failed "Ambiguous merge inserts" at game 4.9M | Include `Result` in the id hash (`e1ca86e`); kept twins get distinct ids, true duplicates still collapse |
| Dedup compared only against canonical | Content group with 3 identical games + 1 same-moves different-players game kept all 3 identical copies (duplicate id) | Skip a survivor whose id is already kept (`fda829e`); real chunk plan went from 96,938 accepted / 96,935 unique to 0 duplicates |
| Driver hung on orphaned workers | SIGKILL of ingest parent left 13 multiprocessing workers holding the stdout pipe; `communicate()` blocked forever | Driver runs each chunk in its own session with `--chunk-timeout 5400` and `killpg`; watchdog kills by session/descendants/work-dir scope |
| Host outage (Dec 12, 4.5 h) | Instance offline, rebooted on new port; 16 zero-byte files in `positions.lance` from interrupted write | Deleted zero-byte files; all tables opened; driver rolled back partial chunk (versions 9914→9871); resumed at chunk 66 with no data loss |
| Finalize stale table handle | `windows.create_index` failed on a data file deleted by the prune, because `GameWindowsStore` was opened before `optimize()` | Reopen stores after compaction; skip index steps already present |
| OOM during finalize retry | `positions.optimize` re-run SIGKILLed (`oom_kill 1`) | Treat tables as compacted once below 2000 data files; skip optimize on retry |
| `--skip-windows` dry run | Finalize tried to optimize a missing `game_windows` table | Only optimize tables present in the DB |

Operational tooling kept on the pod and published under `ops/`:
`run_full_ingest.py` (chunked resumable driver with HF snapshots),
`watchdog.py` + `supervise_watchdog.sh` (restart/OOM/stall/finalize/upload/
destroy with a sandbox self-test `wd_selftest.py`), `finalize_db.py`
(prune → compact → indexes), `cleanup_db.py`, `recover_chunk.py`.

## 6. Known limitations / follow-ups

- **Mid-build HF snapshots are not usable**: they stopped at chunk 5 (500k
  games). The intermediate `part N` commits wrote small tables but not the
  large window directories, leaving a mixed state that was replaced wholesale
  at publish. For a future build, snapshot as a single compressed archive
  (e.g. `tar.zst`) or run `optimize()` + `cleanup_old_versions` every ~10
  chunks so every directory stays under the 10k-file cap.
- The build was OTB-only; Online and Chessmont sources were intentionally
  excluded.
- 816M positions is the OTB total after the dedup v2 rules, content-first
  dedup at ≥20 plies, and the opening-prefix cut — not the 1B planning figure
  from §8 of the plan (which assumed all sources).
- The frozen checkpoint `best_step16000.pt` and the 64-d float16 + IVF_PQ 16
  configuration were used; int8 was rejected at the recall gate earlier.

## 7. Reproduce

On a fresh pod with the source archive, `best_step16000.pt`, the code at
`fda829e`+, and `/root/.hf_token`:

```bash
python /workspace/run_full_ingest.py \
  --pgn /workspace/data/LumbrasGigabase_OTB_Complete.pgn \
  --db /workspace/db --book-db /workspace/book_db --openings-db /workspace/openings_db \
  --checkpoint /workspace/models/best_step16000.pt \
  --work-dir /workspace/work_otb \
  --chunk-games 100000 --sub-chunk-games 10000 \
  --workers 12 --scan-workers 12 \
  --embed-batch 768 --window-embed-batch 96 --window-write-chunk 20000 \
  --snapshot-every 5 --batch-id 1

python /workspace/finalize_db.py --db /workspace/db --book-db /workspace/book_db \
  --optimize-positions
```

then clear `position-db-otb/db/*` in `patrickfrank1/test` and upload
`db/`, `book_db/`, `openings_db/`, `models/`, `ops/`, `work/` under
`position-db-otb/`. The `supervise_watchdog.sh` + `watchdog.py` pair automates
all of this, including OOM downscaling, stall recovery, finalize retries,
upload verification, stale-file pruning and instance destruction.
