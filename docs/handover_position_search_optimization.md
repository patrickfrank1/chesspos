# Handover: position-search optimization and data analysis

- **Date:** 2026-12-14
- **Branch:** `feature/position-search-optimization` (branched from `main`, changes uncommitted)
- **Production database:** `../chessdata/position-db-otb`
- **Source PGN for OTB DB:** `../chessdata/LumbrasGigabase_OTB_Complete.pgn`
- **Additional PGN analyzed:** `../chessdata/chessmont.pgn`

## 1. Implemented changes

### 1.1 Point the demo at the production database

`src/run/serve_position_search.py` now defaults to the production database layout:

| Argument | Default |
|---|---|
| `--db-root` | `../chessdata/position-db-otb` |
| `--index` | `<db-root>/db` |
| `--checkpoint` | `<db-root>/models/best_step16000.pt` |
| `--opening-book-db` | `<db-root>/book_db` |
| `--openings-db` | `<db-root>/openings_db` |

Explicit path flags override the derived defaults. Updated `README.md` and
`docs/position_vector_index.md`.

### 1.2 Player names and search time

- `POST /api/search` fetches `white` / `black` from the `games` table with one
  batched `GamesStore.get_many` lookup and includes them in each game payload.
- `POST /api/search` returns `search_ms` (backend processing duration).
- The UI result card shows a `players` metadata row (`White vs Black`).
- The UI status line shows `N games matched in X ms`.

### 1.3 Tests

BDD tests added in `test/unit/test_position_web.py`:

- CLI production defaults, `--db-root` derivation, explicit path overrides.
- Search response includes player names and `search_ms`.
- UI page renders player names and search duration.

Verification at completion: `test/unit/test_position_web.py` **19 passed**;
ruff format/check and `ty check` passed.

### 1.4 Running demo

A server was started at **http://127.0.0.1:8002** against the production DB
(`/api/info` returns 816,130,451 positions, 64-d). Ports `8000` and `8001` are
occupied by older demo servers using `data/vector/ae-20k` and
`data/vector/s20m-20k`, respectively.

## 2. Missing Kasparov–Topalov game diagnosis

Position queried:

```text
b2r3r/k4p1p/p2q1np1/NppP4/3p1Q2/P4PPB/1PP4P/1K1RR3 w - - 1 24
```

- Position hash: `0x4eb7957cfa6fe3d4`
- Packed position: `0604400001100001100001130007050027710000700b0870c0000707900a000a0100`
- The production `positions` table has exactly two rows with this hash:
  - Bürger, Arsène – Juarez, Gustavo, ICCF 2012, ply 46
  - Sengupta, Arnab – Sadhukhan, Jyoti, FICGS 2008, ply 46
- Both are genuine transpositions to the exact FEN; this is not a search or
  hashing bug.
- The position is not in the opening book.
- The Kasparov–Topalov 1999 Wijk aan Zee game is **absent from the production
  database and from `LumbrasGigabase_OTB_Complete.pgn`**.
- The game is present in `../chessdata/chessmont.pgn` as:

```text
[Event "Hoogovens"]
[Site "Wijk aan Zee"]
[Date "1999.01.20"]
[Round "4"]
[White "Kasparov, Gary"]
[Black "Topalov, Veselin"]
[Result "1-0"]
[ECO "B07"]
```

## 3. Production database scale and storage

Measured from `../chessdata/position-db-otb` (`db/build_summary.json` and
logical/apparent sizes):

| Table / quantity | Value |
|---|---:|
| Games | 12,867,476 |
| `game_content` rows | 12,867,476 (12,845,452 unique content hashes) |
| `game_aliases` rows | 603,858 |
| `positions` rows | 816,130,451 |
| `game_windows` rows | 37,718,937 |
| `opening_occurrences` rows | 181,127,253 |
| Positions / game | 63.43 |
| Windows / game | 2.93 |
| Opening occurrences / game | 14.08 |

Physical directory sizes (`du -sh` / `du -sb`):

| Component | Logical bytes | Approx. |
|---|---:|---:|
| `db/positions.lance` | 196,252,955,581 | 196.3 GB |
| `db/game_windows.lance` | 7,095,792,051 | 7.1 GB |
| `db/games.lance` | 2,994,949,178 | 3.0 GB |
| `db/game_content.lance` | 326,149,402 | 0.33 GB |
| `db/game_aliases.lance` | 20,080,329 | 0.02 GB |
| `book_db` total | 4,091,747,504 | 4.1 GB |
| **Total apparent** | **~210.8 GB** | |
| **Allocated (`du -sh`)** | **~171 GiB** | filesystem compression/sparseness |

Measured bytes per unit:

- `positions`: ~240.5 B/row (planning budget ~252.5 B/row including PQ/scalar indexes)
- `games`: ~232.8 B/game
- `game_content`: ~25.3 B/game
- `game_windows`: ~188.1 B/window
- `opening_occurrences`: ~20.8 B/occurrence

## 4. Elo distribution (production `games` table)

Total games: **12,867,476**.

| Coverage | Games | Share |
|---|---:|---:|
| Both Elos present | 9,893,264 | 76.89% |
| Either missing (`0`) | 2,974,212 | 23.11% |
| Both missing | 1,608,360 | 12.50% |
| White missing | 2,281,991 | 17.73% |
| Black missing | 2,300,581 | 17.88% |

Non-missing Elo statistics:

| Statistic | White | Black | Combined |
|---|---:|---:|---:|
| Mean | 2061.2 | 2058.7 | 2059.9 |
| Std | 367.6 | 367.7 | 367.6 |
| p10 | 1572 | 1570 | 1571 |
| p25 | 1848 | 1845 | 1846 |
| Median | 2122 | 2120 | 2121 |
| p75 | 2330 | 2327 | 2328 |
| p90 | 2474 | 2471 | 2472 |
| p95 | 2546 | 2545 | 2545 |
| p99 | 2668 | 2666 | 2667 |
| Min / max | 1 / 2900 | 1 / 2900 | 1 / 2900 |

Note: non-zero Elos include implausible low values (minimum `1`), likely
metadata noise.

Combined player Elo buckets (both colours, excluding missing):

| Bucket | Players | Share |
|---|---:|---:|
| < 1000 | 244,957 | 1.16% |
| 1000–1199 | 310,198 | 1.47% |
| 1200–1399 | 517,924 | 2.45% |
| 1400–1599 | 1,277,989 | 6.04% |
| 1600–1799 | 2,223,894 | 10.51% |
| 1800–1999 | 3,312,587 | 15.66% |
| 2000–2199 | 4,585,867 | 21.68% |
| 2200–2399 | 5,045,574 | 23.85% |
| 2400–2599 | 3,068,310 | 14.51% |
| 2600–2799 | 552,268 | 2.61% |
| 2800+ | 12,812 | 0.06% |

## 5. Pruning projection: both < 2000 or one < 1800

Two interpretations matter because `elo == 0` means missing.

### A. Missing Elo is **not** treated as “under”

| Rule | Games removed | Share |
|---|---:|---:|
| Both players under 2000 | 2,697,673 | 20.97% |
| One player under 1800 | 3,236,733 | 25.15% |
| **Union** | **3,696,234** | **28.73%** |

- Games kept: 9,171,242
- Estimated saved: **~59 GB apparent (~55 GiB)**
  - positions ~55 GB, windows ~2 GB, games/content ~1 GB, openings ~1 GB
- Estimated remaining DB: **~152 GB apparent**

### B. Missing Elo (`0`) counts as “under”

| Rule | Games removed | Share |
|---|---:|---:|
| Both players under 2000 | 4,851,862 | 37.71% |
| One player under 1800 | 5,848,006 | 45.45% |
| **Union** | **6,307,507** | **49.02%** |

- Games kept: 6,559,969
- Estimated saved: **~100 GB apparent (~93 GiB)**
  - positions ~93 GB, windows ~3.4 GB, games/content ~1.6 GB, openings ~2 GB
- Estimated remaining DB: **~111 GB apparent**

Disk savings are estimated by scaling removed plies to the production
positions/ply ratio (`816,130,451 / 997,257,704 ≈ 0.818`). Game counts are
exact. LanceDB deletion does not immediately reclaim space: compaction, old
version cleanup, and index rebuild are needed.

## 6. Chessmont vs OTB DB: missing-game projection

The exact content-hash scan of `../chessdata/chessmont.pgn` was started with a
64-chunk / 16-worker script (`/tmp/opencode/analyze_chessmont.py`) but stopped
at the user's request; no exact result was produced. Temporary files may still
exist under `/tmp/opencode/`.

Current count from `grep -c '^\[Event "' ../chessdata/chessmont.pgn`:
**21,521,235** game blocks. Sampling showed header-only/empty blocks are a
negligible fraction overall except near the start; exact empty count was not
finalized.

Sample across chessmont (4,900 games spread across the file):

- Avg plies: **87.18** (median 82)
- Secondary sample of 1,225 games including opening book lookup:
  - avg plies: **87.56**
  - avg initial book prefix: **12.92 plies**
  - avg positions after opening cut: **74.64 per game**

Assuming all accepted OTB DB games are present in chessmont:

- Existing OTB DB games: **12,867,476**
- Projected new chessmont games: **~8.65M**
- Projected new positions: **~646M**
- Projected additional storage: **~165–173 GB apparent**
  - `positions`: ~155–163 GB
  - `game_windows`: ~4.8 GB
  - `games`: ~2.0 GB
  - `opening_occurrences`: ~2.3 GB
  - `game_content` + other book tables: ~0.4 GB
- Projected final DB size: **~375–385 GB apparent**
- Current free space on the home filesystem at analysis time: **~162 GB**, so
  ~180 GB additional free disk is advisable.

If instead subtracting the full raw OTB source (13,479,096 games including
deduplicated/aliased games), the projection is ~8.0M new games, ~597M new
positions, and **~152–160 GB** additional storage (~363–371 GB total).
Internal chessmont duplicates collapsed by dedup v2 could reduce this further.

## 7. Follow-up ideas

- Decide whether to ingest the missing Kasparov–Topalov game (extract from
  `chessmont.pgn`; note source spelling `Kasparov, Gary`) and/or prune low-Elo
  games first to free space.
- If ingestion of chessmont is approved, plan for ~180 GB free disk before
  indexing; estimate actual missing distinct games with a cheaper header/id
  pass or run the content-hash scan later.
- Fix/normalize implausibly low Elo values (e.g. `1`) if they affect filters.
