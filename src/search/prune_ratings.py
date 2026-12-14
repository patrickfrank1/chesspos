"""Delete games rejected by the inclusive rating policy from a position DB."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import lancedb
import pyarrow as pa
import pyarrow.compute as pc

from src.search.rating_filter import (
    DEFAULT_MIN_PLAYER_ELO,
    DEFAULT_MIN_TOP_ELO,
    RatingFilter,
)

RATED_TABLES = ("positions", "game_windows", "games")
CHILD_TABLES = ("game_content", "game_aliases")


@dataclass(frozen=True)
class PruneResult:
    """Row counts before and after deleting ineligible games."""

    games_before: int = 0
    games_after: int = 0
    positions_before: int = 0
    positions_after: int = 0
    windows_before: int = 0
    windows_after: int = 0
    content_before: int = 0
    content_after: int = 0
    aliases_before: int = 0
    aliases_after: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _table_names(db) -> set[str]:
    return {str(name) for name in db.list_tables().tables}


def _replace_with_filtered(db, name: str, mask: pa.Array | pa.ChunkedArray) -> None:
    table = db.open_table(name)
    arrow = table.to_arrow()
    schema = table.schema
    filtered = arrow.filter(mask)
    db.create_table(name, data=filtered, schema=schema, mode="overwrite")
    return


def _retained_ids(db, name: str, column: str) -> tuple[pa.Array, pa.Table]:
    table = db.open_table(name)
    arrow = table.to_arrow()
    return arrow.column(column).combine_chunks(), arrow


def prune_low_rated_games(
    db_path: str | Path,
    *,
    rating_filter: RatingFilter | None = None,
) -> PruneResult:
    """Delete ineligible games and their positions/windows/dedup rows.

    The opening tables are rebuilt from the remaining ``games`` table by the
    opening rebuild step, so this function leaves ``book_db`` untouched.
    """
    policy = rating_filter or RatingFilter(
        min_player_elo=DEFAULT_MIN_PLAYER_ELO,
        min_top_elo=DEFAULT_MIN_TOP_ELO,
    )
    db = lancedb.connect(str(db_path))
    present = _table_names(db)
    predicate = policy.ineligible_sql()

    counts_before: dict[str, int] = {}
    for name in ("games", "positions", "game_windows", "game_content", "game_aliases"):
        if name in present:
            counts_before[name] = int(db.open_table(name).count_rows())

    for name in RATED_TABLES:
        if name not in present:
            continue
        table = db.open_table(name)
        table.delete(predicate)

    if "games" in present:
        games_table = db.open_table("games")
        retained, arrow = _retained_ids(db, "games", "game_id")
        retained_set = pa.array(retained)
        if "game_content" in present:
            content = db.open_table("game_content").to_arrow()
            if "canonical_game_id" in content.column_names:
                mask = pc.is_in(
                    content.column("canonical_game_id"), value_set=retained_set
                )
                _replace_with_filtered(db, "game_content", mask)
        if "game_aliases" in present:
            aliases = db.open_table("game_aliases").to_arrow()
            if "canonical_game_id" in aliases.column_names:
                mask = pc.is_in(
                    aliases.column("canonical_game_id"), value_set=retained_set
                )
                _replace_with_filtered(db, "game_aliases", mask)
        del arrow
        # Compact deletions out of the small tables before append-only ingest
        # uses logical offsets into ``games`` via take_offsets().
        for name in ("games", "game_windows"):
            if name in present:
                db.open_table(name).optimize()
        # Reopen after optimize for fresh handles.
        del games_table

    counts_after: dict[str, int] = {}
    present = _table_names(db)
    for name in ("games", "positions", "game_windows", "game_content", "game_aliases"):
        if name in present:
            counts_after[name] = int(db.open_table(name).count_rows())

    return PruneResult(
        games_before=counts_before.get("games", 0),
        games_after=counts_after.get("games", 0),
        positions_before=counts_before.get("positions", 0),
        positions_after=counts_after.get("positions", 0),
        windows_before=counts_before.get("game_windows", 0),
        windows_after=counts_after.get("game_windows", 0),
        content_before=counts_before.get("game_content", 0),
        content_after=counts_after.get("game_content", 0),
        aliases_before=counts_before.get("game_aliases", 0),
        aliases_after=counts_after.get("game_aliases", 0),
    )
