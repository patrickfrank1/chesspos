"""Split a position database into disjoint elite and non-elite databases."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import lancedb
import pyarrow as pa
import pyarrow.compute as pc

DEFAULT_MIN_ELO = 2400
DIRECT_TABLES = ("games", "positions", "game_windows")
MEMBERSHIP_TABLES = ("game_content", "game_aliases")


@dataclass(frozen=True)
class SplitTableCounts:
    """Row counts for one table before and after the split."""

    source: int
    elite: int
    nonelite: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class SplitResult:
    """Counts for every table partitioned into elite and non-elite."""

    min_elo: int
    tables: dict[str, SplitTableCounts]

    def to_dict(self) -> dict[str, object]:
        return {
            "min_elo": self.min_elo,
            "tables": {name: counts.to_dict() for name, counts in self.tables.items()},
        }


def elite_rating_mask(
    white_elo: pa.Array | pa.ChunkedArray,
    black_elo: pa.Array | pa.ChunkedArray,
    *,
    min_elo: int = DEFAULT_MIN_ELO,
) -> pa.Array:
    """Return the inclusive ``both >= min_elo`` boolean mask."""
    white = pc.cast(white_elo, pa.int32())
    black = pc.cast(black_elo, pa.int32())
    threshold = pa.scalar(int(min_elo), pa.int32())
    return pc.and_(
        pc.greater_equal(white, threshold),
        pc.greater_equal(black, threshold),
    )


def _table_names(db) -> set[str]:
    return {str(name) for name in db.list_tables().tables}


def _iter_batches(
    table,
    *,
    columns: Sequence[str],
    batch_size: int,
) -> Iterable[pa.RecordBatch]:
    try:
        table.to_lance()  # type: ignore[attr-defined]
    except (AttributeError, ImportError):
        arrow = table.to_arrow().select(list(columns))
        yield from arrow.to_batches(max_chunksize=max(1, int(batch_size)))
        return
    dataset = table.to_lance()
    scanner = dataset.scanner(
        columns=list(columns),
        batch_size=max(1, int(batch_size)),
    )
    yield from scanner.to_batches()
    return


def _create_table(db, name: str, schema: pa.Schema):
    table = db.create_table(
        name,
        data=schema.empty_table(),
        schema=schema,
        mode="overwrite",
    )
    return table


def _append_batch(table, batch: pa.RecordBatch) -> None:
    if batch.num_rows:
        table.add(pa.Table.from_batches([batch]))
    return


def _split_direct_table(
    source,
    elite_db,
    nonelite_db,
    name: str,
    *,
    min_elo: int,
    batch_size: int,
    progress: Callable[[str], None] | None,
    id_sink: tuple[list[pa.Array], list[pa.Array]] | None,
) -> SplitTableCounts:
    schema = source.schema
    elite_table = _create_table(elite_db, name, schema)
    nonelite_table = _create_table(nonelite_db, name, schema)
    columns = list(schema.names)
    counts = SplitTableCounts(source=0, elite=0, nonelite=0)
    batches = 0
    for batch in _iter_batches(source, columns=columns, batch_size=batch_size):
        mask = elite_rating_mask(
            batch.column("white_elo"),
            batch.column("black_elo"),
            min_elo=min_elo,
        )
        non_mask = pc.invert(mask)
        elite_batch = batch.filter(mask)
        non_batch = batch.filter(non_mask)
        _append_batch(elite_table, elite_batch)
        _append_batch(nonelite_table, non_batch)
        if id_sink is not None and "game_id" in batch.schema.names:
            elite_ids, non_ids = id_sink
            game_ids = batch.column("game_id")
            if elite_batch.num_rows:
                elite_ids.append(game_ids.filter(mask))
            if non_batch.num_rows:
                non_ids.append(game_ids.filter(non_mask))
        counts = SplitTableCounts(
            source=counts.source + batch.num_rows,
            elite=counts.elite + elite_batch.num_rows,
            nonelite=counts.nonelite + non_batch.num_rows,
        )
        batches += 1
        if progress is not None and batches % 100 == 0:
            progress(
                f"{name}: scanned {counts.source:,} rows "
                f"(elite {counts.elite:,}, non-elite {counts.nonelite:,})"
            )
    if progress is not None:
        progress(
            f"{name}: done source={counts.source:,} "
            f"elite={counts.elite:,} nonelite={counts.nonelite:,}"
        )
    return counts


def _split_membership_table(
    source,
    elite_db,
    nonelite_db,
    name: str,
    *,
    elite_ids: pa.Array,
    nonelite_ids: pa.Array,
    batch_size: int,
    progress: Callable[[str], None] | None,
) -> SplitTableCounts:
    schema = source.schema
    elite_table = _create_table(elite_db, name, schema)
    nonelite_table = _create_table(nonelite_db, name, schema)
    columns = list(schema.names)
    key_column = "canonical_game_id"
    counts = SplitTableCounts(source=0, elite=0, nonelite=0)
    for batch in _iter_batches(source, columns=columns, batch_size=batch_size):
        keys = batch.column(key_column)
        mask_elite = pc.is_in(keys, value_set=elite_ids)
        mask_non = pc.is_in(keys, value_set=nonelite_ids)
        elite_batch = batch.filter(mask_elite)
        non_batch = batch.filter(mask_non)
        _append_batch(elite_table, elite_batch)
        _append_batch(nonelite_table, non_batch)
        counts = SplitTableCounts(
            source=counts.source + batch.num_rows,
            elite=counts.elite + elite_batch.num_rows,
            nonelite=counts.nonelite + non_batch.num_rows,
        )
    if counts.elite + counts.nonelite != counts.source:
        raise ValueError(
            f"{name}: {counts.source - counts.elite - counts.nonelite} rows "
            "reference game ids outside the split games table"
        )
    if progress is not None:
        progress(
            f"{name}: done source={counts.source:,} "
            f"elite={counts.elite:,} nonelite={counts.nonelite:,}"
        )
    return counts


def split_position_database(
    source_db: str | Path,
    elite_db: str | Path,
    nonelite_db: str | Path,
    *,
    min_elo: int = DEFAULT_MIN_ELO,
    batch_size: int = 1_000_000,
    progress: Callable[[str], None] | None = None,
) -> SplitResult:
    """Split a combined position DB by the inclusive both-players rating rule.

    ``games``, ``positions`` and ``game_windows`` are split directly on their
    rating columns. ``game_content`` and ``game_aliases`` follow the elite
    membership of their ``canonical_game_id``.
    """
    if int(min_elo) < 0:
        raise ValueError("min_elo must be non-negative")
    source_path = Path(source_db)
    elite_path = Path(elite_db)
    nonelite_path = Path(nonelite_db)
    if elite_path.resolve() == nonelite_path.resolve():
        raise ValueError("elite_db and nonelite_db must be different paths")
    if source_path.resolve() in {elite_path.resolve(), nonelite_path.resolve()}:
        raise ValueError("destination database must differ from source_db")
    elite_path.mkdir(parents=True, exist_ok=True)
    nonelite_path.mkdir(parents=True, exist_ok=True)
    source = lancedb.connect(str(source_path))
    elite = lancedb.connect(str(elite_path))
    nonelite = lancedb.connect(str(nonelite_path))
    present = _table_names(source)
    if "games" not in present:
        raise FileNotFoundError(f"source database has no games table: {source_path}")

    elite_id_parts: list[pa.Array] = []
    nonelite_id_parts: list[pa.Array] = []
    sink = (elite_id_parts, nonelite_id_parts)
    results: dict[str, SplitTableCounts] = {}

    for name in DIRECT_TABLES:
        if name not in present:
            continue
        if progress is not None:
            progress(f"{name}: starting split")
        results[name] = _split_direct_table(
            source.open_table(name),
            elite,
            nonelite,
            name,
            min_elo=int(min_elo),
            batch_size=max(1, int(batch_size)),
            progress=progress,
            id_sink=sink if name == "games" else None,
        )

    elite_ids = (
        pa.chunked_array(elite_id_parts).combine_chunks()
        if elite_id_parts
        else pa.array([], type=pa.uint64())
    )
    nonelite_ids = (
        pa.chunked_array(nonelite_id_parts).combine_chunks()
        if nonelite_id_parts
        else pa.array([], type=pa.uint64())
    )
    for name in MEMBERSHIP_TABLES:
        if name not in present:
            continue
        if progress is not None:
            progress(f"{name}: starting split")
        results[name] = _split_membership_table(
            source.open_table(name),
            elite,
            nonelite,
            name,
            elite_ids=elite_ids,
            nonelite_ids=nonelite_ids,
            batch_size=max(1, int(batch_size)),
            progress=progress,
        )
    return SplitResult(min_elo=int(min_elo), tables=results)
