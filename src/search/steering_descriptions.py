"""Human-readable descriptions for board motifs and Lichess themes.

Descriptions target a player rated about 1500 and use short, active,
ASD-STE100-style phrasing where it stays natural.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

from src.dataset.motifs import MotifKind, MotifSchema

DEFAULT_MOTIF_DOC = (
    Path(__file__).resolve().parents[2] / "docs" / "plan_motif_supervised_bottleneck.md"
)

FAMILY_LABELS = {
    "MAT": "Material and pieces",
    "KIN": "King safety",
    "PAW": "Pawn structure",
    "ACT": "Piece activity",
    "LIN": "Lines and squares",
    "TAC": "Tactics",
    "SPA": "Space and centre",
    "STA": "Game state",
    "END": "Endgame",
}

_THEME_DESCRIPTIONS: dict[str, str] = {
    "advancedPawn": "A pawn has advanced far into the other side of the board.",
    "advantage": "One side has a clear advantage.",
    "anastasiaMate": "A knight and a rook or queen trap the enemy king on the edge and mate it.",
    "arabianMate": "A rook and a knight work together to mate the enemy king.",
    "attackingF2F7": "The attack targets the squares f2 or f7 near the enemy king.",
    "attraction": "A sacrifice pulls an enemy piece to a bad square.",
    "backRankMate": "A rook or queen mates the enemy king on the back rank because its own pieces block escape.",
    "balestraMate": "A bishop and a queen or rook attack the enemy king and leave no escape.",
    "bishopEndgame": "The endgame has bishops as the main pieces.",
    "blindSwineMate": "Two rooks on the seventh rank drive the enemy king to the edge and mate it.",
    "bodenMate": "Two bishops on crossing diagonals cover the enemy king's escape squares and mate it.",
    "capturingDefender": "The player removes a defender of a key piece or square.",
    "castling": "The winning line uses castling as a key move.",
    "clearance": "A piece moves away to open a square or line for another piece.",
    "collinearMove": "A piece moves along the same line as the enemy king or another piece to set up a tactic.",
    "cornerMate": "A rook or queen mates the enemy king in the corner and controls its escape squares.",
    "crushing": "The winning side has a very strong advantage.",
    "defensiveMove": "The winning line needs a move that defends a threat.",
    "deflection": "A sacrifice forces an enemy piece away from a key defensive square.",
    "discoveredAttack": "Moving one piece uncovers an attack from another piece.",
    "discoveredCheck": "Moving one piece uncovers a check from another piece.",
    "doubleBishopMate": "Two bishops work together to mate the enemy king.",
    "doubleCheck": "One move gives check with two pieces at the same time.",
    "dovetailMate": "A queen and another piece cover the squares around the enemy king and mate it.",
    "enPassant": "The winning line uses an en passant capture.",
    "endgame": "The position is in the endgame with few pieces.",
    "epauletteMate": "The enemy king is mated while its own pieces block the squares beside it.",
    "equality": "The winning line forces a draw or an equal position.",
    "exposedKing": "The enemy king has few or no pawns in front of it.",
    "fork": "One piece attacks two or more enemy pieces at the same time.",
    "hangingPiece": "An enemy piece is attacked and has no defense.",
    "hookMate": "A rook and a knight or pawn combine to mate the enemy king on the edge.",
    "interference": "A piece moves between a defender and the square it defends.",
    "intermezzo": "The winning line uses an in-between move before taking back or recapturing.",
    "killBoxMate": "A queen and another piece trap the enemy king in a small area and mate it.",
    "kingsideAttack": "The winning line attacks the enemy king on the kingside.",
    "knightEndgame": "The endgame has knights as the main pieces.",
    "long": "The solution has many moves.",
    "master": "The puzzle comes from a game by a master-level player.",
    "masterVsMaster": "Both players are masters.",
    "mate": "The winning line ends in checkmate.",
    "mateIn1": "The player can mate in one move.",
    "mateIn2": "The player can mate in two moves.",
    "mateIn3": "The player can mate in three moves.",
    "mateIn4": "The player can mate in four moves.",
    "mateIn5": "The player can mate in five moves.",
    "middlegame": "The position is in the middlegame with many pieces.",
    "morphysMate": "A bishop and rook or queen control the escape squares and mate the enemy king on the edge.",
    "oneMove": "The solution has one move.",
    "opening": "The position is in the opening.",
    "operaMate": "A rook checks along the back rank while another piece covers the escape square, as in the Opera Game.",
    "pawnEndgame": "The endgame has pawns and kings as the main pieces.",
    "pillsburysMate": "A rook and bishop or knight mate the enemy king after its escape is cut off.",
    "pin": "A piece is pinned to the king or another important piece and cannot move safely.",
    "promotion": "The winning line promotes a pawn to a stronger piece.",
    "queenEndgame": "The endgame has queens as the main pieces.",
    "queenRookEndgame": "The endgame has queens and rooks as the main pieces.",
    "queensideAttack": "The winning line attacks the enemy king on the queenside.",
    "quietMove": "The winning move is quiet: it does not give check or capture.",
    "rookEndgame": "The endgame has rooks as the main pieces.",
    "sacrifice": "The winning line gives up material to gain a stronger attack or advantage.",
    "short": "The solution has few moves.",
    "skewer": "A piece attacks a valuable enemy piece and the piece behind it must move, exposing the valuable piece.",
    "smotheredMate": "A knight mates the enemy king because its own pieces block every escape square.",
    "superGM": "The puzzle comes from a game by a top-level grandmaster.",
    "swallowstailMate": "A queen mates the enemy king while the king is trapped by its own pieces and the board edge.",
    "trappedPiece": "An enemy piece is trapped and cannot escape a threat.",
    "triangleMate": "A rook or queen mates the enemy king while the escape squares form a small triangle.",
    "underPromotion": "The winning line promotes a pawn to a knight, bishop or rook instead of a queen.",
    "veryLong": "The solution has very many moves.",
    "vukovicMate": "A queen and rook or bishop attack the enemy king and leave no escape.",
    "xRayAttack": "A piece attacks through an enemy piece to a more valuable piece behind it.",
    "zugzwang": "The side to move would prefer to pass, because every move makes its position worse.",
}

_MOTIF_OVERRIDES: dict[str, str] = {
    "MAT-01": "The total material value of the side's pieces on the board. A pawn counts 1, a knight or bishop 3, a rook 5 and a queen 9.",
    "MAT-02": "The material value of White minus the material value of Black.",
    "MAT-05": "The number of pawns, knights, bishops, rooks, queens and kings that the side has.",
    "MAT-08": "The number of the side's bishops on light squares and on dark squares.",
    "MAT-13": "The number of the side's queens.",
    "MAT-19": "The total value of the side's pieces on files e, f, g and h.",
    "MAT-16": "One side has a rook for an enemy bishop or knight.",
    "MAT-18": "The share of the total material that the side has on the board.",
    "PAW-03": "The number of extra pawns the side has on files with more than one of its pawns.",
    "PAW-05": "The side has three or more pawns on the same file.",
    "PAW-21": "The number of the side's pawns on the four central squares d4, e4, d5 and e5.",
    "PAW-08": "How far a passed pawn has advanced toward promotion.",
    "PAW-35": "The number of the side's pawns that are on a diagonal of a friendly bishop.",
    "LIN-09": "The side has more pawns on one square colour than on the other, and it controls fewer squares of that other colour.",
    "LIN-14": "The number of squares that at least two of the side's pieces attack.",
    "SPA-07": "The number of the side's pieces on relative ranks 6, 7 and 8 (the three ranks nearest the enemy back rank).",
    "TAC-01": "The number of legal moves for the side to move.",
    "ACT-01": "The number of minor pieces of the side that have not left their starting squares.",
    "ACT-02": "The number of the side's knights that have not moved from their starting squares.",
    "ACT-03": "The number of the side's bishops that have not moved from their starting squares.",
    "ACT-04": "The number of minor pieces of the side that have moved from their starting squares.",
    "ACT-30": "The number of the side's pieces other than the king that are on their starting squares.",
    "ACT-11": "The number of the side's knights that attack at least two enemy pieces.",
    "ACT-12": "The number of the side's knights that attack at least two valuable enemy pieces.",
    "ACT-13": "The total value of the enemy pieces that the side's knights attack.",
    "ACT-37": "The average distance from the side's pieces to the enemy king.",
    "KIN-01": "The side's king is attacked by one or more enemy pieces.",
    "KIN-03": "The total value of the enemy pieces that attack the side's king.",
    "KIN-19": "The side's king is on the kingside or the queenside.",
    "KIN-21": "The distance between the two kings in king moves.",
    "KIN-27": "The number of squares where the side's king can move without being attacked.",
    "KIN-28": "The number of moves the side's king can make if no check is ignored.",
    "STA-01": "The side that has the turn to move.",
    "STA-02": "The castling rights that are still available.",
    "STA-03": "The square where an en passant capture is possible.",
    "STA-04": "The stage of the game: opening, middlegame or endgame.",
    "LIN-03": "The number of files with no pawns.",
    "LIN-08": "The side's control of light squares or dark squares.",
    "LIN-15": "The number of squares attacked by at least three of the side's pieces.",
    "LIN-16": "The number of squares attacked by both sides.",
    "SPA-09": "The number of the side's pieces on files a through d.",
    "SPA-10": "The number of the side's pieces that attack squares around the enemy king.",
    "SPA-11": "The distance from the side's king to the nearest central square.",
    "SPA-12": "The distance from the side's queen to the enemy king.",
    "SPA-13": "The average distance between the side's pieces.",
    "SPA-14": "The number of the side's pieces on each rank.",
    "TAC-14": "The number of the side's pieces that attack at least two valuable enemy pieces, or the enemy king and another piece.",
    "TAC-08": "The number of the side's pieces that the enemy attacks.",
    "TAC-15": "The number of the side's pieces that attack two or more enemy pieces, or share an attacked enemy piece with another of the side's pieces.",
    "TAC-17": "The number of the side's pieces that defend two or more attacked friendly pieces.",
    "TAC-19": "The number of threats for the side minus the number of threats for the enemy.",
    "TAC-20": "A legal capture makes a lower-value piece take a defended enemy piece.",
    "TAC-21": "A legal capture takes an enemy piece with a piece of equal or lower value.",
    "TAC-24": "The side to move has at most three legal moves, is not in check and cannot capture.",
    "END-01": "The type of endgame, such as queen against king, rook against king or a pawn endgame.",
    "END-06": "The endgame has queens and reduced material.",
}

_TERM_REPLACEMENTS = (
    ("P1 N3 B3 R5 Q9", "pawn 1, knight 3, bishop 3, rook 5, queen 9"),
    ("P,N,B,R,Q,K", "pawns, knights, bishops, rooks, queens, kings"),
    ("P,N,B,R,Q", "pawns, knights, bishops, rooks, queens"),
    ("Chebyshev distance", "distance in king moves"),
    ("a C piece", "a friendly piece"),
    ("a C ", "a friendly "),
    ("an C ", "a friendly "),
    ("C's", "the side's"),
    ("C pieces", "the side's pieces"),
    ("C pawns", "the side's pawns"),
    ("C king", "the side's king"),
    ("C queen", "the side's queen"),
    ("C rook", "the side's rook"),
    ("C bishop", "the side's bishop"),
    ("C knight", "the side's knight"),
    ("C has", "the side has"),
    ("C is", "the side is"),
    ("C ", "the side "),
    ("rel rank", "relative rank"),
    ("rook/queen", "rook or queen"),
    ("knight/bishop", "knight or bishop"),
    ("excl. king", "other than the king"),
    ("≥", "at least "),
    ("≤", "at most "),
    ("−", "-"),
    ("→", " to "),
    ("**H**", ""),
    ("(G)", ""),
    ("enemy", "enemy"),
)


def parse_motif_definitions(
    doc_path: str | Path = DEFAULT_MOTIF_DOC,
) -> dict[str, tuple[str, str]]:
    """Parse ``id -> (name, definition)`` from the plan markdown tables."""
    pattern = re.compile(r"^\|\s*([A-Z]{3}-\d{2})\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|")
    definitions: dict[str, tuple[str, str]] = {}
    for line in Path(doc_path).read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if not match:
            continue
        motif_id, name, definition = match.groups()
        name = name.replace("**H**", "").replace("(G)", "").strip()
        definition = definition.replace("**H**", "").strip()
        definitions[motif_id] = (name, definition)
    return definitions


def _clean_motif_definition(definition: str) -> str:
    text = definition.strip().strip(".")
    for old, new in _TERM_REPLACEMENTS:
        text = text.replace(old, new)
    text = re.sub(r"\s+", " ", text).strip()
    if text:
        text = text[0].upper() + text[1:]
    if not text.endswith("."):
        text += "."
    return text


def motif_descriptions(
    schema: MotifSchema | None = None,
    doc_path: str | Path = DEFAULT_MOTIF_DOC,
) -> list[dict[str, str]]:
    """Return STE100-style draft descriptions for every motif in the schema."""
    schema = schema or MotifSchema.default()
    definitions = parse_motif_definitions(doc_path)
    rows: list[dict[str, str]] = []
    for motif in schema.motifs:
        doc_name, definition = definitions.get(motif.id, (motif.name, motif.name))
        text = _MOTIF_OVERRIDES.get(motif.id)
        if text is None:
            text = _clean_motif_definition(definition)
        kind_prefix = {
            MotifKind.BINARY: "Yes/no: ",
            MotifKind.COUNT: "Count: ",
            MotifKind.NUMERIC: "Number: ",
            MotifKind.CATEGORICAL: "Category: ",
            MotifKind.ORDINAL: "Level: ",
        }[motif.kind]
        text = kind_prefix + text
        rows.append(
            {
                "code": f"board:{motif.id}",
                "kind": "board_motif",
                "name": doc_name.replace("_", " ").strip(),
                "family": motif.id.split("-")[0],
                "description": text,
            }
        )
    return rows


def theme_descriptions() -> list[dict[str, str]]:
    """Return STE100-style descriptions for the 73 supervised Lichess themes."""
    return [
        {
            "code": f"theme:{theme}",
            "kind": "lichess_theme",
            "name": theme,
            "family": "lichess_theme",
            "description": f"Yes/no: {description}",
        }
        for theme, description in _THEME_DESCRIPTIONS.items()
    ]


def all_descriptions(
    schema: MotifSchema | None = None,
) -> list[dict[str, str]]:
    """Return all board-motif and theme description drafts."""
    return motif_descriptions(schema) + theme_descriptions()


def review_samples(
    rows: list[dict[str, str]],
    *,
    count: int = 10,
    seed: int = 20261219,
) -> list[dict[str, str]]:
    """Pick a reproducible mixed sample for the description review gate."""
    board = [row for row in rows if row["kind"] == "board_motif"]
    themes = [row for row in rows if row["kind"] == "lichess_theme"]
    rng = random.Random(seed)
    board_pick = rng.sample(board, min(len(board), max(1, count // 2)))
    theme_pick = rng.sample(themes, min(len(themes), count - len(board_pick)))
    combined = board_pick + theme_pick
    rng.shuffle(combined)
    return combined
