"""Alignment columns and the residue positions they hold.

"Which residue of B is in the same column as residue 332 of A" is a counting
job along two rows of an alignment, and done by eye it slips: in this repo's
agent benchmark (10-16) every wrong answer the server arm gave was a residue
count off by one to ten after `align_sequences` had produced the right
alignment. The count is mechanical, so it is done here.

Positions are 1-based and count residues only; columns are 1-based. A gap is
'-'. '?' and '.' are refused in a mapped row, because whether they occupy a
residue position (missing data at a residue) or not (padding) changes every
count after them, and the file does not say which.
"""

from __future__ import annotations

from typing import Any, cast

from .alignment import AlignmentError
from .engine import is_integer

GAP = "-"
_AMBIGUOUS = set("?.")


def _check_rows(aligned: dict[str, str]) -> int:
    if not aligned:
        raise AlignmentError("No rows: the alignment has no sequences.")
    lengths = {len(s) for s in aligned.values()}
    if len(lengths) != 1:
        raise AlignmentError(
            "Rows are not all the same length, so this is not an alignment. If "
            "the sequences are unaligned, pass aligned=false and they are "
            "aligned with MAFFT first."
        )
    (n,) = lengths
    if n == 0:
        raise AlignmentError("Rows are empty (zero columns).")
    for nm, row in aligned.items():
        bad = _AMBIGUOUS & set(row)
        if bad:
            raise AlignmentError(
                f"Row {nm!r} contains {sorted(bad)}. Whether those hold a residue "
                "position or are padding changes every position after them, so "
                "this tool will not guess: replace them with '-' (padding) or "
                "'N'/'X' (an unknown residue)."
            )
    return n


# Every count below is `str.count` with start and end bounds, which reads the
# row in place: the row is never copied or indexed column by column. A list
# with one entry per column, built for every row, took 1.3 GB for a 32 MiB
# input of two rows.


def _residues_before(row: str, col: int) -> int:
    """How many residues `row` holds in its first `col` columns."""
    return col - row.count(GAP, 0, col)


def _column_of(row: str, position: int) -> int:
    """The 0-based column of `row`'s residue `position` (1-based, in range).

    The residues before column k rise by one at each residue column, so the
    answer is the column just before the first k at which they reach
    `position`, found by bisection. That k is at least `position` (a column
    holds at most one residue) and at most the row's length.
    """
    lo, hi = position, len(row)
    while lo < hi:
        mid = (lo + hi) // 2
        if _residues_before(row, mid) < position:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


def _at_column(row: str, col: int) -> dict[str, Any]:
    """What one row holds at a 0-based column: the residue and its position, or
    at a gap the positions of the nearest residues on either side."""
    before = _residues_before(row, col)
    if row[col] != GAP:
        return {"position": before + 1, "residue": row[col]}
    any_after = row.count(GAP, col + 1) < len(row) - col - 1
    return {
        "position": None,
        "residue": GAP,
        "between": [before or None, before + 1 if any_after else None],
    }


def check_query(
    rows: dict[str, str],
    sequence: str | None,
    position: int | None,
    column: int | None,
) -> None:
    """Refuse a query that the rows' names and residue counts already rule out.

    Neither changes when the rows are aligned, so these checks hold for
    unaligned rows too, and `map_positions` makes them before running MAFFT.
    The column's own bound needs the alignment, and stays in `map_column`.
    """
    if (position is None) == (column is None):
        raise AlignmentError(
            "Give exactly one of position (a residue of `sequence`) and column "
            "(an alignment column)."
        )
    if sequence is not None and not isinstance(sequence, str):
        raise AlignmentError(
            f"sequence must be a sequence name (a string); got {sequence!r}."
        )
    if sequence is not None and sequence not in rows:
        raise AlignmentError(
            f"No sequence named {sequence!r}. Names: {sorted(rows)[:20]}"
            + (" ..." if len(rows) > 20 else "")
        )
    if position is not None:
        if sequence is None:
            raise AlignmentError("position needs sequence: the row the residue is in.")
        row = rows[sequence]
        n_res = len(row) - row.count(GAP)
        if n_res == 0:
            raise AlignmentError(
                f"{sequence!r} has no residues (every column is a gap), so it "
                f"has no position {position!r}. Give a column instead."
            )
        if not is_integer(position) or not 1 <= position <= n_res:
            raise AlignmentError(
                f"position must be 1-{n_res}: {sequence!r} has {n_res} residues "
                f"(gaps not counted); got {position!r}."
            )


def map_column(
    aligned: dict[str, str],
    sequence: str | None,
    position: int | None,
    column: int | None,
) -> dict[str, Any]:
    """The column of `sequence`'s residue `position`, or the given `column`, and
    what every row holds there."""
    n_columns = _check_rows(aligned)
    check_query(aligned, sequence, position, column)
    if position is not None:
        # Narrows None away only: check_query refused a position without a
        # sequence.
        row = aligned[cast(str, sequence)]
        # Native from here on: a numpy integer echoed in `query` would make
        # the result unserialisable.
        position = int(position)
        col = _column_of(row, position)
    else:
        # Narrows None away only (exactly one of position and column was
        # given, checked above); the value may still be a numpy integer
        # until the int() below.
        column = cast(int, column)
        if not is_integer(column) or not 1 <= column <= n_columns:
            raise AlignmentError(
                f"column must be 1-{n_columns} (the alignment has {n_columns} "
                f"columns); got {column!r}."
            )
        column = int(column)
        col = column - 1
    rows = {nm: _at_column(row, col) for nm, row in aligned.items()}
    lo, hi = max(0, col - 5), min(n_columns, col + 6)
    return {
        "column": col + 1,
        "n_columns": n_columns,
        "query": {"sequence": sequence, "position": position, "column": column},
        "rows": rows,
        "window": {
            "columns": [lo + 1, hi],
            "rows": {nm: row[lo:hi] for nm, row in aligned.items()},
        },
    }
