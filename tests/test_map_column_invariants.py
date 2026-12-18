"""map_column's invariants, checked over every row up to a length, not a sample.

hypothesis is not a locked dev dependency here (CI installs it for
`test_fuzz_properties.py` alone), so these tables are enumerated in full:
every row over {residue, gap} up to 9 columns, and every row over a
three-letter alphabet with a non-ASCII residue up to 5, 1,385 rows in all.
Each is checked at every column and every residue against `_expected`, which
works from the list of a row's residue columns, a third way of counting that
shares no code with the module (which counts gaps with `str.count`) or with
the per-column index it replaced.

The invariants:

- a residue's position is how many residues its row holds up to and
  including its column; a gap's `between` is the residue before it and the
  one after it, None where there is none;
- position -> column -> position is the identity, for every residue;
- the window is the column and five either side, clipped to the alignment,
  and its rows are the rows' own slices;
- each row is answered on its own: in a many-row alignment every row reads
  exactly as it would beside a gapless row.
"""

from __future__ import annotations

import itertools

import pytest

from phylokit_mcp.positions import map_column


def _expected(row: str, column: int) -> dict:
    """What `row` holds at 1-based `column`, from its residue columns."""
    residue_cols = [i for i, ch in enumerate(row) if ch != "-"]
    i = column - 1
    if i in residue_cols:
        return {"position": residue_cols.index(i) + 1, "residue": row[i]}
    before = sum(c < i for c in residue_cols)
    after = any(c > i for c in residue_cols)
    return {
        "position": None,
        "residue": "-",
        "between": [before if before else None, before + 1 if after else None],
    }


def _rows(alphabet: str, length: int) -> list[str]:
    return ["".join(t) for t in itertools.product(alphabet, repeat=length)]


TABLES = [("A-", n) for n in range(1, 10)] + [("-Né", n) for n in range(1, 6)]


@pytest.mark.parametrize(("alphabet", "length"), TABLES)
def test_every_row_at_every_column_and_every_residue(alphabet, length):
    rows = _rows(alphabet, length)
    assert len(rows) == len(alphabet) ** length
    ungapped = "N" * length
    checked = 0
    for row in rows:
        aln = {"r": row, "u": ungapped}
        for column in range(1, length + 1):
            out = map_column(aln, None, None, column)
            assert out["column"] == column
            assert out["n_columns"] == length
            assert out["rows"]["r"] == _expected(row, column), (row, column)
            # A gapless row's position is its column.
            assert out["rows"]["u"] == {"position": column, "residue": "N"}
            lo, hi = max(1, column - 5), min(length, column + 5)
            assert out["window"] == {
                "columns": [lo, hi],
                "rows": {"r": row[lo - 1 : hi], "u": ungapped[lo - 1 : hi]},
            }
            checked += 1
        n_res = sum(ch != "-" for ch in row)
        for position in range(1, n_res + 1):
            out = map_column(aln, "r", position, None)
            column = out["column"]
            assert row[column - 1] != "-"
            assert _expected(row, column)["position"] == position, (row, position)
            assert out["rows"]["r"]["position"] == position
            assert out["query"] == {
                "sequence": "r",
                "position": position,
                "column": None,
            }
            checked += 1
    assert checked >= len(rows) * length


def test_each_row_reads_the_same_in_a_many_row_alignment():
    # Every 6-column row over {A, -}, 64 of them, in one alignment.
    rows = _rows("A-", 6)
    aln = {f"s{i:02d}": row for i, row in enumerate(rows)}
    for column in range(1, 7):
        out = map_column(aln, None, None, column)
        assert out["rows"] == {nm: _expected(r, column) for nm, r in aln.items()}
        assert len(out["window"]["rows"]) == 64
    # And by position, from a row with gaps: s05 is row 5 = 0b000101 with A
    # as 0 and - as 1, so its gaps are in columns 4 and 6.
    assert aln["s05"] == "AAA-A-"
    out = map_column(aln, "s05", 4, None)
    assert out["column"] == 5
    assert out["rows"]["s05"] == {"position": 4, "residue": "A"}
