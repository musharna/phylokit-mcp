"""`positions._at_column`: what one row holds at a column, pinned whole.

2 of its 40 mutants survived the mutation run (#51), both in the search for
the nearest residue BEFORE a gap. Every gap a test asked about had a residue
in the column right before it, or no residue before it and none at the end of
the row, so the search could run one column past the start of the row
(`range(col - 1, -2, -1)`, 20), where `index[-1]` is the LAST column, or step
two columns at a time (`-2`, 22), and still give the same answer.

The row here starts with two gaps, has two gaps together in the middle and
ends on a residue: the first two columns have no residue before them while
the last column has one, and the second gap of the middle pair has a gap
right before it and a residue two columns back that is not the nearest one.
Every column is compared whole, read off the row by hand.
"""

from __future__ import annotations

from phylokit_mcp.positions import _at_column, _residue_index, map_column

# Columns:  0    1    2    3    4    5    6
ROW = "--AC--G"
# Residue positions: A=1 (col 2), C=2 (col 3), G=3 (col 6).


def test_every_column_of_a_row_with_leading_and_paired_gaps():
    index = _residue_index(ROW)
    assert index == [None, None, 1, 2, None, None, 3]
    assert [_at_column(ROW, index, col) for col in range(len(ROW))] == [
        # No residue before the first two columns; the row's last residue,
        # in the last column, is not before them.
        {"position": None, "residue": "-", "between": [None, 1]},
        {"position": None, "residue": "-", "between": [None, 1]},
        {"position": 1, "residue": "A"},
        {"position": 2, "residue": "C"},
        {"position": None, "residue": "-", "between": [2, 3]},
        # A gap right before, then C (2): the nearest residue, not A (1).
        {"position": None, "residue": "-", "between": [2, 3]},
        {"position": 3, "residue": "G"},
    ]


def test_a_trailing_gap_has_no_residue_after_it():
    row = "A-C--"
    index = _residue_index(row)
    assert [_at_column(row, index, col) for col in range(len(row))] == [
        {"position": 1, "residue": "A"},
        {"position": None, "residue": "-", "between": [1, 2]},
        {"position": 2, "residue": "C"},
        {"position": None, "residue": "-", "between": [2, None]},
        {"position": None, "residue": "-", "between": [2, None]},
    ]


def test_map_column_reports_the_same_neighbours_for_a_leading_gap():
    """The caller-facing result: column 1, where `b` has no residue before it
    but ends on one."""
    assert map_column({"a": "ACGTACG", "b": ROW}, None, None, 1) == {
        "column": 1,
        "n_columns": 7,
        "query": {"sequence": None, "position": None, "column": 1},
        "rows": {
            "a": {"position": 1, "residue": "A"},
            "b": {"position": None, "residue": "-", "between": [None, 1]},
        },
        "window": {"columns": [1, 6], "rows": {"a": "ACGTAC", "b": "--AC--"}},
    }
