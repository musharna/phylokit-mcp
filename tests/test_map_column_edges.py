"""map_column on the inputs its other tests never reached, each found by a
review of `positions.py` (2026-12-15).

- Memory. map_column built a Python list with one entry per column for EVERY
  row, and kept the queried row's list alive while it built the others, to
  answer a question about one column. A 32 MiB input (the cap) of two rows
  took 1.3 GB of resident memory and 3.3 s. It now counts along the row with
  `str.count`, which allocates nothing, so the peak is measured here with
  tracemalloc rather than a clock: an allocation count does not depend on how
  fast the host is.
- `True` was taken as residue position 1 or column 1, and echoed back as
  `"position": True`: the check was `isinstance(x, int)`, which bool passes.
  The repository's own check, `engine.is_integer`, refuses bool, and also
  accepts numpy integers, which the old check refused as out of range.
- No rows at all was refused as "Rows are not all the same length".
- A row of nothing but gaps, asked for a position, was refused with
  "position must be 1-0".
- A `sequence` that is not a string (a list, from a Python caller) raised a
  bare TypeError from the dict lookup, which the server reports as a crash.

Each refusal sits beside the valid call it must not break.
"""

from __future__ import annotations

import json
import tracemalloc

import numpy as np
import pytest

from phylokit_mcp.alignment import AlignmentError
from phylokit_mcp.positions import map_column

ALN = {"a": "ACGT", "b": "A-GT"}


def _peak_bytes(call):
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        out = call()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return out, peak


N = 1_000_000
LONG = {"a": "AC" * (N // 2), "b": "A-" * (N // 2)}


def test_a_long_alignment_is_mapped_without_copying_or_indexing_a_row():
    # a's residue 999,990 is in column 999,990: a has no gaps. b holds 'A' at
    # odd columns and '-' at even ones, so column 999,990 is a gap with
    # 999,989 columns before it, 499,995 of them odd: residues 499,995 and
    # 499,996 either side.
    out, peak = _peak_bytes(lambda: map_column(LONG, "a", 999_990, None))
    assert out["column"] == 999_990
    assert out["rows"] == {
        "a": {"position": 999_990, "residue": "C"},
        "b": {"position": None, "residue": "-", "between": [499_995, 499_996]},
    }
    assert out["window"] == {
        "columns": [999_985, 999_995],
        "rows": {"a": "ACACACACACA", "b": "A-A-A-A-A-A"},
    }
    # Less than one row's worth of memory: the old per-column index was 8
    # bytes a column for the list alone, before the int objects in it.
    assert peak < N, peak

    # The same bound asked by column, at b's last residue, column 999,999.
    out, peak = _peak_bytes(lambda: map_column(LONG, None, None, 999_999))
    assert out["rows"]["b"] == {"position": 500_000, "residue": "A"}
    assert out["rows"]["a"] == {"position": 999_999, "residue": "A"}
    assert peak < N, peak


def test_a_position_or_column_must_be_an_integer_and_not_a_bool():
    assert map_column(ALN, "b", 1, None)["column"] == 1
    assert map_column(ALN, None, None, 1)["column"] == 1
    with pytest.raises(AlignmentError) as exc:
        map_column(ALN, "b", True, None)
    assert str(exc.value) == (
        "position must be 1-3: 'b' has 3 residues (gaps not counted); got True."
    )
    with pytest.raises(AlignmentError) as exc:
        map_column(ALN, None, None, True)
    assert str(exc.value) == (
        "column must be 1-4 (the alignment has 4 columns); got True."
    )


def test_a_numpy_integer_is_an_integer():
    # b's 2nd residue, G, is in column 3.
    by_pos = map_column(ALN, "b", np.int64(2), None)
    assert by_pos["column"] == 3
    assert type(by_pos["column"]) is int
    by_col = map_column(ALN, None, None, np.int32(3))
    assert by_col["column"] == 3
    assert type(by_col["column"]) is int
    assert by_col["rows"] == by_pos["rows"]
    # The query is echoed as native ints too: a numpy scalar left in the
    # result makes it unserialisable by `json.dumps` (review of #164). The
    # whole result is the one a plain int gets, as JSON.
    assert by_pos["query"] == {"sequence": "b", "position": 2, "column": None}
    assert type(by_pos["query"]["position"]) is int
    assert type(by_col["query"]["column"]) is int
    assert json.dumps(by_pos) == json.dumps(map_column(ALN, "b", 2, None))
    assert json.dumps(by_col) == json.dumps(map_column(ALN, None, None, 3))
    # Out of range is still refused.
    with pytest.raises(AlignmentError):
        map_column(ALN, None, None, np.int64(5))


def test_no_rows_is_refused_as_no_rows():
    assert map_column({"a": "AC"}, None, None, 2)["rows"] == {
        "a": {"position": 2, "residue": "C"}
    }
    with pytest.raises(AlignmentError) as exc:
        map_column({}, None, None, 1)
    assert str(exc.value) == "No rows: the alignment has no sequences."


def test_a_row_of_only_gaps_has_no_position_to_ask_for():
    aln = {"a": "---", "b": "ACG"}
    # Asked by column, the all-gap row has no residue on either side.
    assert map_column(aln, "a", None, 2)["rows"] == {
        "a": {"position": None, "residue": "-", "between": [None, None]},
        "b": {"position": 2, "residue": "C"},
    }
    assert map_column(aln, "b", 3, None)["column"] == 3
    with pytest.raises(AlignmentError) as exc:
        map_column(aln, "a", 1, None)
    assert str(exc.value) == (
        "'a' has no residues (every column is a gap), so it has no position 1. "
        "Give a column instead."
    )


@pytest.mark.parametrize("sequence", [["a"], {"a"}, 1, b"a"])
def test_a_sequence_that_is_not_a_name_is_refused(sequence):
    assert map_column(ALN, "a", 4, None)["column"] == 4
    with pytest.raises(AlignmentError) as exc:
        map_column(ALN, sequence, None, 1)
    assert str(exc.value) == (
        f"sequence must be a sequence name (a string); got {sequence!r}."
    )
