"""`resample_columns`' draw compared whole, and its one surviving mutant.

The whole-module sweep of `bootstrap` (#51) killed 12 of this function's 13
mutants. The thirteenth, `x_resample_columns__mutmut_8`, draws with
`rng.integers(n_sites, size=n_sites)` for `rng.integers(0, n_sites, ...)`.
It is equivalent: numpy's `Generator.integers(low, high=None)` draws from
`[0, low)`, the same range, from the same stream, so every draw is the same
and the generator is left in the same state. That claim is executed below,
not only stated: it held on 3,000 random alignments of 0 to 50 columns when
the sweep was run (numpy 2.4.6).

The expected columns are read from numpy's own draw at the same seed rather
than written out: NEP 19 does not promise a Generator's stream is the same
across numpy versions, and what this function adds is which columns it keeps
and how, not numpy's arithmetic.
"""

from __future__ import annotations

import numpy as np

from phylokit_mcp.bootstrap import resample_columns


def test_each_row_takes_the_same_drawn_columns_in_the_drawn_order():
    """Two rows of five columns, every column distinct: each output row is
    its input row read at the five drawn indices, so a column moves whole,
    repeats when drawn twice and is dropped when not drawn."""
    seqs = {"x": "ACGTN", "y": "-CGTA"}
    idx = np.random.default_rng(3).integers(0, 5, size=5)
    assert len(set(idx.tolist())) < 5  # this seed repeats a column

    got = resample_columns(seqs, np.random.default_rng(3))
    assert got == {nm: "".join(row[i] for i in idx) for nm, row in seqs.items()}
    assert list(got) == ["x", "y"]  # the caller's order is kept
    assert seqs == {"x": "ACGTN", "y": "-CGTA"}  # the input is not modified

    assert resample_columns({"x": "", "y": ""}, np.random.default_rng(3)) == {
        "x": "",
        "y": "",
    }


def test_drawing_from_zero_or_from_the_default_low_is_the_same_draw():
    """Why mutant 8 is equivalent, run rather than asserted in prose."""
    for seed in range(200):
        for n in (0, 1, 2, 7, 60, 435):
            a, b = np.random.default_rng(seed), np.random.default_rng(seed)
            assert a.integers(0, n, size=n).tolist() == b.integers(n, size=n).tolist()
            assert a.integers(0, 2**31) == b.integers(0, 2**31)  # same state after
