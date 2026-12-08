"""A count argument that is not an integer is refused as a ValueError, by name.

Issue #55: `validate_seed`, `validate_replicates` and `simulate_alignment`'s
`length` checked `LOW <= x <= HIGH` before anything checked that `x` was an
integer. A string, None or list raised a bare TypeError from the comparison;
a float passed the range and crashed inside piqtree's pybind binding; and
`length=True` passed as a length of 1. The server's refusal wrapper converts
only ValueError, so each of these reached a Python caller as a crash rather
than the refusal the check exists to give.

`pytest.raises(ValueError)` is the assertion that fails on the old code: a
TypeError is not a ValueError. Each refusal sits beside the valid values the
same check must still accept, numpy integers included (they worked before).
"""

from __future__ import annotations

import numpy as np
import pytest

from phylokit_mcp import server
from phylokit_mcp.alignment import MAX_SITES
from phylokit_mcp.bootstrap import (
    MAX_REPLICATES,
    MIN_REPLICATES,
    UFBOOT_MAX_REPLICATES,
    UFBOOT_MIN_REPLICATES,
    validate_replicates,
)
from phylokit_mcp.engine import validate_seed

# Restated rather than imported, as in test_input_boundary.py.
SEED_MAX = 2**31 - 1
TREE5 = "((a:0.3,b:0.3):0.3,(c:0.3,d:0.3):0.3,e:0.3);"

NOT_INTEGERS = ["not-an-int", None, [], 5.0, 1.5, True]


@pytest.mark.parametrize("bad", NOT_INTEGERS, ids=repr)
def test_a_non_integer_seed_is_refused_by_name(bad):
    with pytest.raises(ValueError) as e:
        validate_seed(bad)
    assert str(e.value) == (
        f"seed must be an integer between 0 and {SEED_MAX} "
        f"(IQ-TREE takes a 32-bit signed seed), got {bad!r}."
    )
    # Positive control: the same check accepts integers, numpy's included.
    validate_seed(5)
    validate_seed(np.int64(5))
    validate_seed(SEED_MAX)


@pytest.mark.parametrize("bad", NOT_INTEGERS, ids=repr)
def test_a_non_integer_replicate_count_is_refused_by_name(bad):
    with pytest.raises(ValueError) as e:
        validate_replicates(bad)
    assert str(e.value).startswith(
        f"replicates must be between {MIN_REPLICATES} and {MAX_REPLICATES}, "
        f"got {bad!r}. "
    )
    with pytest.raises(ValueError) as e:
        validate_replicates(bad, "ufboot")
    assert str(e.value).startswith(
        f"ufboot replicates must be between {UFBOOT_MIN_REPLICATES} and "
        f"{UFBOOT_MAX_REPLICATES}, got {bad!r}. "
    )
    # Positive control.
    validate_replicates(MIN_REPLICATES)
    validate_replicates(np.int64(MAX_REPLICATES))
    validate_replicates(UFBOOT_MIN_REPLICATES, "ufboot")


@pytest.mark.parametrize(
    ("bad", "method", "prefix"),
    [
        (float(MIN_REPLICATES), "bootstrap", "replicates must be between"),
        (float(UFBOOT_MIN_REPLICATES), "ufboot", "ufboot replicates must be between"),
    ],
)
def test_an_in_range_float_replicate_count_is_refused(bad, method, prefix):
    """The values in NOT_INTEGERS all fall below the replicate floor, so the old
    range check refused them by accident. A float inside the range it passed."""
    with pytest.raises(ValueError) as e:
        validate_replicates(bad, method)
    assert str(e.value).startswith(f"{prefix} ")
    assert f"got {bad!r}. " in str(e.value)
    validate_replicates(int(bad), method)


@pytest.mark.parametrize("bad", NOT_INTEGERS, ids=repr)
def test_a_non_integer_simulation_length_is_refused_by_name(bad):
    with pytest.raises(ValueError) as e:
        server.simulate_alignment(newick=TREE5, length=bad)
    assert str(e.value) == (
        f"length must be an integer between 1 and {MAX_SITES}, got {bad!r}."
    )
    # Positive control: a real simulation of the requested length, numpy's
    # integer included.
    for good in (50, np.int64(7)):
        out = server.simulate_alignment(newick=TREE5, length=good)
        rows = [r for r in out["fasta"].splitlines() if not r.startswith(">")]
        assert len(rows) == 5
        assert {len(r) for r in rows} == {int(good)}
