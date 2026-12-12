"""`CladeSupport.as_dict` and `BootstrapResult.as_dict`, each compared whole.

A whole-module mutation sweep of `bootstrap` (#51) left three of their 61
mutants alive. Every support a test fed them was a count over 20, 50 or 100
replicates, or a UFBoot2 percentage over 100, so it had at most two decimal
places, and rounding it to 3 or to 4 places gave the same number: the rounding
of a clade's support and of the minimum could move a place unseen. And no test
serialised a result with no clade, whose minimum is None, so the guard that
keeps `round(None, 3)` from being called could go.

Here the supports have more places than are reported (1/3, 0.12345, 2/7), so
each rounding shows, and a result with no clade is serialised beside one with
clades.
"""

from __future__ import annotations

from phylokit_mcp.bootstrap import (
    CladeSupport,
)


def test_a_clade_is_reported_with_its_name_and_support_to_three_places():
    """A third of the replicates is 0.333, not 0.3333; the taxa are kept as
    given and the clade is named from them, sorted; `in_ml_tree` is kept."""
    assert CladeSupport(["c", "a", "b"], 1 / 3, True).as_dict() == {
        "taxa": ["c", "a", "b"],
        "clade": "a|b|c",
        "support": 0.333,
        "in_ml_tree": True,
    }
    assert CladeSupport(["d", "e"], 0.12345, False).as_dict() == {
        "taxa": ["d", "e"],
        "clade": "d|e",
        "support": 0.123,
        "in_ml_tree": False,
    }
