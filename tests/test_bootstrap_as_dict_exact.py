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
    NONPARAMETRIC,
    UFBOOT,
    CladeSupport,
    _summarise,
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


def test_a_result_is_reported_whole_with_its_minimum_to_three_places():
    """Supports 1.0, 2/7 and 0.12345 under the nonparametric lines: one clade
    of three is supported (0.333), the mean is 0.47 (0.4697 unrounded) and the
    minimum 0.123, not 0.1235. Every key, the lines and both clade lists are
    in the serialised result."""
    clades = [
        CladeSupport(["a", "b"], 1.0, True),
        CladeSupport(["a", "b", "c"], 2 / 7, True),
        CladeSupport(["d", "e"], 0.12345, True),
    ]
    conflicting = [CladeSupport(["b", "c"], 0.7, False)]
    result = _summarise(clades, conflicting, 100, 7, NONPARAMETRIC, 0.70, 0.95)

    assert result.as_dict() == {
        "replicates": 100,
        "method": NONPARAMETRIC,
        "seed": 7,
        "n_clades": 3,
        "n_supported": 1,
        "n_strongly_supported": 1,
        "fraction_resolved": 0.333,
        "mean_support": 0.47,
        "min_support": 0.123,
        "support_thresholds": {"supported": 0.70, "strong": 0.95},
        "clades": [
            {"taxa": ["a", "b"], "clade": "a|b", "support": 1.0, "in_ml_tree": True},
            {
                "taxa": ["a", "b", "c"],
                "clade": "a|b|c",
                "support": 0.286,
                "in_ml_tree": True,
            },
            {"taxa": ["d", "e"], "clade": "d|e", "support": 0.123, "in_ml_tree": True},
        ],
        "conflicting_clades": [
            {"taxa": ["b", "c"], "clade": "b|c", "support": 0.7, "in_ml_tree": False}
        ],
    }


def test_a_result_with_no_clade_is_reported_with_no_minimum():
    """No clade, so no minimum: `None`, not a crash from rounding `None`, and
    not 0. The result with one clade beside it reports its minimum."""
    empty = _summarise([], [], 1000, 1, UFBOOT, 0.95, 0.95)
    assert empty.as_dict() == {
        "replicates": 1000,
        "method": UFBOOT,
        "seed": 1,
        "n_clades": 0,
        "n_supported": 0,
        "n_strongly_supported": 0,
        "fraction_resolved": 0.0,
        "mean_support": 0.0,
        "min_support": None,
        "support_thresholds": {"supported": 0.95, "strong": 0.95},
        "clades": [],
        "conflicting_clades": [],
    }

    one = _summarise(
        [CladeSupport(["a", "b"], 0.9876, True)], [], 1000, 1, UFBOOT, 0.95, 0.95
    )
    assert one.as_dict()["min_support"] == 0.988
    assert one.as_dict()["fraction_resolved"] == 1.0


def test_fraction_resolved_counts_the_supported_line_not_the_strong_one():
    """`fraction_resolved` is a property, which mutmut does not mutate, so it
    is pinned by hand. Of 1.0, 5/7 and 2/7 under the nonparametric lines, two
    clear 0.70 and one clears 0.95: the fraction is 2/3, not the strong
    clades' 1/3. Under UFBoot2's single 0.95 line the same clades give 1/3.
    With no clade the fraction is 0.0, not a division by zero."""
    clades = [
        CladeSupport(["a", "b"], 1.0, True),
        CladeSupport(["a", "b", "c"], 5 / 7, True),
        CladeSupport(["d", "e"], 2 / 7, True),
    ]
    nonparametric = _summarise(clades, [], 100, 1, NONPARAMETRIC, 0.70, 0.95)
    assert (nonparametric.n_supported, nonparametric.n_strongly_supported) == (2, 1)
    assert nonparametric.fraction_resolved == 2 / 3
    assert nonparametric.as_dict()["fraction_resolved"] == 0.667

    ufboot = _summarise(clades, [], 1000, 1, UFBOOT, 0.95, 0.95)
    assert ufboot.fraction_resolved == 1 / 3

    empty = _summarise([], [], 100, 1, NONPARAMETRIC, 0.70, 0.95)
    assert empty.fraction_resolved == 0.0
    assert type(empty.fraction_resolved) is float
