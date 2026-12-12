"""`collect`, called directly: which advisories it asks for, with what, in
what order, and what it returns when there is nothing to say.

The nightly (#51) left its `pinned=True` default alive: every caller passes
`pinned` explicitly, so a default of False, which would attach the
threads_not_pinned warning to every call that omits it, was decided by no
input. Here the bare call is `[]`, and a call with every input supplied and
every advisory firing returns each advisory in the documented order, each one
exactly what its own function returns for that input, so an input passed to
the wrong advisory (or not passed) changes a list element.
"""

from __future__ import annotations

from phylokit_mcp.alignment import summarise
from phylokit_mcp.bootstrap import (
    NONPARAMETRIC,
    STRONG_SUPPORT,
    WEAK_SUPPORT,
    CladeSupport,
    _summarise,
)
from phylokit_mcp.diagnostics import (
    collect,
    conflicting_support,
    criteria_disagree,
    duplicate_sequences,
    gappy_alignment,
    model_choice_is_close,
    poorly_resolved,
    saturated_branch_lengths,
    thin_information,
    unsupported_clades,
)

UNPINNED = {
    "code": "threads_not_pinned",
    "message": (
        "OMP_NUM_THREADS is not 1. Likelihood sums are accumulated in "
        "thread-completion order and floating-point addition is not "
        "associative, so results may not reproduce even with a fixed seed."
    ),
}

# One informative column (A twice, C three times), half the alignment gaps,
# and two groups of identical sequences: thin, gappy and duplicated.
STATS = summarise({"a": "A-", "b": "A-", "c": "C-", "d": "C-", "e": "C-"})
# Half the clades below 0.70, and one conflicting clade above it.
RESULT = _summarise(
    [CladeSupport(["a", "b"], 1.0, True), CladeSupport(["c", "d"], 0.5, True)],
    [CladeSupport(["a", "c"], 0.8, False)],
    100,
    1,
    NONPARAMETRIC,
    WEAK_SUPPORT,
    STRONG_SUPPORT,
)
SELECTION = {
    "best_model": "HKY",
    "indistinguishable_from_best": ["K80"],
    "best_by_criterion": {"aic": "HKY", "aicc": "HKY", "bic": "K80"},
    "criteria_agree": False,
}
NEWICK = "(a:10.0,b:0.1,(c:0.2,d:0.3):0.4,e:0.5);"


def test_with_nothing_supplied_there_is_nothing_to_say():
    """The default is that threads are pinned: a bare call returns no
    advisory at all, and only an explicit `pinned=False` adds the warning."""
    assert collect() == []
    assert collect(pinned=False) == [UNPINNED]
    assert collect(pinned=True) == []


def test_every_advisory_in_order_each_given_its_own_input():
    """With every input supplied, each advisory appears once, in the order
    the tools document (fit, alignment, support, model, threads), and each is
    what its own function returns for that input. The thin_information entry
    is the one that explains an unsupported clade, so it was given the
    result, not only the alignment."""
    expected = [
        saturated_branch_lengths(NEWICK),
        thin_information(STATS, RESULT),
        duplicate_sequences(STATS),
        gappy_alignment(STATS),
        poorly_resolved(RESULT),
        unsupported_clades(RESULT),
        conflicting_support(RESULT),
        model_choice_is_close(SELECTION),
        criteria_disagree(SELECTION),
        UNPINNED,
    ]
    # Every one fires on these inputs, so each slot is a real advisory.
    assert None not in expected
    assert thin_information(STATS, RESULT) != thin_information(STATS)
    assert (
        collect(
            stats=STATS,
            result=RESULT,
            selection=SELECTION,
            pinned=False,
            newick=NEWICK,
        )
        == expected
    )


def test_each_input_alone_brings_only_its_own_advisories():
    """Each group is asked for only when its input is there; a missing input
    is skipped, never handed on as None."""
    assert collect(newick=NEWICK) == [saturated_branch_lengths(NEWICK)]
    assert collect(stats=STATS) == [
        thin_information(STATS),
        duplicate_sequences(STATS),
        gappy_alignment(STATS),
    ]
    assert collect(result=RESULT) == [
        poorly_resolved(RESULT),
        unsupported_clades(RESULT),
        conflicting_support(RESULT),
    ]
    assert collect(selection=SELECTION) == [
        model_choice_is_close(SELECTION),
        criteria_disagree(SELECTION),
    ]
    # An empty Newick string is no tree, not a tree with no long branches.
    assert collect(newick="") == []
