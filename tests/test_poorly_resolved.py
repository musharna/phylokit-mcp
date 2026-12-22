"""`poorly_resolved`, called directly, on trees whose resolved fraction is known.

The 2026-12-08 nightly (#51) left 16 of its 19 mutants alive. Its only caller
is `collect`, reached through `infer_tree`, and the tests there read warning
codes, so the advisory's keys, its message and the rounding of its fraction
could change unseen. #134, merged after that run, compares the advisory whole
inside `infer_tree`'s result at 2 of 3 clades, and that kills 15 of the 16.
The 16th, `>=` read as `>`, lived on: no input has put the resolved fraction
exactly on the 0.70 line, where a tree is resolved and the mutant calls it
poorly resolved.

Each case here builds its `BootstrapResult` with `_summarise`, the summariser
`ufboot_tree` uses, from clades at 1.0 and 0.5, so the resolved fraction is a
count chosen in advance and no clade sits near a support line. The advisory is
compared whole. mutmut 3.8.1 does not mutate text inside an f-string, so the
message's first sentence never reaches a survivor list; it is compared whole
all the same.

The message rounds to a whole percentage. From 69.5% up to the line that read
"Only 70%" while the advisory fired, so there, and only there, it carries the
decimals it needs to read below the line (69.6%).
"""

from __future__ import annotations

from phylokit_mcp.bootstrap import (
    NONPARAMETRIC,
    STRONG_SUPPORT,
    UFBOOT,
    UFBOOT_SUPPORT,
    WEAK_SUPPORT,
    BootstrapResult,
    CladeSupport,
    _summarise,
)
from phylokit_mcp.diagnostics import poorly_resolved


def _tree(supported: int, clades: int, method: str = NONPARAMETRIC) -> BootstrapResult:
    """`clades` ML clades, `supported` of them at 1.0 and the rest at 0.5,
    summarised against the method's own lines."""
    if method == UFBOOT:
        replicates, line, strong = 1000, UFBOOT_SUPPORT, UFBOOT_SUPPORT
    else:
        replicates, line, strong = 100, WEAK_SUPPORT, STRONG_SUPPORT
    values = [1.0] * supported + [0.5] * (clades - supported)
    result = _summarise(
        [CladeSupport([f"a{i}", f"b{i}"], v, True) for i, v in enumerate(values)],
        [],
        replicates,
        1,
        method,
        line,
        strong,
    )
    assert (result.n_supported, result.n_ml_clades) == (supported, clades)
    return result


def test_a_tree_exactly_on_the_line_is_resolved_and_one_below_it_is_not():
    """The line is a share of clades, 0.70, and a tree on it is resolved: 7 of
    10 clades (a 13-taxon tree) is silence, as is every clade supported. Just
    below, at 9 of 13 (0.6923...), the advisory is the whole dict: the fraction
    rounded to three places (not two, not four, not to an integer) and the
    percentage to a whole one, beside the method's own support line."""
    assert poorly_resolved(_tree(7, 10)) is None
    assert poorly_resolved(_tree(10, 10)) is None
    assert poorly_resolved(_tree(9, 13)) == {
        "code": "poorly_resolved",
        "message": (
            "Only 69% of clades clear 0.70 support. Treat this as a partially "
            "resolved tree; collapsing the unsupported nodes to a polytomy is the "
            "honest representation."
        ),
        "fraction_resolved": 0.692,
    }


def test_a_share_that_rounds_to_the_line_is_printed_below_it():
    """16 of 23 (0.6957) read "Only 70%", the line it fell below. 139 of 200 is
    69.5% exactly, a tie that rounds up to 70, and 1399 of 2000 (69.95%) needs a
    second decimal. Positive control: 15 of 23 (65.2%) is still a whole
    percentage."""
    shown = {
        (n, of): poorly_resolved(_tree(n, of))["message"].split(" of clades")[0]
        for n, of in [(15, 23), (16, 23), (139, 200), (1399, 2000)]
    }
    assert shown == {
        (15, 23): "Only 65%",
        (16, 23): "Only 69.6%",
        (139, 200): "Only 69.5%",
        (1399, 2000): "Only 69.95%",
    }


def test_ufboot2_names_its_own_support_line_and_keeps_the_same_share_of_clades():
    """UFBoot2 supports a clade at 0.95, and the message names the line the
    result carries, not 0.70. The share of clades below which a tree is poorly
    resolved is 0.70 for both methods: under UFBoot2, 4 of 5 clades (0.8, below
    the support line but above the share) and 7 of 10 are silence."""
    assert poorly_resolved(_tree(4, 5, UFBOOT)) is None
    assert poorly_resolved(_tree(7, 10, UFBOOT)) is None
    assert poorly_resolved(_tree(1, 3, UFBOOT)) == {
        "code": "poorly_resolved",
        "message": (
            "Only 33% of clades clear 0.95 support. Treat this as a partially "
            "resolved tree; collapsing the unsupported nodes to a polytomy is the "
            "honest representation."
        ),
        "fraction_resolved": 0.333,
    }
