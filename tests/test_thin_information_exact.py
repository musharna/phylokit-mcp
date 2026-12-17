"""`thin_information`, called directly on alignments and bootstrap results
whose numbers are chosen in advance.

The nightly (#51) left five of its mutants alive. Its callers reach it through
the tools, whose tests pin the advisory whole but never at a boundary: no
alignment sat at exactly 10 informative sites per taxon, where the original
is silent and a `>` fires, and no bootstrap result had its weakest clade
exactly on the support line or at zero, the places where
`(min_support or 0.0) >= supported_at` decides the outcome.

Every alignment is measured by `summarise`, and every result summarised by
`_summarise`, the builders the tools use, so `min_support` is the minimum of
the clades given.
"""

from __future__ import annotations

from phylokit_mcp.alignment import summarise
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
from phylokit_mcp.diagnostics import thin_information

INFORMATIVE = "AACCC"  # one column: A in two taxa, C in three


def _stats(informative: int, constant: int = 0):
    """Five taxa; `informative` columns that are, `constant` that are not."""
    columns = [INFORMATIVE] * informative + ["AAAAA"] * constant
    rows = ["".join(col[i] for col in columns) for i in range(5)]
    stats = summarise(dict(zip("abcde", rows)))
    assert (stats.n_taxa, stats.n_parsimony_informative) == (5, informative)
    assert stats.n_sites == informative + constant
    return stats


def _result(supports: list[float], method: str = NONPARAMETRIC) -> BootstrapResult:
    if method == UFBOOT:
        replicates, line, strong = 1000, UFBOOT_SUPPORT, UFBOOT_SUPPORT
    else:
        replicates, line, strong = 100, WEAK_SUPPORT, STRONG_SUPPORT
    clades = [CladeSupport([f"a{i}", f"b{i}"], v, True) for i, v in enumerate(supports)]
    return _summarise(clades, [], replicates, 1, method, line, strong)


FORECAST = "Expect low support for reasons of information content."
EXPLAINED = (
    "At least one clade is unsupported, and this is the likely reason: too "
    "little signal, rather than biological conflict."
)


def _advisory(informative: int, per_taxon: str, sites: int, tail: str) -> dict:
    return {
        "code": "thin_information",
        "message": (
            f"{informative} parsimony-informative sites across 5 taxa ({per_taxon} "
            f"per taxon). Alignment LENGTH is {sites}, but length is not evidence "
            "— only variable sites shared by at least two taxa carry topological "
            f"signal. {tail}"
        ),
        "n_parsimony_informative": informative,
        "n_sites": sites,
    }


def test_ten_informative_sites_per_taxon_is_enough_and_one_fewer_is_thin():
    """The line is 10 per taxon, inclusive: 50 informative sites across five
    taxa is silent. 49 of 50 sites (9.8 per taxon) is the whole advisory, as
    a forecast because there is no result; the message gives the informative
    count and the length separately (49, 50)."""
    assert thin_information(_stats(50)) is None
    assert thin_information(_stats(49, constant=1)) == _advisory(
        49, "9.8", 50, FORECAST
    )


def test_with_a_result_it_explains_an_unsupported_clade_and_is_silent_otherwise():
    """With a bootstrap result the advisory fires only if some clade is below
    the method's line. On a thin alignment: the weakest clade exactly on 0.70
    or above it is silence; just below it, or at zero (falsy, so `or 0.0`
    must not replace it with anything larger), is the advisory with the
    explaining tail."""
    thin = _stats(3, constant=7)
    assert thin_information(thin, _result([1.0, 0.7])) is None
    assert thin_information(thin, _result([1.0, 1.0])) is None
    fired = _advisory(3, "0.6", 10, EXPLAINED)
    assert thin_information(thin, _result([1.0, 0.69])) == fired
    assert thin_information(thin, _result([1.0, 0.0])) == fired


def test_a_result_with_no_clade_has_nothing_unsupported_to_explain():
    """A result with no clade at all (`min_support` None, which `_summarise`
    and `bootstrap_support` both build when the ML tree has no split) has no
    unsupported clade, so the advisory is silent: the CHANGELOG says it "is
    suppressed whenever no clade is unsupported", and its tail would otherwise
    claim "at least one clade is unsupported" about a tree with none. It used
    to read None as 0.0 support and fire. No tool builds this result today
    (IQ-TREE returns a binary tree, and four taxa give it one split), but
    `collect` is public and takes any `BootstrapResult`.

    Positive controls on the same thin alignment: the forecast still fires
    with no result, and a result whose one clade is unsupported still fires
    the explaining tail."""
    thin = _stats(3, constant=7)
    empty = _result([])
    assert (empty.n_ml_clades, empty.min_support) == (0, None)
    assert thin_information(thin, empty) is None
    assert thin_information(thin, _result([], UFBOOT)) is None
    assert thin_information(thin) == _advisory(3, "0.6", 10, FORECAST)
    assert thin_information(thin, _result([0.5])) == _advisory(3, "0.6", 10, EXPLAINED)


def test_the_line_is_the_results_own_not_the_nonparametric_one():
    """Under UFBoot2 the line is 0.95: a weakest clade at 0.9 is unsupported
    there, though it would clear 0.70, and 0.95 itself is silence."""
    thin = _stats(3, constant=7)
    assert thin_information(thin, _result([1.0, 0.95], UFBOOT)) is None
    assert thin_information(thin, _result([1.0, 0.9], UFBOOT)) == _advisory(
        3, "0.6", 10, EXPLAINED
    )


def test_enough_information_is_silent_whatever_the_support():
    """Above the information line the advisory never fires, even with an
    unsupported clade: that clade is then conflict, not thin data."""
    rich = _stats(50)
    assert thin_information(rich, _result([1.0, 0.1])) is None
    # Positive control: the same result on thin data does fire.
    assert thin_information(_stats(3, constant=7), _result([1.0, 0.1])) is not None
