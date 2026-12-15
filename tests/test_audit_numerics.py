"""Numerics audit: rounding, thresholds, float accumulation and state counting.

Every number this server reports is either compared against a line (0.70
support, 2.0 AIC units, 0.5 gaps, 0.7 resolved) or printed beside one. The
tests here pin each comparison to exact values on both sides of its line, and
check that what is PRINTED agrees with what was DECIDED.

Tests marked `xfail(strict=True)` reproduce a bug found by this audit and fail
today for the reason named in the mark (each pins `raises=` to that reason, so
a test failing for any other reason is reported as a failure, not an xfail).
They are listed in the pull request that added this file, with the line, the
input and what the caller sees. The source is left unchanged on purpose: the
fixes belong in the pull requests that own those modules.

Engine use: two tests drive the real IQ-TREE through piqtree, where the bug is
in what the engine is handed or what is made of its scores. The rest replace
the engine with a script (`_ScriptedEngine`, or a fixed `model_finder_stats`)
so every count, and so every rounding, is known in advance.
"""

from __future__ import annotations

import math
import re
from types import SimpleNamespace as NS

import pytest
from cogent3 import make_tree
from piqtree.exceptions import ParseIqTreeError

from phylokit_mcp import bootstrap, inference
from phylokit_mcp.alignment import (
    AlignmentError,
    duplicate_groups,
    parsimony_informative,
    require_phylogenetic_signal,
    summarise,
)
from phylokit_mcp.bootstrap import (
    UFBOOT,
    UFBOOT_SUPPORT,
    WEAK_SUPPORT,
    BootstrapResult,
    CladeSupport,
    _summarise,
    bootstrap_support,
    support_by_split,
)
from phylokit_mcp.diagnostics import (
    gappy_alignment,
    model_choice_is_close,
    poorly_resolved,
)
from phylokit_mcp.inference import _information_criteria, rank_models, select_model
from phylokit_mcp.positions import map_column
from phylokit_mcp.server import _annotate, infer_tree

from .test_bootstrap_counts import _ScriptedEngine

# --------------------------------------------------------------------------
# Information criteria: the formulas, and AICc where it is undefined
# --------------------------------------------------------------------------


def test_information_criteria_are_the_textbook_formulas_exactly():
    """AIC = 2k - 2lnL; BIC = k ln n - 2lnL; AICc = AIC + 2k(k+1)/(n-k-1),
    defined only while n - k - 1 > 0."""
    aic, aicc, bic = _information_criteria(-100.0, 5, 300)
    assert aic == 210.0
    assert aicc == 210.0 + 60 / 294
    assert bic == 5 * math.log(300) + 200.0

    # n = k + 2: the last n at which the correction is finite (denominator 1).
    assert _information_criteria(-100.0, 5, 7) == (
        210.0,
        270.0,
        5 * math.log(7) + 200.0,
    )
    # n = k + 1: the denominator is 0, and AICc is declined, not infinite.
    aic, aicc, _ = _information_criteria(-100.0, 5, 6)
    assert (aic, aicc) == (210.0, None)


# Two models on a 16-site alignment. BIG has 15 free parameters, so its AICc
# is undefined (16 - 15 - 1 = 0): the correction term 2k(k+1)/(n-k-1) grows
# without bound as k approaches n - 1. SMALL has 14, and a finite AICc of
# 232 + 2*14*15/1 = 652.
OVERFIT = {
    "BIG": NS(lnL=-100.0, nfp=15),  # AIC 230
    "SMALL": NS(lnL=-102.0, nfp=14),  # AIC 232
}


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="rank_models ranks a model whose AICc is undefined by its AIC under "
    "criterion AICc, so the most over-parameterised model wins",
)
def test_aicc_ranking_does_not_score_an_undefined_aicc_as_its_aic():
    # Positive control: by AIC, BIG wins by exactly 2.0.
    by_aic = rank_models(OVERFIT, 16, "AIC")
    assert [(m.name, m.aic, m.delta) for m in by_aic] == [
        ("BIG", 230.0, 0.0),
        ("SMALL", 232.0, 2.0),
    ]
    # Positive control: where both AICc are defined, AICc ranks by AICc.
    by_aicc_long = rank_models(OVERFIT, 1000, "AICc")
    assert [m.name for m in by_aicc_long] == ["BIG", "SMALL"]
    assert by_aicc_long[0].aicc == 230.0 + 2 * 15 * 16 / 984

    # The bug: at 16 sites BIG's AICc is None, and the ranking key falls back
    # to its AIC (230), which beats SMALL's real AICc (652) by 422 units. An
    # undefined AICc is the limit of a correction that grows without bound, so
    # it must not rank ahead of a model whose AICc exists.
    by_aicc = rank_models(OVERFIT, 16, "AICc")
    assert by_aicc[0].aicc is None or by_aicc[1].aicc is not None
    assert by_aicc[0].name == "SMALL", [(m.name, m.aicc, m.delta) for m in by_aicc]


# Ten sites, four taxa: JC has 5 free parameters (the branch lengths) and a
# defined AICc; HKY+F (9) and GTR+F+G4 (14) do not (10 - 9 - 1 = 0).
TEN_SITES = {
    "a": "ACGTACGTAC",
    "b": "ACGTACGTTC",
    "c": "ACGAACCTTC",
    "d": "TCGAACCTTG",
}


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="select_substitution_model under AICc names a best model whose AICc "
    "is undefined (real ModelFinder, 10 sites)",
)
def test_real_modelfinder_aicc_winner_has_an_aicc():
    """The real engine: ModelFinder's scores on a 10-site alignment."""
    models = ["JC", "HKY+F", "GTR+F+G4"]
    by_aic = select_model(TEN_SITES, criterion="AIC", models=models)
    rows = {r["model"]: r for r in by_aic["ranking"]}
    # Positive control: JC wins by AIC (75.2 against 79.4 and 81.8, far
    # outside the engine's trailing-digit drift), and its AICc is its AIC
    # plus 2*5*6/(10-5-1) = 15.
    assert by_aic["best_model"] == "JC"
    assert rows["JC"]["n_free_parameters"] == 5
    assert rows["JC"]["aicc"] == pytest.approx(rows["JC"]["aic"] + 15.0, abs=2e-3)
    assert rows["HKY+F"]["aicc"] is None
    assert rows["GTR+F+G4"]["aicc"] is None

    # The bug: under AICc the caller is told HKY+F is best, a model for which
    # AICc does not exist, ranked ahead of JC by HKY+F's AIC; and the
    # criteria_disagree advisory then reports a disagreement that is an
    # artefact of that fallback.
    by_aicc = select_model(TEN_SITES, criterion="AICc", models=models)
    best = {r["model"]: r for r in by_aicc["ranking"]}[by_aicc["best_model"]]
    assert best["aicc"] is not None, by_aicc["ranking"]


# --------------------------------------------------------------------------
# The 2.0 line for "indistinguishable": float accumulation
# --------------------------------------------------------------------------

# JC+I adds one parameter and gains no likelihood, so its AIC is the best
# model's plus exactly 2: on the "within 2.0" line. 2k - 2lnL is computed in
# floating point, and at this lnL (IQ-TREE reports 4 decimals) the difference
# of the two AICs comes out as 2.0000000000002274.
NESTED = {
    "JC": NS(lnL=-1018.1525, nfp=5),
    "K2P": NS(lnL=-1017.6525, nfp=6),  # AIC +1.0
    "JC+I": NS(lnL=-1018.1525, nfp=6),  # AIC +2.0
    "JC+G4": NS(lnL=-1018.9025, nfp=6),  # AIC +3.5
}


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="a model exactly 2.0 AIC units behind is left out of "
    "indistinguishable_from_best: the delta accumulates to 2.0000000000002",
)
def test_a_delta_of_exactly_two_is_indistinguishable(monkeypatch):
    monkeypatch.setattr(inference, "model_finder_stats", lambda aln, seed: NESTED)
    seqs = {t: "ACGTACGTAC" for t in "abcd"}
    out = select_model(seqs, criterion="AIC", top_n=4)

    # Positive controls: the ranking the caller reads, and the clear cases on
    # either side of the line.
    assert [(r["model"], r["delta"]) for r in out["ranking"]] == [
        ("JC", 0.0),
        ("K2P", 1.0),
        ("JC+I", 2.0),
        ("JC+G4", 3.5),
    ]
    assert "K2P" in out["indistinguishable_from_best"]
    assert "JC+G4" not in out["indistinguishable_from_best"]

    # The bug: the reply prints JC+I's delta as 2.0, the documented line is
    # "within 2.0", and the model is not listed, so model_choice_is_close
    # names one tie where there are two.
    assert out["indistinguishable_from_best"] == ["K2P", "JC+I"]
    assert model_choice_is_close(out)["models"] == ["K2P", "JC+I"]


# --------------------------------------------------------------------------
# Support values: exact division at 1000 replicates, and how they are printed
# --------------------------------------------------------------------------

ML5 = "((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1,E:0.1);"
OTHER5 = "((A,B),(C,E),D);"  # keeps C|D|E, replaces C|D with C|E
SEQS5 = {t: "ACGTACGTAC" for t in "ABCDE"}


def _bootstrap_1000(monkeypatch, n_ml: int) -> BootstrapResult:
    engine = _ScriptedEngine([ML5] * n_ml + [OTHER5] * (1000 - n_ml))
    monkeypatch.setattr(bootstrap, "piqtree", lambda: engine)
    result = bootstrap_support(SEQS5, make_tree(ML5), "JC", replicates=1000)
    assert len(engine.calls) == 1000
    return result


def test_support_at_1000_replicates_is_judged_exactly_at_the_line(monkeypatch):
    """700 of 1000 is supported, 699 of 1000 is not: the division is exact
    enough that the inclusive line holds at the maximum replicate count."""
    at_line = _bootstrap_1000(monkeypatch, 700)
    assert at_line.clades == [
        CladeSupport(["C", "D", "E"], 1.0, True),
        CladeSupport(["C", "D"], 0.7, True),
    ]
    assert (at_line.n_supported, at_line.n_strongly_supported) == (2, 1)
    assert at_line.as_dict()["fraction_resolved"] == 1.0
    assert at_line.as_dict()["mean_support"] == 0.85

    below = _bootstrap_1000(monkeypatch, 699)
    assert below.clades[1] == CladeSupport(["C", "D"], 0.699, True)
    assert (below.n_supported, below.n_strongly_supported) == (1, 1)
    assert below.as_dict()["clades"][1]["support"] == 0.699
    assert below.as_dict()["min_support"] == 0.699
    # (1.0 + 0.699) / 2 = 0.8495, which is stored just below the half, so it
    # rounds down; not a line anything is judged against.
    assert below.as_dict()["mean_support"] == 0.849
    # 301 replicates of C|E are not a conflicting clade (< 0.70).
    assert below.conflicting_clades == []


def _labels(newick: str) -> list[str]:
    """Internal-node labels, in the order the string writes them."""
    return re.findall(r"\)([^:,();]+):", newick)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="newick_with_support prints support 0.699 as '0.70', the supported "
    "line, for a clade every other output calls unsupported",
)
def test_newick_label_never_rounds_an_unsupported_clade_up_to_the_line(
    monkeypatch,
):
    """`infer_tree` labels nodes with `_annotate(tree, by_clade, tips)`, where
    `by_clade` maps each clade name to its unrounded support."""
    at_line = _bootstrap_1000(monkeypatch, 700)
    by_clade = {c.as_dict()["clade"]: c.support for c in at_line.clades}
    # Positive control: the clade at exactly 0.70 is labelled 0.70.
    assert _annotate(make_tree(ML5), by_clade, set("ABCDE")) == (
        "((A:0.1,B:0.1)1.00:0.1,(C:0.1,D:0.1)0.70:0.1,E:0.1);"
    )

    below = _bootstrap_1000(monkeypatch, 699)
    by_clade = {c.as_dict()["clade"]: c.support for c in below.clades}
    newick = _annotate(make_tree(ML5), by_clade, set("ABCDE"))
    whole, cd = _labels(newick)
    assert whole == "1.00"
    # The same clade is below the line in `support.clades` (0.699), counted
    # unsupported, and collapsed in `newick_supported`. Its label must not
    # read as the line itself.
    assert float(cd) < WEAK_SUPPORT, newick


def test_ufboot_labels_are_read_on_the_same_scale_as_the_line():
    """IQ-TREE writes UFBoot2 support as 0-100; 95 must become exactly 0.95,
    the supported line, and 94 must fall below it."""
    tree = make_tree("((A:0.1,B:0.1)95:0.1,(C:0.1,D:0.1)94:0.1,E:0.1);")
    support = support_by_split(tree, set("ABCDE"), 1000)
    assert support == {frozenset("CDE"): 0.95, frozenset("CD"): 0.94}
    clades = [CladeSupport(sorted(s), v, True) for s, v in support.items()]
    result = _summarise(clades, [], 1000, 1, UFBOOT, UFBOOT_SUPPORT, UFBOOT_SUPPORT)
    assert (result.n_supported, result.n_strongly_supported) == (1, 1)
    assert result.as_dict()["fraction_resolved"] == 0.5


# --------------------------------------------------------------------------
# Printed percentages beside a threshold
# --------------------------------------------------------------------------


def _resolved(n_supported: int, n_clades: int) -> BootstrapResult:
    return BootstrapResult(
        replicates=100,
        clades=[],
        conflicting_clades=[],
        n_ml_clades=n_clades,
        n_supported=n_supported,
        n_strongly_supported=0,
        mean_support=0.5,
        min_support=0.1,
        seed=1,
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="poorly_resolved prints 16/23 (0.696) as 'Only 70% of clades clear "
    "0.70 support', rounding up to the line it says was missed",
)
def test_poorly_resolved_never_prints_the_line_it_fired_below():
    # Positive controls: 17 of 23 (0.739) clears 0.7, and 11 of 22 prints 50%.
    assert poorly_resolved(_resolved(17, 23)) is None
    assert poorly_resolved(_resolved(11, 22)) == {
        "code": "poorly_resolved",
        "message": (
            "Only 50% of clades clear 0.70 support. Treat this as a partially "
            "resolved tree; collapsing the unsupported nodes to a polytomy is "
            "the honest representation."
        ),
        "fraction_resolved": 0.5,
    }

    # 23 clades is a 26-taxon tree. 16 of them supported is 0.6957: below the
    # line, so the advisory fires, and the field says 0.696.
    warning = poorly_resolved(_resolved(16, 23))
    assert warning is not None
    assert warning["fraction_resolved"] == 0.696
    shown = float(re.match(r"Only (\d+(?:\.\d+)?)%", warning["message"]).group(1))
    assert shown < 70, warning["message"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="summarise rounds fraction_gaps to 4 places before gappy_alignment "
    "compares it with 0.5, so 49.996% gaps fires the >=50% advisory",
)
def test_gappy_threshold_is_compared_before_rounding():
    def rows(gaps_per_row: int) -> dict[str, str]:
        return {
            t: base * (25_000 - gaps_per_row) + "-" * gaps_per_row
            for t, base in zip("abcd", "ACGT")
        }

    # Positive controls: exactly half gaps fires, at 0.5.
    half = summarise(rows(12_500))
    assert half.fraction_gaps == 0.5
    assert gappy_alignment(half)["fraction_gaps"] == 0.5
    # 49,992 of 100,000 (0.49992) rounds to 0.4999 and does not fire.
    assert gappy_alignment(summarise(rows(12_498))) is None

    # The bug: 49,996 of 100,000 is 0.49996, below the line, but it is
    # rounded to 0.5 first and then compared, so the advisory fires and tells
    # the caller "50% of the alignment is gaps".
    stats = summarise(rows(12_499))
    assert 4 * 12_499 / 100_000 < 0.5
    assert gappy_alignment(stats) is None, stats.fraction_gaps


# --------------------------------------------------------------------------
# State counting: T and U are one nucleotide
# --------------------------------------------------------------------------

# Two rows in DNA spelling and two in RNA spelling of the SAME sequence.
# cogent3 coerces U to T on the way in, so the engine receives four identical
# sequences.
S40 = "ACGTTGCATTAGCTAGCTTAGGCTATCGATCGTTAGCATG"
T_AND_U = {"a": S40, "b": S40, "c": S40.replace("T", "U"), "d": S40.replace("T", "U")}


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="parsimony_informative counts T and U as two states, so an "
    "alignment of identical sequences reports 13 informative sites",
)
def test_parsimony_informative_counts_t_and_u_as_one_state():
    # Positive control: two real states, twice each, in every column.
    assert parsimony_informative({"a": "TA", "b": "TA", "c": "AT", "d": "AT"}) == 2
    assert parsimony_informative({"a": "T", "b": "t", "c": "T", "d": "T"}) == 0

    # The bug: T,T,U,U is one state four times, as cogent3 itself holds it.
    from phylokit_mcp.alignment import to_cogent3

    held = to_cogent3(T_AND_U)
    assert {str(held.get_seq(n)) for n in held.names} == {S40}
    assert parsimony_informative(T_AND_U) == 0
    assert summarise(T_AND_U).n_parsimony_informative == 0


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="duplicate_groups compares spellings, so a DNA row and its RNA "
    "spelling are not reported as duplicate sequences",
)
def test_duplicate_groups_reads_u_as_t():
    # Positive control: case is folded already.
    assert duplicate_groups({"a": "ACGT", "b": "acgt", "c": "ACGA"}) == [["a", "b"]]
    # The bug: two groups where cogent3 (and the engine) holds one.
    assert duplicate_groups(T_AND_U) == [["a", "b", "c", "d"]]


@pytest.mark.xfail(
    strict=True,
    raises=ParseIqTreeError,
    reason="infer_tree on a DNA/RNA-spelled alignment of identical sequences "
    "passes the signal check and crashes in IQ-TREE ('likelihood not found')",
)
def test_infer_tree_refuses_identical_sequences_spelled_with_t_and_u():
    """The real engine. The no-signal refusal exists so that a signal-free
    alignment never reaches IQ-TREE, which can only fail on it with a
    parsing error that reads as a server crash."""
    fasta_t = "".join(f">{n}\n{S40}\n" for n in "abcd")
    # Positive control: spelled with T throughout, the same data is refused
    # with the reason, before the engine is called.
    with pytest.raises(AlignmentError, match="All 4 sequences are identical"):
        infer_tree(fasta_t, model="JC", replicates=20)
    with pytest.raises(AlignmentError, match="no phylogenetic signal"):
        require_phylogenetic_signal({n: S40 for n in "abcd"})

    fasta_tu = "".join(f">{n}\n{s}\n" for n, s in T_AND_U.items())
    with pytest.raises(AlignmentError, match="All 4 sequences are identical"):
        infer_tree(fasta_tu, model="JC", replicates=20)


# --------------------------------------------------------------------------
# Positions: the 11-column window at both edges
# --------------------------------------------------------------------------


def test_position_window_is_clipped_exactly_at_both_edges():
    """1-based columns; the window is the column +-5, inclusive, clipped."""
    aligned = {"a": "AC-GTACGTACGTA", "b": "ACGG-ACGTACGTA"}
    first = map_column(aligned, "a", 1, None)
    assert first["column"] == 1
    assert first["window"]["columns"] == [1, 6]
    assert first["window"]["rows"] == {"a": "AC-GTA", "b": "ACGG-A"}

    last = map_column(aligned, None, None, 14)
    assert last["window"]["columns"] == [9, 14]
    assert last["rows"]["a"] == {"position": 13, "residue": "A"}
    assert last["rows"]["b"] == {"position": 13, "residue": "A"}

    mid = map_column(aligned, "a", 3, None)  # a's 3rd residue: column 4
    assert mid["column"] == 4
    assert mid["window"]["columns"] == [1, 9]
    assert mid["rows"]["b"] == {"position": 4, "residue": "G"}
    gap = map_column(aligned, None, None, 3)
    assert gap["rows"]["a"] == {"position": None, "residue": "-", "between": [2, 3]}

    # Negative control beside it: one past the last column is refused.
    with pytest.raises(AlignmentError, match="column must be 1-14"):
        map_column(aligned, None, None, 15)
