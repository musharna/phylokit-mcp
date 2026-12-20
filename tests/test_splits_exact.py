"""Each function in `phylokit_mcp.splits`, compared against exact values.

Written for the whole-module mutation sweep of `splits` (#51). Before it, 9
of the module's 92 mutants survived: 2 in `canonical_splits` (both
equivalent) and 7 in `splits_to_newick`, whose tests compared the tree it
writes by topology, so the text the server hands back as `newick_supported`,
for a caller to copy as is, went unobserved. Most of the rest were killed
only through a caller (`compare_trees`, `infer_tree`). These tests kill each
function's mutants beside the function, so a change to a caller's tests
cannot leave them unwatched.
"""

from __future__ import annotations

import pytest
from cogent3 import make_tree

from phylokit_mcp.splits import (
    canonical_splits,
    format_split,
    normalised_robinson_foulds,
    splits_to_newick,
)


def _splits(newick: str) -> set[frozenset[str]]:
    tree = make_tree(newick)
    return canonical_splits(tree, tree.get_tip_names())


# --- canonical_splits -------------------------------------------------------


@pytest.mark.parametrize(
    ("newick", "expected"),
    [
        # Four taxa is the first count with an internal edge. Each tree is the
        # same quartet written another way, or a different quartet, and the
        # split is always the half WITHOUT A, the reference taxon.
        ("((A,B),(C,D));", {frozenset({"C", "D"})}),
        ("(A,B,(C,D));", {frozenset({"C", "D"})}),
        ("(A,(B,(C,D)));", {frozenset({"C", "D"})}),
        ("((C,D),(B,A));", {frozenset({"C", "D"})}),
        ("((A,C),(B,D));", {frozenset({"B", "D"})}),
        ("((A,D),(C,B));", {frozenset({"B", "C"})}),
        # A star on four taxa has no internal edge.
        ("(A,B,C,D);", set()),
    ],
)
def test_four_taxa_give_the_one_split_on_the_side_without_the_reference(
    newick: str, expected: set[frozenset[str]]
):
    assert _splits(newick) == expected


def test_three_taxa_give_no_split_and_four_give_one():
    """The edge of the taxon-count rule, from both sides in one test."""
    assert _splits("(A,B,C);") == set()
    assert _splits("((A,B),(C,D));") == {frozenset({"C", "D"})}


def test_the_reference_is_the_least_name_not_the_first_tip_written():
    # M is the least name; it is written last and sits inside a clade, so
    # every split must be the half that does not contain M.
    assert _splits("(((Z,Y),(X,W)),(V,M));") == {
        frozenset({"W", "X", "Y", "Z"}),
        frozenset({"Y", "Z"}),
        frozenset({"W", "X"}),
    }


def test_every_non_trivial_split_of_a_seven_taxon_tree_exactly():
    # Pairs (size 2), the side of size n - 2 = 5, and nothing of size 1 or
    # n - 1: both ends of the size rule on one tree.
    assert _splits("(((A:1,B:1):1,(C:1,D:1):1):1,(E:1,F:1):1,G:1);") == {
        frozenset({"C", "D"}),
        frozenset({"E", "F"}),
        frozenset({"E", "F", "G"}),
        frozenset({"C", "D", "E", "F", "G"}),
    }
    assert _splits("(A,(B,(C,(D,(E,(F,G))))));") == {
        frozenset({"F", "G"}),
        frozenset({"E", "F", "G"}),
        frozenset({"D", "E", "F", "G"}),
        frozenset({"C", "D", "E", "F", "G"}),
    }


# --- format_split -----------------------------------------------------------


def test_format_split_is_the_sorted_names_joined_by_a_bar():
    assert format_split(frozenset({"gamma", "Alpha", "beta"})) == "Alpha|beta|gamma"
    assert format_split(frozenset({"x"})) == "x"


def test_format_split_quotes_a_name_holding_the_bar_or_the_quote():
    """Two different clades must never share a name. Bare, {"a|b", "c"} and
    {"a", "b|c"} both read `a|b|c`; quoting only a name holding `|`, the tips
    {"'p", "q'"} and the one tip {"p|q"} would both read `'p|q'`. So a name
    holding `|` or `'` is quoted, an inner `'` doubled."""
    # Positive control: names without either character are written as is.
    assert format_split(frozenset({"p", "q_r", "s t"})) == "p|q_r|s t"

    assert format_split(frozenset({"p|q"})) == "'p|q'"
    assert format_split(frozenset({"'p", "q'"})) == "'''p'|'q'''"
    assert format_split(frozenset({"a|b", "c"})) == "'a|b'|c"
    assert format_split(frozenset({"a", "b|c"})) == "a|'b|c'"
    assert (
        len(
            {
                format_split(frozenset(s))
                for s in ({"p|q"}, {"'p", "q'"}, {"p", "q"}, {"'p|q'"})
            }
        )
        == 4
    )


# --- normalised_robinson_foulds ---------------------------------------------


def test_normalised_rf_divides_the_difference_by_both_trees_split_counts():
    ab, abc, de = frozenset("ab"), frozenset("abc"), frozenset("de")
    # Sizes 3 and 1 with one split shared: RF 2 over 3 + 1 splits. The sizes
    # differ so that neither their difference nor the RF stands in for the sum.
    assert normalised_robinson_foulds({ab, abc, de}, {ab}) == 0.5
    assert normalised_robinson_foulds({ab}, {ab, abc, de}) == 0.5
    # No split in common: the maximum, 1.0.
    assert normalised_robinson_foulds({ab, abc}, {de}) == 1.0
    # Identical, and nothing to compare: 0.0 and None are different answers.
    assert normalised_robinson_foulds({ab, de}, {ab, de}) == 0.0
    assert normalised_robinson_foulds(set(), set()) is None


def test_normalised_rf_against_a_tree_with_no_splits_is_one_not_none():
    # One tree resolved, the other a star: the denominator is 1, not 0.
    assert normalised_robinson_foulds({frozenset("cd")}, set()) == 1.0
    assert normalised_robinson_foulds(set(), {frozenset("cd")}) == 1.0


# --- splits_to_newick -------------------------------------------------------


def test_splits_to_newick_writes_one_fixed_text_for_each_split_set():
    """The text, not just the topology: the server returns it to be copied.

    Siblings are written in the order of their names, then loose tips by name,
    whatever the order the splits were given in or their sizes.
    """
    assert splits_to_newick("abcd", set()) == "(a,b,c,d);"
    assert splits_to_newick("abcd", {frozenset("cd")}) == "((c,d),a,b);"
    # A larger sibling whose name sorts after a smaller one.
    assert (
        splits_to_newick("abcdef", {frozenset("def"), frozenset("bc")})
        == "((b,c),(d,e,f),a);"
    )
    # A split nested in another, beside one that is not.
    assert (
        splits_to_newick(
            "abcdefg", {frozenset("bc"), frozenset("ef"), frozenset("bcd")}
        )
        == "(((b,c),d),(e,f),a,g);"
    )
    # Three levels deep, and the result reads back as the same splits.
    nested = {frozenset("ef"), frozenset("def"), frozenset("cdef")}
    text = splits_to_newick("abcdef", nested)
    assert text == "((((e,f),d),c),a,b);"
    assert _splits(text) == nested


def test_splits_to_newick_refuses_two_incompatible_splits_whole():
    # Positive control first: compatible splits of the same sizes are accepted.
    assert (
        splits_to_newick("abcdef", {frozenset("bc"), frozenset("de")})
        == "((b,c),(d,e),a,f);"
    )
    with pytest.raises(ValueError) as overlap:
        splits_to_newick("abcdef", {frozenset("bc"), frozenset("cd")})
    assert str(overlap.value) == (
        "splits b|c and c|d are not compatible: no single tree contains both."
    )
    # The clash need not be between neighbours in size order: b|c|d is checked
    # against d|e across b|c, which sorts between them and clashes with neither.
    with pytest.raises(ValueError) as apart:
        splits_to_newick(
            "abcdefg", {frozenset("bcd"), frozenset("bc"), frozenset("de")}
        )
    assert str(apart.value) == (
        "splits b|c|d and d|e are not compatible: no single tree contains both."
    )
