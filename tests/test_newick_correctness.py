"""Three ways `parse_newick` let a Newick string through as a different tree, or
refused it without naming the argument, each pinned beside the valid input.

1. Text after the tree. cogent3's parser stops at the first top-level ';' and
   never reads the rest, so `(a,b,c);(a,a);` was accepted as `(a,b,c);`. Two
   trees pasted into `newick_a` were compared as the first alone, the second
   dropped unread, and the repeated `a` in it was never refused.
2. A tip renamed by the parser. cogent3 gives every node a unique name in the
   order it builds them, children first, and reserves `edge` for unnamed
   nodes. So a tip whose label an internal node took first (`((a,b)c,(c,d),e);`)
   or a tip named `edge` came back as `c.2` or `edge.0`: `compare_trees`
   reported a taxon the caller never wrote and `simulate_alignment` returned a
   sequence named after it. The repeat check read the labels as written, so it
   saw nothing wrong.
3. A malformed support value (`(a,b)x/y`) left the parser as a bare ValueError,
   not a TreeInputError, so the refusal did not say which argument held it.
"""

from __future__ import annotations

import pytest
from cogent3 import make_tree

from phylokit_mcp import server
from phylokit_mcp.newick import TreeInputError, parse_newick

AFTER = (
    "holds text after the ';' that ends its tree. Give one tree; the parser "
    "stops at that ';' and would otherwise ignore the rest unread."
)


def _refusal(text: str, *label: str) -> TreeInputError:
    with pytest.raises(TreeInputError) as exc:
        parse_newick(text, *label)
    return exc.value


def _node_names(tree) -> list[str]:
    return [n.name for n in tree.preorder()]


# ------------------------------------------------------ 1. text after the tree


@pytest.mark.parametrize(
    "text",
    [
        "(a,b,c);(a,a);",
        "((a,b),(c,d),e);((a,c),(b,d),e);",
        "((a,b),(c,d),e);\n((a,c),(b,d),e);\n",
        "(a,b,c);x",
        "(a,b,c);(",
        "(a,b,c);[a comment after the tree]",
        "(a,b,c);'an unclosed quote",
        "(a,b,c);;x",
    ],
)
def test_text_after_the_trees_closing_semicolon_is_refused(text):
    assert str(_refusal(text, "newick_a")) == f"newick_a {AFTER}"


@pytest.mark.parametrize(
    ("text", "tips"),
    [
        # Positive controls: whitespace, a newline and a repeated ';' after
        # the tree hold nothing, and a ';' inside a quoted label or a comment
        # is not the tree's end.
        ("(a,b,c);", ["a", "b", "c"]),
        ("(a,b,c)", ["a", "b", "c"]),
        ("(a,b,c);\n\n", ["a", "b", "c"]),
        ("(a,b,c);;", ["a", "b", "c"]),
        ("(a,b,c); \n ;", ["a", "b", "c"]),
        ("(a,'x;y',c);", ["a", "x;y", "c"]),
        ("(a[;],b,c);", ["a", "b", "c"]),
        ("(a,b,c)[&R];", ["a", "b", "c"]),
    ],
)
def test_a_single_tree_with_nothing_after_it_is_accepted(text, tips):
    assert parse_newick(text).get_tip_names() == tips


def test_compare_trees_refuses_two_trees_in_one_argument():
    one = "((a,b),(c,d),e);"
    two = "((a,b),(c,d),e);((a,c),(b,d),e);"
    with pytest.raises(TreeInputError) as exc:
        server.compare_trees(newick_a=two, newick_b=one)
    assert str(exc.value) == f"newick_a {AFTER}"
    # Positive control: the first tree alone is accepted and compared.
    res = server.compare_trees(newick_a=one, newick_b=one)
    assert res["robinson_foulds"] == 0
    assert res["warnings"] == []


# ------------------------------------------------- 2. a tip keeps its label


@pytest.mark.parametrize(
    ("text", "tips"),
    [
        # An internal node labelled with a tip's name, built before that tip.
        ("((a,b)c,(c,d),e);", ["a", "b", "c", "d", "e"]),
        ("(((a,b)e,(c,d)),e,f);", ["a", "b", "c", "d", "e", "f"]),
        ("((a,b)'c':1,(c,d),e);", ["a", "b", "c", "d", "e"]),
        ("((a,b)c/0.9,(c,d),e);", ["a", "b", "c", "d", "e"]),
        # The names cogent3 reserves for unnamed internal nodes.
        ("((edge,b),(c,d),e);", ["edge", "b", "c", "d", "e"]),
        ("((a,b),(edge.0,d),e);", ["a", "b", "edge.0", "d", "e"]),
        ("((a,b),(c,d)edge.0,edge.0.2);", ["a", "b", "c", "d", "edge.0.2"]),
        # Positive controls: an internal label after the tip it repeats, and
        # one that repeats no tip, were never a problem.
        ("((c,d),(a,b)c,e);", ["c", "d", "a", "b", "e"]),
        ("((a,b)x,(c,d)x,e);", ["a", "b", "c", "d", "e"]),
    ],
)
def test_every_tip_keeps_the_label_it_was_written_with(text, tips):
    tree = parse_newick(text)
    assert tree.get_tip_names() == tips
    names = _node_names(tree)
    assert len(set(names)) == len(names), names


def test_an_internal_label_after_its_tip_leaves_the_tree_as_make_tree_builds_it():
    # Positive control: where cogent3 renames no tip, the tree is the one
    # make_tree builds, internal names and supports included.
    for text in ("((c,d),(a,b)c,e);", "((a,b)x/0.5:1,(c,d)x,e)r;", "((a,b),(c,d),e);"):
        built = make_tree(text)
        tree = parse_newick(text)
        assert _node_names(tree) == _node_names(built)
        assert tree.get_newick(with_node_names=True, with_distances=True) == (
            built.get_newick(with_node_names=True, with_distances=True)
        )
        assert [n.support for n in tree.preorder()] == [
            n.support for n in built.preorder()
        ]


def test_the_supports_and_lengths_of_a_renamed_tree_are_kept():
    tree = parse_newick("((a:1,b:2)c/0.9:3,(c:4,d:5)0.5:6,e:7);")
    assert tree.get_newick(with_distances=True) == (
        "((a:1.0,b:2.0):3.0,(c:4.0,d:5.0):6.0,e:7.0);"
    )
    assert [n.support for n in tree.preorder() if n.children] == [None, 0.9, 0.5]
    assert tree.name == "root"
    # A label on the root is its name, as make_tree reads it.
    labelled = parse_newick("((a,b)c,(c,d),e)r;")
    assert labelled.get_tip_names() == ["a", "b", "c", "d", "e"]
    assert labelled.name == make_tree("((a,b)c,(c,d),e)r;").name == "r"


def test_compare_trees_compares_a_tip_an_internal_label_named_first():
    labelled = "((a,b)c,(c,d),e);"
    plain = "((a,b),(c,d),e);"
    res = server.compare_trees(newick_a=labelled, newick_b=plain)
    assert res["shared_taxa"] == 5
    assert res["warnings"] == []
    assert res["identical_topology"] is True
    # Positive control: a real difference in topology is still one.
    res = server.compare_trees(newick_a=labelled, newick_b="((a,c),(b,d),e);")
    assert res["shared_taxa"] == 5
    assert res["robinson_foulds"] == 4


def test_simulate_alignment_names_each_sequence_as_the_tree_names_its_tip():
    res = server.simulate_alignment(
        "((a:1,b:1)c:1,(c:1,edge:1):1,e:1);", length=10, seed=1
    )
    names = [ln[1:] for ln in res["fasta"].splitlines() if ln.startswith(">")]
    assert names == ["a", "b", "c", "edge", "e"]
    # Read back with parse_newick: cogent3's own make_tree would rename `edge`.
    assert parse_newick(res["true_newick"]).get_tip_names() == names


# ------------------------------------------ 3. a malformed support value


def test_a_malformed_support_value_is_refused_under_the_argument_label():
    exc = _refusal("((a,b)x/y,c,d);", "newick_b")
    assert str(exc) == (
        "newick_b is not valid Newick: Support value at node: 'x' should be "
        "int or float not 'y'."
    )
    assert type(exc.__cause__) is ValueError
    assert str(_refusal("((a,b)x/1/2,c,d);")) == (
        "newick is not valid Newick: Support value at node: 'x' should be "
        "int or float not '1/2'."
    )
    # Positive control: a name and a numeric support are a labelled clade.
    tree = parse_newick("((a,b)x/0.9,c,d);", "newick_b")
    assert tree.get_tip_names() == ["a", "b", "c", "d"]
    assert [n.support for n in tree.preorder() if n.children] == [None, 0.9]
