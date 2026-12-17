"""`parse_newick`'s invariants, checked over a fixed table of generated trees.

hypothesis is not a locked dev dependency (CI adds it for
`test_fuzz_properties.py` alone), so these properties are table-driven: a
seeded generator writes the same trees on every run, and each tree is one
parametrised case, named by its text.

The generator draws tips and internal labels from pools that hold the names
cogent3 treats specially: `edge` and `edge.N`, which its builder gives unnamed
nodes; `root`, which `make_tree` gives an unlabelled root; `c.2`, the shape of
its renamed repeats; an internal label equal to a tip; numeric supports and
`name/support` labels. Lengths are optional per edge.

Invariants:
- every tip keeps the label it was written with, and no two nodes below the
  root share a name;
- where cogent3's own `make_tree` renames no tip, the tree is the one it
  builds; where it does, only names differ: lengths and supports are its own;
- surrounding whitespace and a repeated ';' change nothing, and any other text
  after the tree is refused under the argument's label;
- every prefix of a valid tree is a tree or a TreeInputError, never another
  exception;
- written back with its lengths and read again, a tree has the same tips and
  clades; and `compare_trees` finds it identical to itself.
"""

from __future__ import annotations

import random

import pytest
from cogent3 import make_tree

from phylokit_mcp import server
from phylokit_mcp.newick import TreeInputError, parse_newick
from phylokit_mcp.splits import canonical_splits

TIPS = ["a", "b", "c", "d", "e", "f", "g"]
TIPS += ["edge", "edge.0", "edge.1", "root", "c.2", "a_b", "é", "7", "x.2.2"]
INTERNAL = [None, None, None, "0.95", "100", "x/0.5", "c", "edge", "edge.0", "n1"]
LENGTHS = [None, None, "0.1", "1", "2.5e-3", "0"]


def _generated(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)

    def length() -> str:
        value = rng.choice(LENGTHS)
        return "" if value is None else f":{value}"

    trees = []
    for _ in range(n):
        nodes = [t + length() for t in rng.sample(TIPS, rng.randint(1, 9))]
        while len(nodes) > 3:
            k = rng.randint(2, min(3, len(nodes) - 1))
            group = [
                nodes.pop(i) for i in sorted(rng.sample(range(len(nodes)), k))[::-1]
            ]
            label = rng.choice(INTERNAL) or ""
            nodes.append("(" + ",".join(group) + ")" + label + length())
        trees.append("(" + ",".join(nodes) + ");")
    return trees


TREES = _generated(20261215, 120)


def _written_tips(text: str) -> list[str]:
    """The tip labels in `text`, left to right, read without cogent3: in these
    trees a tip is the token after '(' or ',' and before ':', ',' or ')'."""
    tips, token, after_open = [], "", True
    for ch in text:
        if ch in "(),:;":
            if after_open and token:
                tips.append(token)
            token, after_open = "", ch in "(,"
        else:
            token += ch
    return tips


def _structure(tree) -> list[tuple]:
    return [(n.length, n.support, len(n.children)) for n in tree.preorder()]


def test_the_table_reaches_the_cases_it_was_built_for():
    # A control on the generator: the table holds trees where make_tree
    # renames a tip, and trees where it does not.
    renamed = [t for t in TREES if make_tree(t).get_tip_names() != _written_tips(t)]
    assert 10 <= len(renamed) <= len(TREES) - 10
    assert any(len(_written_tips(t)) >= 4 for t in renamed)


@pytest.mark.parametrize("text", TREES)
def test_every_tip_keeps_its_label_and_no_two_nodes_share_a_name(text):
    tree = parse_newick(text)
    assert tree.get_tip_names() == _written_tips(text)
    below_root = [n.name for n in tree.preorder()][1:]
    assert len(set(below_root)) == len(below_root), below_root


@pytest.mark.parametrize("text", TREES)
def test_only_names_differ_from_make_tree_and_only_where_it_renames_a_tip(text):
    built, tree = make_tree(text), parse_newick(text)
    assert _structure(tree) == _structure(built)
    assert tree.name == built.name
    if built.get_tip_names() == _written_tips(text):
        assert tree.get_newick(with_node_names=True, with_distances=True) == (
            built.get_newick(with_node_names=True, with_distances=True)
        )


@pytest.mark.parametrize("text", TREES)
def test_whitespace_and_a_repeated_terminator_change_nothing(text):
    want = parse_newick(text).get_newick(with_node_names=True, with_distances=True)
    for variant in (f" \n\t{text}\n ", f"{text};", f"{text}\n;\n", text[:-1]):
        got = parse_newick(variant).get_newick(
            with_node_names=True, with_distances=True
        )
        assert got == want, variant


@pytest.mark.parametrize("text", TREES)
def test_anything_else_after_the_tree_is_refused_under_the_label(text):
    for tail in (TREES[0], "x", "[c]", "'q", "(", ")"):
        with pytest.raises(TreeInputError) as exc:
            parse_newick(f"{text}\n{tail}", "newick_b")
        assert str(exc.value).startswith("newick_b holds text after the ';'"), tail


@pytest.mark.parametrize("text", TREES)
def test_every_prefix_is_a_tree_or_a_refusal(text):
    accepted = 0
    for end in range(len(text) + 1):
        try:
            parse_newick(text[:end])
        except TreeInputError:
            continue
        accepted += 1
    # Positive control: at least the whole tree, and the tree without its
    # ';', are accepted.
    assert accepted >= 2


@pytest.mark.parametrize("text", TREES)
def test_written_back_and_read_again_a_tree_has_the_same_tips_and_clades(text):
    tree = parse_newick(text)
    again = parse_newick(tree.get_newick(with_distances=True), "true_newick")
    tips = tree.get_tip_names()
    assert again.get_tip_names() == tips
    assert canonical_splits(again, tips) == canonical_splits(tree, tips)


@pytest.mark.parametrize("text", [t for t in TREES if len(_written_tips(t)) >= 4])
def test_compare_trees_finds_a_tree_identical_to_itself(text):
    res = server.compare_trees(newick_a=text, newick_b=text)
    assert res["shared_taxa"] == len(_written_tips(text))
    assert res["warnings"] == []
    assert res["robinson_foulds"] == 0
    assert res["identical_topology"] is True
