"""`newick._raw_tip_labels`: the tip labels as written, read the way
`make_tree` reads them.

`parse_newick` builds the tree with `make_tree`, which keeps an unquoted `_`
as written, and checks the tips with `_raw_tip_labels`, which until this file
called cogent3's parser with its own default, `underscore_unmunge=True`, and
read every unquoted `_` as a space. So the check saw different names from the
tree it was checking: `(a_b,'a b',c,d);`, two different tips in the tree,
was refused as naming `'a b'` twice, and a real repeat of `a_b` was refused
under the name `'a b'`, which the caller never wrote. Found while checking
whether three surviving mutants of this function (#51) were equivalent.
"""

from __future__ import annotations

import pytest
from cogent3 import make_tree

from phylokit_mcp.newick import TreeInputError, _raw_tip_labels, parse_newick

REPEATED = (
    "A tree cannot hold one taxon at two places; the parser would otherwise "
    "rename the repeat (e.g. 'a' -> 'a.2') and the result would describe a "
    "taxon that is not in your data."
)


@pytest.mark.parametrize(
    ("text", "labels"),
    [
        ("(a_b,'a b',c,d);", ["a_b", "a b", "c", "d"]),
        ("('x_y',z_w,c,d);", ["x_y", "z_w", "c", "d"]),
        ("((Homo_sapiens,Pan_troglodytes),(c,d),e);", None),
    ],
)
def test_labels_are_read_as_make_tree_reads_them(text, labels):
    tips = make_tree(text).get_tip_names()
    assert _raw_tip_labels(text) == tips
    if labels is not None:
        assert tips == labels


def test_a_tip_with_an_underscore_and_one_with_a_space_are_different_tips():
    tree = parse_newick("((a_b,'a b'),(c,d),e);", "newick_a")
    assert tree.get_tip_names() == ["a_b", "a b", "c", "d", "e"]


def test_a_repeated_tip_is_refused_under_the_name_the_caller_wrote():
    # Positive control: the same shape, every tip once.
    assert parse_newick("((a_b,x),(c,d),e);").get_tip_names() == [
        "a_b",
        "x",
        "c",
        "d",
        "e",
    ]
    with pytest.raises(TreeInputError) as exc:
        parse_newick("((a_b,a_b),(c,d),e);", "newick_b")
    assert str(exc.value) == (
        f"newick_b names the same tip more than once: ['a_b']. {REPEATED}"
    )
