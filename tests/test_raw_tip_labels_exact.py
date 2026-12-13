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


def test_a_label_make_tree_refuses_is_refused_by_the_scan_too():
    """3 of the function's 13 mutants survived the mutation run (#51), all in
    the call that hands each node on to cogent3's own builder. Two pass it
    no children (4) or no name (5), which skips the builder's split of an
    internal label into a name and a support, so the scan alone accepted a
    label cogent3 refuses. Under `parse_newick`, `make_tree` raises first, so
    only a direct call shows this; the scan is meant to read Newick exactly
    as `make_tree` does, refusals included.

    The third (9, the keyword arguments dropped) is equivalent: cogent3's
    `parse_string` calls the builder with five positional arguments and
    never with a keyword, so there are none to drop. Of the mutants of the
    `underscore_unmunge=False` the fix added, 12 (`None`) is equivalent too:
    cogent3's tokeniser reads the flag only as `if self.underscore_unmunge
    and "_" in text`, where None is false; `True` and the argument dropped
    fail the tests above."""
    good = "((a,b)0.9/1,c,d);"
    assert _raw_tip_labels(good) == make_tree(good).get_tip_names()
    assert _raw_tip_labels(good) == ["a", "b", "c", "d"]

    bad = "((a,b)x/y,c,d);"
    with pytest.raises(ValueError) as built:
        make_tree(bad)
    with pytest.raises(ValueError) as scanned:
        _raw_tip_labels(bad)
    assert type(scanned.value) is type(built.value) is ValueError
    assert (
        str(scanned.value)
        == str(built.value)
        == ("Support value at node: 'x' should be int or float not 'y'.")
    )
