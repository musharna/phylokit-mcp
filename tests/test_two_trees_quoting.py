"""`server._two_trees`: a `;` inside a quoted label or a comment is not the end
of a tree.

`_two_trees` used to split the file on every `;`. The Newick parser does not:
a quoted label (`'a;b'`) and a bracketed comment (`[x;y]`) may hold one. So a
tree `compare_trees` accepted as `newick_a` was refused when the same text came
from `trees_path`, as "found 3" for a file holding two trees.
"""

from __future__ import annotations

import pytest

from phylokit_mcp import server
from phylokit_mcp.newick import parse_newick
from phylokit_mcp.server import _two_trees, compare_trees

QUOTED = "(('a;b',c),(d,e));"
COMMENTED = "((a,c)[x;y],(d,e));"
DOUBLE_QUOTED = '(("a;b",c),(d,e));'
ESCAPED_QUOTE = "(('a'';b',c),(d,e));"
PLAIN = "((a,d),(c,e));"


@pytest.mark.parametrize(
    "tree", [QUOTED, COMMENTED, DOUBLE_QUOTED, ESCAPED_QUOTE], ids=repr
)
def test_a_semicolon_inside_a_label_or_comment_does_not_split_the_tree(tree, tmp_path):
    # The tree is one the parser reads as one tree, with the `;` inside it.
    parse_newick(tree)
    assert _two_trees(f"{tree}\n{PLAIN}\n") == (tree, PLAIN)
    assert _two_trees(f"{PLAIN}{tree}") == (PLAIN, tree)
    # End to end, the path gives the answer the inline text gives. The other
    # tree swaps `c` and `d`, under the same labels.
    other = tree.replace("c", "\0").replace("d", "c").replace("\0", "d")
    assert other != tree
    path = tmp_path / "trees.nwk"
    path.write_text(f"{tree}\n{other}\n")
    by_path = compare_trees(trees_path=str(path))
    assert by_path == compare_trees(tree, other)
    assert by_path["robinson_foulds"] == 2


def test_a_quote_after_a_comment_with_text_opens_a_label():
    # The comment's text completes a label, so this quote opens one, and the
    # `;` inside it does not end the tree: cogent3 reads it the same way.
    tree = "((a,c)[x]'y;z',(d,e));"
    assert _two_trees(f"{tree}{PLAIN}") == (tree, PLAIN)
    assert _reference_semicolons(tree) == 1


def test_trees_without_quotes_or_comments_split_as_before():
    # Positive control: the plain case, and a last tree with no final `;`.
    assert _two_trees("(a,b,c);\n(a,c,b);\n") == ("(a,b,c);", "(a,c,b);")
    assert _two_trees("(a,b,c);(a,c,b)") == ("(a,b,c);", "(a,c,b);")
    # A quote character inside a comment opens no label: the `;` after the
    # comment still ends the tree.
    assert _two_trees("((a,c)[it's],(d,e));" + PLAIN) == (
        "((a,c)[it's],(d,e));",
        PLAIN,
    )


@pytest.mark.parametrize(
    "tree",
    [
        # A quote after the start of an unquoted label is part of it, so the
        # `;` after `a'b` still ends the tree, as it did before the fix.
        "((a'b,c),(d,e));",
        '((a"b,c),(d,e));',
        # An empty comment leaves an empty label open, so a quote right after
        # `[]` is part of it.
        "((a,c)[]'y,(d,e));",
    ],
    ids=repr,
)
def test_a_quote_that_starts_no_label_opens_nothing(tree):
    assert _two_trees(f"{tree}{PLAIN}") == (tree, PLAIN)


def _reference_semicolons(text: str) -> int | None:
    """How many `;` cogent3's own tokeniser reads as syntax; None if it refuses
    the text for ending inside a quoted label or a comment."""
    from cogent3.parse.newick import TreeParseError, _Tokeniser

    tok = _Tokeniser(text, underscore_unmunge=False)
    count = 0
    try:
        for value in tok.tokens():
            # A label is yielded with `tok.token` cleared; syntax keeps it set.
            if value == ";" and tok.token == ";":
                count += 1
    except TreeParseError:
        return None
    return count


def _ours(text: str) -> int | None:
    try:
        return len(list(server._split_trees(text))) - 1
    except ValueError:
        return None


ALPHABET = ["a", "b", " ", "\t", "'", '"', "''", "[", "]", ";", ",", "(", ")", ":", "1"]


def test_semicolons_are_counted_as_cogent3_counts_them():
    """Differential, table-generated (hypothesis is not a locked dependency):
    every text over Newick's quoting and comment characters, up to length 4,
    and 3000 seeded random ones up to length 24. A newline is left out:
    cogent3 refuses one inside a quoted label, and the parser that reads the
    split tree refuses it there too."""
    import itertools
    import random

    singles = [c for c in ALPHABET if len(c) == 1]
    texts = [
        "".join(p) for n in range(1, 5) for p in itertools.product(singles, repeat=n)
    ]
    rng = random.Random(20261215)
    texts += [
        "".join(rng.choice(ALPHABET) for _ in range(rng.randint(1, 24)))
        for _ in range(3000)
    ]
    disagree = [t for t in texts if _ours(t) != _reference_semicolons(t)]
    assert disagree == []
    # Positive control: the generated texts include both outcomes.
    assert any(_ours(t) is None for t in texts)
    assert any((_ours(t) or 0) >= 2 for t in texts)


def test_three_trees_are_still_three_when_one_quotes_a_semicolon():
    with pytest.raises(ValueError) as exc:
        _two_trees(f"{QUOTED}{PLAIN}{PLAIN}")
    assert str(exc.value) == (
        "trees_path must hold exactly two Newick trees (each ending in ';'), "
        "tree A then tree B; found 3."
    )


@pytest.mark.parametrize(
    ("text", "what"),
    [
        (f"(('a;b,c),(d,e));{PLAIN}", "a quoted label"),
        (f"((a,c)[x;y,(d,e));{PLAIN}", "a [comment]"),
    ],
)
def test_text_that_ends_inside_a_label_or_comment_is_refused_by_name(text, what):
    with pytest.raises(ValueError) as exc:
        _two_trees(text)
    assert str(exc.value) == (
        f"trees_path ends inside {what}: a quote or bracket opened in the "
        "file is never closed, so where each tree ends cannot be read."
    )
