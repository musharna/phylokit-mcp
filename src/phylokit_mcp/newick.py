"""Reading a caller-supplied Newick string -- the tree tools' input boundary.

cogent3 is the parser, and it has behaviours a caller cannot see through the
server. A malformed string raises its TreeParseError, which is not a ValueError,
so the server reported it as `Error executing tool` with the reason dropped. A
repeated tip label is silently renamed (`a`, `a.2`), so two trees that name the
same taxon twice were compared as if they held a taxon called `a.2` -- a
distance over a taxon that does not exist, returned as a normal result. And the
parser stops at the first ';' that closes a tree, so whatever follows it, a
second tree included, is never read.

All of these are the caller's input, so all are refused here, as
TreeInputError, with the parser's own message where it has one. So is text that
ends in ':', which the parser reports as a bare TypeError rather than as its
own error, and an internal label whose support is not a number, which it
reports as a bare ValueError.

The renaming has a second trigger that is not the caller's fault: cogent3 names
nodes children first and reserves `edge` for unnamed ones, so a tip whose label
an internal node took first (`((a,b)c,(c,d),e);`), or a tip named `edge`, would
be renamed too. Those trees are valid, so they are built keeping every tip's
label and renaming the internal node instead.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable, Iterator


class TreeInputError(ValueError):
    """A Newick string the tree tools cannot use, with the reason named."""


def _raw_tip_labels(text: str) -> list[str | None]:
    """Tip labels exactly as written, before cogent3 renames duplicates.

    Uses cogent3's own parser, so what counts as a tip and a label is its
    definition rather than a second one written here; the callback only records
    what it is handed and builds no tree. It parses
    with the option `make_tree` uses, `underscore_unmunge=False`: the parser's
    own default reads an unquoted `_` as a space, so the labels checked would
    not be the tree's (`a_b` and `'a b'` would read as one repeated tip).
    """
    from cogent3.core.tree import PhyloNode
    from cogent3.parse.newick import parse_string

    labels: list[str | None] = []

    def record(children: Any, name: str | None, *_: Any) -> None:
        if children:
            # Raises on a support that is no number, as building the node does.
            PhyloNode.parse_token(name)
        else:
            labels.append(name)

    parse_string(text, record, underscore_unmunge=False)  # type: ignore[arg-type]
    return labels


def _text_after_tree(text: str) -> bool:
    """Whether `text` holds anything after the ';' that ends its first tree.

    cogent3's `parse_string` breaks out of its token loop at that ';' and never
    reads the rest. This walks the same tokeniser the same way, so a ';' inside
    a quoted label or a comment is not taken for the end: it counts the depth
    from the '(' and ')' tokens, and skips the token after ':' or '[' as the
    parser does (it reads that token as the length or the comment). It is only
    called on text the parser has accepted, so the depth is back to 0 at that
    ';', and a tree written without one has nothing after it. After the ';',
    a newline or another ';' is nothing; any other token, or text the
    tokeniser cannot finish (an unclosed quote or comment), is something.
    """
    from cogent3.parse.newick import TreeParseError, _Tokeniser

    tokens = _Tokeniser(text, underscore_unmunge=False).tokens()
    depth, ended = 0, False
    try:
        for token in tokens:
            if ended:
                if token not in ("\n", ";", None):
                    return True
            elif token in (":", "["):
                next(tokens)
            elif token == "(":
                depth += 1
            elif token == ")":
                depth -= 1
            elif depth == 0 and token == ";":
                ended = True
    except TreeParseError:
        return True
    return False


def _build_keeping_tip_labels(text: str, tips: list[str]):
    """The tree `make_tree(text)` builds, but with every tip under its label.

    cogent3's TreeBuilder gives each node the first free name in the order it
    builds them, children first, so an internal node labelled `c` that is
    built before the tip `c` keeps `c`, and the tip becomes `c.2`; and it
    holds `edge` for unnamed nodes from the start. Here every tip label is
    marked as taken before parsing, and a tip takes its own label without
    asking, so it is the internal node that moves to the next free name.
    `parse_newick` has already refused unnamed and repeated tips, so every tip
    label is unique. The rest is what `make_tree` does for a Newick string.
    """
    from cogent3.core.tree import TreeBuilder
    from cogent3.parse.newick import parse_string

    class _TipsFirst(TreeBuilder):
        def __init__(self) -> None:
            super().__init__()
            for tip in tips:
                self._used_names.setdefault(tip, 1)
            self._building_tip = False

        def create_edge(self, children, name, *args: Any, **kwargs: Any):
            self._building_tip = not children
            return super().create_edge(children, name, *args, **kwargs)

        def _unique_name(self, name):
            if self._building_tip:
                return name
            return super()._unique_name(name)

    tree = parse_string(text, _TipsFirst().create_edge, underscore_unmunge=False)
    if not tree.name_loaded:
        tree.name = "root"
    return tree


@contextmanager
def _refusing_bad_newick(text: str, label: str) -> Iterator[None]:
    """Turn what cogent3's parser raises on `text` into a refusal naming it."""
    from cogent3.parse.newick import TreeParseError

    try:
        yield
    except TreeParseError as exc:
        raise TreeInputError(f"{label} is not valid Newick: {exc}") from exc
    except TypeError as exc:
        # cogent3's parser reads the token after ':' as the length, and at the
        # end of the text that token is its end marker, None: `float(None)` is
        # a TypeError, not its TreeParseError. Only that input is the caller's
        # fault; any other TypeError is a bug and stays one.
        if not text.endswith(":"):
            raise
        raise TreeInputError(
            f"{label} is not valid Newick: it ends with ':', which must be "
            "followed by a branch length (e.g. 'a:0.1')."
        ) from exc
    except ValueError as exc:
        # The one ValueError the parser raises is cogent3's split of an
        # internal label into a name and a support (`x/y`, `x/1/2`): the
        # caller's text, so it is refused under the argument's name.
        raise TreeInputError(f"{label} is not valid Newick: {exc}") from exc


def parse_newick(
    text: str,
    label: str = "newick",
    check_size: Callable[[int], None] | None = None,
):
    """Parse `text` into a cogent3 tree, or refuse it with the reason.

    `check_size` is given the number of tips before the tree is built, so a
    caller with a cap can raise there: a tree is far larger than its text.
    """
    from cogent3 import make_tree

    text = text.strip()
    if not text:
        raise TreeInputError(f"{label} is empty.")
    with _refusing_bad_newick(text, label):
        tips = _raw_tip_labels(text)
    if check_size is not None:
        check_size(len(tips))
    with _refusing_bad_newick(text, label):
        tree = make_tree(text)

    if _text_after_tree(text):
        raise TreeInputError(
            f"{label} holds text after the ';' that ends its tree. Give one "
            "tree; the parser stops at that ';' and would otherwise ignore the "
            "rest unread."
        )
    unnamed = sum(1 for t in tips if not t)
    if unnamed:
        raise TreeInputError(
            f"{label} has {unnamed} unnamed tip(s). Every tip needs a label, "
            "or the trees cannot be compared taxon by taxon."
        )
    dupes = sorted(n for n, c in Counter(tips).items() if c > 1)  # type: ignore[type-var]
    if dupes:
        raise TreeInputError(
            f"{label} names the same tip more than once: {dupes[:8]}. A tree "
            "cannot hold one taxon at two places; the parser would otherwise "
            "rename the repeat (e.g. 'a' -> 'a.2') and the result would describe "
            "a taxon that is not in your data."
        )
    if tree.get_tip_names() != tips:
        # No tip is repeated, so the parser renamed one only because an
        # internal node, or its own `edge` naming, took the label first.
        tree = _build_keeping_tip_labels(text, tips)  # type: ignore[arg-type]
    return tree
