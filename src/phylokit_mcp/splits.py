"""Bipartitions — the unit in which topology agreement is actually measured.

Two trees are compared by the SPLITS they contain, not by their Newick strings.
The same topology has many valid Newick representations (rotate any child order,
re-root anywhere on an unrooted tree) so string comparison answers a different
question from the one a caller means when they ask whether two trees agree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterable

Split = frozenset[str]

# The most taxa two trees may share for `compare_trees`. Each internal edge
# becomes a set of the taxa below it, so a tree's splits hold up to n^2 / 2
# names, and the reply lists every differing one. Measured on two caterpillar
# trees in different orders (every split differs): 1,000 shared taxa took
# 0.6 s, 174 MB and a 4 MB reply; 6,000 took 18 s and 1.8 GB from a 47 KB
# input. Pruning a larger tree to the shared taxa is linear (100,000 tips to
# 200 in 3.5 s), so the cap is on the shared set, not on either tree.
MAX_SHARED_TAXA = 1000


def canonical_splits(tree, tip_names: Iterable[str]) -> set[Split]:
    """The non-trivial unrooted bipartitions of ``tree``.

    Each internal edge divides the taxa in two. Which half you name is arbitrary
    on an unrooted tree, so a split is canonicalised by anchoring on a fixed
    reference taxon — the half WITHOUT it is the representative. Without that
    anchoring the same biological split gets two different identities depending
    on where the tree happens to be rooted, and support counts silently split
    between them.

    Splits with fewer than two taxa on a side are dropped: every tree on the same
    taxa contains those, so they carry no information about topology and would
    inflate any agreement measure toward 1.
    """
    tips = frozenset(tip_names)
    if len(tips) < 4:
        # An unrooted tree on <4 taxa has no internal edge, so no split exists
        # to support. This is not an error; it is an empty set.
        return set()
    ref = min(tips)
    out: set[Split] = set()
    # The tips below each edge whose parent is still to come, by node identity.
    # Children come first, so an edge's tips are its children's sets joined;
    # walking its subtree instead cost the square of the nesting depth.
    pending: dict[int, Split] = {}
    for edge in tree.postorder(include_self=False):
        if edge.is_tip():
            pending[id(edge)] = frozenset((edge.name,))
            continue
        parts = [pending.pop(id(child)) for child in edge.children]
        if len(parts) == 1:
            # A redundant bracket, `((a,b))`: its child's split over again.
            pending[id(edge)] = parts[0]
            continue
        below = pending[id(edge)] = frozenset().union(*parts)
        side = below if ref not in below else tips - below
        if 2 <= len(side) <= len(tips) - 2:
            out.add(side)
    return out


def format_split(split: Split) -> str:
    """A stable, sorted, human-readable name for a clade.

    `|` separates the tip names, so a name holding `|` (or the quote that
    marks such a name) is written in single quotes, an inner `'` doubled, as
    Newick quotes a label; every other name is written as is. Each token then
    either holds no `|` or `'`, or is quoted, so distinct clades get distinct
    names. A list comprehension, not a call per name: it runs once per tip of
    every clade the server names.
    """
    return "|".join(
        [
            "'" + name.replace("'", "''") + "'" if "|" in name or "'" in name else name
            for name in sorted(split)
        ]
    )


def robinson_foulds(splits_a: set[Split], splits_b: set[Split]) -> int:
    """Symmetric difference of split sets — the unnormalised RF distance."""
    return len(splits_a ^ splits_b)


def normalised_robinson_foulds(
    splits_a: set[Split], splits_b: set[Split]
) -> float | None:
    """RF as a fraction of the maximum possible for these trees.

    Returns None when the maximum is zero — i.e. neither tree has any internal
    structure to disagree about. Reporting 0.0 there would read as "identical",
    which is a stronger claim than "there was nothing to compare".
    """
    denom = len(splits_a) + len(splits_b)
    if denom == 0:
        return None
    return robinson_foulds(splits_a, splits_b) / denom


def splits_to_newick(tip_names: Iterable[str], splits: set[Split]) -> str:
    """An unrooted Newick tree holding exactly ``splits``, polytomies elsewhere.

    ``splits`` are canonical (the side without the reference taxon, as
    `canonical_splits` returns them), so every one is a set of non-reference
    tips and a compatible family of them is a laminar family: any two are
    nested or disjoint. Each split becomes a node under the smallest split that
    contains it; the reference taxon and every uncovered tip hang from the root.
    Topology only: no branch lengths, which a collapsed edge would not have.
    """
    tips = frozenset(tip_names)
    ordered = sorted(splits, key=lambda s: (-len(s), format_split(s)))
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if not (b <= a or not (a & b)):
                raise ValueError(
                    f"splits {format_split(a)} and {format_split(b)} are not "
                    "compatible: no single tree contains both."
                )
    children: dict[Split, list[Split]] = {tips: []}
    for s in ordered:
        parent = min(
            (p for p in children if s < p), key=lambda p: (len(p), format_split(p))
        )
        children[parent].append(s)
        children[s] = []

    from cogent3.core.tree import PhyloNode

    def build(node: Split) -> PhyloNode:
        kids = children[node]
        covered = frozenset().union(*kids) if kids else frozenset()
        parts = [build(k) for k in sorted(kids, key=format_split)]
        parts += [PhyloNode(name) for name in sorted(node - covered)]
        # An internal node's name is not written (`with_node_names=False`).
        return PhyloNode("", children=parts)

    # cogent3's writer, as `newick` and `newick_topology` use: it quotes a
    # label holding `_`, `'`, `(` and the like, which bare would read back as
    # a different taxon (Newick reads an unquoted `_` as a blank).
    return build(tips).get_newick()
