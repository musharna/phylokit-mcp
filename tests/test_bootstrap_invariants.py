"""`bootstrap.py`'s invariants, over generated alignments and trees.

Table-driven over seeded random cases, not hypothesis: hypothesis is not a dev
dependency, and adding one would touch the lockfile. Each case is a seed, so a
failure names the case that reproduces it.

The expected values are worked out here from the generator's own clades, not
by calling `canonical_splits` or `format_split`, so a defect shared by the
module and its helpers cannot cancel out:

- `resample_columns` keeps every name in order, every row at the alignment's
  length, every column whole, draws from every column and from no other, and
  is the same draw for the same seed.
- `bootstrap_support` reports each ML clade at exactly its count over the
  replicates, every other clade at or above 0.70 as conflicting, both lists
  strongest first then by name, and a summary consistent with its own list.
- `support_by_split` gives every internal edge its label / 100 whichever way
  the tree is rooted, including a root bifurcation with one edge labelled.
- `ufboot_tree` reports exactly the engine's labels, no conflicting clades,
  and the 0.95 line for both thresholds.
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest
from cogent3 import make_tree

from phylokit_mcp import bootstrap
from phylokit_mcp.bootstrap import (
    MAX_REPLICATES,
    MIN_REPLICATES,
    NONPARAMETRIC,
    STRONG_SUPPORT,
    UFBOOT,
    UFBOOT_MAX_REPLICATES,
    UFBOOT_MIN_REPLICATES,
    UFBOOT_SUPPORT,
    WEAK_SUPPORT,
    bootstrap_support,
    resample_columns,
    support_by_split,
    ufboot_tree,
    validate_replicates,
)

SEEDS = range(40)

# ---------------------------------------------------------------- generators


def _taxa(r: random.Random) -> list[str]:
    """4 to 9 distinct, Newick-safe names, some sharing prefixes."""
    pool = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "a1", "a_2", "B.3", "x-y"]
    return r.sample(pool, r.randint(4, 9))


def _topology(r: random.Random, taxa: list[str]) -> tuple:
    """A random unrooted binary tree: nested tuples, a trifurcating root."""
    nodes: list = list(taxa)
    r.shuffle(nodes)
    while len(nodes) > 3:
        i, j = sorted(r.sample(range(len(nodes)), 2))
        b, a = nodes.pop(j), nodes.pop(i)
        nodes.append((a, b))
    return tuple(nodes)


def _leaves(node) -> frozenset[str]:
    if isinstance(node, str):
        return frozenset([node])
    return frozenset().union(*(_leaves(child) for child in node))


def _internal(root: tuple) -> list[frozenset[str]]:
    """The leaf set below every internal node except the root."""
    out: list[frozenset[str]] = []

    def walk(node):
        for child in node:
            if not isinstance(child, str):
                out.append(_leaves(child))
                walk(child)

    walk(root)
    return out


def _newick(root: tuple, labels: dict[frozenset[str], int] | None = None) -> str:
    def render(node) -> str:
        if isinstance(node, str):
            return node
        inner = "(" + ",".join(render(c) for c in node) + ")"
        if labels is not None and node is not root:
            inner += str(labels[_leaves(node)])
        return inner

    return render(root) + ";"


def _side(clade: frozenset[str], taxa: list[str]) -> frozenset[str] | None:
    """The canonical half, worked out independently: the half without the
    alphabetically first taxon; None for a trivial split."""
    every = frozenset(taxa)
    ref = min(taxa)
    side = every - clade if ref in clade else clade
    return side if 2 <= len(side) <= len(taxa) - 2 else None


def _splits(root: tuple, taxa: list[str]) -> set[frozenset[str]]:
    return {s for c in _internal(root) if (s := _side(c, taxa)) is not None}


def _name(split: frozenset[str]) -> str:
    return "|".join(sorted(split))


class _Script:
    """Hands back the scripted trees in order; records each call's model."""

    def __init__(self, newicks: list[str]) -> None:
        self.trees = [make_tree(n) for n in newicks]
        self.models: list[str] = []

    def build_tree(self, alignment, model, **kwargs):
        self.models.append(model)
        return self.trees[len(self.models) - 1]


# ---------------------------------------------------------- resample_columns


@pytest.mark.parametrize("seed", SEEDS)
def test_resampling_keeps_names_lengths_and_whole_columns(seed):
    r = random.Random(seed)
    n_taxa, n_sites = r.randint(1, 8), r.randint(1, 60)
    # Any character, unicode included: resampling never reads a residue.
    alphabet = "ACGT-N?xé€"
    rows = {
        f"t{i}": "".join(r.choice(alphabet) for _ in range(n_sites))
        for i in range(n_taxa)
    }
    before = dict(rows)

    out = resample_columns(rows, np.random.default_rng(seed))

    assert rows == before, "the input was modified"
    assert list(out) == list(rows), "names lost, added or reordered"
    assert {len(row) for row in out.values()} == {n_sites}
    columns = list(zip(*rows.values(), strict=True))
    drawn = np.random.default_rng(seed).integers(0, n_sites, size=n_sites)
    assert list(zip(*out.values(), strict=True)) == [columns[i] for i in drawn]
    assert resample_columns(rows, np.random.default_rng(seed)) == out


def test_resampling_draws_from_the_first_and_last_column_and_no_other():
    """Every column distinct, so each output column names its source: over
    many draws both ends are reached and nothing outside them is."""
    n_sites = 5
    rows = {"p": "abcde", "q": "fghij", "r": "klmno"}
    source = {col: i for i, col in enumerate(zip(*rows.values(), strict=True))}
    seen: set[int] = set()
    rng = np.random.default_rng(0)
    for _ in range(200):
        out = resample_columns(rows, rng)
        seen |= {source[col] for col in zip(*out.values(), strict=True)}
    assert seen == set(range(n_sites))
    # One site: the only column there is, every time.
    assert resample_columns({"p": "a", "q": "b"}, rng) == {"p": "a", "q": "b"}


# --------------------------------------------------------- bootstrap_support


def _bootstrap_case(seed: int):
    """An ML tree, a pool of rival topologies, and a run of replicates drawn
    from the pool with uneven weights, so supports land on both sides of
    0.70 and 0.95 and some rivals' clades clear 0.70."""
    r = random.Random(seed)
    taxa = _taxa(r)
    ml = _topology(r, taxa)
    pool = [ml] + [_topology(r, taxa) for _ in range(r.randint(1, 4))]
    weights = [r.random() for _ in pool]
    replicates = r.choice([20, 21, 33, 50])
    drawn = r.choices(pool, weights=weights, k=replicates)
    return taxa, ml, drawn, replicates


@pytest.mark.parametrize("seed", SEEDS)
def test_every_support_is_its_count_and_every_list_is_ranked(monkeypatch, seed):
    taxa, ml, drawn, replicates = _bootstrap_case(seed)
    engine = _Script([_newick(t) for t in drawn])
    monkeypatch.setattr(bootstrap, "piqtree", lambda: engine)
    seqs = {t: "ACGTACGTAC" for t in taxa}

    result = bootstrap_support(
        seqs, make_tree(_newick(ml)), "JC", replicates=replicates, seed=seed
    )

    counts: dict[frozenset[str], int] = {}
    for tree in drawn:
        for split in _splits(tree, taxa):
            counts[split] = counts.get(split, 0) + 1
    ml_splits = _splits(ml, taxa)

    def ranked(splits):
        return sorted(splits, key=lambda s: (-counts.get(s, 0), _name(s)))

    assert engine.models == ["JC"] * replicates
    assert result.replicates == replicates
    assert result.seed == seed
    assert result.method == NONPARAMETRIC
    assert [(frozenset(c.taxa), c.support, c.in_ml_tree) for c in result.clades] == [
        (s, counts.get(s, 0) / replicates, True) for s in ranked(ml_splits)
    ]
    rivals = [
        s
        for s in counts
        if s not in ml_splits and counts[s] / replicates >= WEAK_SUPPORT
    ]
    assert [
        (frozenset(c.taxa), c.support, c.in_ml_tree) for c in result.conflicting_clades
    ] == [(s, counts[s] / replicates, False) for s in ranked(rivals)]
    for clade in result.clades + result.conflicting_clades:
        assert clade.taxa == sorted(clade.taxa)

    values = [counts.get(s, 0) / replicates for s in ml_splits]
    assert result.n_ml_clades == len(ml_splits) == len(taxa) - 3
    assert result.n_supported == sum(v >= WEAK_SUPPORT for v in values)
    assert result.n_strongly_supported == sum(v >= STRONG_SUPPORT for v in values)
    assert result.n_strongly_supported <= result.n_supported <= result.n_ml_clades
    assert result.min_support == min(values)
    assert result.mean_support == pytest.approx(sum(values) / len(values))
    assert 0.0 <= result.fraction_resolved <= 1.0
    assert result.fraction_resolved == result.n_supported / result.n_ml_clades

    # The dict is what the server returns: JSON as is, three places at most.
    out = json.loads(json.dumps(result.as_dict()))
    assert out["n_clades"] == result.n_ml_clades
    assert [c["support"] for c in out["clades"]] == [
        round(c.support, 3) for c in result.clades
    ]
    assert [c["clade"] for c in out["clades"]] == [
        _name(frozenset(c.taxa)) for c in result.clades
    ]
    assert out["support_thresholds"] == {
        "supported": WEAK_SUPPORT,
        "strong": STRONG_SUPPORT,
    }


def test_the_generated_cases_reach_every_branch_they_claim_to():
    """The table is only as good as its spread: at least one case puts an ML
    clade below 0.70, one between the lines, one at or above 0.95, and one
    rival clade at or above 0.70."""
    below = between = strong = rival = 0
    for seed in SEEDS:
        taxa, ml, drawn, replicates = _bootstrap_case(seed)
        counts: dict[frozenset[str], int] = {}
        for tree in drawn:
            for split in _splits(tree, taxa):
                counts[split] = counts.get(split, 0) + 1
        ml_splits = _splits(ml, taxa)
        for split, count in counts.items():
            v = count / replicates
            if split not in ml_splits:
                rival += v >= WEAK_SUPPORT
            elif v < WEAK_SUPPORT:
                below += 1
            elif v < STRONG_SUPPORT:
                between += 1
            else:
                strong += 1
        below += sum(1 for s in ml_splits if s not in counts)
    assert min(below, between, strong, rival) > 0, (below, between, strong, rival)


# ---------------------------------------------------------- support_by_split


def _labelled_case(seed: int):
    r = random.Random(1000 + seed)
    taxa = _taxa(r)
    root = _topology(r, taxa)
    labels = {clade: r.randint(0, 100) for clade in _internal(root)}
    expected = {}
    for clade, label in labels.items():
        side = _side(clade, taxa)
        if side is not None:
            expected[side] = label / 100.0
    return taxa, root, labels, expected


@pytest.mark.parametrize("seed", SEEDS)
def test_support_is_the_label_whichever_way_the_tree_is_rooted(seed):
    taxa, root, labels, expected = _labelled_case(seed)
    tree = make_tree(_newick(root, labels))
    assert support_by_split(tree, set(taxa), 1000) == expected
    for tip in taxa:
        assert support_by_split(tree.rooted_with_tip(tip), set(taxa), 1000) == (
            expected
        ), f"rooted with {tip}"


@pytest.mark.parametrize("seed", SEEDS)
def test_a_root_bifurcation_takes_the_label_of_its_one_labelled_edge(seed):
    """Split one root child off as its own side of a bifurcation: the two root
    edges are one split, and only the inner one carries a label."""
    taxa, root, labels, expected = _labelled_case(seed)
    first, *inner = root

    def render(node) -> str:
        if isinstance(node, str):
            return node
        body = "(" + ",".join(render(c) for c in node) + ")"
        return body + (str(labels[_leaves(node)]) if _leaves(node) in labels else "")

    # `first` keeps its label (if internal); the new inner root edge has none.
    newick = f"({render(first)},({','.join(render(c) for c in inner)}));"
    assert support_by_split(make_tree(newick), set(taxa), 1000) == expected


def test_two_different_labels_on_one_split_are_refused_and_one_is_not():
    same = make_tree("((a,b)90,((c,d)80,e)90);")
    assert support_by_split(same, set("abcde"), 1000) == {
        frozenset("cde"): 0.9,
        frozenset("cd"): 0.8,
    }
    differ = make_tree("((a,b)90,((c,d)80,e)70);")
    with pytest.raises(RuntimeError, match=r"two edges of clade c\|d\|e"):
        support_by_split(differ, set("abcde"), 1000)


# --------------------------------------------------------------- ufboot_tree


@pytest.mark.parametrize("seed", SEEDS)
def test_ufboot_reports_the_engine_labels_and_nothing_else(monkeypatch, seed):
    taxa, root, labels, expected = _labelled_case(seed)
    engine = _Script([_newick(root, labels)])
    monkeypatch.setattr(bootstrap, "piqtree", lambda: engine)
    seqs = {t: "ACGTACGTAC" for t in taxa}

    tree, result = ufboot_tree(seqs, "JC", replicates=1000, seed=seed)

    assert tree is engine.trees[0]
    assert {frozenset(c.taxa): c.support for c in result.clades} == expected
    assert [c.support for c in result.clades] == sorted(
        (c.support for c in result.clades), reverse=True
    )
    assert all(c.in_ml_tree for c in result.clades)
    assert result.conflicting_clades == []
    assert result.method == UFBOOT
    assert result.supported_at == result.strong_at == UFBOOT_SUPPORT
    assert (
        result.n_supported
        == result.n_strongly_supported
        == sum(v >= UFBOOT_SUPPORT for v in expected.values())
    )
    assert json.loads(json.dumps(result.as_dict()))["support_thresholds"] == {
        "supported": UFBOOT_SUPPORT,
        "strong": UFBOOT_SUPPORT,
    }


# -------------------------------------------------------- validate_replicates


@pytest.mark.parametrize(
    ("method", "low", "high"),
    [
        ("bootstrap", MIN_REPLICATES, MAX_REPLICATES),
        ("ufboot", UFBOOT_MIN_REPLICATES, UFBOOT_MAX_REPLICATES),
    ],
)
def test_replicates_are_accepted_exactly_on_the_closed_range(method, low, high):
    for good in (low, low + 1, high - 1, high, np.int64(low), np.int32(high)):
        validate_replicates(good, method)
    for bad in (low - 1, high + 1, -low, 0, True, float(low), str(low), None, [low]):
        with pytest.raises(ValueError, match="replicates must be between") as exc:
            validate_replicates(bad, method)
        assert repr(bad) in str(exc.value)
