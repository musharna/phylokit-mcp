"""The invariants `server.py` documents, checked over generated inputs.

Table-driven rather than hypothesis: hypothesis is not a locked dependency
(CI installs it for `test_fuzz_properties.py` alone), and these run on every
`pytest`. Each table is drawn from a seeded `random.Random`, so a failure names
its case and reruns identically.

- `compare_trees` measures splits, not text: a tree against any rewriting of
  itself (child order, rooting, branch lengths, quoting) is distance 0; the
  distance is symmetric, equals the clades listed on either side, and its
  normalised form lies in [0, 1].
- `_two_trees` returns two trees as written, whatever quoting and comments they
  hold, and the file gives the answer the inline text gives.
- `_annotate` puts each clade's own support on its own edge and changes nothing
  else about the tree.
- `simulate_alignment` returns one row per tip, under the tip's name, each of
  the requested length, and `true_newick` is the tree given.
- `infer_tree`'s four Newick views are one topology: `newick_supported` holds
  exactly the clades at or above the method's line and no clade the ML tree
  lacks.
- `map_positions` is a round trip: a residue's column, mapped back, is that
  residue.
- `_surfaces_refusals` turns every ValueError, and only a ValueError, into a
  ToolError with the same text, and leaves the return value alone.
"""

from __future__ import annotations

import random

import pytest
from cogent3 import make_tree
from mcp.server.mcpserver.exceptions import ToolError

from phylokit_mcp import server
from phylokit_mcp.alignment import AlignmentError
from phylokit_mcp.splits import canonical_splits, format_split

SEED = 20261215


def _random_tree(rng: random.Random, names: list[str], lengths: bool) -> str:
    """A random unrooted binary tree on `names`, as Newick."""
    nodes = list(names)
    rng.shuffle(nodes)

    def bl() -> str:
        return f":{rng.uniform(0.01, 0.3):.3f}" if lengths else ""

    nodes = [f"{n}{bl()}" for n in nodes]
    while len(nodes) > 3:
        i, j = sorted(rng.sample(range(len(nodes)), 2))
        b, a = nodes.pop(j), nodes.pop(i)
        nodes.append(f"({a},{b}){bl()}")
    return f"({','.join(nodes)});"


def _names(n: int) -> list[str]:
    return [f"t{i}" for i in range(n)]


def _rewrite(newick: str, rng: random.Random, tip: str) -> str:
    """The same unrooted topology, written differently: rooted at a tip's edge,
    children in another order, and no branch lengths."""
    tree = make_tree(newick).rooted_with_tip(tip)
    for node in tree.preorder():
        if node.children:
            rng.shuffle(node.children)
    return tree.get_newick(with_distances=False)


TREE_CASES = [
    (seed, n) for seed, n in enumerate([4, 5, 6, 7, 8, 10, 13, 20, 33, 50] * 3)
]


@pytest.mark.parametrize(("seed", "n"), TREE_CASES)
def test_compare_trees_reads_topology_not_text(seed, n):
    rng = random.Random(SEED + seed)
    names = _names(n)
    a = _random_tree(rng, names, lengths=True)
    a_again = _rewrite(a, rng, rng.choice(names))
    assert a_again != a
    same = server.compare_trees(a, a_again)
    assert same["robinson_foulds"] == 0
    assert same["identical_topology"] is True
    assert same["normalised_robinson_foulds"] == 0.0
    assert same["only_in_a"] == same["only_in_b"] == []
    assert same["n_shared_clades"] == n - 3  # a binary unrooted tree's clades
    assert same["shared_taxa"] == n
    assert same["warnings"] == []


@pytest.mark.parametrize(("seed", "n"), TREE_CASES)
def test_compare_trees_is_symmetric_and_counts_what_it_lists(seed, n):
    rng = random.Random(SEED + 1000 + seed)
    names = _names(n)
    a = _random_tree(rng, names, lengths=rng.random() < 0.5)
    b = _random_tree(rng, names, lengths=rng.random() < 0.5)
    ab, ba = server.compare_trees(a, b), server.compare_trees(b, a)
    assert ab["robinson_foulds"] == ba["robinson_foulds"]
    assert ab["normalised_robinson_foulds"] == ba["normalised_robinson_foulds"]
    assert (ab["only_in_a"], ab["only_in_b"]) == (ba["only_in_b"], ba["only_in_a"])
    assert ab["robinson_foulds"] == len(ab["only_in_a"]) + len(ab["only_in_b"])
    assert ab["n_shared_clades"] + len(ab["only_in_a"]) == n - 3
    assert ab["n_shared_clades"] + len(ab["only_in_b"]) == n - 3
    assert 0.0 <= ab["normalised_robinson_foulds"] <= 1.0
    assert ab["identical_topology"] is (ab["robinson_foulds"] == 0)
    # Every listed clade is a clade of the tree it is listed under.
    splits_a = {format_split(s) for s in canonical_splits(make_tree(a), names)}
    splits_b = {format_split(s) for s in canonical_splits(make_tree(b), names)}
    assert set(ab["only_in_a"]) == splits_a - splits_b
    assert set(ab["only_in_b"]) == splits_b - splits_a


@pytest.mark.parametrize("seed", range(10))
def test_compare_trees_on_different_taxa_measures_the_shared_ones(seed):
    rng = random.Random(SEED + 2000 + seed)
    shared = _names(rng.randint(4, 12))
    a = _random_tree(rng, [*shared, "only_a1", "only_a2"], lengths=False)
    b = _random_tree(rng, [*shared, "only_b"], lengths=False)
    out = server.compare_trees(a, b)
    assert out["shared_taxa"] == len(shared)
    (warning,) = out["warnings"]
    assert warning["code"] == "taxon_sets_differ"
    assert (warning["only_in_a"], warning["only_in_b"]) == (
        ["only_a1", "only_a2"],
        ["only_b"],
    )
    # The distance is that of the two trees pruned to the shared taxa.
    pruned_a = make_tree(a).get_sub_tree(shared).get_newick()
    pruned_b = make_tree(b).get_sub_tree(shared).get_newick()
    pruned = server.compare_trees(pruned_a, pruned_b)
    assert out["robinson_foulds"] == pruned["robinson_foulds"]
    assert out["only_in_a"] == pruned["only_in_a"]
    assert pruned["warnings"] == []


LABELS = ["t", "'t;x'", "'t[;]'", '"t;y"', "'t''s;z'", "t[note;here]"]


@pytest.mark.parametrize("seed", range(12))
def test_two_trees_returns_each_tree_as_written(seed, tmp_path):
    rng = random.Random(SEED + 3000 + seed)
    names = _names(rng.randint(4, 9))
    # One tip of each tree takes a label holding `;`, `[` or a quote.
    a = _random_tree(rng, names, lengths=rng.random() < 0.5).replace(
        "t0", rng.choice(LABELS).replace("t", "t0", 1), 1
    )
    b = _random_tree(rng, names, lengths=rng.random() < 0.5).replace(
        "t0", rng.choice(LABELS).replace("t", "t0", 1), 1
    )
    sep = rng.choice(["", "\n", "\n\n", "  ", "\r\n", "\t"])
    end = rng.choice(["", "\n", " \n"])
    assert server._two_trees(f"{a}{sep}{b}{end}") == (a, b)
    path = tmp_path / "trees.nwk"
    path.write_text(f"{a}{sep}{b}{end}")
    try:
        inline = server.compare_trees(a, b)
    except ValueError as exc:
        with pytest.raises(type(exc)) as by_path:
            server.compare_trees(trees_path=str(path))
        assert str(by_path.value) == str(exc)
    else:
        assert server.compare_trees(trees_path=str(path)) == inline


@pytest.mark.parametrize(("seed", "n"), TREE_CASES[:15])
def test_annotate_puts_each_clades_support_on_its_own_edge(seed, n):
    rng = random.Random(SEED + 4000 + seed)
    names = _names(n)
    newick = _random_tree(rng, names, lengths=True)
    tree = make_tree(newick)
    splits = canonical_splits(tree, names)
    # Every clade but one has a support; the one without keeps no label.
    keys = sorted(format_split(s) for s in splits)
    skipped = rng.choice(keys)
    support = {k: rng.randint(0, 100) / 100 for k in keys if k != skipped}
    annotated = server._annotate(tree, support, set(names))
    back = make_tree(annotated)
    assert server.compare_trees(annotated, newick)["robinson_foulds"] == 0
    seen = {}
    for edge in back.get_edge_vector(include_root=False):
        if edge.is_tip():
            continue
        below = frozenset(t.name for t in edge.tips())
        side = below if "t0" not in below else frozenset(names) - below
        if 2 <= len(side) <= n - 2:
            seen[format_split(side)] = getattr(edge, "support", None)
    assert seen.pop(skipped) is None
    assert seen == {k: float(f"{v:.2f}") for k, v in support.items()}

    # Branch lengths survive the annotation unchanged.
    def lengths(text: str) -> list[float]:
        return sorted(
            e.length for e in make_tree(text).get_edge_vector(include_root=False)
        )

    assert lengths(annotated) == lengths(newick)


SIM_CASES = [
    (seed, n, length)
    for seed, (n, length) in enumerate(
        [(4, 1), (4, 37), (5, 200), (7, 64), (9, 15), (12, 300), (16, 50), (25, 120)]
    )
]


@pytest.mark.parametrize(("seed", "n", "length"), SIM_CASES)
def test_simulate_alignment_returns_one_row_per_tip_under_its_name(seed, n, length):
    rng = random.Random(SEED + 5000 + seed)
    # Labels from the characters simulate_alignment takes: those IQ-TREE keeps
    # as written and infer_tree accepts in a sequence name.
    pool = "abcXYZ019_-."
    names = sorted(
        {
            "".join(rng.choice(pool) for _ in range(rng.randint(1, 6))) + str(i)
            for i in range(n)
        }
    )
    newick = _random_tree(rng, names, lengths=True)
    out = server.simulate_alignment(newick, "JC", length, seed + 1)
    rows = {}
    for block in out["fasta"].split(">")[1:]:
        head, seq = block.split("\n", 1)
        rows[head] = seq.replace("\n", "")
    assert sorted(rows) == names
    assert {len(s) for s in rows.values()} == {length}
    assert set("".join(rows.values())) <= set("ACGT")
    assert out["alignment"]["n_taxa"] == n
    assert out["alignment"]["n_sites"] == length
    assert out["seed"] == seed + 1
    assert server.compare_trees(out["true_newick"], newick)["robinson_foulds"] == 0
    # The same seed is the same alignment.
    assert (
        server.simulate_alignment(newick, "JC", length, seed + 1)["fasta"]
        == out["fasta"]
    )


@pytest.mark.parametrize("support_method", ["bootstrap", "ufboot"])
def test_infer_tree_newick_views_are_one_topology(support_method, fasta_hard):
    replicates = 20 if support_method == "bootstrap" else 1000
    out = server.infer_tree(
        fasta_hard, "JC", replicates=replicates, seed=3, support_method=support_method
    )
    for view in ("newick_with_support", "newick_topology"):
        assert server.compare_trees(out[view], out["newick"])["robinson_foulds"] == 0
    line = out["support"]["support_thresholds"]["supported"]
    supported = sorted(
        c["clade"] for c in out["support"]["clades"] if c["support"] >= line
    )
    vs_ml = server.compare_trees(out["newick_supported"], out["newick"])
    # Collapsing only removes clades: none of the supported tree's is new.
    assert vs_ml["only_in_a"] == []
    names = sorted(make_tree(out["newick"]).get_tip_names())
    held = canonical_splits(make_tree(out["newick_supported"]), names)
    assert sorted(format_split(s) for s in held) == supported
    # The hard alignment has clades on both sides of the line, so both checks bite.
    assert (
        0 < len(supported) < len(out["support"]["clades"]) or support_method == "ufboot"
    )


MAP_CASES = list(range(15))


@pytest.mark.parametrize("seed", MAP_CASES)
def test_map_positions_round_trips_residue_and_column(seed):
    rng = random.Random(SEED + 6000 + seed)
    n_rows, n_cols = rng.randint(2, 6), rng.randint(1, 40)
    rows = {}
    for i in range(n_rows):
        row = "".join(rng.choice("ACGT--") for _ in range(n_cols))
        rows[f"s{i}"] = row if row.strip("-") else "A" + row[1:]
    fasta = "".join(f">{k}\n{v}\n" for k, v in rows.items())
    for name, row in rows.items():
        residues = [c for c in row if c != "-"]
        for pos in range(1, len(residues) + 1):
            hit = server.map_positions(True, sequence=name, position=pos, fasta=fasta)
            assert hit["rows"][name] == {"position": pos, "residue": residues[pos - 1]}
            assert row[hit["column"] - 1] == residues[pos - 1]
            back = server.map_positions(True, column=hit["column"], fasta=fasta)
            assert back["rows"] == hit["rows"]
            lo, hi = back["window"]["columns"]
            assert 1 <= lo <= hit["column"] <= hi <= n_cols
            assert back["window"]["rows"] == {
                k: v[lo - 1 : hi] for k, v in rows.items()
            }
            assert back["aligned_by"] is None and back["warnings"] == []


class _Refusal(AlignmentError):
    pass


SURFACE_CASES = [
    (ValueError("plain"), ToolError),
    (_Refusal("a subclass"), ToolError),
    (AlignmentError(""), ToolError),
    (TypeError("a bug"), TypeError),
    (RuntimeError("an engine crash"), RuntimeError),
    (KeyError("k"), KeyError),
]


@pytest.mark.parametrize(("error", "surfaces_as"), SURFACE_CASES, ids=repr)
def test_surfaces_refusals_converts_value_errors_only(error, surfaces_as):
    def tool(x: int = 1) -> dict:
        if x == 0:
            raise error
        return {"x": x}

    wrapped = server._surfaces_refusals(tool)
    assert wrapped(x=7) == {"x": 7}  # positive control: the value passes through
    with pytest.raises(surfaces_as) as exc:
        wrapped(x=0)
    if surfaces_as is ToolError:
        assert str(exc.value) == str(error)
        assert exc.value.__cause__ is error
    else:
        assert exc.value is error
