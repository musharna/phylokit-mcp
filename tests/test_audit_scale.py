"""Scale audit: large inputs, judged by work counts and memory, never by time.

Each test feeds one tool path an input that is large in one direction (deep
nesting, many records, many trees, many tips, many columns) and bounds what
the call costs, in one of three units, all deterministic on any host:

- steps of Python executed, counted with `sys.monitoring`: a LINE event per
  line entered and a JUMP event per loop iteration (a loop written on one
  line raises one LINE event however often it runs, but a JUMP each time). A
  bound is a RATIO between an input and the same input doubled, so it reads
  the growth rate (about 2 for linear work, about 4 for quadratic) and not
  the speed of the machine or a constant that a refactor may move. Work done
  inside C (a slice, `str.count`, building a frozenset) raises no event: this
  counter sees Python-level work only;
- tree nodes constructed, counted at cogent3's `PhyloNode.__init__`;
- peak bytes allocated, read with `tracemalloc`, against a multiple of the
  input's size.

Every test also checks the exact result of the legitimate path at scale, so a
bound cannot pass by refusing or truncating the work it measures.

The four defects this audit found are fixed. Each bound is one test, and its
exact-value checks are a sibling over the same measurements (a shared module
fixture).

Memory is measured on the function at fault with inline text rather than
through `read_path`. Without configured roots, `read_path` calls
`fh.read(MAX_INPUT_BYTES + 1)`, which allocates a 32 MiB buffer for any file,
so tracemalloc's peak would be 32 MiB whatever the defect. Those pages are
allocated, not written, so they are not resident and are not a defect.
Files are still read for real, through the tools, where a test checks a
refusal's text.
"""

from __future__ import annotations

import itertools
import random
import sys
import tracemalloc

import pytest

from phylokit_mcp import server
from phylokit_mcp.alignment import (
    MAX_TAXA,
    AlignmentError,
    refuse_too_many_records,
)
from phylokit_mcp.newick import parse_newick
from phylokit_mcp.positions import map_column
from phylokit_mcp.splits import (
    MAX_SHARED_TAXA,
    canonical_splits,
    format_split,
    splits_to_newick,
)

# --------------------------------------------------------------------------
# Counters


def _steps_executed(fn, *args, **kwargs):
    """Python steps `fn(*args, **kwargs)` executes, and its result.

    Counts every LINE and JUMP event in every code object while `fn` runs: the
    server, cogent3, the standard library. A fix that moves work to another
    module is still counted, and one that does less is counted as doing less.
    """
    mon = sys.monitoring
    tool = next(i for i in range(6) if mon.get_tool(i) is None)
    events = (mon.events.LINE, mon.events.JUMP)
    count = 0

    def on_event(*_):
        nonlocal count
        count += 1

    mon.use_tool_id(tool, "phylokit-scale-audit")
    try:
        for event in events:
            mon.register_callback(tool, event, on_event)
        mon.set_events(tool, mon.events.LINE | mon.events.JUMP)
        try:
            result = fn(*args, **kwargs)
        finally:
            mon.set_events(tool, 0)
    finally:
        for event in events:
            mon.register_callback(tool, event, None)
        mon.free_tool_id(tool)
    return count, result


def _peak_bytes(fn, *args, **kwargs):
    """Peak bytes Python allocates while `fn` runs, and what it returned or
    raised (as the exception object, so a refusal can be measured too)."""
    already = tracemalloc.is_tracing()
    if not already:
        tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    try:
        try:
            outcome = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - returned for the caller to assert on
            outcome = exc
        return tracemalloc.get_traced_memory()[1] - base, outcome
    finally:
        if not already:
            tracemalloc.stop()


def _count_nodes_built(fn, *args, **kwargs):
    """cogent3 tree nodes constructed while `fn` runs, and what it returned or
    raised. Every tree the tools hold is built from these."""
    from cogent3.core.tree import PhyloNode

    built = 0
    original = PhyloNode.__init__

    def counting_init(self, *a, **k):
        nonlocal built
        built += 1
        return original(self, *a, **k)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PhyloNode, "__init__", counting_init)
        try:
            outcome = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - returned for the caller to assert on
            outcome = exc
    return built, outcome


# --------------------------------------------------------------------------
# Inputs


def _redundant_brackets(depth: int) -> str:
    """Four tips under `depth` redundant bracket pairs: one internal node with
    four children, then a chain of single-child nodes up to the root. Valid
    Newick (cogent3 parses it, `compare_trees` accepts it) with no split."""
    return "(" * depth + "a,b,c,d" + ")" * depth + ";"


def _star_with_extra_tips(n_extra: int) -> str:
    """A star over a, b, c, d and `n_extra` more tips: the pruning path."""
    return "(a,b,c,d," + ",".join(f"x{i}" for i in range(n_extra)) + ");"


def _caterpillar(order: list[str], length: float | None = None) -> str:
    """A fully nested (rooted, binary) caterpillar over `order`: the first two
    names form the deepest cherry, each later name joins one level up."""
    bl = "" if length is None else f":{length}"
    head = "(" * (len(order) - 1) + f"{order[0]}{bl},{order[1]}{bl})"
    body = "".join(f"{bl},{name}{bl})" for name in order[2:])
    return head + body + ";"


def _caterpillar_splits(order: list[str]) -> set[frozenset[str]]:
    """The non-trivial splits of `_caterpillar(order)`, written out by hand.

    Every internal edge of a caterpillar separates a prefix of `order` from
    the rest. Canonical form is the side without the smallest name. This is
    an oracle independent of `canonical_splits`: no tree is walked.
    """
    taxa = frozenset(order)
    ref = min(order)
    out = set()
    for k in range(2, len(order) - 1):
        prefix = frozenset(order[:k])
        out.add(prefix if ref not in prefix else taxa - prefix)
    return out


# --------------------------------------------------------------------------
# Defects, all fixed
#
# Each is three pieces. A module-scoped fixture takes every measurement once
# and asserts nothing. One test holds every exact-value check, refusal check
# and control on the instrument. The other holds the bound.

_FOUR = "((a,b),(c,d));"


@pytest.fixture(scope="module")
def redundant_brackets_work():
    """Steps for compare_trees on D = 600 and 1,200 redundant brackets, and on
    the pruning path (a star of 2,000 and 4,000 extra tips) as the metric's
    linear reference. Warm-up first: imports and caches are paid once."""
    server.compare_trees(_redundant_brackets(10), _FOUR)
    server.compare_trees(_star_with_extra_tips(10), _FOUR)
    return {
        "deep": [
            _steps_executed(server.compare_trees, _redundant_brackets(d), _FOUR)
            for d in (600, 1200)
        ],
        "star": [
            _steps_executed(server.compare_trees, _star_with_extra_tips(n), _FOUR)
            for n in (2000, 4000)
        ],
    }


def test_redundant_brackets_compare_exactly_and_the_metric_reads_linear_as_two(
    redundant_brackets_work,
):
    """The valid path behind the bound below, exact at both sizes measured,
    and the step counter reading about 2 on a path the source states is
    linear (pruning a larger tree to the shared taxa)."""
    expected = {
        "robinson_foulds": 1,
        "normalised_robinson_foulds": 1.0,
        "identical_topology": False,
        "n_shared_clades": 0,
        "only_in_a": [],
        "only_in_b": ["c|d"],
        "shared_taxa": 4,
        "warnings": [],
    }
    (_, result_d), (_, result_2d) = redundant_brackets_work["deep"]
    assert result_d == expected
    assert result_2d == expected
    # The trees really are D levels deep: the brackets were not collapsed.
    edges = parse_newick(_redundant_brackets(600)).get_edge_vector(include_root=False)
    assert len(edges) == 600 - 1 + 4

    (star_d, star_result), (star_2d, _) = redundant_brackets_work["star"]
    assert star_result["robinson_foulds"] == 1
    assert star_result["shared_taxa"] == 4
    assert star_result["warnings"][0]["only_in_a"] == sorted(
        f"x{i}" for i in range(2000)
    )
    assert 1.8 <= star_2d / star_d <= 2.5, (star_d, star_2d)


def test_redundant_brackets_cost_compare_trees_work_linear_in_their_depth(
    redundant_brackets_work,
):
    """Wrapping four tips in D redundant brackets adds D single-child edges.
    None of them is a split, but `canonical_splits` collected `edge.tips()` for
    each, and cogent3 finds the tips by walking the edge's whole subtree: work
    sum(D - k) = D^2 / 2 node visits for a 2D + 8 character input.
    `MAX_SHARED_TAXA` caps taxa, not edges, so nothing bounded D: a 100 KB
    tree held `_ENGINE_LOCK` for 104 s.

    Doubling the depth should about double the work. It was about 3.7x at
    these sizes (4x in the limit).
    """
    (steps_d, _), (steps_2d, _) = redundant_brackets_work["deep"]
    assert steps_2d / steps_d <= 2.5, (steps_d, steps_2d, steps_2d / steps_d)


_MANY_TREES = "ab;" * 300_000


@pytest.fixture(scope="module")
def two_trees_memory():
    """`_two_trees`' peak on two long trees, and on 300,000 short ones."""
    two_long = (
        "(" + ",".join(f"t{i}" for i in range(70_000)) + ");\n"
        "(" + ",".join(f"u{i}" for i in range(70_000)) + ");\n"
    )
    return {
        "two_long": two_long,
        "valid": _peak_bytes(server._two_trees, two_long),
        "refused": _peak_bytes(server._two_trees, _MANY_TREES),
    }


def test_a_trees_file_is_split_exactly_and_many_trees_are_refused(
    tmp_path, two_trees_memory
):
    """The valid path and the refusal behind the bound below: real files
    through the real tool, then `_two_trees`' own outputs as measured, with
    the valid split inside the bound the refusal is held to."""
    refused = tmp_path / "many.nwk"
    refused.write_text(_MANY_TREES, encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        server.compare_trees(trees_path=str(refused))
    assert str(caught.value) == (
        "trees_path must hold exactly two Newick trees (each ending in ';'), "
        "tree A then tree B; found 300000."
    )
    accepted = tmp_path / "two.nwk"
    accepted.write_text("((a,b),(c,d),e);\n((a,c),(b,d),e);\n", encoding="utf-8")
    assert server.compare_trees(trees_path=str(accepted)) == {
        "robinson_foulds": 4,
        "normalised_robinson_foulds": 1.0,
        "identical_topology": False,
        "n_shared_clades": 0,
        # Canonical sides leave out the smallest name, a: {a,b} is c|d|e.
        "only_in_a": ["c|d", "c|d|e"],
        "only_in_b": ["b|d", "b|d|e"],
        "shared_taxa": 5,
        "warnings": [],
    }

    two_long = two_trees_memory["two_long"]
    peak_ok, trees = two_trees_memory["valid"]
    first, second = two_long.split("\n")[:2]
    assert trees == (first, second)
    assert peak_ok <= 4 * len(two_long), (peak_ok, peak_ok / len(two_long))

    _, outcome = two_trees_memory["refused"]
    assert type(outcome) is ValueError
    assert str(outcome).startswith("trees_path must hold exactly two Newick trees")


def test_a_trees_file_with_many_trees_is_refused_within_a_memory_bound(
    two_trees_memory,
):
    """`compare_trees(trees_path=...)` refuses any file not holding exactly two
    trees. `_two_trees` decided that by keeping every ';'-separated piece and
    only then counting them: a 900 KB file of 300,000 trees peaked at about
    31 MB, and one at the 32 MiB input cap at over a gigabyte. Past two, a
    tree is now counted and not kept, so the refusal costs no more than the
    valid split does.
    """
    peak_refused, _ = two_trees_memory["refused"]
    assert peak_refused <= 4 * len(_MANY_TREES), (
        peak_refused,
        peak_refused / len(_MANY_TREES),
    )


_FAR_PAST_THE_TIP_CAP = (10 * MAX_TAXA, 20 * MAX_TAXA)


@pytest.fixture(scope="module")
def simulate_nodes_built():
    """Nodes built by simulate_alignment at the tip cap (through the real
    engine), one past it, and 10x and 20x past it."""

    def tree(n_tips: int) -> str:
        return _caterpillar([f"t{i}" for i in range(n_tips)], length=0.05)

    out = {
        "at_cap": _count_nodes_built(
            server.simulate_alignment, tree(MAX_TAXA), length=12, seed=3
        )
    }
    for n_tips in (MAX_TAXA + 1, *_FAR_PAST_THE_TIP_CAP):
        out[n_tips] = _count_nodes_built(server.simulate_alignment, tree(n_tips))
    return out


def test_simulate_alignment_takes_a_tree_at_the_tip_cap_and_refuses_past_it(
    simulate_nodes_built,
):
    """The valid path behind the bound below, through the real engine: a fully
    nested 200-tip caterpillar simulates, every tip a row of the asked length.
    Every tree past the cap is refused, naming the range."""
    built_at_cap, result = simulate_nodes_built["at_cap"]
    assert isinstance(result, dict), result
    lines = result["fasta"].splitlines()
    rows = dict(zip(lines[0::2], lines[1::2], strict=True))
    assert sorted(rows) == sorted(f">t{i}" for i in range(MAX_TAXA))
    assert {len(s) for s in rows.values()} == {12}
    assert result["alignment"]["n_taxa"] == MAX_TAXA
    assert result["alignment"]["n_sites"] == 12
    # The counter sees the tree that is built: 2n - 1 nodes.
    assert built_at_cap >= 2 * MAX_TAXA - 1

    for n_tips in (MAX_TAXA + 1, *_FAR_PAST_THE_TIP_CAP):
        _, refused = simulate_nodes_built[n_tips]
        assert type(refused) is ValueError, (n_tips, refused)
        assert str(refused).startswith(
            f"The tree has {n_tips} tips; simulate_alignment takes 4-200, "
        )


def test_simulate_alignment_refuses_a_tree_past_the_tip_cap_without_building_it(
    simulate_nodes_built,
):
    """`simulate_alignment` takes 4-200 tips, and counted them by building the
    whole tree twice: 7,998 nodes for 2,000 tips, 15,998 for 4,000, all to say
    "takes 4-200". A 50,000-tip star (330 KB) peaked at 50 MB. The tips are
    now counted from the text, so the nodes a refusal builds do not depend on
    how far past the cap the input goes: no more than one just past it.
    """
    built_one_over, _ = simulate_nodes_built[MAX_TAXA + 1]
    built_far = {n: simulate_nodes_built[n][0] for n in _FAR_PAST_THE_TIP_CAP}
    assert max(built_far.values()) <= built_one_over, (built_one_over, built_far)


_TOO_MANY_RECORDS = "".join(f">n{i}\nA\n" for i in range(100_000))


@pytest.fixture(scope="module")
def load_memory():
    """`_load`'s peak on a valid 200 x 4,000 alignment, and infer_tree's on a
    100,000-record FASTA of about the same size."""
    rng = random.Random(7)
    rows = {
        f"t{i}": "".join(rng.choice("ACGT") for _ in range(4000))
        for i in range(MAX_TAXA)
    }
    valid = "".join(
        f">{nm}\n" + "\n".join(s[j : j + 60] for j in range(0, len(s), 60)) + "\n"
        for nm, s in rows.items()
    )
    return {
        "rows": rows,
        "valid_text": valid,
        "valid": _peak_bytes(server._load, valid),
        "refused": _peak_bytes(server.infer_tree, fasta=_TOO_MANY_RECORDS),
    }


def test_a_cap_sized_alignment_loads_exactly_and_too_many_records_are_refused(
    load_memory,
):
    """The valid path behind the bound below, exact and inside the bound the
    refusal is held to, and the refusal itself, through the real tool."""
    peak_ok, loaded = load_memory["valid"]
    assert loaded == load_memory["rows"]
    valid = load_memory["valid_text"]
    assert peak_ok <= 4 * len(valid), (peak_ok, peak_ok / len(valid))

    _, outcome = load_memory["refused"]
    assert type(outcome) is AlignmentError
    assert str(outcome) == (
        f"Got 100000 sequences; this server caps at {MAX_TAXA}. Bootstrap cost "
        "grows with taxon count and the server is synchronous."
    )


def test_every_tool_with_a_sequence_cap_refuses_before_reading_the_records():
    """All of them, through the public functions, each inside the bound; and
    the count is of headers, not of '>' characters."""
    refusal = f"Got 100000 sequences; this server caps at {MAX_TAXA}."
    for fn, kwargs in (
        (server.infer_tree, {}),
        (server.select_substitution_model, {}),
        (server.align_sequences, {}),
        (server.map_positions, {"aligned": False, "sequence": "n0", "position": 1}),
    ):
        peak, outcome = _peak_bytes(fn, fasta=_TOO_MANY_RECORDS, **kwargs)
        assert type(outcome) is AlignmentError, (fn.__name__, outcome)
        assert str(outcome).startswith(refusal), (fn.__name__, outcome)
        assert peak <= 4 * len(_TOO_MANY_RECORDS), (fn.__name__, peak)

    # Reading a column off a finished alignment has no such cap.
    read = server.map_positions(
        aligned=True, fasta=_TOO_MANY_RECORDS, sequence="n7", position=1
    )
    assert len(read["rows"]) == 100_000

    # At the cap, with a '>' in every description and none of them a header.
    # The spaces and the mixed line ends are ones `parse_fasta` reads past.
    arrows = "".join(
        f"\x0b >t{i} a->b >c{end}ACGT{end}{end}"
        for i, end in zip(range(MAX_TAXA), itertools.cycle(("\n", "\r", "\r\n")))
    )
    assert arrows.count(">") == 3 * MAX_TAXA
    assert list(server._load(arrows)) == [f"t{i}" for i in range(MAX_TAXA)]
    # The count alone: past it, `validate` would refuse with the same words.
    refuse_too_many_records(arrows)
    with pytest.raises(AlignmentError, match="Got 201 sequences; this server caps"):
        refuse_too_many_records(arrows + ">one_more\nACGT\n")


def test_splits_match_a_walk_of_every_subtree_on_random_trees():
    """`canonical_splits` joins the tips of an edge's children. The oracle is
    the definition: the tips found by walking down from each edge."""

    def by_walking(tree, names):
        tips, ref = frozenset(names), min(names)
        out = set()
        for edge in tree.get_edge_vector(include_root=False):
            below = frozenset(t.name for t in edge.tips()) or {edge.name}
            side = frozenset(below if ref not in below else tips - below)
            if 2 <= len(side) <= len(tips) - 2:
                out.add(side)
        return out

    rng = random.Random(11)
    seen_bracket = seen_polytomy = 0
    for _ in range(200):
        names = [f"t{i}" for i in range(rng.randint(4, 14))]
        nodes = list(names)
        rng.shuffle(nodes)
        while len(nodes) > 3:
            k = rng.choice((1, 2, 2, 3))
            seen_bracket += k == 1
            seen_polytomy += k == 3
            joined = "(" + ",".join(nodes.pop() for _ in range(k)) + ")"
            nodes.insert(rng.randrange(len(nodes) + 1), joined)
        tree = parse_newick("(" + ",".join(nodes) + ");")
        assert canonical_splits(tree, names) == by_walking(tree, names)
    assert seen_bracket > 50
    assert seen_polytomy > 50


def test_too_many_sequences_are_refused_within_a_memory_bound(load_memory):
    """The tree tools take at most 200 sequences, and refuse more in
    `validate`. By then `parse_fasta` had split the whole text into lines and
    built a dict entry for every record: a 990 KB FASTA of 100,000 one-residue
    records peaked at about 16 MB to say "caps at 200", and one at the 32 MiB
    input cap at over half a gigabyte. The headers are now counted first.
    """
    peak_refused, _ = load_memory["refused"]
    assert peak_refused <= 4 * len(_TOO_MANY_RECORDS), (
        peak_refused,
        peak_refused / len(_TOO_MANY_RECORDS),
    )


# --------------------------------------------------------------------------
# Guards that hold today


def test_caterpillars_nested_to_the_shared_taxa_cap_compare_exactly():
    """Two 1,000-tip caterpillars, each nested 999 levels deep, at exactly
    `MAX_SHARED_TAXA`: no recursion limit is hit, and every number in the
    result matches splits written out by hand. One more shared taxon is
    refused, before any split is built.
    """
    n = MAX_SHARED_TAXA
    order = [f"t{i:04d}" for i in range(n)]

    # The same caterpillar read from the other end is the same unrooted tree.
    same = server.compare_trees(_caterpillar(order), _caterpillar(order[::-1]))
    assert same == {
        "robinson_foulds": 0,
        "normalised_robinson_foulds": 0.0,
        "identical_topology": True,
        "n_shared_clades": n - 3,
        "only_in_a": [],
        "only_in_b": [],
        "shared_taxa": n,
        "warnings": [],
    }

    # Swap the first tip with the middle one. A prefix that holds both (k > 500)
    # is a split of both trees; a shorter one holds t0000 in A and t0500 in B,
    # so it differs. Shared: k = 501 .. n-2, i.e. n - 502 = 498 splits.
    half = n // 2
    swapped = [order[half], *order[1:half], order[0], *order[half + 1 :]]
    expected_a = _caterpillar_splits(order)
    expected_b = _caterpillar_splits(swapped)
    result = server.compare_trees(_caterpillar(order), _caterpillar(swapped))
    rf = len(expected_a ^ expected_b)
    assert len(expected_a & expected_b) == n - half - 2 == 498
    assert rf == 2 * ((n - 3) - 498) == 998
    assert result == {
        "robinson_foulds": rf,
        "normalised_robinson_foulds": rf / (2 * (n - 3)),
        "identical_topology": False,
        "n_shared_clades": len(expected_a & expected_b),
        "only_in_a": sorted(format_split(s) for s in expected_a - expected_b),
        "only_in_b": sorted(format_split(s) for s in expected_b - expected_a),
        "shared_taxa": n,
        "warnings": [],
    }

    # Negative half: one taxon past the cap.
    over = [f"t{i:04d}" for i in range(n + 1)]
    with pytest.raises(ValueError) as caught:
        server.compare_trees(_caterpillar(over), _caterpillar(over[::-1]))
    assert str(caught.value) == (
        f"The trees share {n + 1} taxa; compare_trees caps at {n}, because the "
        "clades it builds and lists grow with the square of that number. Prune "
        "both trees to the taxa that matter first."
    )


def test_newick_supported_nests_every_split_at_max_taxa():
    """`infer_tree`'s `newick_supported` is built by `splits_to_newick`, which
    renders recursively. At `MAX_TAXA` the deepest possible family of splits,
    a caterpillar's 197, nests 198 levels; the string comes out exact and
    parses back to the same splits. An incompatible pair is still refused.
    """
    order = [f"t{i:03d}" for i in range(MAX_TAXA)]
    splits = _caterpillar_splits(order)
    assert len(splits) == MAX_TAXA - 3

    text = splits_to_newick(order, splits)
    # Built independently: canonical sides are the suffixes {t_k .. t_199};
    # each nests the next, with t_k beside it; t000 and t001 hang at the root.
    expected = f"({order[-2]},{order[-1]})"
    for k in range(MAX_TAXA - 3, 1, -1):
        expected = f"({expected},{order[k]})"
    expected = f"({expected},{order[0]},{order[1]});"
    assert text == expected
    assert canonical_splits(parse_newick(text), order) == splits

    clash = {frozenset(order[1:3]), frozenset(order[2:4])}
    with pytest.raises(ValueError) as caught:
        splits_to_newick(order, clash)
    assert str(caught.value) == (
        "splits t001|t002 and t002|t003 are not compatible: no single tree "
        "contains both."
    )


def test_map_column_work_is_at_most_linear_in_the_number_of_columns():
    """At a gap, `map_column` finds the nearest residue on each side. With
    every row a gap from column 2 to the second-last, that search crosses half
    of every row, so doubling the columns may at most double the work. An
    index rebuilt per column, or a walk per residue, would square it.

    Only a ceiling, no floor: since #164, `map_column` counts with
    `str.count`, in C, so the Python steps this counter sees no longer grow
    with the columns at all (183 at both sizes). Asserting that they grow
    would pin an implementation, not a cost.
    """
    n_rows = 10

    def rows(n_cols: int) -> dict[str, str]:
        return {f"s{i}": "A" + "-" * (n_cols - 2) + "C" for i in range(n_rows)}

    def expected(n_cols: int) -> dict:
        col = n_cols // 2
        lo, hi = col - 1 - 5, col - 1 + 6
        return {
            "column": col,
            "n_columns": n_cols,
            "query": {"sequence": None, "position": None, "column": col},
            "rows": {
                f"s{i}": {"position": None, "residue": "-", "between": [1, 2]}
                for i in range(n_rows)
            },
            "window": {
                "columns": [lo + 1, hi],
                "rows": {f"s{i}": "-" * (hi - lo) for i in range(n_rows)},
            },
        }

    map_column(rows(100), None, None, 50)  # warm-up
    small, out_small = _steps_executed(map_column, rows(1000), None, None, 500)
    large, out_large = _steps_executed(map_column, rows(2000), None, None, 1000)
    assert out_small == expected(1000)
    assert out_large == expected(2000)
    # Negative half: a column past the end is refused, not clamped.
    with pytest.raises(AlignmentError) as caught:
        map_column(rows(1000), None, None, 1001)
    assert str(caught.value) == (
        "column must be 1-1000 (the alignment has 1000 columns); got 1001."
    )
    assert large / small <= 2.5, (small, large, large / small)


def test_the_counters_measure_what_they_claim():
    """The counters are the tests' instruments; each is checked against a
    quantity known in advance, so a counter that reads 0 or saturates cannot
    pass the bounds above vacuously."""

    def loop(n: int) -> int:
        total = 0
        for i in range(n):
            total += i
        return total

    def one_line(n: int) -> int:
        return next((i for i in range(n) if i == n - 1), -1)

    loop(1)
    one_line(1)
    steps_100, r100 = _steps_executed(loop, 100)
    steps_200, r200 = _steps_executed(loop, 200)
    assert (r100, r200) == (4950, 19900)
    # Per iteration: a LINE for the `for`, a LINE for the body and a JUMP back,
    # so 100 more iterations are exactly 300 more steps.
    assert steps_200 - steps_100 == 300

    # A loop on one line raises one LINE event in all, but still a JUMP per
    # iteration: 100 more iterations are at least 100 more steps.
    flat_100, f100 = _steps_executed(one_line, 100)
    flat_200, f200 = _steps_executed(one_line, 200)
    assert (f100, f200) == (99, 199)
    assert flat_200 - flat_100 >= 100

    peak, buf = _peak_bytes(bytearray, 4 << 20)
    assert len(buf) == 4 << 20
    assert 4 << 20 <= peak <= (4 << 20) + (64 << 10)

    def boom() -> None:
        raise AlignmentError("x")

    _, raised = _peak_bytes(boom)
    assert type(raised) is AlignmentError


def test_the_node_counter_sees_one_build_per_parse():
    """`_count_nodes_built` against trees whose node count is known: a
    caterpillar on n tips has 2n - 1 nodes, and `parse_newick` builds it once
    (`make_tree`; `_raw_tip_labels` reads the text and builds nothing)."""
    from cogent3.core.tree import PhyloNode

    original = PhyloNode.__init__
    for n in (4, 50):
        built, tree = _count_nodes_built(
            parse_newick, _caterpillar([f"t{i}" for i in range(n)])
        )
        assert len(tree.get_tip_names()) == n
        assert built == 2 * n - 1
    # Restored afterwards, so nothing outside a measurement is counted.
    assert PhyloNode.__init__ is original


def test_a_redundant_bracket_tree_names_no_extra_taxa(tmp_path):
    """The deep trees above are valid input, read the same inline and from a
    file: the depth adds edges and no tips."""
    deep = _redundant_brackets(2000)
    path = tmp_path / "pair.nwk"
    path.write_text(deep + "\n((a,c),(b,d));\n", encoding="utf-8")
    from_file = server.compare_trees(trees_path=str(path))
    inline = server.compare_trees(deep, "((a,c),(b,d));")
    assert (
        from_file
        == inline
        == {
            "robinson_foulds": 1,
            "normalised_robinson_foulds": 1.0,
            "identical_topology": False,
            "n_shared_clades": 0,
            "only_in_a": [],
            "only_in_b": ["b|d"],
            "shared_taxa": 4,
            "warnings": [],
        }
    )
    assert sorted(parse_newick(deep).get_tip_names()) == ["a", "b", "c", "d"]
    with pytest.raises(ValueError) as caught:
        server.compare_trees(_redundant_brackets(2000), "((a,b),c);")
    assert str(caught.value) == (
        "Only 3 shared taxa; at least 4 are needed for an unrooted tree to have "
        "any internal edge to compare."
    )
