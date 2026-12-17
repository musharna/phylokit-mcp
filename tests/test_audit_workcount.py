"""Work-count guards for the hot paths: how many engine searches, MAFFT
launches, ModelFinder runs and per-character checks a call does, as a function
of its input, and that a refused call does none of the expensive work.

Counts, never seconds. `benchmarks/perf/ratchet.py` (`test_perf_ratchet.py`)
already locks the total work of each tool on ONE fixed happy-path input; it
cannot see work that grows with an argument (replicates, taxa, sites, distinct
characters), and it never runs a refusal. These tests cover those two gaps.

Every boundary counted here is driven for real at least once: IQ-TREE through
piqtree (`build_tree`, `model_finder`, `simulate_alignment`) and the MAFFT
binary, counted at `subprocess.Popen.__init__` so any route to a process is
seen. The scripted engine stands in only where the count must reach 1000
replicates, which real IQ-TREE cannot do in a unit test.

Like `test_align.py`, the MAFFT tests FAIL when MAFFT is not on PATH rather
than skip: a skipped launch count is green on a machine that cannot launch.

Tests marked `xfail(strict=True)` reproduce a defect: they pass when it is
fixed, and strict makes that pass a failure until the mark is removed.
"""

from __future__ import annotations

import collections
import os
import subprocess
from pathlib import Path

import pytest
from cogent3 import make_tree
from cogent3.core.tree import PhyloNode

from phylokit_mcp import alignment, engine, roots, server
from phylokit_mcp.alignment import (
    MAX_SITES,
    AlignmentError,
    parsimony_informative,
    validate,
)
from phylokit_mcp.inputs import InputFileError, PathOutsideRootsError
from phylokit_mcp.splits import MAX_SHARED_TAXA

from .conftest import TRUE_CLADES, TRUE_NEWICK

# Four unaligned sequences with shared variation: MAFFT aligns them without
# gaps, and the result clears infer_tree's own checks.
UNALIGNED = ">a\nACGTACGTAA\n>b\nACGTTCGTAA\n>c\nACGAACGTTA\n>d\nACGAACGATA\n"
ONE_MAFFT_RUN = {"mafft": 1, "mafft --version": 1}


# --------------------------------------------------------------------------
# Counters
# --------------------------------------------------------------------------


@pytest.fixture
def launches(monkeypatch) -> collections.Counter[str]:
    """Every process the code under test starts, keyed as the ratchet keys
    them: the executable's base name, plus ` --version` for a version probe."""
    seen: collections.Counter[str] = collections.Counter()
    real_init = subprocess.Popen.__init__

    def counting_init(self, args, *a, **kw):
        argv = [args] if isinstance(args, str | os.PathLike) else list(args)
        key = os.path.basename(str(argv[0]))
        if "--version" in argv[1:]:
            key += " --version"
        seen[key] += 1
        real_init(self, args, *a, **kw)

    monkeypatch.setattr(subprocess.Popen, "__init__", counting_init)
    return seen


def _count_engine(monkeypatch, name: str) -> collections.Counter[str]:
    """Count calls to piqtree's `name`, still running the real function."""
    pt = engine.piqtree()
    real = getattr(pt, name)
    seen: collections.Counter[str] = collections.Counter()

    def counting(*args, **kwargs):
        seen[name] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(pt, name, counting)
    return seen


class _ScriptedEngine:
    """piqtree with `build_tree` returning the true tree, so a call can be
    asked for 1000 replicates. Records each call's keyword arguments."""

    __version__ = "scripted"

    def __init__(self) -> None:
        self.build_tree_kwargs: list[dict] = []

    def build_tree(self, aln, model, **kwargs):
        self.build_tree_kwargs.append(kwargs)
        tree = make_tree(TRUE_NEWICK)
        tree.params["lnL"] = -1000.0
        return tree


@pytest.fixture
def scripted(monkeypatch) -> _ScriptedEngine:
    fake = _ScriptedEngine()
    monkeypatch.setattr(engine, "_piqtree", fake)
    return fake


def _refusal(call, *args, **kwargs) -> tuple[type, str]:
    """The exception a call raises, as (type, message)."""
    try:
        call(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - returned whole, type and text
        return type(exc), str(exc)
    raise AssertionError(f"{call.__name__} did not refuse {args!r} {kwargs!r}")


# --------------------------------------------------------------------------
# infer_tree: one ML search, plus one per nonparametric replicate
# --------------------------------------------------------------------------


def test_the_real_bootstrap_runs_one_search_per_replicate_plus_the_ml_tree(
    monkeypatch, launches, fasta_easy
):
    """Real IQ-TREE. 20 replicates are 21 `build_tree` calls, every one with
    the same engine seed, and no process is started (IQ-TREE runs in-process)."""
    seen = _count_engine(monkeypatch, "build_tree")
    seeds: list[int] = []
    counted = engine.piqtree().build_tree

    def record_seed(*args, **kwargs):
        seeds.append(kwargs["rand_seed"])
        return counted(*args, **kwargs)

    monkeypatch.setattr(engine.piqtree(), "build_tree", record_seed)
    result = server.infer_tree(fasta_easy, model="JC", replicates=20, seed=3)
    assert result["support"]["replicates"] == 20
    assert {c["clade"] for c in result["support"]["clades"]} == TRUE_CLADES
    assert seen == {"build_tree": 21}
    assert seeds == [3] * 21
    assert launches == {}


@pytest.mark.parametrize("replicates", [20, 137, 1000])
def test_search_count_is_replicates_plus_one_at_every_size(
    scripted, launches, fasta_easy, replicates
):
    """Scripted engine, to reach 1000. The count is linear in `replicates`
    with slope exactly one: no replicate is searched twice and none skipped."""
    result = server.infer_tree(fasta_easy, model="JC", replicates=replicates, seed=1)
    assert result["support"]["replicates"] == replicates
    assert len(scripted.build_tree_kwargs) == replicates + 1
    # Every replicate recovered the scripted tree, so every clade is at 1.0:
    # the replicates were counted, not just launched.
    assert {c["support"] for c in result["support"]["clades"]} == {1.0}
    assert launches == {}


def test_ufboot_is_one_search_whatever_the_replicate_count(monkeypatch, fasta_easy):
    """Real IQ-TREE. UFBoot2 samples its replicates inside the ML search, so
    1000 and 2000 replicates are each ONE `build_tree` call, carrying the
    count. A regression to a per-replicate loop would be 1001 calls."""
    seen = _count_engine(monkeypatch, "build_tree")
    asked: list[int] = []
    counted = engine.piqtree().build_tree

    def record(*args, **kwargs):
        asked.append(kwargs.get("bootstrap_replicates"))
        return counted(*args, **kwargs)

    monkeypatch.setattr(engine.piqtree(), "build_tree", record)
    for n in (1000, 2000):
        r = server.infer_tree(
            fasta_easy, model="JC", support_method="ufboot", replicates=n, seed=1
        )
        assert r["support"]["replicates"] == n
        assert r["support"]["method"].startswith("ultrafast bootstrap")
    assert seen == {"build_tree": 2}
    assert asked == [1000, 2000]


SIGNAL_FREE = "".join(f">{t}\nACGTACGTAC\n" for t in "ABCD")


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"replicates": 19},
            "replicates must be between 20 and 1000, got 19.",
        ),
        (
            {"support_method": "ufboot", "replicates": 999},
            "ufboot replicates must be between 1000 and 10000, got 999.",
        ),
        ({"seed": -1}, "seed must be an integer between 0 and 2147483647"),
        ({"model": "LG+G"}, "Model 'LG+G' is a protein model but sequence_type"),
        ({"support_method": "nope"}, "support_method must be one of"),
    ],
    ids=["replicates", "ufboot-replicates", "seed", "model", "method"],
)
def test_a_refused_infer_tree_runs_no_search(scripted, fasta_easy, kwargs, expected):
    """Every argument check runs before the ML search (server.py says so).
    Counted on the engine, not inferred from the message."""
    args = {"model": "JC", "replicates": 20, **kwargs}
    kind, message = _refusal(server.infer_tree, fasta_easy, **args)
    assert issubclass(kind, ValueError)
    assert message.startswith(expected)
    assert scripted.build_tree_kwargs == []
    # Positive control: the same alignment with valid arguments searches 21 times.
    server.infer_tree(fasta_easy, model="JC", replicates=20)
    assert len(scripted.build_tree_kwargs) == 21


def test_a_signal_free_alignment_runs_no_search(scripted, fasta_easy):
    kind, message = _refusal(server.infer_tree, SIGNAL_FREE, model="JC", replicates=20)
    assert kind is AlignmentError
    assert message.startswith(
        "This alignment carries no phylogenetic signal. All 4 sequences are identical."
    )
    assert scripted.build_tree_kwargs == []
    server.infer_tree(fasta_easy, model="JC", replicates=20)
    assert len(scripted.build_tree_kwargs) == 21


# --------------------------------------------------------------------------
# select_substitution_model: one ModelFinder run, none on a refusal
# --------------------------------------------------------------------------


@pytest.fixture
def model_finder_runs(monkeypatch) -> collections.Counter[str]:
    engine.piqtree()
    from piqtree.iqtree import _model_finder as mf

    real = mf.iq_model_finder
    seen: collections.Counter[str] = collections.Counter()

    def counting(*args, **kwargs):
        seen["iq_model_finder"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(mf, "iq_model_finder", counting)
    return seen


def test_model_selection_runs_model_finder_once_for_every_criterion(
    model_finder_runs, launches, fasta_easy
):
    """Real ModelFinder. One run serves the ranking AND `best_by_criterion`
    for all three criteria; rescoring per criterion would be three runs."""
    r = server.select_substitution_model(fasta_easy, criterion="BIC", top_n=3)
    assert set(r["best_by_criterion"]) == {"AIC", "AICc", "BIC"}
    assert len(r["ranking"]) == 3
    assert r["n_models_compared"] > 3
    assert model_finder_runs == {"iq_model_finder": 1}
    assert launches == {}


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"criterion": "XIC"}, "criterion must be one of ('AIC', 'AICc', 'BIC')"),
        ({"top_n": "3"}, "top_n must be an integer"),
        ({"seed": 2**31}, "seed must be an integer between 0 and 2147483647"),
        ({"models": []}, "models is empty; omit it to rank every model."),
        ({"sequence_type": "rna"}, "Unknown sequence_type 'rna'."),
    ],
    ids=["criterion", "top_n", "seed", "models", "sequence_type"],
)
def test_a_refused_model_selection_runs_no_model_finder(
    model_finder_runs, fasta_easy, kwargs, expected
):
    kind, message = _refusal(server.select_substitution_model, fasta_easy, **kwargs)
    assert issubclass(kind, ValueError)
    assert message.startswith(expected)
    assert model_finder_runs == {}
    # Positive control, in the same test: a valid call runs it exactly once.
    server.select_substitution_model(fasta_easy, top_n=1)
    assert model_finder_runs == {"iq_model_finder": 1}


# --------------------------------------------------------------------------
# simulate_alignment: one AliSim call, none on a refusal
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("newick", "length", "expected"),
    [
        (TRUE_NEWICK, 0, "length must be an integer between 1 and 100000, got 0."),
        (TRUE_NEWICK, MAX_SITES + 1, "length must be an integer between 1 and"),
        ("((a:1,b:1):1,(c:1,d):1);", 50, "1 edge(s) have no branch length"),
        ("((a:1,b:1):1,(c:1,d:-1):1);", 50, "1 branch length(s) are not finite"),
        ("(a:1,b:1,c:1);", 50, "The tree has 3 tips; simulate_alignment takes 4-200"),
    ],
    ids=["length-0", "length-cap", "no-length", "negative", "three-tips"],
)
def test_a_refused_simulation_never_reaches_the_engine(
    monkeypatch, newick, length, expected
):
    seen = _count_engine(monkeypatch, "simulate_alignment")
    kind, message = _refusal(
        server.simulate_alignment, newick, model="JC", length=length
    )
    assert issubclass(kind, ValueError)
    assert message.startswith(expected)
    assert seen == {}
    ok = server.simulate_alignment(TRUE_NEWICK, model="JC", length=50, seed=1)
    assert ok["alignment"]["n_sites"] == 50
    assert seen == {"simulate_alignment": 1}


# --------------------------------------------------------------------------
# compare_trees: splits built once per tree, never past the cap
# --------------------------------------------------------------------------


@pytest.fixture
def split_work(monkeypatch) -> collections.Counter[str]:
    seen: collections.Counter[str] = collections.Counter()
    real_splits = server.canonical_splits
    real_sub = PhyloNode.get_sub_tree

    def splits(*args, **kwargs):
        seen["canonical_splits"] += 1
        return real_splits(*args, **kwargs)

    def sub_tree(self, *args, **kwargs):
        seen["get_sub_tree"] += 1
        return real_sub(self, *args, **kwargs)

    monkeypatch.setattr(server, "canonical_splits", splits)
    monkeypatch.setattr(PhyloNode, "get_sub_tree", sub_tree)
    return seen


def _star(n: int, extra: str = "") -> str:
    return "(" + ",".join(f"t{i}" for i in range(n)) + extra + ");"


def test_compare_trees_builds_no_splits_past_the_shared_taxon_cap(split_work):
    """The cap exists because split construction is quadratic in the shared
    taxa (splits.py); a refusal that came after it would not bound anything."""
    kind, message = _refusal(
        server.compare_trees, _star(MAX_SHARED_TAXA + 1), _star(MAX_SHARED_TAXA + 1)
    )
    assert kind is ValueError
    assert message.startswith("The trees share 1001 taxa; compare_trees caps at 1000")
    assert split_work == {}
    # Positive control: exactly at the cap, one split set per tree.
    r = server.compare_trees(_star(MAX_SHARED_TAXA), _star(MAX_SHARED_TAXA))
    assert r["shared_taxa"] == MAX_SHARED_TAXA
    assert r["robinson_foulds"] == 0
    assert split_work == {"canonical_splits": 2}


def test_compare_trees_prunes_only_a_tree_that_has_extra_taxa(split_work):
    same = server.compare_trees("((a,b),(c,d),e);", "((a,c),(b,d),e);")
    assert same["robinson_foulds"] == 4
    assert split_work == {"canonical_splits": 2}
    split_work.clear()
    one_extra = server.compare_trees("((a,b),(c,d),(e,x));", "((a,b),(c,d),e);")
    assert one_extra["shared_taxa"] == 5
    assert one_extra["warnings"][0]["only_in_a"] == ["x"]
    assert split_work == {"canonical_splits": 2, "get_sub_tree": 1}


# --------------------------------------------------------------------------
# Per-character and per-cell work
# --------------------------------------------------------------------------


@pytest.fixture
def fresh_accepts_cache():
    alignment._accepts.cache_clear()
    yield
    alignment._accepts.cache_clear()


@pytest.mark.parametrize(("n_taxa", "n_sites"), [(4, 10), (200, 5000)])
def test_the_alphabet_check_asks_cogent3_once_per_distinct_character(
    fresh_accepts_cache, n_taxa, n_sites
):
    """Not once per cell: 4 x 10 and 200 x 5000 both make exactly 4 cogent3
    checks, one per letter, and a second validation makes none."""
    row = ("ACGT" * n_sites)[:n_sites]
    validate({f"s{i}": row for i in range(n_taxa)}, "dna")
    info = alignment._accepts.cache_info()
    assert (info.misses, info.hits) == (4, 0)
    validate({f"s{i}": row for i in range(n_taxa)}, "dna")
    assert alignment._accepts.cache_info().misses == 4
    # Positive control: a fifth, rejected letter is checked once more, and named.
    kind, message = _refusal(validate, {f"s{i}": row[:-1] + "*" for i in range(4)})
    assert kind is AlignmentError
    assert message.startswith("Unrecognised characters for dna: ['*'].")
    assert alignment._accepts.cache_info().misses == 5


class _CountingRows(dict):
    """An alignment that counts how often a row is looked up by name."""

    lookups = 0

    def __getitem__(self, key):
        type(self).lookups += 1
        return super().__getitem__(key)


@pytest.mark.parametrize(("n_taxa", "n_sites"), [(4, 12), (40, 300)])
def test_the_parsimony_count_reads_each_cell_at_most_once(n_taxa, n_sites):
    """One pass over the cells: at most taxa x sites row reads, plus the one
    that measures the row length. A column built by slicing every row anew,
    or a nested rescan, is quadratic and lands far above the bound."""
    half = n_taxa // 2
    # Two states, each in half of the taxa: every site is informative.
    rows = {f"s{i}": ("A" if i < half else "C") * n_sites for i in range(n_taxa)}
    seqs = _CountingRows(rows)
    _CountingRows.lookups = 0
    assert parsimony_informative(seqs, "dna") == n_sites
    assert _CountingRows.lookups <= n_taxa * n_sites + 1


def test_each_tool_makes_a_fixed_number_of_parsimony_passes_at_any_size(
    monkeypatch, scripted, fasta_easy
):
    """infer_tree counts informative sites twice (once to refuse a signal-free
    alignment, once for the summary) and the count does not grow with the
    replicates. A per-replicate summary would add a pass per replicate."""
    passes: collections.Counter[str] = collections.Counter()
    real = alignment.parsimony_informative

    def counting(*args, **kwargs):
        passes["parsimony_informative"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(alignment, "parsimony_informative", counting)
    for replicates in (20, 200):
        passes.clear()
        r = server.infer_tree(fasta_easy, model="JC", replicates=replicates)
        assert r["alignment"]["n_parsimony_informative"] > 0
        assert passes == {"parsimony_informative": 2}


# --------------------------------------------------------------------------
# MAFFT: launches per call (the real binary)
# --------------------------------------------------------------------------


def test_align_sequences_launches_mafft_once_and_its_version_probe_once(launches):
    r = server.align_sequences(UNALIGNED)
    assert r["ready_for_infer_tree"] is True
    assert r["engine"]["version"].startswith("v7")
    assert launches == ONE_MAFFT_RUN


@pytest.mark.parametrize(
    ("fasta", "sequence_type", "expected"),
    [
        (">a\nAC-GT\n>b\nACGT\n", "dna", "Input contains gap or missing-data"),
        (">a\nACGT\n", "dna", "Need at least 2 sequences to align, got 1."),
        (">a\nACGT\n>b\nACGT\n", "rna", "Unknown sequence_type 'rna'."),
        (">a\nAC*GT\n>b\nACGT\n", "dna", "Unrecognised characters for dna: ['*']."),
        (">a|b\nACGT\n>c\nACGT\n", "dna", "Sequence name 'a|b' contains characters"),
    ],
    ids=["gaps", "one-sequence", "sequence-type", "stop", "name"],
)
def test_a_refused_alignment_launches_nothing(launches, fasta, sequence_type, expected):
    kind, message = _refusal(server.align_sequences, fasta, sequence_type)
    assert kind is AlignmentError
    assert message.startswith(expected)
    assert launches == {}
    server.align_sequences(UNALIGNED)
    assert launches == ONE_MAFFT_RUN


def test_map_positions_launches_mafft_only_for_unaligned_input(launches):
    aligned = server.map_positions(
        aligned=True, fasta=">a\n--ACG\n>b\nAAACG\n", sequence="a", position=1
    )
    assert aligned["column"] == 3
    assert launches == {}
    unaligned = server.map_positions(
        aligned=False, fasta=UNALIGNED, sequence="a", position=5
    )
    assert unaligned["rows"]["a"]["position"] == 5
    assert launches == ONE_MAFFT_RUN


def test_capabilities_probes_mafft_once_and_lists_models_once(monkeypatch, launches):
    models = _count_engine(monkeypatch, "available_models")
    r = server.capabilities()
    assert r["aligner_version"].startswith("v7")
    assert r["n_substitution_models"] > 0
    assert launches == {"mafft --version": 1}
    assert models == {"available_models": 1}


# --------------------------------------------------------------------------
# Defects: expensive work done before a refusal that needed none of it
# --------------------------------------------------------------------------


@pytest.fixture
def out_dir(tmp_path):
    roots.set_roots(None)
    yield tmp_path
    roots.set_roots(None)


def _existing(d: Path) -> str:
    p = d / "exists.fa"
    p.write_text("keep\n")
    return str(p)


def _no_dir(d: Path) -> str:
    return str(d / "missing" / "out.fa")


def _outside_roots(d: Path) -> str:
    inside = d / "root"
    inside.mkdir()
    roots.set_roots([str(inside)])
    return str(d / "out.fa")


@pytest.mark.xfail(
    strict=True,
    reason="align_sequences runs MAFFT before checking out_path, so an unusable "
    "out_path is refused only after the whole alignment (server.py:702 vs :729)",
)
@pytest.mark.parametrize(
    ("make_path", "kind", "expected"),
    [
        (_existing, InputFileError, "already exists; give a new path"),
        (_no_dir, InputFileError, "no such directory:"),
        (_outside_roots, PathOutsideRootsError, "which is outside the configured"),
    ],
    ids=["exists", "no-directory", "outside-roots"],
)
def test_an_unusable_out_path_is_refused_before_mafft_runs(
    launches, out_dir, make_path, kind, expected
):
    # Positive control first: a new path in an existing directory is written,
    # after exactly one MAFFT run and one version probe.
    good = out_dir / "aligned.fa"
    r = server.align_sequences(UNALIGNED, out_path=str(good))
    assert r["written_to"] == str(good.resolve())
    assert good.read_text().startswith(">a\n")
    assert launches == ONE_MAFFT_RUN
    launches.clear()

    bad = make_path(out_dir)
    got_kind, message = _refusal(server.align_sequences, UNALIGNED, out_path=bad)
    assert got_kind is kind
    assert expected in message
    # What the caller pays for the refusal. Every one of these is knowable
    # from the path alone, before the input is aligned.
    assert launches == {}


@pytest.mark.xfail(
    strict=True,
    reason="map_positions(aligned=False) runs MAFFT and its version probe before "
    "refusing a query knowable from the input alone (server.py:789 vs :805)",
)
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ({"sequence": "a"}, "Give exactly one of position"),
        ({"sequence": "a", "position": 1, "column": 1}, "Give exactly one of position"),
        ({"sequence": "zz", "position": 1}, "No sequence named 'zz'."),
        ({"position": 1}, "position needs sequence: the row the residue is in."),
        ({"sequence": "a", "position": 11}, "position must be 1-10: 'a' has 10"),
    ],
    ids=["neither", "both", "unknown-sequence", "no-sequence", "past-the-end"],
)
def test_an_impossible_query_is_refused_before_mafft_runs(launches, query, expected):
    """Each refusal depends only on the names and the unaligned residue counts,
    which the input already has: aligning cannot change either."""
    # Positive control first: a valid query is one MAFFT run and one probe.
    ok = server.map_positions(aligned=False, fasta=UNALIGNED, sequence="a", position=10)
    assert ok["rows"]["a"] == {"position": 10, "residue": "A"}
    assert launches == ONE_MAFFT_RUN
    launches.clear()

    kind, message = _refusal(
        server.map_positions, aligned=False, fasta=UNALIGNED, **query
    )
    assert kind is AlignmentError
    assert message.startswith(expected)
    assert launches == {}


@pytest.mark.xfail(
    strict=True,
    reason="alignment._accepts is an unbounded functools.cache keyed on caller "
    "characters, so a refused alignment leaves one entry per distinct rejected "
    "character for the life of the process (alignment.py:34)",
)
def test_a_refused_alignment_does_not_grow_the_alphabet_cache_per_character(
    fresh_accepts_cache,
):
    """20,000 distinct CJK characters, 5,000 per row in 4 rows (within
    MAX_SITES): the call is refused, as it should be, and the process keeps
    20,000 cache entries it will never need. The whole of Unicode fits in one
    call at the size caps, about 1.1 million entries per molecule type. The
    bound is generous: both alphabets and their case variants are ASCII, so a
    cache holding only characters that can ever be accepted stays under
    2 x 128 entries."""
    # Positive control: a valid alignment costs one entry per letter used.
    validate({f"s{i}": "ACGTACGT" for i in range(4)}, "dna")
    assert alignment._accepts.cache_info().currsize == 4

    width = 5000
    cjk = [chr(c) for c in range(0x4E00, 0x4E00 + 4 * width)]
    hostile = {f"s{i}": "".join(cjk[i * width : (i + 1) * width]) for i in range(4)}
    kind, message = _refusal(validate, hostile, "dna")
    assert kind is AlignmentError
    assert message.startswith(
        f"Unrecognised characters for dna: {sorted(cjk)[:8]}. If this is a protein"
    )
    assert alignment._accepts.cache_info().currsize <= 2 * 128
