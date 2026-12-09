"""`simulate_alignment` called directly, its whole result compared with hand-worked values.

Written for the 20 mutants of `simulate_alignment` that survived the nightly
run (#51). Every direct call passed `length`; no test read a simulation's
advisories; `true_newick` was read only through `compare_trees`, which
compares topology and ignores branch lengths; and each range was tested by
refusing a value outside it, never by accepting the value on its edge. So
the 500-site and seed-1 defaults, each edge moved by one (1 and 100,000
sites, 4 tips), the true tree written without its branch lengths, the
advisories computed without the alignment or the thread state, and most of
two refusal messages all went unobserved. Through MCP the tool's schema
fills in every argument, so only a direct call reads the defaults at all.

Most tests here replace AliSim with a stand-in that hands back a planted
alignment, so every number in the result is known before the call. The rest
is real: the argument checks, the Newick parser, the molecule type read from
the model by piqtree's own parser, the summary and the advisories. Three
tests drive the real engine, through a wrapper that records what it is
handed, for what a stand-in cannot vouch for: the documented defaults, and
that each edge of the ranges is a simulation the engine runs.
"""

from __future__ import annotations

import pytest
from cogent3 import make_aligned_seqs

from phylokit_mcp import engine
from phylokit_mcp.alignment import parse_fasta, summarise
from phylokit_mcp.server import simulate_alignment

# Five tips, every branch length different, so a writer that drops or moves a
# length cannot reproduce the string.
TREE = "((a:0.1,b:0.2):0.05,(c:0.3,d:0.4):0.06,e:0.5);"

# What the stand-in returns, in the tree's tip order, as AliSim returns it.
# Twelve columns: 2, 5, 8 and 11 are parsimony-informative (two states, each
# in at least two taxa), 1, 10 and 12 hold a singleton, the rest are constant.
# c and d are identical.
ROWS = {
    "a": "ACGTACGTACGT",
    "b": "ACGTACGAACGA",
    "c": "ATGTTCGAACCT",
    "d": "ATGTTCGAACCT",
    "e": "GTGTACGTATCT",
}
FASTA = (
    ">a\nACGTACGTACGT\n>b\nACGTACGAACGA\n>c\nATGTTCGAACCT\n"
    ">d\nATGTTCGAACCT\n>e\nGTGTACGTATCT\n"
)
ALIGNMENT = {
    "n_taxa": 5,
    "n_sites": 12,
    "moltype": "dna",
    "n_parsimony_informative": 4,
    "fraction_gaps": 0.0,
    "duplicate_sequences": [["c", "d"]],
}

# Every argument away from its default (JC, 500, 1), so that a default
# standing in for the argument cannot pass.
GOOD = {"model": "HKY", "length": 12, "seed": 7}

THIN = {
    "code": "thin_information",
    "message": (
        "4 parsimony-informative sites across 5 taxa (0.8 per taxon). Alignment "
        "LENGTH is 12, but length is not evidence — only variable sites shared by "
        "at least two taxa carry topological signal. Expect low support for "
        "reasons of information content."
    ),
    "n_parsimony_informative": 4,
    "n_sites": 12,
}
DUPLICATES = {
    "code": "duplicate_sequences",
    "message": (
        "Some sequences are identical. Their branching order relative to one "
        "another is arbitrary — the tree will show one, drawn no differently from "
        "a resolved node — and their branch lengths will be zero."
    ),
    "groups": [["c", "d"]],
}
UNPINNED = {
    "code": "threads_not_pinned",
    "message": (
        "OMP_NUM_THREADS is not 1. Likelihood sums are accumulated in "
        "thread-completion order and floating-point addition is not "
        "associative, so results may not reproduce even with a fixed seed."
    ),
}

NO_LENGTHS_TAIL = (
    "Branch lengths are the amount of change to simulate; without them every "
    "sequence comes back identical to the root, which is an alignment with no "
    "signal, not a simulation."
)


def _tips_refusal(n: int) -> str:
    return (
        f"The tree has {n} tips; simulate_alignment takes 4-200, the same range "
        "infer_tree accepts, so that its output can be fed straight back in."
    )


def _star(n: int) -> str:
    """A star tree on `n` tips, every branch 0.1."""
    return "(" + ",".join(f"t{i}:0.1" for i in range(n)) + ");"


class _AliSim:
    """AliSim's stand-in: hands back `rows` as piqtree does (a cogent3
    alignment), and records each call's keyword arguments, the tree as the
    Newick it was handed."""

    def __init__(self, rows: dict[str, str], moltype: str):
        self.rows = rows
        self.moltype = moltype
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        if kwargs.get("tree") is not None:
            kwargs["tree"] = kwargs["tree"].get_newick(with_distances=True)
        self.calls.append(kwargs)
        return make_aligned_seqs(self.rows, moltype=self.moltype)


def _script(monkeypatch, rows=ROWS, moltype: str = "dna") -> _AliSim:
    """The stand-in in piqtree's place, with the threads pinned as the server
    pins them. Pinned here, not left to the import: `engine.py` only sets
    OMP_NUM_THREADS if the shell has not, and every result below would then
    carry the unpinned advisory."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    alisim = _AliSim(rows, moltype)
    monkeypatch.setattr(engine.piqtree(), "simulate_alignment", alisim)
    return alisim


def _watch(monkeypatch) -> list[tuple[dict, object]]:
    """Wrap the REAL engine: record each call's arguments and what it returns."""
    real = engine.piqtree().simulate_alignment
    seen: list[tuple[dict, object]] = []

    def watched(**kwargs):
        aln = real(**kwargs)
        seen.append(
            ({**kwargs, "tree": kwargs["tree"].get_newick(with_distances=True)}, aln)
        )
        return aln

    monkeypatch.setattr(engine.piqtree(), "simulate_alignment", watched)
    return seen


def test_the_whole_result_is_known_in_advance(monkeypatch):
    """Every field, compared whole, from one engine call that carries the
    caller's tree, model, length and seed. The true tree comes back with its
    branch lengths, the rows as the engine returned them, and the advisories
    of the planted alignment: 4 informative sites over 5 taxa, and c and d
    identical. The threads are pinned, so there is no third advisory."""
    alisim = _script(monkeypatch)
    result = simulate_alignment(TREE, **GOOD)

    assert alisim.calls == [
        {"tree": TREE, "model": "HKY", "length": 12, "rand_seed": 7}
    ]
    assert result == {
        "fasta": FASTA,
        "true_newick": TREE,
        "model": "HKY",
        "alignment": ALIGNMENT,
        "seed": 7,
        "warnings": [THIN, DUPLICATES],
    }


def test_unpinned_threads_are_reported_on_the_simulation(monkeypatch):
    """The thread state is read when the call is made: with OMP_NUM_THREADS
    changed, the same simulation carries the advisory as well."""
    alisim = _script(monkeypatch)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    unpinned = simulate_alignment(TREE, **GOOD)
    assert unpinned["warnings"] == [THIN, DUPLICATES, UNPINNED]

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    pinned = simulate_alignment(TREE, **GOOD)
    assert pinned["warnings"] == [THIN, DUPLICATES]
    assert unpinned == {**pinned, "warnings": [THIN, DUPLICATES, UNPINNED]}
    assert len(alisim.calls) == 2


# Columns 2, 3, 5 and 6 each hold two residues, each residue in at least two
# taxa; column 4 holds a singleton and column 1 is constant. Over the DNA
# alphabet only column 5 (A and C) counts, so a summary that read these rows
# as DNA would say 1, and the test checks that it would.
PROTEIN_ROWS = {
    "a": "MKWLAE",
    "b": "MRWLAE",
    "c": "MKFLCD",
    "d": "MRFLCD",
    "e": "MKWICE",
}


def test_a_protein_model_simulates_and_summarises_protein(monkeypatch):
    """The molecule type comes from the model, never from the residues: LG
    simulates protein, and its sites are counted over the protein alphabet."""
    assert summarise(PROTEIN_ROWS, "dna").n_parsimony_informative == 1
    alisim = _script(monkeypatch, PROTEIN_ROWS, "protein")
    result = simulate_alignment(TREE, model="LG", length=6, seed=7)

    assert alisim.calls == [{"tree": TREE, "model": "LG", "length": 6, "rand_seed": 7}]
    assert result == {
        "fasta": ">a\nMKWLAE\n>b\nMRWLAE\n>c\nMKFLCD\n>d\nMRFLCD\n>e\nMKWICE\n",
        "true_newick": TREE,
        "model": "LG",
        "alignment": {
            "n_taxa": 5,
            "n_sites": 6,
            "moltype": "protein",
            "n_parsimony_informative": 4,
            "fraction_gaps": 0.0,
            "duplicate_sequences": [],
        },
        "seed": 7,
        "warnings": [
            {
                "code": "thin_information",
                "message": (
                    "4 parsimony-informative sites across 5 taxa (0.8 per taxon). "
                    "Alignment LENGTH is 6, but length is not evidence — only "
                    "variable sites shared by at least two taxa carry topological "
                    "signal. Expect low support for reasons of information content."
                ),
                "n_parsimony_informative": 4,
                "n_sites": 6,
            }
        ],
    }


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (
            {"seed": -1},
            (
                "seed must be an integer between 0 and 2147483647 (IQ-TREE takes a "
                "32-bit signed seed), got -1."
            ),
        ),
        ({"model": "XYZ"}, "Unknown substitution model: 'XYZ'"),
        # Every edge unlengthed: seven names, and the message shows the first
        # four sorted, not in the order the tree lists them (a, b, ab, c). The
        # internal nodes are labelled so that every name shown is one the tree
        # chose: an unlabelled node would show cogent3's own name for it
        # (edge.0, ...), an undocumented detail of that library.
        (
            {"newick": "((a,b)ab,(c,d)cd,e);"},
            "7 edge(s) have no branch length (e.g. ['a', 'ab', 'b', 'c']). "
            + NO_LENGTHS_TAIL,
        ),
        # Some edges lengthed: only the three without one are named.
        (
            {"newick": "((a:0.1,b)ab:0.2,(c,d:0.1)cd,e:0.3);"},
            "3 edge(s) have no branch length (e.g. ['b', 'c', 'cd']). "
            + NO_LENGTHS_TAIL,
        ),
    ],
)
def test_each_refusal_comes_before_the_engine_runs(monkeypatch, bad, message):
    """Refused whole and as a ValueError, which the server passes on to the
    caller with its text, and before the engine is asked. The positive
    control is the same call with the one argument put right."""
    alisim = _script(monkeypatch)
    with pytest.raises(ValueError) as refused:
        simulate_alignment(**{"newick": TREE, **GOOD, **bad})
    assert type(refused.value) is ValueError
    assert str(refused.value) == message
    assert alisim.calls == []

    assert simulate_alignment(**{"newick": TREE, **GOOD})["alignment"] == ALIGNMENT
    assert len(alisim.calls) == 1


def test_called_with_only_a_tree_the_simulation_is_the_documented_default(
    monkeypatch,
):
    """JC, 500 sites, seed 1, on the real engine. Only a direct call reads
    these defaults: through MCP the tool's schema fills in every argument
    first. The rows returned are the engine's own, in its order."""
    seen = _watch(monkeypatch)
    result = simulate_alignment(TREE)

    assert [call for call, _ in seen] == [
        {"tree": TREE, "model": "JC", "length": 500, "rand_seed": 1}
    ]
    simulated = seen[0][1]
    assert list(parse_fasta(result["fasta"]).items()) == [
        (name, str(simulated.get_seq(name))) for name in simulated.names
    ]
    assert list(simulated.names) == ["a", "b", "c", "d", "e"]
    assert (result["model"], result["seed"], result["true_newick"]) == ("JC", 1, TREE)
    assert (result["alignment"]["n_sites"], result["alignment"]["moltype"]) == (
        500,
        "dna",
    )


def test_length_runs_from_1_to_100000_sites_inclusive(monkeypatch):
    """One past either end is refused whole, before the engine is asked; each
    end itself is a simulation the real engine runs, of exactly that length."""
    seen = _watch(monkeypatch)
    refusals = {
        0: "length must be an integer between 1 and 100000, got 0.",
        100_001: "length must be an integer between 1 and 100000, got 100001.",
    }
    for length, message in refusals.items():
        with pytest.raises(ValueError) as refused:
            simulate_alignment(TREE, length=length)
        assert type(refused.value) is ValueError
        assert str(refused.value) == message
    assert seen == []

    for length in (1, 100_000):
        out = simulate_alignment(TREE, length=length)
        assert out["alignment"]["n_sites"] == length
        rows = parse_fasta(out["fasta"])
        assert {name: len(row) for name, row in rows.items()} == dict.fromkeys(
            "abcde", length
        )
    assert [call["length"] for call, _ in seen] == [1, 100_000]


def test_a_tree_takes_4_to_200_tips_inclusive(monkeypatch):
    """The range infer_tree accepts. One past either end is refused whole,
    before the engine is asked; each end is simulated by the real engine."""
    seen = _watch(monkeypatch)
    for n in (3, 201):
        with pytest.raises(ValueError) as refused:
            simulate_alignment(_star(n), length=5)
        assert type(refused.value) is ValueError
        assert str(refused.value) == _tips_refusal(n)
    assert seen == []

    for n in (4, 200):
        out = simulate_alignment(_star(n), length=5)
        assert out["alignment"]["n_taxa"] == n
        assert list(parse_fasta(out["fasta"])) == [f"t{i}" for i in range(n)]
    assert [call["tree"] for call, _ in seen] == [_star(4), _star(200)]
