"""`infer_tree` called directly, its whole result compared with values worked out by hand.

Written for the mutants of `infer_tree` that survived the nightly run (#51). A
test that reads only the field it is about cannot see an argument dropped from
an engine call, or another field gone wrong; and through MCP the tool's schema
fills in every argument, so `infer_tree`'s own defaults run only when it is
called directly. Here every engine call and the whole result are compared.

Most tests here replace IQ-TREE with a script of trees, so every number in the
result is known before the call: the ML tree, its log-likelihood, and the
replicate trees whose counts are each clade's support. Everything else is real:
FASTA parsing, the argument checks, the column resampling, cogent3's alignment,
split canonicalisation, the Newick writers and the advisories. Two tests drive
the real engine, through a wrapper that records what it is handed, for what a
script cannot stand in for: the documented defaults, and a protein alignment
read as protein at every step.
"""

from __future__ import annotations

import pytest
from cogent3 import make_tree

from phylokit_mcp import bootstrap, engine, inference
from phylokit_mcp.alignment import AlignmentError
from phylokit_mcp.inputs import InputFileError
from phylokit_mcp.server import infer_tree

from .test_protein import PROTEIN

# Six taxa, twelve columns. Columns 2, 3, 4, 7, 8 and 11 are parsimony-
# informative (two states, each in at least two taxa); column 5 has one state
# three times and three singletons, column 6 two gaps and one state, column 12
# one singleton, and 1, 9 and 10 are constant. E and F are identical. Two gaps
# in 72 characters is 0.0278.
ROWS = {
    "A": "ACGTA-GGTCAT",
    "B": "ACGAC-GGTCAT",
    "C": "ATGTGCGATCAT",
    "D": "ATGATCGATCAG",
    "E": "ATAAACTATCGT",
    "F": "ATAAACTATCGT",
}
FASTA = "".join(f">{name}\n{row}\n" for name, row in ROWS.items())
ALIGNMENT = {
    "n_taxa": 6,
    "n_sites": 12,
    "moltype": "dna",
    "n_parsimony_informative": 6,
    "fraction_gaps": 0.0278,
    "duplicate_sequences": [["E", "F"]],
}

# The scripted ML tree. Anchored on A, its clades are C|D|E|F (the edge above
# A and B), C|D and E|F. D's branch sits at the optimiser's ceiling (>= 9.9).
ML = "((A:0.1,B:0.2):0.05,(C:0.3,D:9.95):0.15,(E:0.01,F:0.02):0.25);"
LNL = -123.25

# 20 replicate trees. Out of 20: E|F is in all of them (1.00), C|D|E|F in the
# 13 SAME and the NEAR (14, exactly the 0.70 line), C|D in the 13 SAME (0.65).
# The other splits (D|E|F 1, B|D|E|F 6, B|D 6) stay below the line, so no
# clade conflicts with the ML tree.
SAME = "((A,B),(C,D),(E,F));"
NEAR = "((A,B),C,(D,(E,F)));"
FAR = "((A,C),(B,D),(E,F));"
REPLICATES = [SAME] * 13 + [NEAR] + [FAR] * 6


def _engine() -> dict:
    """The engine as piqtree itself reports it. Imported here, not at the top:
    an import sorter puts piqtree above phylokit_mcp, and piqtree must load
    after `phylokit_mcp.engine` has pinned the threads."""
    import piqtree

    return {
        "name": "IQ-TREE 3 via piqtree",
        "version": piqtree.__version__,
        "iqtree_version": piqtree.__iqtree_version__,
    }


# Every argument the bootstrap path forwards, each away from its default, so
# that a default standing in for the argument cannot pass.
GOOD = {"model": "JC", "replicates": 20, "seed": 7}

SATURATED = {
    "code": "saturated_branch_lengths",
    "message": (
        "1 branch length(s) reached the optimiser's ceiling of 10.0 substitutions "
        "per site (largest 9.9500). Those branches were not estimated, they were "
        "stopped there: the sequences are so divergent along them that the "
        "likelihood no longer distinguishes longer from longer still. Read them as "
        "'at least 10.0', not as a measurement, and treat any distance computed "
        "from this tree as a lower bound."
    ),
    "n_saturated": 1,
    "max_branch_length": 9.95,
}
THIN = {
    "code": "thin_information",
    "message": (
        "6 parsimony-informative sites across 6 taxa (1.0 per taxon). Alignment "
        "LENGTH is 12, but length is not evidence — only variable sites shared by "
        "at least two taxa carry topological signal. At least one clade is "
        "unsupported, and this is the likely reason: too little signal, rather "
        "than biological conflict."
    ),
    "n_parsimony_informative": 6,
    "n_sites": 12,
}
DUPLICATES = {
    "code": "duplicate_sequences",
    "message": (
        "Some sequences are identical. Their branching order relative to one "
        "another is arbitrary — the tree will show one, drawn no differently from "
        "a resolved node — and their branch lengths will be zero."
    ),
    "groups": [["E", "F"]],
}


def _poorly_resolved(line: str) -> dict:
    return {
        "code": "poorly_resolved",
        "message": (
            f"Only 67% of clades clear {line} support. Treat this as a partially "
            "resolved tree; collapsing the unsupported nodes to a polytomy is the "
            "honest representation."
        ),
        "fraction_resolved": 0.667,
    }


def _unsupported(line: str, support: float) -> dict:
    return {
        "code": "unsupported_clades",
        "message": (
            f"1 of 3 clades in this tree fall below {line} bootstrap support. Those "
            "groupings are not distinguishable from alternatives given these data — "
            "the tree draws them with the same confidence as the rest, but they are "
            "not results."
        ),
        "clades": [
            {"taxa": ["C", "D"], "clade": "C|D", "support": support, "in_ml_tree": True}
        ],
    }


def _clade(taxa: str, support: float) -> dict:
    return {
        "taxa": list(taxa),
        "clade": "|".join(taxa),
        "support": support,
        "in_ml_tree": True,
    }


def _tree(newick: str, lnl: float | None = None):
    tree = make_tree(newick)
    if lnl is not None:
        tree.params["lnL"] = lnl
    return tree


class _Engine:
    """IQ-TREE's stand-in: hands back the scripted trees in order, and records
    each call as (the alignment's molecule type, model, keyword arguments)."""

    def __init__(self, trees: list):
        self.trees = trees
        self.calls: list[tuple[str, str, dict]] = []

    def build_tree(self, alignment, model, **kwargs):
        self.calls.append((alignment.moltype.label, model, kwargs))
        assert len(self.calls) <= len(self.trees), (
            f"engine call {len(self.calls)}, but only {len(self.trees)} trees were "
            "scripted"
        )
        return self.trees[len(self.calls) - 1]


def _script(monkeypatch, *runs: list) -> _Engine:
    """One scripted engine behind both the ML search and the bootstrap, with
    the threads pinned as the server pins them. Pinned here, not left to the
    import: `engine.py` only sets OMP_NUM_THREADS if the shell has not, and
    every result below would then carry the unpinned advisory."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    eng = _Engine([tree for run in runs for tree in run])
    monkeypatch.setattr(inference, "piqtree", lambda: eng)
    monkeypatch.setattr(bootstrap, "piqtree", lambda: eng)
    return eng


def _nonparametric_run() -> list:
    return [_tree(ML, LNL)] + [_tree(n) for n in REPLICATES]


def _watch(monkeypatch) -> list[tuple]:
    """Wrap the REAL engine: record each call and the tree it returns."""
    real = engine.piqtree()
    seen: list[tuple] = []

    class Watched:
        def build_tree(self, alignment, model, **kwargs):
            tree = real.build_tree(alignment, model, **kwargs)
            seen.append((alignment.moltype.label, model, kwargs, tree))
            return tree

    monkeypatch.setattr(inference, "piqtree", Watched)
    monkeypatch.setattr(bootstrap, "piqtree", Watched)
    return seen


def test_an_ml_tree_without_a_likelihood_fails_the_call(monkeypatch):
    """The ML tree the engine hands back carries no log-likelihood: the call
    fails, naming what the tree did carry. It used to return the whole result
    with `log_likelihood: None` and no warning, a fitted tree reported as if
    it had never been scored. The same run with the likelihood is the control."""
    _script(monkeypatch, _nonparametric_run())
    assert infer_tree(FASTA, **GOOD)["log_likelihood"] == LNL

    _script(monkeypatch, [_tree(ML)] + [_tree(n) for n in REPLICATES])
    with pytest.raises(RuntimeError) as exc:
        infer_tree(FASTA, **GOOD)
    assert str(exc.value) == (
        "IQ-TREE returned a tree with no log-likelihood (params: {}); the "
        "engine's output format has changed."
    )


def test_the_nonparametric_result_is_known_in_advance(monkeypatch):
    """Every field, compared whole. C|D|E|F sits exactly on the 0.70 line, so
    `newick_supported` keeps it (the line is inclusive) and collapses C|D. The
    branch at 9.95, the identical pair E/F, the 6 informative sites and the
    clade below the line each raise their advisory, so a call that loses the
    Newick, the alignment statistics or the support result loses a warning."""
    eng = _script(monkeypatch, _nonparametric_run())
    result = infer_tree(FASTA, **GOOD)

    # The ML search and every replicate get the caller's model and seed, and
    # each states the sequence type to IQ-TREE rather than leaving it to guess.
    assert (
        eng.calls == [("dna", "JC", {"rand_seed": 7, "other_options": "-st DNA"})] * 21
    )
    assert result == {
        "newick": ML,
        "newick_with_support": (
            "((A:0.1,B:0.2)0.70:0.05,(C:0.3,D:9.95)0.65:0.15,(E:0.01,F:0.02)1.00:0.25);"
        ),
        "newick_supported": "(((E,F),C,D),A,B);",
        "newick_topology": "((A,B),(C,D),(E,F));",
        "model": "JC",
        "log_likelihood": LNL,
        "alignment": ALIGNMENT,
        "support": {
            "replicates": 20,
            "method": "nonparametric bootstrap over alignment columns",
            "seed": 7,
            "n_clades": 3,
            "n_supported": 2,
            "n_strongly_supported": 1,
            "fraction_resolved": 0.667,
            "mean_support": 0.783,
            "min_support": 0.65,
            "support_thresholds": {"supported": 0.7, "strong": 0.95},
            "clades": [
                _clade("EF", 1.0),
                _clade("CDEF", 0.7),
                _clade("CD", 0.65),
            ],
            "conflicting_clades": [],
        },
        # The method's own claim, pinned in test_support.py; the two methods'
        # claims differ, so the right one has to be asked for.
        "reproducibility": engine.reproducibility("bootstrap"),
        "engine": _engine(),
        "branch_length_units": "substitutions per site",
        "warnings": [
            SATURATED,
            THIN,
            DUPLICATES,
            _poorly_resolved("0.70"),
            _unsupported("0.70", 0.65),
        ],
    }
    assert engine.reproducibility("bootstrap") != engine.reproducibility("ufboot")


def test_the_ufboot_result_is_known_in_advance(monkeypatch):
    """The same tree with UFBoot2 labels, from ONE engine call that carries the
    caller's seed and replicate count. C|D|E|F sits exactly on UFBoot2's own
    line, 0.95. A second call leaves `replicates` out and gets the method's own
    default, 1000, not the nonparametric 100 (which IQ-TREE would refuse)."""
    labelled = "((A:0.1,B:0.2)95:0.05,(C:0.3,D:9.95)94:0.15,(E:0.01,F:0.02)100:0.25);"
    eng = _script(monkeypatch, [_tree(labelled, -130.5), _tree(labelled, -130.5)])
    result = infer_tree(
        FASTA, model="JC", replicates=1001, seed=7, support_method="ufboot"
    )

    assert eng.calls == [
        (
            "dna",
            "JC",
            {"rand_seed": 7, "bootstrap_replicates": 1001, "other_options": "-st DNA"},
        )
    ]
    assert result == {
        "newick": ML,
        "newick_with_support": (
            "((A:0.1,B:0.2)0.95:0.05,(C:0.3,D:9.95)0.94:0.15,(E:0.01,F:0.02)1.00:0.25);"
        ),
        "newick_supported": "(((E,F),C,D),A,B);",
        "newick_topology": "((A,B),(C,D),(E,F));",
        "model": "JC",
        "log_likelihood": -130.5,
        "alignment": ALIGNMENT,
        "support": {
            "replicates": 1001,
            "method": "ultrafast bootstrap (UFBoot2, IQ-TREE), read from the ML tree",
            "seed": 7,
            "n_clades": 3,
            "n_supported": 2,
            "n_strongly_supported": 2,
            "fraction_resolved": 0.667,
            "mean_support": 0.963,
            "min_support": 0.94,
            "support_thresholds": {"supported": 0.95, "strong": 0.95},
            "clades": [
                _clade("EF", 1.0),
                _clade("CDEF", 0.95),
                _clade("CD", 0.94),
            ],
            "conflicting_clades": [],
        },
        "reproducibility": engine.reproducibility("ufboot"),
        "engine": _engine(),
        "branch_length_units": "substitutions per site",
        "warnings": [
            SATURATED,
            THIN,
            DUPLICATES,
            _poorly_resolved("0.95"),
            _unsupported("0.95", 0.94),
        ],
    }

    default = infer_tree(FASTA, model="JC", seed=7, support_method="ufboot")
    assert eng.calls[1] == (
        "dna",
        "JC",
        {"rand_seed": 7, "bootstrap_replicates": 1000, "other_options": "-st DNA"},
    )
    assert default["support"]["replicates"] == 1000


def test_called_with_only_an_alignment_the_run_is_the_documented_default(monkeypatch):
    """GTR+G, seed 1, DNA, and the nonparametric bootstrap at 100 replicates,
    on the real engine. Only a direct call reads these defaults: through MCP the
    tool's schema fills in every argument before the call, so `infer_tree`'s
    own defaults are never used there. The ML tree reported is the one the
    engine returned, with the log-likelihood the engine computed for it."""
    seen = _watch(monkeypatch)
    result = infer_tree(FASTA)

    assert [call[:3] for call in seen] == [
        ("dna", "GTR+G", {"rand_seed": 1, "other_options": "-st DNA"})
    ] * 101
    ml_tree = seen[0][3]
    assert result["newick"] == ml_tree.get_newick(with_distances=True)
    assert result["log_likelihood"] == ml_tree.params["lnL"] < 0
    assert result["model"] == "GTR+G"
    assert result["alignment"] == ALIGNMENT
    assert result["reproducibility"] == engine.reproducibility("bootstrap")
    support = result["support"]
    assert (support["method"], support["replicates"], support["seed"]) == (
        "nonparametric bootstrap over alignment columns",
        100,
        1,
    )


def test_a_protein_alignment_is_read_as_protein_at_every_step(monkeypatch):
    """Declared, never sniffed. Under the default `sequence_type` the residues
    are refused as DNA before the engine runs; declared protein, the
    alignment, the signal check, the summary and both methods' engine calls
    all read it as protein. Its 4 informative sites are informative only over
    the protein alphabet: counted as DNA there are none. Real engine."""
    seen = _watch(monkeypatch)
    fasta = "".join(f">{name}\n{row}\n" for name, row in PROTEIN.items())
    with pytest.raises(AlignmentError) as as_dna:
        infer_tree(fasta, model="LG", replicates=20, seed=3)
    assert str(as_dna.value) == (
        "Unrecognised characters for dna: ['E', 'I', 'L']. If this is a protein "
        "alignment, pass sequence_type='protein': the molecule type is declared, "
        "never guessed, because an alignment of only A/C/G/T is a valid protein "
        "alignment too and guessing wrong silently fits the wrong substitution model."
    )
    assert seen == []

    alignment = {
        "n_taxa": 4,
        "n_sites": 32,
        "moltype": "protein",
        "n_parsimony_informative": 4,
        "fraction_gaps": 0.0,
        "duplicate_sequences": [],
    }
    nonparametric = infer_tree(
        fasta, model="LG", replicates=20, seed=3, sequence_type="protein"
    )
    assert [call[:3] for call in seen] == [
        ("protein", "LG", {"rand_seed": 3, "other_options": "-st AA"})
    ] * 21
    ml_tree = seen[0][3]
    assert nonparametric["newick"] == ml_tree.get_newick(with_distances=True)
    assert nonparametric["log_likelihood"] == ml_tree.params["lnL"] < 0
    assert nonparametric["alignment"] == alignment
    assert nonparametric["model"] == "LG"
    assert [c["clade"] for c in nonparametric["support"]["clades"]] == ["c|d"]

    seen.clear()
    ufboot = infer_tree(
        fasta, model="LG", seed=3, sequence_type="protein", support_method="ufboot"
    )
    assert [call[:3] for call in seen] == [
        (
            "protein",
            "LG",
            {"rand_seed": 3, "bootstrap_replicates": 1000, "other_options": "-st AA"},
        )
    ]
    ml_tree = seen[0][3]
    assert ufboot["newick"] == ml_tree.get_newick(with_distances=True)
    assert ufboot["log_likelihood"] == ml_tree.params["lnL"] < 0
    assert ufboot["alignment"] == alignment
    assert [c["clade"] for c in ufboot["support"]["clades"]] == ["c|d"]


def test_the_alignment_is_read_from_exactly_one_of_fasta_and_fasta_path(
    monkeypatch, tmp_path
):
    """Both, neither, and a path that does not exist are each refused in full,
    naming the parameters as the caller spells them, before the engine runs.
    Either one alone is read, and the two give the same result."""
    path = tmp_path / "aln.fasta"
    path.write_text(FASTA)
    missing = tmp_path / "missing.fasta"
    eng = _script(monkeypatch, _nonparametric_run(), _nonparametric_run())

    with pytest.raises(InputFileError) as both:
        infer_tree(FASTA, fasta_path=str(path), **GOOD)
    assert str(both.value) == (
        "Give fasta or fasta_path, not both: with both there is no way to know "
        "which one you meant."
    )
    with pytest.raises(InputFileError) as neither:
        infer_tree(**GOOD)
    assert str(neither.value) == (
        "Give fasta (the text inline) or fasta_path (the path of a file)."
    )
    with pytest.raises(InputFileError) as absent:
        infer_tree(fasta_path=str(missing), **GOOD)
    assert str(absent.value) == f"fasta_path: no such file: {missing}."
    assert eng.calls == []

    by_text = infer_tree(FASTA, **GOOD)
    by_path = infer_tree(fasta_path=str(path), **GOOD)
    assert by_text["alignment"] == ALIGNMENT
    assert by_path == by_text
    assert len(eng.calls) == 42


SIGNAL_FREE = "".join(f">{name}\nACGTACGTAC\n" for name in "abcd")


@pytest.mark.parametrize(
    ("bad", "refusal", "message"),
    [
        (
            {"seed": -1},
            ValueError,
            (
                "seed must be an integer between 0 and 2147483647 (IQ-TREE takes a "
                "32-bit signed seed), got -1."
            ),
        ),
        (
            {"replicates": 19},
            ValueError,
            (
                "replicates must be between 20 and 1000, got 19. Fewer than 20 gives "
                "a support value whose own sampling error is larger than the "
                "differences it is being used to judge."
            ),
        ),
        (
            {"support_method": "ufboot", "replicates": 999},
            ValueError,
            (
                "ufboot replicates must be between 1000 and 10000, got 999. IQ-TREE "
                "refuses UFBoot2 below 1000; it is cheap enough that the floor costs "
                "little."
            ),
        ),
        (
            {"support_method": "jackknife"},
            ValueError,
            "support_method must be one of ['bootstrap', 'ufboot'], got 'jackknife'.",
        ),
        (
            {"model": "LG"},
            ValueError,
            (
                "Model 'LG' is a protein model but sequence_type is 'dna'. Use a dna "
                "model such as 'GTR+G' or 'HKY', or pass sequence_type='protein' if "
                "the data are protein."
            ),
        ),
        (
            {"sequence_type": "rna"},
            AlignmentError,
            "Unknown sequence_type 'rna'. Valid: ['dna', 'protein'].",
        ),
        (
            {"fasta": SIGNAL_FREE},
            AlignmentError,
            (
                "This alignment carries no phylogenetic signal. All 4 sequences are "
                "identical. Every topology fits it equally well, so there is no tree "
                "to infer — this is a property of the data, not a transient failure, "
                "and retrying will not change it. Supply an alignment with variation "
                "shared across taxa."
            ),
        ),
    ],
)
def test_each_refusal_comes_before_the_engine_runs(monkeypatch, bad, refusal, message):
    """Every check runs before the maximum-likelihood search, as the code says:
    a refused call never reaches the engine. The positive control is the same
    call with the one argument put right, in the same test."""
    eng = _script(monkeypatch, _nonparametric_run())
    with pytest.raises(refusal) as refused:
        infer_tree(**{"fasta": FASTA, **GOOD, **bad})
    assert type(refused.value) is refusal
    assert str(refused.value) == message
    assert eng.calls == []

    assert infer_tree(**{"fasta": FASTA, **GOOD})["alignment"] == ALIGNMENT
    assert len(eng.calls) == 21


def test_an_engine_with_unpinned_threads_is_reported_on_the_tree(monkeypatch):
    """Pinned (the server's own setting), no advisory; with OMP_NUM_THREADS
    changed, the result says so twice: an advisory, and the reproducibility
    claim. Thread pinning is read when the call is made."""
    eng = _script(monkeypatch, _nonparametric_run(), _nonparametric_run())
    pinned = infer_tree(FASTA, **GOOD)
    assert pinned["reproducibility"]["threads_pinned"] is True
    assert "threads_not_pinned" not in [w["code"] for w in pinned["warnings"]]

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    unpinned = infer_tree(FASTA, **GOOD)
    assert unpinned["reproducibility"]["threads_pinned"] is False
    assert unpinned["warnings"][-1] == {
        "code": "threads_not_pinned",
        "message": (
            "OMP_NUM_THREADS is not 1. Likelihood sums are accumulated in "
            "thread-completion order and floating-point addition is not "
            "associative, so results may not reproduce even with a fixed seed."
        ),
    }
    assert unpinned["warnings"][:-1] == pinned["warnings"]
    assert len(eng.calls) == 42
