"""Golden outputs: each tool's whole rendered result, for representative inputs,
compared exactly against text and numbers worked out by hand from the code.

What the other tests mostly compare is one field, a code, or a value read back
through a consumer that ignores part of it. A client reads the WHOLE result: the
key order of the JSON, every advisory's wording and its numbers, the three
Newick strings, the reproducibility note. Here each of those is pinned whole.

Where the real engine's output drifts (`engine.SUPPORT_DRIFT`), the engine is a
script, so every count is known before the call: `infer_tree`'s replicate trees
and UFBoot2 tree, and ModelFinder's per-model statistics. Everything around the
script is real (parsing, validation, column resampling, cogent3's alignment and
tree objects, the split arithmetic, the advisories). The real engine, real MAFFT
and a real server process are driven too, for what a script cannot stand in for.

The derivations sit beside each expected value. The tests marked
`xfail(strict=True)` reproduce defects in rendered output found while writing
these; each reason names the defect.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass

import anyio
import pytest
from cogent3 import make_tree

from phylokit_mcp import bootstrap, engine, inference, msa, server
from phylokit_mcp.alignment import AlignmentError, AlignmentStats
from phylokit_mcp.bootstrap import NONPARAMETRIC, UFBOOT
from phylokit_mcp.diagnostics import collect
from phylokit_mcp.inputs import InputFileError
from phylokit_mcp.newick import TreeInputError
from phylokit_mcp.server import (
    align_sequences,
    build_server,
    capabilities,
    compare_trees,
    infer_tree,
    map_positions,
    select_substitution_model,
    simulate_alignment,
)

from .conftest import TRUE_CLADES

# --------------------------------------------------------------------------
# The alignment every scripted tool call reads.
#
#        12345678
#   A    ACGTACGT
#   B    ACGTACGA
#   C    ACCTTCG-
#   D    ACCTTCGA
#   E    AGGTACTT
#   F    AGGTACTT     (identical to E)
#   G    TCGAACGT
#
# Parsimony-informative (two states each in two or more rows):
#   col 1  A6 T1          no
#   col 2  C5 G2          yes
#   col 3  G5 C2          yes
#   col 4  T6 A1          no
#   col 5  A5 T2          yes
#   col 6  C7             no
#   col 7  G5 T2          yes
#   col 8  T4 A2 (-1)     yes        -> 5 informative sites
# Gaps: 1 of 7 x 8 = 56 characters = 0.017857 -> 0.0179 (4 places).
# 5 / 7 = 0.714 informative sites per taxon -> "0.7 per taxon".
# --------------------------------------------------------------------------
ROWS = {
    "A": "ACGTACGT",
    "B": "ACGTACGA",
    "C": "ACCTTCG-",
    "D": "ACCTTCGA",
    "E": "AGGTACTT",
    "F": "AGGTACTT",
    "G": "TCGAACGT",
}
FASTA = "".join(f">{n}\n{s}\n" for n, s in ROWS.items())
ALIGNMENT = {
    "n_taxa": 7,
    "n_sites": 8,
    "moltype": "dna",
    "n_parsimony_informative": 5,
    "fraction_gaps": 0.0179,
    "duplicate_sequences": [["E", "F"]],
}
EM = "—"  # the em dash the advisories use

DUPLICATES = {
    "code": "duplicate_sequences",
    "message": (
        "Some sequences are identical. Their branching order relative to one "
        f"another is arbitrary {EM} the tree will show one, drawn no differently "
        f"from a resolved node {EM} and their branch lengths will be zero."
    ),
    "groups": [["E", "F"]],
}


def _thin(n_pi: int, n_taxa: int, per_taxon: str, n_sites: int, tail: str) -> dict:
    return {
        "code": "thin_information",
        "message": (
            f"{n_pi} parsimony-informative sites across {n_taxa} taxa "
            f"({per_taxon} per taxon). Alignment LENGTH is {n_sites}, but length "
            f"is not evidence {EM} only variable sites shared by at least two "
            f"taxa carry topological signal. {tail}"
        ),
        "n_parsimony_informative": n_pi,
        "n_sites": n_sites,
    }


AFTER_SUPPORT = (
    "At least one clade is unsupported, and this is the likely reason: too "
    "little signal, rather than biological conflict."
)
FORECAST = "Expect low support for reasons of information content."

_NOTE_HEAD = (
    "Not bit-exact, in any setting: IQ-TREE reads the wall clock during its "
    "search, so the same request with the same seed -- repeated in this process "
    "or sent to a fresh one -- can return branch lengths and a log-likelihood "
    "that differ in the trailing digits, and "
)
_NOTE_TAIL = (
    " Compare trees with compare_trees, and numbers with a tolerance, never by "
    "string equality."
)
REPRODUCIBILITY = {
    "bootstrap": {
        "deterministic_across_processes": False,
        "bit_exact_on_repeat_within_process": False,
        "max_support_drift_within_process": 0.05,
        "max_support_drift_across_processes": 0.05,
        "bootstrap_resampling_exact": True,
        "threads_pinned": True,
        "note": _NOTE_HEAD
        + "a support value that differs by up to about 0.05. That is a replicate "
        "flipping, smaller than the bootstrap's own sampling error. The seed "
        "does fix the column resampling exactly." + _NOTE_TAIL,
    },
    "ufboot": {
        "deterministic_across_processes": False,
        "bit_exact_on_repeat_within_process": False,
        "max_support_drift_within_process": None,
        "max_support_drift_across_processes": None,
        "bootstrap_resampling_exact": False,
        "threads_pinned": True,
        "note": _NOTE_HEAD
        + "support values that differ by no fixed bound: on a 60-site test "
        "alignment one clade moved 0.16 across 6 calls on one machine and 0.12 "
        "across 48 on another, so none is claimed. IQ-TREE draws the UFBoot2 "
        "replicates inside its search, so the seed does not pin the support "
        "either. A clade near the 0.95 line can be called supported on one call "
        "and not on the next." + _NOTE_TAIL,
    },
}

MODEL_REPRODUCIBILITY = {
    "deterministic_across_processes": False,
    "bit_exact_on_repeat_within_process": False,
    "threads_pinned": True,
    "note": "Not bit-exact, in any setting: ModelFinder reads the wall clock while "
    "it fits each model, so the same request with the same seed -- repeated in "
    "this process or sent to a fresh one -- can return log-likelihoods and "
    "deltas that differ in the trailing digits, and, between models whose "
    "scores are close, a different ranking or best_model. Treat models within "
    "the indistinguishable margin as tied, and compare numbers with a "
    "tolerance, never by string equality.",
}

TREE_KEYS = [
    "newick",
    "newick_with_support",
    "newick_supported",
    "newick_topology",
    "model",
    "log_likelihood",
    "alignment",
    "support",
    "reproducibility",
    "engine",
    "branch_length_units",
    "warnings",
]


def _clade(taxa: str, support: float, in_ml: bool) -> dict:
    return {
        "taxa": list(taxa),
        "clade": "|".join(taxa),
        "support": support,
        "in_ml_tree": in_ml,
    }


def _engine_block() -> dict:
    return {
        "name": "IQ-TREE 3 via piqtree",
        "version": engine.engine_version(),
        "iqtree_version": engine.iqtree_version(),
    }


# --------------------------------------------------------------------------
# infer_tree, nonparametric bootstrap, scripted engine
#
# The ML tree (what `build_ml_tree` returns) and its four clades, each written
# as the side WITHOUT taxon A:
#
#   (((A:0.1,B:0.2):0.05,(C:0.3,G:0.4):0.06):0.07,(E:0.1,F:0.1):0.08,D:0.5);
#     (A,B)              -> C|D|E|F|G
#     (C,G)              -> C|G
#     ((A,B),(C,G))      -> D|E|F
#     (E,F)              -> E|F
#
# 20 replicate trees: 14 x T1, 4 x T2, 2 x T3.
#   T1 (((A,B),(C,D)),(E,F),G)   C|D|E|F|G  C|D  E|F|G  E|F
#   T2 (((A,B),(C,G)),(E,F),D)   C|D|E|F|G  C|G  D|E|F  E|F
#   T3 (((A,C),(B,D)),(E,F),G)   B|D|E|F|G  B|D  E|F|G  E|F
#
# ML clades:  E|F 20/20 = 1.0, C|D|E|F|G 18/20 = 0.9, C|G 4/20 = 0.2,
#             D|E|F 4/20 = 0.2  (ties ranked by name: C|G before D|E|F)
# Elsewhere:  E|F|G 16/20 = 0.8 and C|D 14/20 = 0.7 reach the 0.70 line, so
#             they are conflicting clades; B|D and B|D|E|F|G (0.1) are not.
# Supported (>= 0.70): 2 of 4 -> fraction_resolved 0.5; strong (>= 0.95): 1.
# Mean (1.0 + 0.9 + 0.2 + 0.2) / 4 = 0.575; min 0.2.
# --------------------------------------------------------------------------
ML = "(((A:0.1,B:0.2):0.05,(C:0.3,G:0.4):0.06):0.07,(E:0.1,F:0.1):0.08,D:0.5);"
T1, T2, T3 = (
    "(((A,B),(C,D)),(E,F),G);",
    "(((A,B),(C,G)),(E,F),D);",
    "(((A,C),(B,D)),(E,F),G);",
)


class _Replicates:
    """The engine `bootstrap_support` calls, returning scripted trees in turn."""

    def __init__(self, newicks: list[str]):
        self.newicks = newicks
        self.calls: list[tuple[str, dict]] = []

    def build_tree(self, alignment, model, **kwargs):
        self.calls.append((model, kwargs))
        return make_tree(self.newicks[len(self.calls) - 1])


def _ml_tree(newick: str, lnl: float):
    tree = make_tree(newick)
    tree.params["lnL"] = lnl
    return tree


def test_infer_tree_nonparametric_result_whole(monkeypatch):
    ml_calls = []

    def fake_build_ml_tree(seqs, model, seed=1, moltype="dna"):
        ml_calls.append((dict(seqs), model, seed, moltype))
        return _ml_tree(ML, -40.5)

    replicates = _Replicates([T1] * 14 + [T2] * 4 + [T3] * 2)
    monkeypatch.setattr(server, "build_ml_tree", fake_build_ml_tree)
    monkeypatch.setattr(bootstrap, "piqtree", lambda: replicates)

    # Positive control first: the same call with 19 replicates is refused
    # before anything runs, so the scripted engine is never reached.
    with pytest.raises(ValueError, match=r"^replicates must be between 20 and 1000"):
        infer_tree(fasta=FASTA, model="JC", replicates=19, seed=3)
    assert ml_calls == [] and replicates.calls == []

    out = infer_tree(fasta=FASTA, model="JC", replicates=20, seed=3)

    assert list(out) == TREE_KEYS
    assert out == {
        "newick": ML,
        # Each internal node carries its clade's support, 2 places, before
        # the branch length: (A,B) is C|D|E|F|G (0.90), (C,G) 0.20,
        # ((A,B),(C,G)) is D|E|F (0.20), (E,F) 1.00.
        "newick_with_support": (
            "(((A:0.1,B:0.2)0.90:0.05,(C:0.3,G:0.4)0.20:0.06)0.20:0.07,"
            "(E:0.1,F:0.1)1.00:0.08,D:0.5);"
        ),
        # Supported: C|D|E|F|G and E|F. The largest hangs from the root, E|F
        # inside it, the uncovered tips after the clades, all sorted by name.
        "newick_supported": "(((E,F),C,D,G),A,B);",
        "newick_topology": "(((A,B),(C,G)),(E,F),D);",
        "model": "JC",
        "log_likelihood": -40.5,
        "alignment": ALIGNMENT,
        "support": {
            "replicates": 20,
            "method": "nonparametric bootstrap over alignment columns",
            "seed": 3,
            "n_clades": 4,
            "n_supported": 2,
            "n_strongly_supported": 1,
            "fraction_resolved": 0.5,
            "mean_support": 0.575,
            "min_support": 0.2,
            "support_thresholds": {"supported": 0.7, "strong": 0.95},
            "clades": [
                _clade("EF", 1.0, True),
                _clade("CDEFG", 0.9, True),
                _clade("CG", 0.2, True),
                _clade("DEF", 0.2, True),
            ],
            "conflicting_clades": [
                _clade("EFG", 0.8, False),
                _clade("CD", 0.7, False),
            ],
        },
        "reproducibility": REPRODUCIBILITY["bootstrap"],
        "engine": _engine_block(),
        "branch_length_units": "substitutions per site",
        "warnings": [
            _thin(5, 7, "0.7", 8, AFTER_SUPPORT),
            DUPLICATES,
            {
                "code": "poorly_resolved",
                "message": (
                    "Only 50% of clades clear 0.70 support. Treat this as a "
                    "partially resolved tree; collapsing the unsupported nodes "
                    "to a polytomy is the honest representation."
                ),
                "fraction_resolved": 0.5,
            },
            {
                "code": "unsupported_clades",
                "message": (
                    "2 of 4 clades in this tree fall below 0.70 bootstrap "
                    "support. Those groupings are not distinguishable from "
                    f"alternatives given these data {EM} the tree draws them "
                    "with the same confidence as the rest, but they are not "
                    "results."
                ),
                "clades": [_clade("CG", 0.2, True), _clade("DEF", 0.2, True)],
            },
            {
                "code": "conflicting_support",
                "message": (
                    "2 clade(s) reached at least 0.70 support across replicates "
                    "but are ABSENT from the maximum-likelihood tree. The data "
                    "support a grouping the reported topology does not show, so "
                    "the single best tree is not the whole story."
                ),
                "clades": [_clade("EFG", 0.8, False), _clade("CD", 0.7, False)],
            },
        ],
    }
    # The ML search ran once on the caller's rows, seed and molecule type;
    # every replicate search on the same model, the caller's seed and the
    # declared sequence type (`-st`, so IQ-TREE never guesses it).
    assert NONPARAMETRIC == out["support"]["method"]
    assert ml_calls == [(ROWS, "JC", 3, "dna")]
    assert (
        replicates.calls == [("JC", {"rand_seed": 3, "other_options": "-st DNA"})] * 20
    )


# --------------------------------------------------------------------------
# infer_tree, UFBoot2, scripted engine
#
# One engine call returns the ML tree with IQ-TREE's labels (percent) on its
# internal nodes: the same topology and lengths as ML above, labelled 90, 20,
# 20, 100. Support is the label / 100, so the clades and their values are those
# of the nonparametric case; only the lines move, to 0.95 for both.
# Supported (>= 0.95): E|F alone -> 1 of 4, fraction_resolved 0.25.
# No conflicting clades: IQ-TREE labels only the clades of its own tree.
# --------------------------------------------------------------------------
UFBOOT_ML = (
    "(((A:0.1,B:0.2)90:0.05,(C:0.3,G:0.4)20:0.06)20:0.07,(E:0.1,F:0.1)100:0.08,D:0.5);"
)


class _UFBootEngine:
    def __init__(self, newick: str = UFBOOT_ML):
        self.newick = newick
        self.calls: list[tuple[str, dict]] = []

    def build_tree(self, alignment, model, **kwargs):
        self.calls.append((model, kwargs))
        return _ml_tree(self.newick, -41.25)


def test_infer_tree_ufboot_sibling_clades_and_a_fraction_that_rounds(monkeypatch):
    """Three clades: B|C|D and E|F at 100, and (A,G), whose far side from A is
    B|C|D|E|F, at 50. Supported: 2 of 3 = 0.6667 -> 0.667 (and "67%"); mean
    2.5 / 3 = 0.8333 -> 0.833. B|C|D and E|F are siblings under the root, so
    `newick_supported` orders them by name ("B|C|D" < "E|F"), not by size."""
    fake = _UFBootEngine(
        "((B:0.1,C:0.1,D:0.1)100:0.1,(E:0.1,F:0.1)100:0.1,(A:0.1,G:0.1)50:0.1);"
    )
    monkeypatch.setattr(bootstrap, "piqtree", lambda: fake)
    # Positive control: an unknown support method is refused before the engine.
    with pytest.raises(ValueError, match=r"^support_method must be one of"):
        infer_tree(fasta=FASTA, model="JC", support_method="jackknife")
    assert fake.calls == []

    out = infer_tree(fasta=FASTA, model="JC", seed=3, support_method="ufboot")

    assert out["newick_supported"] == "((B,C,D),(E,F),A,G);"
    support = {k: v for k, v in out["support"].items() if k != "support_thresholds"}
    assert support == {
        "replicates": 1000,
        "method": UFBOOT,
        "seed": 3,
        "n_clades": 3,
        "n_supported": 2,
        "n_strongly_supported": 2,
        "fraction_resolved": 0.667,
        "mean_support": 0.833,
        "min_support": 0.5,
        "clades": [
            _clade("BCD", 1.0, True),
            _clade("EF", 1.0, True),
            _clade("BCDEF", 0.5, True),
        ],
        "conflicting_clades": [],
    }
    assert out["warnings"][2:] == [
        {
            "code": "poorly_resolved",
            "message": (
                "Only 67% of clades clear 0.95 support. Treat this as a "
                "partially resolved tree; collapsing the unsupported nodes to a "
                "polytomy is the honest representation."
            ),
            "fraction_resolved": 0.667,
        },
        {
            "code": "unsupported_clades",
            "message": (
                "1 of 3 clades in this tree fall below 0.95 bootstrap support. "
                "Those groupings are not distinguishable from alternatives given "
                f"these data {EM} the tree draws them with the same confidence "
                "as the rest, but they are not results."
            ),
            "clades": [_clade("BCDEF", 0.5, True)],
        },
    ]


def test_infer_tree_ufboot_result_whole(monkeypatch):
    fake = _UFBootEngine()
    monkeypatch.setattr(bootstrap, "piqtree", lambda: fake)

    # Positive control: 999 UFBoot2 replicates are refused before the engine.
    with pytest.raises(ValueError, match=r"^ufboot replicates must be between"):
        infer_tree(fasta=FASTA, model="JC", seed=3, support_method="ufboot",
                   replicates=999)  # fmt: skip
    assert fake.calls == []

    out = infer_tree(fasta=FASTA, model="JC", seed=3, support_method="ufboot")

    assert list(out) == TREE_KEYS
    assert out == {
        # The labels IQ-TREE wrote are not carried into the plain Newick.
        "newick": ML,
        "newick_with_support": (
            "(((A:0.1,B:0.2)0.90:0.05,(C:0.3,G:0.4)0.20:0.06)0.20:0.07,"
            "(E:0.1,F:0.1)1.00:0.08,D:0.5);"
        ),
        "newick_supported": "((E,F),A,B,C,D,G);",
        "newick_topology": "(((A,B),(C,G)),(E,F),D);",
        "model": "JC",
        "log_likelihood": -41.25,
        "alignment": ALIGNMENT,
        "support": {
            "replicates": 1000,
            "method": UFBOOT,
            "seed": 3,
            "n_clades": 4,
            "n_supported": 1,
            "n_strongly_supported": 1,
            "fraction_resolved": 0.25,
            "mean_support": 0.575,
            "min_support": 0.2,
            "support_thresholds": {"supported": 0.95, "strong": 0.95},
            "clades": [
                _clade("EF", 1.0, True),
                _clade("CDEFG", 0.9, True),
                _clade("CG", 0.2, True),
                _clade("DEF", 0.2, True),
            ],
            "conflicting_clades": [],
        },
        "reproducibility": REPRODUCIBILITY["ufboot"],
        "engine": _engine_block(),
        "branch_length_units": "substitutions per site",
        "warnings": [
            _thin(5, 7, "0.7", 8, AFTER_SUPPORT),
            DUPLICATES,
            {
                "code": "poorly_resolved",
                "message": (
                    "Only 25% of clades clear 0.95 support. Treat this as a "
                    "partially resolved tree; collapsing the unsupported nodes "
                    "to a polytomy is the honest representation."
                ),
                "fraction_resolved": 0.25,
            },
            {
                "code": "unsupported_clades",
                "message": (
                    "3 of 4 clades in this tree fall below 0.95 bootstrap "
                    "support. Those groupings are not distinguishable from "
                    f"alternatives given these data {EM} the tree draws them "
                    "with the same confidence as the rest, but they are not "
                    "results."
                ),
                "clades": [
                    _clade("CDEFG", 0.9, True),
                    _clade("CG", 0.2, True),
                    _clade("DEF", 0.2, True),
                ],
            },
        ],
    }
    assert UFBOOT == "ultrafast bootstrap (UFBoot2, IQ-TREE), read from the ML tree"
    assert fake.calls == [
        (
            "JC",
            {
                "rand_seed": 3,
                "bootstrap_replicates": 1000,
                "other_options": "-st DNA",
            },
        )
    ]


def test_infer_tree_on_the_real_engine_renders_the_true_tree(fasta_easy):
    """Real IQ-TREE, on the 300-site fixture whose ML tree is the true tree with
    every clade at or near 1.00 (drift is at most 0.05). The strings that do not
    depend on the drift are compared whole; the labelled one is compared with
    its labels taken out, and the labels against the clade list."""
    # Positive control: a protein model on DNA is refused before the engine.
    with pytest.raises(ValueError, match=r"^Model 'LG' is a protein model"):
        infer_tree(fasta=fasta_easy, model="LG", replicates=20)

    out = infer_tree(fasta=fasta_easy, model="JC", replicates=20, seed=1)

    assert list(out) == TREE_KEYS
    assert {c["clade"] for c in out["support"]["clades"]} == TRUE_CLADES
    # TRUE_CLADES, laid out by `splits_to_newick`: C|D|E|F|G under the root,
    # holding C|D and E|F|G (by name), E|F inside E|F|G.
    assert out["newick_supported"] == "(((C,D),((E,F),G)),A,B);"
    labels = re.findall(r"\)([0-9.]+):", out["newick_with_support"])
    assert re.sub(r"\)[0-9.]+:", "):", out["newick_with_support"]) == out["newick"]
    assert sorted(labels) == sorted(
        f"{c['support']:.2f}" for c in out["support"]["clades"]
    )
    assert re.sub(r":[0-9.e-]+", "", out["newick"]) == out["newick_topology"]
    assert out["alignment"] == {
        "n_taxa": 7,
        "n_sites": 300,
        "moltype": "dna",
        "n_parsimony_informative": 51,
        "fraction_gaps": 0.0,
        "duplicate_sequences": [],
    }
    assert out["reproducibility"] == REPRODUCIBILITY["bootstrap"]
    assert out["engine"] == _engine_block()
    assert out["warnings"] == []


# --------------------------------------------------------------------------
# select_substitution_model, scripted ModelFinder statistics
#
# The alignment is ROWS repeated five times: 40 sites, 25 informative (each
# informative column five times), 5 gaps of 280 = 0.0179, E and F identical.
# 25 / 7 = 3.57 -> "3.6 per taxon".
#
#   model       lnL        k   AIC = 2k - 2lnL    BIC = k ln 40 - 2lnL   AICc = AIC + 2k(k+1)/(40-k-1)
#   JC         -100.25    11   222.5              241.07767              222.5 + 264/28 = 231.92857
#   F81        -100.2504  11   222.5008           241.07847              231.92937
#   K2P         -99.0     12   222.0              242.26655              222.0 + 312/27 = 233.55556
#   HKY+F       -97.5     15   225.0              250.33319              225.0 + 480/24 = 245.0
#   GTR+F+G4    -90.75    20   221.5              255.27759              221.5 + 840/19 = 265.71053
#   (ln 40 = 3.6888794541)
#
# AIC order: GTR+F+G4 221.5, K2P 222.0, JC 222.5, F81 222.5008, HKY+F 225.0;
# deltas 0, 0.5, 1.0, 1.0008 (-> 1.001), 3.5. Within 2.0: K2P, JC, F81.
# Best by AICc: JC (231.929); by BIC: JC (241.078). The criteria disagree.
# JC and F81: same k, log-likelihoods 4e-4 apart (< 1e-3) -> one model.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class _Stat:
    lnL: float
    nfp: int


STATS = {
    "JC": _Stat(-100.25, 11),
    "F81": _Stat(-100.2504, 11),
    "K2P": _Stat(-99.0, 12),
    "HKY+F": _Stat(-97.5, 15),
    "GTR+F+G4": _Stat(-90.75, 20),
}
FASTA_40 = "".join(f">{n}\n{s * 5}\n" for n, s in ROWS.items())
ALIGNMENT_40 = {**ALIGNMENT, "n_sites": 40, "n_parsimony_informative": 25}


def _score(model, lnl, k, aic, aicc, bic, delta) -> dict:
    return {
        "model": model,
        "log_likelihood": lnl,
        "n_free_parameters": k,
        "aic": aic,
        "aicc": aicc,
        "bic": bic,
        "delta": delta,
    }


GTR = _score("GTR+F+G4", -90.75, 20, 221.5, 265.711, 255.278, 0.0)
K2P = _score("K2P", -99.0, 12, 222.0, 233.556, 242.267, 0.5)
JC = _score("JC", -100.25, 11, 222.5, 231.929, 241.078, 1.0)
F81 = _score("F81", -100.2504, 11, 222.501, 231.929, 241.078, 1.001)
HKY = _score("HKY+F", -97.5, 15, 225.0, 245.0, 250.333, 3.5)

SAME_MODEL = {
    "code": "same_model_two_names",
    "message": (
        "'JC' and 'F81' have the same log-likelihood and parameter count: they "
        "are one model here. ModelFinder scores a bare 'F81', 'HKY', 'TN' or "
        "'GTR' with equal base frequencies (F81 = JC, HKY = K2P, TN = TNe, "
        "GTR = SYM); the textbook F81 and HKY85 are 'F81+F' and 'HKY+F'."
    ),
    "models": ["JC", "F81"],
}


def _close(n: int, winner: str, models: list[str]) -> dict:
    return {
        "code": "model_choice_is_close",
        "message": (
            f"{n} model(s) score within 2.0 of the winner ({winner}), which is "
            "the conventional line for 'indistinguishable'. Reporting the best "
            "model as THE model overstates what the comparison established."
        ),
        "models": models,
    }


def _disagree(best: dict) -> dict:
    return {
        "code": "criteria_disagree",
        "message": (
            f"AIC, AICc and BIC do not choose the same model: {best}. BIC "
            "penalises parameters more heavily, so this pattern usually means "
            "the extra parameters buy a real but small likelihood gain. Which "
            "to prefer is a judgement, not a result the data settle."
        ),
        "best_by_criterion": best,
    }


@pytest.fixture
def model_finder(monkeypatch):
    seeds: list[int] = []

    def fake(aln, seed):
        seeds.append(seed)
        return dict(STATS)

    monkeypatch.setattr(inference, "model_finder_stats", fake)
    return seeds


def test_select_substitution_model_result_whole(model_finder):
    # Positive control: a lower-case criterion is refused before ModelFinder.
    with pytest.raises(
        ValueError,
        match=re.escape("criterion must be one of ('AIC', 'AICc', 'BIC'), got 'aic'"),
    ):
        select_substitution_model(fasta=FASTA_40, criterion="aic")
    assert model_finder == []

    out = select_substitution_model(fasta=FASTA_40, seed=5)

    best = {"AIC": "GTR+F+G4", "AICc": "JC", "BIC": "JC"}
    assert list(out) == [
        "criterion",
        "best_model",
        "n_models_compared",
        "ranking",
        "indistinguishable_from_best",
        "best_by_criterion",
        "criteria_agree",
        "seed",
        "alignment",
        "reproducibility",
        "warnings",
    ]
    assert out == {
        "criterion": "AIC",
        "best_model": "GTR+F+G4",
        "n_models_compared": 5,
        "ranking": [GTR, K2P, JC, F81, HKY],
        "indistinguishable_from_best": ["K2P", "JC", "F81"],
        "best_by_criterion": best,
        "criteria_agree": False,
        "seed": 5,
        "alignment": ALIGNMENT_40,
        "reproducibility": MODEL_REPRODUCIBILITY,
        "warnings": [
            _thin(25, 7, "3.6", 40, FORECAST),
            DUPLICATES,
            _close(3, "GTR+F+G4", ["K2P", "JC", "F81"]),
            _disagree(best),
            SAME_MODEL,
        ],
    }
    assert model_finder == [5]


def test_select_substitution_model_named_set_result_whole(model_finder):
    """JC69 and K80 are read as JC and K2P and listed in `resolved_names`; F81
    is IQ-TREE's own name and is not rewritten. A named set is returned whole
    whatever `top_n` is. Within the set, AIC ranks K2P 222.0, JC 222.5 (0.5),
    F81 222.5008 (0.5008 -> 0.501); AICc and BIC both pick JC."""
    with pytest.raises(
        ValueError,
        match=re.escape(
            "model_finder did not score ['TIM9']. Use IQ-TREE names with their "
            "suffixes, e.g. 'HKY+F', 'F81+F', 'K2P', 'JC', 'GTR+F+G4'. Base "
            "names it scored: ['F81', 'GTR', 'HKY', 'JC', 'K2P']."
        ),
    ):
        select_substitution_model(fasta=FASTA_40, models=["JC", "TIM9"])

    out = select_substitution_model(
        fasta=FASTA_40, top_n=1, models=["JC69", "K80", "F81"]
    )

    best = {"AIC": "K2P", "AICc": "JC", "BIC": "JC"}
    assert list(out)[-5:] == [
        "restricted_to",
        "resolved_names",
        "alignment",
        "reproducibility",
        "warnings",
    ]
    assert out == {
        "criterion": "AIC",
        "best_model": "K2P",
        "n_models_compared": 3,
        "ranking": [
            {**K2P, "delta": 0.0},
            {**JC, "delta": 0.5},
            {**F81, "delta": 0.501},
        ],
        "indistinguishable_from_best": ["JC", "F81"],
        "best_by_criterion": best,
        "criteria_agree": False,
        "seed": 1,
        "restricted_to": ["JC", "K2P", "F81"],
        "resolved_names": {"JC69": "JC", "K80": "K2P"},
        "alignment": ALIGNMENT_40,
        "reproducibility": MODEL_REPRODUCIBILITY,
        "warnings": [
            _thin(25, 7, "3.6", 40, FORECAST),
            DUPLICATES,
            _close(2, "K2P", ["JC", "F81"]),
            _disagree(best),
            SAME_MODEL,
        ],
    }


# --------------------------------------------------------------------------
# compare_trees
# --------------------------------------------------------------------------
TAXON_SETS_DIFFER = (
    "The two trees do not have the same taxa, so the distance is computed on "
    "the shared subset only and is not comparable to an RF distance between "
    "trees on the full taxon set."
)


def test_compare_trees_on_different_taxon_sets_result_whole():
    """Shared taxa A-E. Pruned, A is ((A,B),(C,D),E): splits AB|CDE and CD|ABE,
    written without A as C|D|E and C|D. B is ((A,C),(B,D),E): B|D|E and B|D.
    No split in common: RF 4 of a possible 2 + 2, normalised 1.0."""
    with pytest.raises(TreeInputError, match=re.escape("newick_b is not valid Newick")):
        compare_trees("((A,B),(C,D),(E,F));", "((A,C),(B,D),(E,G);")

    out = compare_trees("((A,B),(C,D),(E,F));", "((A,C),(B,D),(E,G));")

    assert list(out) == [
        "robinson_foulds",
        "normalised_robinson_foulds",
        "identical_topology",
        "n_shared_clades",
        "only_in_a",
        "only_in_b",
        "shared_taxa",
        "warnings",
    ]
    assert out == {
        "robinson_foulds": 4,
        "normalised_robinson_foulds": 1.0,
        "identical_topology": False,
        "n_shared_clades": 0,
        "only_in_a": ["C|D", "C|D|E"],
        "only_in_b": ["B|D", "B|D|E"],
        "shared_taxa": 5,
        "warnings": [
            {
                "code": "taxon_sets_differ",
                "message": TAXON_SETS_DIFFER,
                "only_in_a": ["F"],
                "only_in_b": ["G"],
            }
        ],
    }


def test_compare_trees_identical_and_star_results_whole():
    """A rotated Newick string is the same tree: three shared splits, RF 0.
    A star has no split, so star against star has nothing to normalise by
    (None, not 0.0); star against ((A,B),(C,D)) differs by C|D alone."""
    rotated = compare_trees("((A,B),(C,D),(E,F));", "((F,E),(D,C),(B,A));")
    assert rotated == {
        "robinson_foulds": 0,
        "normalised_robinson_foulds": 0.0,
        "identical_topology": True,
        "n_shared_clades": 3,
        "only_in_a": [],
        "only_in_b": [],
        "shared_taxa": 6,
        "warnings": [],
    }
    assert compare_trees("(A,B,C,D);", "((A,B),(C,D));") == {
        "robinson_foulds": 1,
        "normalised_robinson_foulds": 1.0,
        "identical_topology": False,
        "n_shared_clades": 0,
        "only_in_a": [],
        "only_in_b": ["C|D"],
        "shared_taxa": 4,
        "warnings": [],
    }
    assert compare_trees("(A,B,C,D);", "(D,C,B,A);") == {
        "robinson_foulds": 0,
        "normalised_robinson_foulds": None,
        "identical_topology": True,
        "n_shared_clades": 0,
        "only_in_a": [],
        "only_in_b": [],
        "shared_taxa": 4,
        "warnings": [],
    }


def test_compare_trees_refusals_word_for_word(tmp_path):
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Only 3 shared taxa; at least 4 are needed for an unrooted tree to "
            "have any internal edge to compare."
        ),
    ):
        compare_trees("((A,B),(C,D));", "((A,B),(C,E));")
    with pytest.raises(
        ValueError,
        match=re.escape("Give newick_a and newick_b, or trees_path, not both."),
    ):
        compare_trees("((A,B),(C,D));", None, trees_path=str(tmp_path / "t.nwk"))
    with pytest.raises(
        ValueError, match=re.escape("Give both newick_a and newick_b, or trees_path.")
    ):
        compare_trees("((A,B),(C,D));")

    three = tmp_path / "three.nwk"
    three.write_text("((A,B),(C,D));\n((A,C),(B,D));\n((A,D),(B,C));\n")
    with pytest.raises(
        ValueError,
        match=re.escape(
            "trees_path must hold exactly two Newick trees (each ending in ';'), "
            "tree A then tree B; found 3."
        ),
    ):
        compare_trees(trees_path=str(three))
    # A relative path names the directory it was resolved against.
    with pytest.raises(InputFileError) as missing:
        compare_trees(trees_path="no-such-golden-trees.nwk")
    assert str(missing.value) == (
        "trees_path: no such file: no-such-golden-trees.nwk (relative paths "
        f"resolve against the server's working directory, {os.getcwd()})."
    )

    # Positive control: two trees in a file give what they give inline.
    two = tmp_path / "two.nwk"
    two.write_text("((A,B),(C,D),(E,F));\n((A,C),(B,D),(E,G));\n")
    assert compare_trees(trees_path=str(two)) == compare_trees(
        "((A,B),(C,D),(E,F));", "((A,C),(B,D),(E,G));"
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "compare_trees names clades by joining tips with '|', so with a '|' in "
        "a tip label two different clades get one name and the same name is "
        "listed in both only_in_a and only_in_b"
    ),
)
def test_compare_trees_names_each_differing_clade_distinctly():
    """`format_split` joins a clade's tips with `|`, and `parse_newick` accepts
    a `|` in a label. Taxa 0, a, a|b, b|c, c, d: A has clades {a|b, c} and
    {a, d}; B has {a, b|c} and {a|b, d}. The first of A's and the first of B's
    are different clades, both written `a|b|c`, so the caller sees `a|b|c`
    listed as only in A AND only in B, beside n_shared_clades 0."""
    # Positive control: the same trees with the `|` taken out of the labels
    # give disjoint lists that name every differing clade once.
    plain = compare_trees("((ab,c),(a,d),(0,bc));", "((a,bc),(ab,d),(0,c));")
    # Anchored on "0": A's clades are ab|c, a|d and the far side of (0,bc),
    # a|ab|c|d; B's are a|bc, ab|d and a|ab|bc|d. None in common.
    assert plain["only_in_a"] == ["ab|c", "a|ab|c|d", "a|d"]  # "b" < "|"
    assert plain["only_in_b"] == ["ab|d", "a|ab|bc|d", "a|bc"]
    assert plain["robinson_foulds"] == 6

    out = compare_trees("((a|b,c),(a,d),(0,b|c));", "((a,b|c),(a|b,d),(0,c));")
    assert out["robinson_foulds"] == 6
    assert set(out["only_in_a"]).isdisjoint(out["only_in_b"]), out


# --------------------------------------------------------------------------
# map_positions
#
#   column   1234567
#   a        AC--GTA     positions 1 2 . . 3 4 5
#   b        -CAAG-A     positions . 1 2 3 4 . 5
#   c        ACA-GTT     positions 1 2 3 . 4 5 6
# --------------------------------------------------------------------------
SHORT = ">a\nAC--GTA\n>b\n-CAAG-A\n>c\nACA-GTT\n"


def test_map_positions_by_position_and_by_column_results_whole():
    with pytest.raises(
        AlignmentError,
        match=re.escape(
            "position must be 1-5: 'a' has 5 residues (gaps not counted); got 6."
        ),
    ):
        map_positions(aligned=True, fasta=SHORT, sequence="a", position=6)

    # Residue 3 of a (G) is in column 5; b and c hold their 4th residue there.
    by_position = map_positions(aligned=True, fasta=SHORT, sequence="a", position=3)
    assert list(by_position) == [
        "column",
        "n_columns",
        "query",
        "rows",
        "window",
        "aligned_by",
        "warnings",
    ]
    assert by_position == {
        "column": 5,
        "n_columns": 7,
        "query": {"sequence": "a", "position": 3, "column": None},
        "rows": {
            "a": {"position": 3, "residue": "G"},
            "b": {"position": 4, "residue": "G"},
            "c": {"position": 4, "residue": "G"},
        },
        # Five columns either side, clipped to the alignment: 1-7.
        "window": {"columns": [1, 7], "rows": {"a": "AC--GTA", "b": "-CAAG-A", "c": "ACA-GTT"}},
        "aligned_by": None,
        "warnings": [],
    }  # fmt: skip

    # Column 4: a and c are at a gap, between their 2nd/3rd and 3rd/4th residues.
    by_column = map_positions(aligned=True, fasta=SHORT, column=4)
    assert by_column["query"] == {"sequence": None, "position": None, "column": 4}
    assert by_column["rows"] == {
        "a": {"position": None, "residue": "-", "between": [2, 3]},
        "b": {"position": 3, "residue": "A"},
        "c": {"position": None, "residue": "-", "between": [3, 4]},
    }


def test_map_positions_window_is_clipped_to_eleven_columns():
    """15 columns; column 8 shows columns 3-13 (8 +/- 5). Row `g` has no residue
    before column 9, so at column 8 it is between nothing and its residue 1."""
    fasta = ">s\nACGTACGTACGTACG\n>g\n--------ACGTACG\n"
    out = map_positions(aligned=True, fasta=fasta, column=8)
    assert out["window"] == {
        "columns": [3, 13],
        "rows": {"s": "GTACGTACGTA", "g": "------ACGTA"},
    }
    assert out["rows"] == {
        "s": {"position": 8, "residue": "T"},
        "g": {"position": None, "residue": "-", "between": [None, 1]},
    }
    with pytest.raises(
        AlignmentError,
        match=re.escape("column must be 1-15 (the alignment has 15 columns); got 16."),
    ):
        map_positions(aligned=True, fasta=fasta, column=16)


def test_map_positions_refusal_on_a_row_with_no_residues_names_no_empty_range():
    fasta = ">a\nAC-GT\n>g\n-----\n>b\nACAGT\n"
    # Positive control: a row with residues is answered.
    assert map_positions(aligned=True, fasta=fasta, sequence="a", position=3)[
        "rows"
    ] == {
        "a": {"position": 3, "residue": "G"},
        "g": {"position": None, "residue": "-", "between": [None, None]},
        "b": {"position": 4, "residue": "G"},
    }
    with pytest.raises(AlignmentError) as refused:
        map_positions(aligned=True, fasta=fasta, sequence="g", position=1)
    # Until #164: "position must be 1-0: 'g' has 0 residues (gaps not
    # counted); got 1.", a range that holds no position (a strict xfail).
    assert "1-0" not in str(refused.value), str(refused.value)


# --------------------------------------------------------------------------
# align_sequences, real MAFFT
#
# Equal-length input that differs only by substitutions: MAFFT inserts no gap,
# so the alignment is the input row for row.
#        123456789012
#   a    ACGTACGTACGT
#   b    ACGTACGAACGT
#   c    ACCTACGAACGA
#   d    ACCTACGTACGT
# Informative: col 3 (G2 C2) and col 8 (T2 A2); col 12 is T3 A1. 2 / 4 = 0.5.
# --------------------------------------------------------------------------
UNALIGNED = ">a\nACGTACGTACGT\n>b\nACGTACGAACGT\n>c\nACCTACGAACGA\n>d\nACCTACGTACGT\n"
MAFFT_OPTIONS = ["--auto", "--thread", "1", "--preservecase", "--inputorder", "--nuc"]


def _mafft_block() -> dict:
    return {"name": "MAFFT", "version": msa.mafft_version(), "options": MAFFT_OPTIONS}


def test_align_sequences_result_whole():
    with pytest.raises(
        AlignmentError,
        match=re.escape(
            "Input contains gap or missing-data characters ['-']. align_sequences "
            "takes UNALIGNED sequences; remove the gaps first. If the sequences "
            "are already aligned, pass them to infer_tree as they are."
        ),
    ):
        align_sequences(fasta=">a\nAC-GT\n>b\nACGT\n")

    out = align_sequences(fasta=UNALIGNED)

    assert list(out) == [
        "fasta",
        "written_to",
        "alignment",
        "sequence_type",
        "input_lengths",
        "engine",
        "ready_for_infer_tree",
        "warnings",
    ]
    assert out == {
        "fasta": UNALIGNED,
        "written_to": None,
        "alignment": {
            "n_taxa": 4,
            "n_sites": 12,
            "moltype": "dna",
            "n_parsimony_informative": 2,
            "fraction_gaps": 0.0,
            "duplicate_sequences": [],
        },
        "sequence_type": "dna",
        "input_lengths": {"min": 12, "max": 12},
        "engine": _mafft_block(),
        "ready_for_infer_tree": True,
        "warnings": [_thin(2, 4, "0.5", 12, FORECAST)],
    }


def test_align_sequences_two_sequences_result_whole():
    out = align_sequences(fasta=">x\nACGTAC\n>y\nACGTTC\n")
    assert out == {
        "fasta": ">x\nACGTAC\n>y\nACGTTC\n",
        "written_to": None,
        "alignment": {
            "n_taxa": 2,
            "n_sites": 6,
            "moltype": "dna",
            "n_parsimony_informative": 0,
            "fraction_gaps": 0.0,
            "duplicate_sequences": [],
        },
        "sequence_type": "dna",
        "input_lengths": {"min": 6, "max": 6},
        "engine": _mafft_block(),
        "ready_for_infer_tree": False,
        "warnings": [
            _thin(0, 2, "0.0", 6, FORECAST),
            {
                "code": "too_few_taxa_for_a_tree",
                "message": (
                    "2 sequences were aligned, but infer_tree needs at least 4: "
                    "an unrooted tree on fewer has only one topology."
                ),
            },
        ],
    }
    with pytest.raises(
        AlignmentError, match=re.escape("Need at least 2 sequences to align, got 1.")
    ):
        align_sequences(fasta=">x\nACGTAC\n")


def test_align_sequences_out_path_file_holds_the_rows_byte_for_byte(tmp_path):
    target = tmp_path / "aligned.fasta"
    out = align_sequences(fasta=UNALIGNED, out_path=str(target))
    assert out["fasta"] is None
    assert out["written_to"] == str(target.resolve())
    assert target.read_bytes() == UNALIGNED.encode("ascii")
    assert out["ready_for_infer_tree"] is True

    # Negative: the same path again is refused and the file is left as it was.
    with pytest.raises(
        InputFileError,
        match=re.escape(
            f"out_path: {target} already exists; give a new path (it is never "
            "overwritten)."
        ),
    ):
        align_sequences(fasta=">p\nAAAA\n>q\nAAAT\n", out_path=str(target))
    assert target.read_bytes() == UNALIGNED.encode("ascii")


# --------------------------------------------------------------------------
# simulate_alignment
# --------------------------------------------------------------------------
FOUR = "((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);"


def _informative(rows: dict[str, str]) -> int:
    """An independent count: columns with two states each in two or more rows."""
    n = 0
    for column in zip(*rows.values(), strict=True):
        counts = [column.count(s) for s in "ACGT"]
        n += sum(c >= 2 for c in counts) >= 2
    return n


def test_simulate_alignment_refusals_word_for_word():
    cases = {
        "((A:0.1,B:0.1):0.1,C:0.1);": (
            "The tree has 3 tips; simulate_alignment takes 4-200, the same range "
            "infer_tree accepts, so that its output can be fed straight back in."
        ),
        "((A,B:0.1):0.1,(C:0.1,D:0.1):0.1);": (
            "1 edge(s) have no branch length (e.g. ['A']). Branch lengths are "
            "the amount of change to simulate; without them every sequence comes "
            "back identical to the root, which is an alignment with no signal, "
            "not a simulation."
        ),
        # Postorder: A first, then C.
        "((A:-1,B:0.1):0.1,(C:nan,D:0.1):0.1);": (
            "2 branch length(s) are not finite and non-negative ([-1.0, nan]). "
            "IQ-TREE simulates a negative or NaN length as 0 and cannot read an "
            "infinite one, so the tree returned as the true tree would not be "
            "the tree simulated."
        ),
    }
    for newick, message in cases.items():
        with pytest.raises(ValueError) as refused:
            simulate_alignment(newick=newick, length=10)
        assert str(refused.value) == message, newick
    with pytest.raises(ValueError) as refused:
        simulate_alignment(newick=FOUR, length=0)
    assert str(refused.value) == (
        "length must be an integer between 1 and 100000, got 0."
    )
    # Positive control: the tree with every length given, and length 1, runs.
    assert simulate_alignment(newick=FOUR, length=1)["alignment"]["n_sites"] == 1


def test_simulate_alignment_result_whole_on_the_real_engine():
    out = simulate_alignment(newick=FOUR, model="JC", length=40, seed=11)

    assert list(out) == [
        "fasta",
        "true_newick",
        "model",
        "alignment",
        "seed",
        "warnings",
    ]
    assert re.fullmatch(r"(>[ABCD]\n[ACGT]{40}\n){4}", out["fasta"]), out["fasta"]
    rows = dict(re.findall(r">(\w)\n(\w+)\n", out["fasta"]))
    assert sorted(rows) == ["A", "B", "C", "D"]
    assert len(set(rows.values())) == 4  # no two rows identical
    # piqtree 0.8.3's simulation under this seed is the same in every process
    # (measured: identical rows from two fresh processes). 6 informative
    # sites, counted here independently of `parsimony_informative` too, so a
    # change in the engine's rows and a change in the counting read apart.
    assert _informative(rows) == 6
    assert out == {
        "fasta": out["fasta"],
        "true_newick": FOUR,
        "model": "JC",
        "alignment": {
            "n_taxa": 4,
            "n_sites": 40,
            "moltype": "dna",
            "n_parsimony_informative": 6,
            "fraction_gaps": 0.0,
            "duplicate_sequences": [],
        },
        "seed": 11,
        "warnings": [_thin(6, 4, "1.5", 40, FORECAST)],
    }
    # Seeded: the same request gives the same rows.
    assert simulate_alignment(newick=FOUR, model="JC", length=40, seed=11) == out


def test_simulate_missing_length_refusal_names_only_what_the_caller_wrote():
    """The refusal gives example edges "e.g. [...]" so the caller can find them.
    A tip is named by its label. An unlabelled internal edge gets the name
    cogent3 made up for it, `edge.0`, which the caller cannot find in their
    tree (and which a real tip may also be called)."""
    # Positive control: a tip without a length is named by its label.
    with pytest.raises(ValueError, match=re.escape("(e.g. ['A'])")):
        simulate_alignment(newick="((A,B:0.1):0.1,(C:0.1,D:0.1):0.1);", length=10)
    newick = "((A:0.1,B:0.1),(C:0.1,D:0.1):0.1);"
    with pytest.raises(
        ValueError, match=r"^1 edge\(s\) have no branch length"
    ) as refused:
        simulate_alignment(newick=newick, length=10)
    # Today: "1 edge(s) have no branch length (e.g. ['edge.0']). ..."
    assert "edge." not in str(refused.value), str(refused.value)


# --------------------------------------------------------------------------
# capabilities, the instructions, and advisories no tool call above reaches
# --------------------------------------------------------------------------
def test_capabilities_result_whole():
    out = capabilities()
    assert out == {
        "engine": "IQ-TREE 3 via piqtree",
        "engine_version": engine.engine_version(),
        "iqtree_version": engine.iqtree_version(),
        "n_substitution_models": 215,
        "criteria": ["AIC", "AICc", "BIC"],
        "aligner_version": msa.mafft_version(),
        "aligner_error": None,
        "limits": {
            "min_sequences_to_align": 2,
            "min_taxa": 4,
            "max_taxa": 200,
            "max_sites": 100000,
            "min_replicates": 20,
            "max_replicates": 1000,
            "ufboot_min_replicates": 1000,
            "ufboot_max_replicates": 10000,
            "max_compare_shared_taxa": 1000,
        },
        "support_thresholds": {
            "supported": 0.7,
            "strong": 0.95,
            "ufboot_supported": 0.95,
        },
        "threads_pinned": True,
    }
    assert "substitution_models" not in out
    with_models = capabilities(include_models=True)
    assert len(with_models["substitution_models"]) == 215
    assert with_models["substitution_models"] == sorted(
        with_models["substitution_models"]
    )
    assert {"JC", "GTR", "LG", "WAG"} <= set(with_models["substitution_models"])


def test_the_instructions_render_the_thresholds_as_numbers():
    text = server.INSTRUCTIONS
    assert (
        "different scales: nonparametric clades are supported at 0.70,\n"
        "UFBoot2 clades at 0.95 (Hoang et al. 2018)." in text
    )
    assert "winner. Models within 2.0 of the best are conventionally\n" in text
    # No placeholder survived unrendered.
    assert "{" not in text and "}" not in text


def test_fit_and_alignment_advisories_word_for_word():
    """Saturated branches, a gappy alignment and unpinned threads, together, in
    `collect`'s order. 40 informative sites over 4 taxa is exactly 10 per
    taxon: on the line, so `thin_information` stays silent."""
    stats = AlignmentStats(
        n_taxa=4,
        n_sites=10,
        moltype="dna",
        n_parsimony_informative=40,
        fraction_gaps=0.6,
        duplicate_sequences=[],
    )
    out = collect(stats=stats, pinned=False, newick="(A:9.95,B:0.1,(C:0.1,D:10):0.2);")
    assert out == [
        {
            "code": "saturated_branch_lengths",
            "message": (
                "2 branch length(s) reached the optimiser's ceiling of 10.0 "
                "substitutions per site (largest 10.0000). Those branches were "
                "not estimated, they were stopped there: the sequences are so "
                "divergent along them that the likelihood no longer "
                "distinguishes longer from longer still. Read them as 'at least "
                "10.0', not as a measurement, and treat any distance computed "
                "from this tree as a lower bound."
            ),
            "n_saturated": 2,
            "max_branch_length": 10.0,
        },
        {
            "code": "gappy_alignment",
            "message": (
                "60% of the alignment is gaps or missing data. Sites are still "
                "resampled whole by the bootstrap, so support values remain "
                "interpretable, but the effective information is far below the "
                "nominal 10 sites."
            ),
            "fraction_gaps": 0.6,
        },
        {
            "code": "threads_not_pinned",
            "message": (
                "OMP_NUM_THREADS is not 1. Likelihood sums are accumulated in "
                "thread-completion order and floating-point addition is not "
                "associative, so results may not reproduce even with a fixed seed."
            ),
        },
    ]
    # Positive control: just under each line, nothing fires.
    calm = AlignmentStats(4, 10, "dna", 40, 0.4999, [])
    assert collect(stats=calm, pinned=True, newick="(A:9.89,B:0.1,C:0.2);") == []


# --------------------------------------------------------------------------
# The wire: a real server process, over stdio, as a client sees the result
# --------------------------------------------------------------------------
def _rpc(proc, message: dict) -> dict | None:
    proc.stdin.write(json.dumps(message) + "\n")
    proc.stdin.flush()
    if "id" not in message:
        return None
    while True:
        line = proc.stdout.readline()
        if not line:
            raise AssertionError("the server closed stdout")
        reply = json.loads(line)
        if reply.get("id") == message["id"]:
            return reply


def _call(proc, rid: int, name: str, arguments: dict) -> dict:
    reply = _rpc(
        proc,
        {"jsonrpc": "2.0", "id": rid, "method": "tools/call",
         "params": {"name": name, "arguments": arguments}},
    )  # fmt: skip
    assert reply is not None
    return reply["result"]


def test_a_real_server_process_sends_the_result_and_the_refusal_verbatim():
    """The JSON a client reads: the structured result is the direct call's,
    the text block is that result as indented JSON, and a refusal is one text
    block holding the SDK's prefix and the tool's own message."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "phylokit_mcp.server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    try:
        _rpc(proc, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                       "clientInfo": {"name": "golden", "version": "0"}},
        })  # fmt: skip
        _rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        good = _call(proc, 2, "compare_trees",
                     {"newick_a": "((A,B),(C,D),(E,F));", "newick_b": "((A,C),(B,D),(E,G));"})  # fmt: skip
        bad = _call(proc, 3, "compare_trees",
                    {"newick_a": "((A,B),(C,D));", "newick_b": "((A,B),(C,E));"})  # fmt: skip
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)

    direct = compare_trees("((A,B),(C,D),(E,F));", "((A,C),(B,D),(E,G));")
    assert good == {
        "content": [{"type": "text", "text": json.dumps(direct, indent=2)}],
        "structuredContent": direct,
        "isError": False,
    }
    assert bad == {
        "content": [
            {
                "type": "text",
                "text": (
                    "Error executing tool compare_trees: Only 3 shared taxa; at "
                    "least 4 are needed for an unrooted tree to have any "
                    "internal edge to compare."
                ),
            }
        ],
        "isError": True,
    }


def test_in_process_mcp_returns_the_direct_result_unchanged(model_finder):
    """Through the registered tool, with the scripted ModelFinder: the
    structured content equals the direct call, key order included."""
    mcp = build_server()

    async def call() -> dict:
        r = await mcp.call_tool(
            "select_substitution_model", {"fasta": FASTA_40, "seed": 5}
        )
        return r.structured_content

    via_mcp = anyio.run(call)
    direct = select_substitution_model(fasta=FASTA_40, seed=5)
    assert via_mcp == direct
    assert list(via_mcp) == list(direct)
    assert via_mcp["ranking"][3] == F81
    assert model_finder == [5, 5]
