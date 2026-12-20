"""`select_substitution_model`'s result compared whole, around a stand-in ranker.

Two of its mutants survived the whole-module sweep of #51 (47, 49): the
default of `selection.pop("model_warnings", [])` could become None or go, and
every test still passed, because every ranker the tests used, the real one
and the stand-ins in `test_models.py`, returns that key. The tool is written
to accept a selection without it, and this pins what it returns then: the
advisories alone, with nothing appended and no crash.

The stand-in ranks two models; the alignment is real and small enough to
count by hand. Rows A and B are identical. Column 4 (T,T,A,A) and column 9
(A,A,T,T) are the parsimony-informative ones; columns 1 and 10 vary in one
row only. So 2 sites across 4 taxa, 0.5 per taxon, under the 10-per-taxon
line of `thin_information`.
"""

from __future__ import annotations

import pytest

from phylokit_mcp import server
from phylokit_mcp.inference import CRITERIA

FASTA = ">A\nACGTACGTAC\n>B\nACGTACGTAC\n>C\nACGAACGTTC\n>D\nTCGAACGTTA\n"

RANKING = [{"model": "HKY", "delta": 0.0}, {"model": "JC", "delta": 5.0}]

ADVISORIES = [
    {
        "code": "thin_information",
        "message": (
            "2 parsimony-informative sites across 4 taxa (0.5 per taxon). Alignment "
            "LENGTH is 10, but length is not evidence — only variable sites shared "
            "by at least two taxa carry topological signal. Expect low support for "
            "reasons of information content."
        ),
        "n_parsimony_informative": 2,
        "n_sites": 10,
    },
    {
        "code": "duplicate_sequences",
        "message": (
            "Some sequences are identical. Their branching order relative to one "
            "another is arbitrary — the tree will show one, drawn no differently "
            "from a resolved node — and their branch lengths will be zero."
        ),
        "groups": [["A", "B"]],
    },
]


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


def _expected(warnings: list[dict]) -> dict:
    return {
        "criterion": "AIC",
        "best_model": "HKY",
        "n_models_compared": 2,
        "ranking": RANKING,
        "indistinguishable_from_best": [],
        "best_by_criterion": {"AIC": "HKY", "AICc": "HKY", "BIC": "HKY"},
        "criteria_agree": True,
        "seed": 1,
        "alignment": {
            "n_taxa": 4,
            "n_sites": 10,
            "moltype": "dna",
            "n_parsimony_informative": 2,
            "fraction_gaps": 0.0,
            "duplicate_sequences": [["A", "B"]],
        },
        "reproducibility": MODEL_REPRODUCIBILITY,
        "warnings": warnings,
    }


@pytest.fixture
def ranker(monkeypatch):
    """A stand-in for `select_model`; `extra` is what it puts under
    `model_warnings`, or None to leave the key out."""
    monkeypatch.setattr(server.engine, "threads_pinned", lambda: True)

    def install(extra: list[dict] | None) -> None:
        def fake(seqs, *, criterion, seed, top_n, moltype, models):
            out = {
                "criterion": criterion,
                "best_model": "HKY",
                "n_models_compared": 2,
                "ranking": RANKING,
                "indistinguishable_from_best": [],
                "best_by_criterion": {c: "HKY" for c in CRITERIA},
                "criteria_agree": True,
                "seed": seed,
            }
            if extra is not None:
                out["model_warnings"] = extra
            return out

        monkeypatch.setattr(server, "select_model", fake)

    return install


def test_a_selection_without_model_warnings_returns_the_advisories_alone(ranker):
    ranker(None)
    assert server.select_substitution_model(fasta=FASTA) == _expected(ADVISORIES)


def test_model_warnings_follow_the_advisories_and_leave_the_selection(ranker):
    twin = {"code": "same_model", "models": ["F81", "JC"]}
    ranker([twin])
    assert server.select_substitution_model(fasta=FASTA) == _expected(
        [*ADVISORIES, twin]
    )
    ranker([])
    assert server.select_substitution_model(fasta=FASTA) == _expected(ADVISORIES)
