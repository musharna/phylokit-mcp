"""The declared sequence type reaches IQ-TREE; IQ-TREE does not guess it.

piqtree hands IQ-TREE the names and the sequence strings, nothing else, and
IQ-TREE then works out the sequence type from the characters. A protein
alignment of A, C, G and T only (alanine, cysteine, glycine, threonine) is
valid protein, and `sequence_type="protein"` is this server's declaration that
it is protein; IQ-TREE read it as DNA all the same. `select_substitution_model`
then ranked 168 nucleotide models for it and named a DNA model best, with no
warning, and `build_ml_tree` failed with IQ-TREE's "File not found LG". Found
while killing `build_ml_tree`'s mutants in the #51 sweep.

Real engine throughout: the guess is IQ-TREE's, so only IQ-TREE can show it.
"""

from __future__ import annotations

import piqtree
import pytest

from phylokit_mcp.inference import build_ml_tree, select_model
from phylokit_mcp.server import select_substitution_model

# Six taxa in two groups, letters A, C, G and T only: protein or DNA as declared.
ROWS = {
    "a": "ACGTACGTACGTAAGTACGTACCTACGTACGGTACCA",
    "b": "ACGTACGTACGTAAGTACGTACCTACGTAAGGTACCA",
    "c": "ACGTTCGTACGAACGTACGAACGTACGTTCGGTTCCA",
    "d": "ACGTTCGTACGAACGTACGAACGTACGTTAGGTTCCT",
    "e": "TCGTTCGAACGAACGTTCGAACGTAGGTTCGCTTGCT",
    "f": "TCGTTCGAACGAACGTTCGAACGTAGGTTAGCTTGCA",
}


def _bases(kind: str) -> set[str]:
    """IQ-TREE's own base model names for one sequence type, upper-cased:
    piqtree lists "Blosum62" where ModelFinder reports "BLOSUM62"."""
    table = piqtree.available_models(kind)
    return {str(m).upper() for m in table.columns["Abbreviation"]}


def _ranked_bases(result: dict) -> set[str]:
    return {m["model"].split("+")[0].upper() for m in result["ranking"]}


@pytest.fixture(scope="module")
def bases() -> dict[str, set[str]]:
    dna, protein = _bases("dna"), _bases("protein")
    assert dna and protein and not dna & protein
    return {"dna": dna, "protein": protein}


def test_model_selection_ranks_protein_models_for_declared_protein(bases):
    as_protein = select_model(ROWS, top_n=1000, moltype="protein")
    assert _ranked_bases(as_protein) <= bases["protein"]
    assert "LG" in _ranked_bases(as_protein)
    assert as_protein["best_model"].split("+")[0].upper() in bases["protein"]
    # Positive control: the same rows declared DNA are ranked as DNA. Not
    # compared as a subset of piqtree's DNA list, which lacks "K3Pu", a name
    # ModelFinder ranks (see `model_finder_stats`).
    as_dna = select_model(ROWS, top_n=1000, moltype="dna")
    assert not _ranked_bases(as_dna) & bases["protein"]
    assert {"JC", "K3PU"} <= _ranked_bases(as_dna)


def test_the_tool_ranks_protein_models_for_declared_protein(bases):
    fasta = "".join(f">{name}\n{row}\n" for name, row in ROWS.items())
    out = select_substitution_model(fasta=fasta, sequence_type="protein", top_n=5)
    assert out["alignment"]["moltype"] == "protein"
    assert _ranked_bases(out) <= bases["protein"]
    assert out["n_models_compared"] > 100
    # Positive control: the default declaration, DNA, still ranks DNA models.
    dna = select_substitution_model(fasta=fasta, top_n=1000)
    assert not _ranked_bases(dna) & bases["protein"]
    assert "JC" in _ranked_bases(dna)


def test_a_protein_model_builds_a_tree_on_declared_protein():
    tree = build_ml_tree(ROWS, "LG", seed=1, moltype="protein")
    assert set(tree.get_tip_names()) == set(ROWS)
    assert tree.params["lnL"] < 0
    # Positive control: as DNA, the rows take a DNA model.
    as_dna = build_ml_tree(ROWS, "JC", seed=1, moltype="dna")
    assert set(as_dna.get_tip_names()) == set(ROWS)
    # The two fits are of different models over different alphabets.
    assert tree.params["lnL"] != as_dna.params["lnL"]
