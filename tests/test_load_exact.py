"""`server._load` called directly: its default, its refusal, and its result.

Two of its mutants survived the whole-module sweep of #51 (1, 2): its default
`sequence_type` could become "XXdnaXX" or "DNA", because both tools that call
it pass a sequence type of their own. The default is what a direct caller
gets, and it is the documented one: DNA, declared rather than sniffed.
"""

from __future__ import annotations

import pytest

from phylokit_mcp.alignment import AlignmentError
from phylokit_mcp.server import _load

DNA = ">A\nACGTAC\n>B\nACGAAC\n>C\nTCGAAC\n>D\nTCGATC\n"
PROTEIN = ">A\nMKLVWQ\n>B\nMKLVWE\n>C\nMKLAWQ\n>D\nMRLAWQ\n"
ROWS = {"A": "ACGTAC", "B": "ACGAAC", "C": "TCGAAC", "D": "TCGATC"}


def test_the_default_is_dna():
    assert _load(DNA) == ROWS
    assert _load(DNA, "dna") == ROWS
    # Protein read under the default is refused as DNA, by name. K, M, R, V and
    # W are not named: each is an IUPAC nucleotide ambiguity code, which DNA
    # accepts.
    with pytest.raises(AlignmentError) as exc:
        _load(PROTEIN)
    assert str(exc.value) == (
        "Unrecognised characters for dna: ['E', 'L', 'Q']."
        " If this is a protein alignment, pass sequence_type='protein': the "
        "molecule type is declared, never guessed, because an alignment of only "
        "A/C/G/T is a valid protein alignment too and guessing wrong silently "
        "fits the wrong substitution model."
    )
    assert _load(PROTEIN, "protein") == {
        "A": "MKLVWQ",
        "B": "MKLVWE",
        "C": "MKLAWQ",
        "D": "MRLAWQ",
    }


def test_an_unknown_sequence_type_is_refused_with_the_valid_ones():
    for bad in ("rna", "DNA", ""):
        with pytest.raises(AlignmentError) as exc:
            _load(DNA, bad)
        assert str(exc.value) == (
            f"Unknown sequence_type {bad!r}. Valid: ['dna', 'protein']."
        )
    # Positive control: the same alignment under a valid type is read.
    assert _load(DNA, "dna") == ROWS
