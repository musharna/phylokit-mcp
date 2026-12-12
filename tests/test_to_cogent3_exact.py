"""`to_cogent3`, the input-parsing boundary, against cogent3 itself.

The tools validate before they reach it, so its refusals are met only by a
direct caller, and the earlier tests asked only whether it raised. Here the
alignment it returns is read back (its molecule type and rows), and each
refusal is compared whole, beside an accepted input. The AlphabetError
branch carries cogent3's own message in parentheses; that text is cogent3's,
so it is read from cogent3 in the test rather than written into it.
"""

from __future__ import annotations

import pytest
from cogent3 import make_aligned_seqs
from cogent3.core.alphabet import AlphabetError

from phylokit_mcp.alignment import AlignmentError, to_cogent3

DNA = {"a": "ACGT", "b": "ACGA", "c": "TCGT", "d": "TCGA"}
PROTEIN = {"a": "MKVE", "b": "MKVE", "c": "MRVE", "d": "MRVQ"}


def _cogent3_says(seqs: dict[str, str], moltype: str) -> str:
    with pytest.raises(AlphabetError) as exc:
        make_aligned_seqs(seqs, moltype=moltype)
    return str(exc.value)


def test_the_alignment_carries_the_declared_molecule_type_and_the_rows():
    dna = to_cogent3(DNA)  # the default is DNA
    assert (dna.moltype.label, dna.to_dict()) == ("dna", DNA)
    protein = to_cogent3(PROTEIN, "protein")
    assert (protein.moltype.label, protein.to_dict()) == ("protein", PROTEIN)


def test_an_unknown_molecule_type_is_refused_whole():
    with pytest.raises(AlignmentError) as exc:
        to_cogent3(DNA, "rna")
    assert str(exc.value) == "Unknown sequence_type 'rna'. Valid: ['dna', 'protein']."
    # Positive control: both declared types are accepted.
    assert to_cogent3(DNA, "dna").moltype.label == "dna"
    assert to_cogent3(DNA, "protein").moltype.label == "protein"


def test_characters_cogent3_rejects_become_a_refusal_naming_the_first_eight():
    """Ten characters DNA has no state for: the refusal lists the first
    eight, sorted, then cogent3's own reason."""
    bad = {"a": "EFIJLOPQZ*", "b": "ACGTACGTAC", "c": "ACGTACGTAC", "d": "ACGTACGTAC"}
    with pytest.raises(AlignmentError) as exc:
        to_cogent3(bad, "dna")
    assert str(exc.value) == (
        "Unrecognised characters for dna: ['*', 'E', 'F', 'I', 'J', 'L', 'O', "
        f"'P'] ({_cogent3_says(bad, 'dna')})."
    )
    assert isinstance(exc.value.__cause__, AlphabetError)
    # The same rows are a protein alignment except for `*`, `J` and `O` (`Z`,
    # Glu or Gln, is a protein ambiguity code cogent3 accepts)...
    with pytest.raises(AlignmentError) as exc:
        to_cogent3(bad, "protein")
    assert str(exc.value) == (
        "Unrecognised characters for protein: ['*', 'J', 'O'] "
        f"({_cogent3_says(bad, 'protein')})."
    )
    # ...and without those three, `Z` kept, they are accepted.
    clean = {k: v.translate(str.maketrans("*JO", "AAA")) for k, v in bad.items()}
    assert "Z" in clean["a"]
    assert to_cogent3(clean, "protein").to_dict() == clean
