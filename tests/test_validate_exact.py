"""`validate()` refusals, pinned to their exact text, each beside an accepted input.

The earlier tests matched a fragment of each message (`match="at least 4"`),
so the nightly mutation run (#51) found 37 changes to `validate` that no test
observed: a boundary moved by one (`>` to `>=` at 200 taxa and 100,000 sites,
`== 0` to `== 1` for empty sequences), a slice widened (`[:4]` names per
length, `[:8]` characters), the DNA-only hint shown for protein or for
nothing, and every sentence of every message. The message IS the product of
a refusal -- it is what tells the caller which remedy applies -- so each test
here compares it whole, and puts the accepted case at the boundary next to
the refused one, so a check that refuses everything fails too.
"""

from __future__ import annotations

import pytest

from phylokit_mcp.alignment import AlignmentError, validate

VALID = {"a": "ACGT", "b": "ACGA", "c": "TCGT", "d": "TCGA"}

DNA_HINT = (
    " If this is a protein alignment, pass sequence_type='protein': the "
    "molecule type is declared, never guessed, because an alignment of "
    "only A/C/G/T is a valid protein alignment too and guessing wrong "
    "silently fits the wrong substitution model."
)
STOP_HINT = (
    " '*' is a stop codon, and the engine has no state for it: trim stops "
    "(or replace them with X) before aligning or inferring."
)


def _refusal(seqs: dict[str, str], *moltype: str) -> str:
    with pytest.raises(AlignmentError) as exc:
        validate(seqs, *moltype)
    return str(exc.value)


def _taxa(n: int, length: int = 4) -> dict[str, str]:
    return {f"t{i:03d}": "ACGT"[i % 4] * length for i in range(n)}


def test_three_taxa_refused_four_accepted():
    assert _refusal(_taxa(3)) == (
        "Need at least 4 sequences, got 3. An unrooted tree on three or fewer "
        "taxa has only one topology, so there is nothing to infer and no clade "
        "that could be supported."
    )
    assert validate(_taxa(4)) is None


def test_two_hundred_and_one_taxa_refused_two_hundred_accepted():
    assert _refusal(_taxa(201)) == (
        "Got 201 sequences; this server caps at 200. Bootstrap cost grows with "
        "taxon count and the server is synchronous."
    )
    assert validate(_taxa(200)) is None


def test_ragged_refusal_lists_each_length_sorted_with_its_first_four_names():
    """Five names share length 4, inserted out of order: the message must list
    lengths ascending, names sorted, and stop at four names per length."""
    ragged = {
        "z": "ACGTA",
        "f": "ACGT",
        "e": "ACGT",
        "d": "ACGT",
        "c": "ACGT",
        "b": "ACGT",
    }
    assert _refusal(ragged) == (
        "Sequences are not all the same length, so this is not an alignment. "
        "Lengths present — 4 sites: b, c, d, e; 5 sites: z. If they are "
        "unaligned, run align_sequences first; the tree tools will not guess "
        "an alignment."
    )
    # Positive control: equal lengths, the same names, pass.
    assert validate({k: "ACGT" for k in ragged}) is None


def test_zero_sites_refused_one_site_accepted():
    assert _refusal({k: "" for k in VALID}) == "Sequences are empty (zero sites)."
    assert validate({"a": "A", "b": "C", "c": "G", "d": "T"}) is None


def test_one_hundred_thousand_and_one_sites_refused_one_hundred_thousand_accepted():
    assert _refusal(_taxa(4, 100_001)) == (
        "Alignment is 100001 sites; this server caps at 100000."
    )
    assert validate(_taxa(4, 100_000)) is None


def test_newick_hostile_name_refused_every_allowed_character_accepted():
    hostile = {"a,b": "ACGT", "b": "ACGT", "c": "ACGT", "d": "ACGT"}
    assert _refusal(hostile) == (
        "Sequence name 'a,b' contains characters that are unsafe in Newick "
        "(the tree format uses ,:;() as syntax). Use letters, digits, "
        "underscore, dot or hyphen."
    )
    # Positive control: letters of both cases, digits, `_`, `.` and `-`.
    assert validate({"Az09_.-x": "ACGT", "b": "ACGT", "c": "ACGT", "d": "ACGT"}) is None


def test_name_with_a_final_newline_refused():
    """`_NAME_OK` ended in `$`, which also matches before a final newline, so
    `validate` passed "a\\n" while refusing "a\\nb"."""
    seqs = {"a\n": "ACGT", "b": "ACGA", "c": "TCGT", "d": "TCGA"}
    assert _refusal(seqs) == (
        "Sequence name 'a\\n' contains characters that are unsafe in Newick "
        "(the tree format uses ,:;() as syntax). Use letters, digits, "
        "underscore, dot or hyphen."
    )
    # Positive control: the same name without the newline passes.
    assert validate(VALID) is None


def test_dna_refusal_by_default_lists_first_eight_and_carries_both_hints():
    """Ten rejected characters, `*` among them, under the default molecule
    type: the message names `dna`, lists the first eight sorted, and carries
    the protein hint and the stop-codon hint, in that order."""
    bad = {"a": "EFIJLOPQZ*", "b": "ACGTACGTAC", "c": "ACGTACGTAC", "d": "ACGTACGTAC"}
    assert _refusal(bad) == (
        "Unrecognised characters for dna: "
        "['*', 'E', 'F', 'I', 'J', 'L', 'O', 'P']." + DNA_HINT + STOP_HINT
    )
    # Positive control: the default accepts DNA, ambiguity codes and gaps.
    assert (
        validate({"a": "ACGTN-", "b": "acgtr-", "c": "ACGURY", "d": "ACGT?-"}) is None
    )


def test_protein_refusal_has_no_dna_hint_and_protein_is_accepted():
    """The protein hint is for a DNA caller; a protein caller who already
    declared the type must not be told to declare it."""
    bad = {"a": "MKVJE", "b": "MKVLE", "c": "MKVLE", "d": "MKVLE"}
    assert _refusal(bad, "protein") == "Unrecognised characters for protein: ['J']."
    # Positive control: letters DNA rejects are protein residues.
    assert (
        validate({"a": "MKVLE", "b": "MKFLE", "c": "MQVLE", "d": "PKVLE"}, "protein")
        is None
    )
