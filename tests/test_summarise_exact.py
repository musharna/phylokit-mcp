"""`summarise`, compared whole against statistics worked out by hand.

The earlier tests read one field at a time from easy inputs: a gap fraction
of exactly 0.5 written only with `-`, a DNA alignment under the default. So
counting `?` with the wrong sign, a fifth decimal place, the molecule type
not forwarded to the informative-site count, or the empty-alignment branch
could change unseen. Each input below is chosen so that every one of those
changes a field, and the dataclass is compared whole.
"""

from __future__ import annotations

from phylokit_mcp.alignment import AlignmentStats, summarise


def test_a_protein_alignment_with_both_missing_symbols_and_a_repeating_fraction():
    """Five taxa, three sites. Missing data is `-` five times and `?` twice:
    7 of 15 characters, 0.46666..., reported to four places. The K/R column
    is informative only as protein (neither letter is a nucleotide), and two
    pairs of rows are identical."""
    seqs = {"a": "K-?", "b": "K-?", "c": "R-L", "d": "R?L", "e": "R-L"}
    assert summarise(seqs, "protein") == AlignmentStats(
        n_taxa=5,
        n_sites=3,
        moltype="protein",
        n_parsimony_informative=1,
        fraction_gaps=0.4667,
        duplicate_sequences=[["a", "b"], ["c", "e"]],
    )


def test_the_default_is_dna():
    seqs = {"a": "AC", "b": "AC", "c": "GT", "d": "GT"}
    assert summarise(seqs) == AlignmentStats(
        n_taxa=4,
        n_sites=2,
        moltype="dna",
        n_parsimony_informative=2,
        fraction_gaps=0.0,
        duplicate_sequences=[["a", "b"], ["c", "d"]],
    )


def test_empty_sequences_have_no_gap_fraction_rather_than_a_division_by_zero():
    """Zero characters in all: the fraction is 0.0, not a ZeroDivisionError
    and not 1.0. (The tools refuse zero sites before they summarise; this
    pins the function's own answer.)"""
    assert summarise({"a": "", "b": "", "c": "", "d": ""}) == AlignmentStats(
        n_taxa=4,
        n_sites=0,
        moltype="dna",
        n_parsimony_informative=0,
        fraction_gaps=0.0,
        duplicate_sequences=[["a", "b", "c", "d"]],
    )
    # Positive control: one gap in four characters is measured.
    assert summarise({"a": "-", "b": "A", "c": "A", "d": "A"}).fraction_gaps == 0.25
