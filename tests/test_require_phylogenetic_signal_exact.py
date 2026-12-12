"""`require_phylogenetic_signal`, refusals compared whole, each beside an
alignment with exactly enough signal to pass.

The nightly (#51) left five of its mutants alive, all in the message: the
earlier tests matched fragments ("no phylogenetic signal", "identical"), so
the "No site has two different states ..." sentence and the tail every
refusal shares could change unseen. The refusals here are compared whole.

The message has two branches, and choosing between them takes two
conditions: the duplicate groups cover every taxon, AND there is one group.
Two identical pairs that differ only in an ambiguity code cover every taxon
with two groups and carry no signal, so they separate the conditions.
"""

from __future__ import annotations

import pytest

from phylokit_mcp.alignment import AlignmentError, require_phylogenetic_signal

TAIL = (
    " Every topology fits it equally well, so there is no tree to infer — this "
    "is a property of the data, not a transient failure, and retrying will not "
    "change it. Supply an alignment with variation shared across taxa."
)
NO_SITE = (
    "No site has two different states each appearing in two or more "
    "sequences, so no site can distinguish one grouping from another."
)


def _refusal(seqs: dict[str, str], *moltype: str) -> str:
    with pytest.raises(AlignmentError) as exc:
        require_phylogenetic_signal(seqs, *moltype)
    return str(exc.value)


def test_identical_sequences_are_refused_whole_and_one_informative_site_passes():
    """Five sequences, identical once case is folded: the message counts
    them. One informative column in an otherwise constant alignment is enough
    to pass, by the default molecule type."""
    same = {"a": "ACGT", "b": "acgt", "c": "ACGT", "d": "AcGt", "e": "ACGT"}
    assert _refusal(same) == (
        "This alignment carries no phylogenetic signal. All 5 sequences are "
        "identical." + TAIL
    )
    one_site = {"a": "ACGA", "b": "ACGA", "c": "ACGT", "d": "ACGT", "e": "ACGT"}
    assert require_phylogenetic_signal(one_site) is None


def test_two_identical_pairs_without_signal_are_not_called_identical():
    """a = b and c = d, the pairs differing only where one has N: every taxon
    is in a duplicate group, but there are two groups, so the sequences are
    not all identical, and no site is informative (N is not a state)."""
    pairs = {"a": "ACGT", "b": "ACGT", "c": "ACGN", "d": "ACGN"}
    assert _refusal(pairs) == (
        "This alignment carries no phylogenetic signal. " + NO_SITE + TAIL
    )
    # Positive control: make the pairs differ in a real state and it passes.
    assert (
        require_phylogenetic_signal(
            {"a": "ACGT", "b": "ACGT", "c": "ACGA", "d": "ACGA"}
        )
        is None
    )


def test_singleton_variation_is_refused_with_the_no_site_message():
    """Three identical and one differing at every column: one duplicate group
    that does not cover the fourth taxon."""
    singleton = {"a": "AAAA", "b": "AAAA", "c": "AAAA", "d": "CCCC"}
    assert _refusal(singleton) == (
        "This alignment carries no phylogenetic signal. " + NO_SITE + TAIL
    )


def test_the_signal_is_counted_in_the_declared_molecule_type():
    """M/K/R are not nucleotide states, so as DNA these carry no signal; as
    protein the K/R column is informative and the alignment passes."""
    protein = {"a": "MK", "b": "MK", "c": "MR", "d": "MR"}
    assert require_phylogenetic_signal(protein, "protein") is None
    assert _refusal(protein, "dna") == (
        "This alignment carries no phylogenetic signal. " + NO_SITE + TAIL
    )
