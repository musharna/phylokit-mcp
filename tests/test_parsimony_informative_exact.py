"""`parsimony_informative`, on alignments where each column tests one rule.

A site is informative when at least two states each appear in at least two
taxa. The earlier tests each held one column of one kind, and the largest
count any of them expected was 1, so a count that starts at 1, or a site
counted twice, or a state seen twice in only one taxon, could pass. Here
each column below is a different case, and the total is exact.
"""

from __future__ import annotations

from phylokit_mcp.alignment import parsimony_informative

# Five taxa; read each string as a column, top to bottom.
COLUMNS = [
    ("AACCG", True),  # two states twice each, plus a singleton
    ("AAAAC", False),  # one state, plus a singleton
    ("AAAAA", False),  # constant
    ("--NN?", False),  # gaps and ambiguity are not states
    ("aaCcT", True),  # case is folded
    ("ACGTU", False),  # five states, each once
    ("AAUUG", True),  # U is a nucleotide state
    ("TTTGG", True),  # three and two
]


def _rows(columns: list[str]) -> dict[str, str]:
    return {name: "".join(col[i] for col in columns) for i, name in enumerate("abcde")}


def test_each_column_is_judged_on_its_own_and_the_total_is_exact():
    seqs = _rows([col for col, _ in COLUMNS])
    expected = sum(informative for _, informative in COLUMNS)
    assert expected == 4
    assert parsimony_informative(seqs) == 4
    # Each column alone, so a total that is right by cancellation fails here.
    for col, informative in COLUMNS:
        assert parsimony_informative(_rows([col])) == int(informative), col


def test_the_states_are_the_declared_molecule_types():
    """K/R and E/Q are amino acids and not nucleotides; A/C are both. As
    protein all three columns are informative, as DNA (the default) one."""
    seqs = _rows(["KKRRM", "EEQQP", "AACCG"])
    assert parsimony_informative(seqs, "protein") == 3
    assert parsimony_informative(seqs, "dna") == 1
    assert parsimony_informative(seqs) == 1
