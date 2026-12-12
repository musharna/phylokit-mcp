"""`duplicate_groups`, on an input where every way of ordering or filtering
the groups gives a different answer.

The earlier tests used one pair inserted in sorted order, so the size filter
(`> 1`), the order of the groups and the order inside each were decided by
no input. Here the groups are inserted out of order, their first names and
second names sort differently, one has three members, two taxa are
singletons, and case differs within a group.
"""

from __future__ import annotations

from phylokit_mcp.alignment import duplicate_groups


def test_groups_of_two_or_more_sorted_inside_and_by_first_name():
    seqs = {
        "c": "gggg",
        "m": "TTTT",
        "z": "ACGT",
        "a": "acgt",
        "b": "GGGG",
        "n": "CCCC",
        "f": "AaAa",
        "e": "aaaa",
        "d": "AAAA",
    }
    assert duplicate_groups(seqs) == [["a", "z"], ["b", "c"], ["d", "e", "f"]]


def test_no_repeated_sequence_is_no_group():
    """Differing in one character is not a duplicate. Positive control in
    the same test: the same four with one row repeated is one group."""
    distinct = {"a": "ACGT", "b": "ACGA", "c": "ACTT", "d": "TCGT"}
    assert duplicate_groups(distinct) == []
    assert duplicate_groups({**distinct, "e": "acga"}) == [["b", "e"]]
