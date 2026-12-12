"""`saturated_branch_lengths`, called directly on Newick strings whose lengths
are chosen so that each reading of them gives a different advisory.

The nightly (#51) left three of its mutants alive: the exponent's letter read
in one case only (`[ee]`, `[EE]`), and the 9.9 trigger made exclusive. The
earlier tests wrote their one exponent as `9.99e0`, which is 9.99 whether the
exponent is read or dropped, and no length sat exactly on 9.9. Here every
exponent changes the value it is attached to (`1e1` is 10, its mantissa 1),
and the trigger is tried on the line and just below it. The advisory is
compared whole.
"""

from __future__ import annotations

from phylokit_mcp.diagnostics import saturated_branch_lengths


def _advisory(n: int, largest: str, value: float) -> dict:
    return {
        "code": "saturated_branch_lengths",
        "message": (
            f"{n} branch length(s) reached the optimiser's ceiling of 10.0 "
            f"substitutions per site (largest {largest}). Those branches were not "
            "estimated, they were stopped there: the sequences are so divergent "
            "along them that the likelihood no longer distinguishes longer from "
            "longer still. Read them as 'at least 10.0', not as a measurement, and "
            "treat any distance computed from this tree as a lower bound."
        ),
        "n_saturated": n,
        "max_branch_length": value,
    }


def test_a_length_exactly_on_the_trigger_fires_and_one_just_below_does_not():
    """9.9 is the trigger, inclusive: the optimiser stops just short of 10."""
    assert saturated_branch_lengths("(A:9.9,B:0.1,(C:0.2,D:0.3):0.4);") == _advisory(
        1, "9.9000", 9.9
    )
    assert saturated_branch_lengths("(A:9.8999999,B:0.1,(C:0.2,D:0.3):0.4);") is None


def test_an_exponent_is_read_in_either_case():
    """IQ-TREE writes `1e-06`; a lower-case-only or upper-case-only reader
    takes the mantissa alone, so `1e1` / `1E1` would read as 1 and the
    saturated branch would go unreported, and `99e-2` / `99E-2` (0.99) as 99,
    a false alarm."""
    for e in ("e", "E"):
        saturated = f"(A:1{e}1,B:1{e}-06,(C:0.2,D:0.3):0.4);"
        assert saturated_branch_lengths(saturated) == _advisory(1, "10.0000", 10.0)
        # Positive control in the same alphabet: a small length with an
        # exponent is not saturated.
        assert saturated_branch_lengths(f"(A:99{e}-2,B:0.1,(C:0.2,D:0.3):0.4);") is None


def test_every_saturated_length_is_counted_and_the_largest_named():
    """Three at or past the trigger, written three ways, beside two that are
    not; the message gives the largest to four places."""
    newick = "((A:9.95,B:1.23456E1):9.9,(C:0.5,D:9.89):1e-06);"
    assert saturated_branch_lengths(newick) == _advisory(3, "12.3456", 12.3456)
