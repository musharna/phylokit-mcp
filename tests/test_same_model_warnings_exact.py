"""same_model_warnings called directly, at the inputs its other tests never reach.

Its tests through `restrict_models` and `select_model` (test_restrict_models.py,
test_models.py) list the real pair first, put no stat-less entry ahead of it,
never skip a pair before reporting a later one, and keep every near-pair well
inside or well outside the tolerance. So a scan that STOPPED at a stat-less
entry or at a pair `shown` leaves out, or a tolerance read as `<`, passed them
all (#51 sweep, mutants 23, 47 and 31).
"""

from __future__ import annotations

import math

from phylokit_mcp.inference import SAME_MODEL_LNL_TOLERANCE, same_model_warnings


class Stat:
    def __init__(self, lnL: float, nfp: int) -> None:
        self.lnL = lnL
        self.nfp = nfp


def _warning(a: str, b: str) -> dict:
    return {
        "code": "same_model_two_names",
        "message": (
            f"{a!r} and {b!r} have the same log-likelihood and parameter count: "
            "they are one model here. ModelFinder scores a bare 'F81', 'HKY', 'TN' "
            "or 'GTR' with equal base frequencies (F81 = JC, HKY = K2P, TN = TNe, "
            "GTR = SYM); the textbook F81 and HKY85 are 'F81+F' and 'HKY+F'."
        ),
        "models": [a, b],
    }


def test_an_entry_without_statistics_ahead_of_a_pair_does_not_end_the_scan():
    """The stat-less entry is skipped, and the pair after it still reported.
    With the entry last, as the other tests have it, stopping and skipping
    give the same answer."""
    stats = {
        "broken": object(),
        "JC": Stat(-100.0, 9),
        "F81": Stat(-100.0, 9),
    }
    assert same_model_warnings(stats) == [_warning("JC", "F81")]
    # The same entries with the stat-less one last: the answer must not move.
    stats_last = {"JC": stats["JC"], "F81": stats["F81"], "broken": stats["broken"]}
    assert same_model_warnings(stats_last) == [_warning("JC", "F81")]


def test_a_pair_left_out_by_shown_does_not_end_the_scan():
    """HKY/K2P comes first and neither is shown, so it is skipped; F81/JC
    after it has a shown name and must still be reported. Without `shown`,
    both pairs are reported, in the order they were met."""
    stats = {
        "HKY": Stat(-100.5, 10),
        "K2P": Stat(-100.5, 10),
        "F81": Stat(-100.0, 9),
        "JC": Stat(-100.0, 9),
    }
    assert same_model_warnings(stats, shown=["F81"]) == [_warning("F81", "JC")]
    assert same_model_warnings(stats, shown=["JC"]) == [_warning("F81", "JC")]
    assert same_model_warnings(stats) == [
        _warning("HKY", "K2P"),
        _warning("F81", "JC"),
    ]
    # A shown list that names neither pair reports nothing.
    assert same_model_warnings(stats, shown=["TNe"]) == []


def test_two_likelihoods_exactly_the_tolerance_apart_are_one_model():
    """The tolerance is inclusive: a gap of exactly 1e-3 is one model, the next
    float above it is two. Near 0 is the only place the gap can be exactly
    1e-3: the difference of two doubles near -100 is a multiple of 2**-46,
    which 1e-3 is not, so a realistic likelihood cannot sit on the line."""
    on_line = -0.001
    assert abs(0.0 - on_line) == SAME_MODEL_LNL_TOLERANCE == 1e-3
    past_line = math.nextafter(on_line, -math.inf)
    assert abs(0.0 - past_line) > SAME_MODEL_LNL_TOLERANCE

    on = {"JC": Stat(0.0, 9), "F81": Stat(on_line, 9)}
    assert same_model_warnings(on) == [_warning("JC", "F81")]
    past = {"JC": Stat(0.0, 9), "F81": Stat(past_line, 9)}
    assert same_model_warnings(past) == []
