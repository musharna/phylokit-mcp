"""AICc ranking where AICc is undefined: ranked as IQ-TREE ranks it.

AICc = AIC + 2k(k+1)/(n-k-1) is undefined once a model has n-1 or more free
parameters. `rank_models` reports such a model's `aicc` as None, and used to
RANK it by its AIC under criterion="AICc", which drops the correction term
entirely: the models with the most parameters, the ones AICc penalises hardest,
were the only ones ranked with no penalty at all. On a 12-taxon, 30-site
alignment (branch lengths are free parameters, so every model has 21 or more)
`select_model(criterion="AICc")` named GTR+F+ASC, 29 parameters on 30 sites,
while IQ-TREE's own ModelFinder named JC+ASC.

IQ-TREE computes AICc as AIC + 2k(k+1)/max(n-k-1, 1) (main/phylotesting.cpp,
`computeInformationScores`), so an undefined AICc is ranked with the largest
correction it can have, never with none. The ranking now uses that value; the
reported `aicc` stays None, because it is not AICc.
"""

from __future__ import annotations

import random
from unittest import mock

import pytest
import yaml

from phylokit_mcp import engine
from phylokit_mcp.inference import rank_models, select_model


class FakeStat:
    def __init__(self, lnL: float, nfp: int) -> None:
        self.lnL = lnL
        self.nfp = nfp


def test_an_undefined_aicc_is_ranked_with_iqtrees_correction_not_without_one():
    # n = 10: "undefined" has k = 9 (n-k-1 = 0), "defined" k = 2.
    stats = {"undefined": FakeStat(-100.0, 9), "defined": FakeStat(-108.0, 2)}
    ranked = rank_models(stats, 10, "AICc")
    # AIC alone would put "undefined" first (218 < 220).
    assert [m.name for m in rank_models(stats, 10, "AIC")] == ["undefined", "defined"]
    assert [(m.name, m.aicc) for m in ranked] == [
        ("defined", 220.0 + 12 / 7),
        ("undefined", None),
    ]
    # IQ-TREE's value for the undefined model: 218 + 2*9*10/max(0, 1).
    assert ranked[0].delta == 0.0
    assert ranked[1].delta == (218.0 + 180.0) - (220.0 + 12 / 7)


def test_a_negative_denominator_takes_the_same_floor_as_zero():
    # n = 10, k = 15: n-k-1 = -6, which IQ-TREE floors at 1 like 0.
    stats = {"big": FakeStat(-50.0, 15), "small": FakeStat(-130.0, 3)}
    ranked = rank_models(stats, 10, "AICc")
    assert [m.name for m in ranked] == ["small", "big"]
    assert ranked[1].delta == (130.0 + 2 * 15 * 16) - (266.0 + 24 / 6)


def test_when_every_aicc_is_undefined_the_ranking_is_still_finite_and_ordered():
    stats = {"a": FakeStat(-10.0, 5), "b": FakeStat(-9.0, 6), "c": FakeStat(-10.0, 4)}
    ranked = rank_models(stats, 4, "AICc")
    keys = {
        m.name: m.aic + 2 * m.n_free_parameters * (m.n_free_parameters + 1)
        for m in ranked
    }
    assert [m.name for m in ranked] == ["c", "a", "b"]
    assert [m.delta for m in ranked] == [keys[n] - keys["c"] for n in ("c", "a", "b")]
    assert all(m.aicc is None for m in ranked)


def test_aic_and_bic_rankings_are_unchanged_by_an_undefined_aicc():
    """Positive control: only the AICc key changed."""
    stats = {"undefined": FakeStat(-100.0, 9), "defined": FakeStat(-108.0, 2)}
    assert [(m.name, m.delta) for m in rank_models(stats, 10, "AIC")] == [
        ("undefined", 0.0),
        ("defined", 2.0),
    ]
    by_bic = rank_models(stats, 10, "BIC")
    assert [m.name for m in by_bic] == ["defined", "undefined"]


def _short_wide_alignment() -> dict[str, str]:
    """12 taxa x 30 sites: 21 branch lengths make every model's k >= 21, so the
    richer models have n-k-1 <= 0. Fixed by a seeded generator, not simulated,
    so it does not depend on the engine's simulator."""
    rng = random.Random(3)
    base = [rng.choice("ACGT") for _ in range(30)]
    return {
        f"t{i}": "".join(c if rng.random() > 0.3 else rng.choice("ACGT") for c in base)
        for i in range(12)
    }


def _select_and_capture(seqs: dict[str, str], criterion: str) -> tuple[dict, dict]:
    """`select_model` on the real engine, and ModelFinder's own best model and
    score per criterion from the raw output of that same call (two ModelFinder
    runs are not bit-exact, so a second run cannot be the reference)."""
    engine.piqtree()
    from piqtree.iqtree import _model_finder as mf

    captured: list[str] = []
    real = mf.iq_model_finder

    def spy(*args):
        captured.append(real(*args))
        return captured[-1]

    with mock.patch.object(mf, "iq_model_finder", spy):
        out = select_model(seqs, criterion=criterion, seed=1, top_n=10_000)
    assert len(captured) == 1
    raw = yaml.safe_load(captured[0])
    best = {
        k: v for k, v in raw.items() if k.startswith(("best_model_", "best_score_"))
    }
    return out, best


def test_the_aicc_winner_is_the_model_iqtree_itself_chooses_on_real_data():
    seqs = _short_wide_alignment()
    out, iq = _select_and_capture(seqs, "AICc")
    ranking = {m["model"]: m for m in out["ranking"]}
    # Some models here do have n-k-1 <= 0, or the test would test nothing.
    assert any(m["aicc"] is None for m in out["ranking"])
    best = out["ranking"][0]
    # The winner's AICc is IQ-TREE's best AICc score, and IQ-TREE's winner is
    # tied with it (JC+ASC and F81+ASC are one model here).
    assert best["aicc"] == pytest.approx(iq["best_score_AICc"], abs=1e-2)
    assert ranking[iq["best_model_AICc"]]["delta"] == pytest.approx(0.0, abs=1e-2)
    assert out["best_by_criterion"]["AICc"] == best["model"]
    # Positive control: AIC and BIC agree with IQ-TREE on the same run.
    for crit in ("AIC", "BIC"):
        winner = ranking[out["best_by_criterion"][crit]]
        assert winner[crit.lower()] == pytest.approx(iq[f"best_score_{crit}"], abs=1e-2)
