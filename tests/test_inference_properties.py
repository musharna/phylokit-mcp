"""Invariants of `inference.py`'s ranking, over seeded tables of model scores.

hypothesis is not a locked dependency (see `test_fuzz_properties.py`), so these
are table-driven: each case is a set of ModelFinder-shaped statistics drawn
from `random.Random(seed)`, with sample sizes small enough that a share of the
models have an undefined AICc, and the same invariant is asserted on every one.
Each invariant states what a caller reads off the ranking; the last tests are
the refusals, each beside an accepted input.
"""

from __future__ import annotations

import math
import random
from unittest import mock

import pytest

from phylokit_mcp import inference
from phylokit_mcp.inference import (
    CRITERIA,
    DELTA_INDISTINGUISHABLE,
    SAME_MODEL_LNL_TOLERANCE,
    _information_criteria,
    _stats_by_name,
    model_moltype,
    rank_models,
    restrict_models,
    same_model_warnings,
    select_model,
)

SEEDS = range(60)


class Stat:
    def __init__(self, lnL: float, nfp: int) -> None:
        self.lnL = lnL
        self.nfp = nfp

    def __repr__(self) -> str:
        return f"Stat({self.lnL}, {self.nfp})"


def _case(seed: int) -> tuple[dict[str, Stat], int]:
    """1-12 models and a sample size; about a third of cases have some model
    with k >= n-1, and some share a parameter count and lnL (twins)."""
    rng = random.Random(seed)
    n_sites = rng.choice([5, 12, 30, 200, 5000])
    stats: dict[str, Stat] = {}
    for i in range(rng.randint(1, 12)):
        if stats and rng.random() < 0.2:
            twin = rng.choice(list(stats.values()))
            stats[f"m{i}"] = Stat(twin.lnL + rng.uniform(-5e-4, 5e-4), twin.nfp)
        else:
            stats[f"m{i}"] = Stat(rng.uniform(-3000.0, -5.0), rng.randint(0, 40))
    return stats, n_sites


def _key(m, criterion: str) -> float:
    if criterion == "AICc" and m.aicc is None:
        k = m.n_free_parameters
        return m.aic + 2 * k * (k + 1)
    return {"AIC": m.aic, "AICc": m.aicc, "BIC": m.bic}[criterion]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("criterion", CRITERIA)
def test_the_ranking_is_every_model_once_best_first_with_deltas_to_the_best(
    seed, criterion
):
    stats, n = _case(seed)
    ranked = rank_models(stats, n, criterion)
    assert sorted(m.name for m in ranked) == sorted(stats)
    keys = [_key(m, criterion) for m in ranked]
    assert keys == sorted(keys)
    assert ranked[0].delta == 0.0
    assert [m.delta for m in ranked] == [k - keys[0] for k in keys]
    assert all(m.delta >= 0 for m in ranked)


@pytest.mark.parametrize("seed", SEEDS)
def test_each_score_is_its_definition_and_aicc_exists_only_where_defined(seed):
    stats, n = _case(seed)
    for m in rank_models(stats, n):
        k, lnl = m.n_free_parameters, m.log_likelihood
        assert (k, lnl) == (stats[m.name].nfp, stats[m.name].lnL)
        assert m.aic == 2 * k - 2 * lnl
        assert m.bic == k * math.log(n) - 2 * lnl
        if n - k - 1 > 0:
            assert m.aicc == m.aic + 2 * k * (k + 1) / (n - k - 1)
            assert m.aicc >= m.aic
        else:
            assert m.aicc is None


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("criterion", CRITERIA)
def test_equal_fit_with_more_parameters_never_ranks_ahead(seed, criterion):
    """What every criterion is for. The richer model's AICc may be undefined
    (k >= n-1): it still ranks behind, which ranking it by AIC broke."""
    stats, n = _case(seed)
    rng = random.Random(seed)
    lean = rng.randint(0, max(0, n - 3))
    rich = lean + rng.randint(1, 45)
    lnl = rng.uniform(-3000.0, -5.0)
    stats = {**stats, "lean": Stat(lnl, lean), "rich": Stat(lnl, rich)}
    order = [m.name for m in rank_models(stats, n, criterion)]
    assert order.index("lean") < order.index("rich")


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("criterion", CRITERIA)
def test_the_ranking_does_not_depend_on_the_order_models_were_reported_in(
    seed, criterion
):
    stats, n = _case(seed)
    names = list(stats)
    random.Random(seed + 1000).shuffle(names)
    shuffled = {name: stats[name] for name in names}
    a = rank_models(stats, n, criterion)
    b = rank_models(shuffled, n, criterion)
    assert sorted((m.name, m.delta) for m in a) == sorted((m.name, m.delta) for m in b)
    assert [m.delta for m in a] == [m.delta for m in b]


@pytest.mark.parametrize("seed", SEEDS)
def test_shifting_every_log_likelihood_leaves_the_deltas(seed):
    stats, n = _case(seed)
    shifted = {k: Stat(s.lnL - 123.25, s.nfp) for k, s in stats.items()}
    for criterion in CRITERIA:
        a = {m.name: m.delta for m in rank_models(stats, n, criterion)}
        b = {m.name: m.delta for m in rank_models(shifted, n, criterion)}
        assert a.keys() == b.keys()
        assert all(a[k] == pytest.approx(b[k], abs=1e-9) for k in a)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_name_repeated_with_the_same_statistics_is_one_model(seed):
    """piqtree repeats the best models under `Model` keys; any object whose
    str() is the name, with the same statistics, collapses into it."""

    class Key:
        def __init__(self, name: str) -> None:
            self.name = name

        def __str__(self) -> str:
            return self.name

    stats, n = _case(seed)
    doubled: dict = dict(stats)
    for name in list(stats)[::2]:
        doubled[Key(name)] = Stat(stats[name].lnL, stats[name].nfp)
    assert list(_stats_by_name(doubled)) == list(stats)
    assert [m.name for m in rank_models(doubled, n)] == [
        m.name for m in rank_models(stats, n)
    ]
    first = next(iter(stats))
    doubled[Key(first)] = Stat(stats[first].lnL + 1.0, stats[first].nfp)
    with pytest.raises(RuntimeError, match="twice with different statistics"):
        _stats_by_name(doubled)


@pytest.mark.parametrize("seed", SEEDS)
def test_every_same_model_warning_pairs_two_names_of_one_model(seed):
    stats, _ = _case(seed)
    names = list(stats)
    warnings = same_model_warnings(stats)
    seconds = [w["models"][1] for w in warnings]
    assert len(seconds) == len(set(seconds))
    for w in warnings:
        first, second = w["models"]
        assert w["code"] == "same_model_two_names"
        assert names.index(first) < names.index(second)
        assert stats[first].nfp == stats[second].nfp
        assert abs(stats[first].lnL - stats[second].lnL) <= SAME_MODEL_LNL_TOLERANCE
    # `shown` keeps exactly the pairs with a shown member.
    shown = names[: len(names) // 2]
    assert same_model_warnings(stats, shown=shown) == [
        w for w in warnings if set(w["models"]) & set(shown)
    ]


@pytest.mark.parametrize("seed", SEEDS)
def test_models_with_different_parameter_counts_are_never_called_one(seed):
    rng = random.Random(seed)
    stats = {f"m{k}": Stat(-100.0, k) for k in rng.sample(range(50), 8)}
    assert same_model_warnings(stats) == []


@pytest.mark.parametrize("seed", SEEDS)
def test_restricting_keeps_the_named_models_once_each_in_the_order_named(seed):
    stats, _ = _case(seed)
    rng = random.Random(seed)
    names = [rng.choice(list(stats)) for _ in range(rng.randint(1, 6))]
    subset, resolved, warnings = restrict_models(stats, names)
    assert list(subset) == list(dict.fromkeys(names))
    assert resolved == {}
    assert warnings == same_model_warnings(subset)
    with pytest.raises(ValueError, match=r"did not score \['nope'\]"):
        restrict_models(stats, [*names, "nope"])


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("top_n", [-3, 0, 1, 4, 100])
def test_select_model_reports_what_its_ranking_says(seed, top_n):
    stats, _ = _case(seed)
    seqs = {"a": "A" * 30, "b": "C" * 30, "c": "G" * 30, "d": "T" * 30}
    with mock.patch.object(inference, "model_finder_stats", lambda aln, s: stats):
        out = select_model(seqs, criterion="BIC", top_n=top_n)
    ranked = rank_models(stats, 30, "BIC")
    assert out["best_model"] == out["ranking"][0]["model"] == ranked[0].name
    assert out["n_models_compared"] == len(stats)
    assert [r["model"] for r in out["ranking"]] == [
        m.name for m in ranked[: max(1, top_n)]
    ]
    assert out["indistinguishable_from_best"] == [
        m.name for m in ranked[1:] if m.delta <= DELTA_INDISTINGUISHABLE
    ]
    assert out["best_by_criterion"] == {
        c: rank_models(stats, 30, c)[0].name for c in CRITERIA
    }
    assert out["criteria_agree"] == (len(set(out["best_by_criterion"].values())) == 1)


@pytest.mark.parametrize(
    ("k", "n", "defined"),
    [(0, 1, False), (0, 2, True), (5, 6, False), (5, 7, True), (10, 3, False)],
)
def test_aicc_is_withheld_exactly_where_its_denominator_is_not_positive(k, n, defined):
    aic, aicc, bic = _information_criteria(-10.0, k, n)
    assert aic == 2 * k + 20.0
    assert bic == k * math.log(n) + 20.0
    assert (aicc is not None) == defined


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "NaN", "1e999"])
def test_a_non_finite_parameter_is_refused_in_process(value):
    """The same refusal `test_hostile_tool_arguments.py` drives through the
    server process, here where coverage sees it, beside the finite value."""
    with pytest.raises(ValueError, match="not a finite number"):
        model_moltype(f"GTR+G{{{value}}}")
    assert model_moltype("GTR+G{0.5}") == "dna"


def test_a_brace_group_that_is_not_a_number_is_refused_not_raised(monkeypatch):
    """piqtree's parser rejects such text itself; the check's own `except`
    is reached only if it ever passes one on, so a stand-in parser does. The
    value sits in the +G group: the substitution model's own braces are read
    before the parser (`inference._fixed_rates`), so 'JC{x}' never reaches
    this check."""
    import piqtree.model

    class Parsed:
        submod_type = type("K", (), {"model_type": lambda self: "nucleotide"})()

        def __init__(self, text: str) -> None:
            self.text = text

        def __str__(self) -> str:
            return self.text

    monkeypatch.setattr(piqtree.model, "make_model", Parsed)
    assert model_moltype("JC{1.5}") == "dna"
    with pytest.raises(ValueError, match=r"parameter 'x' that is not a finite"):
        model_moltype("JC+G{x}")
