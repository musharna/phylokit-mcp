"""Model selection, and the reason it returns a ranking rather than a name.

A caller handed one model name will state it as a finding. These tests pin the
behaviour that makes that statement checkable: the margin over the runner-up,
and whether the three criteria even agree.
"""

from __future__ import annotations

import math

import pytest

from phylokit_mcp import inference, server
from phylokit_mcp.alignment import AlignmentError
from phylokit_mcp.diagnostics import criteria_disagree, model_choice_is_close
from phylokit_mcp.inference import (
    CRITERIA,
    DELTA_INDISTINGUISHABLE,
    ModelScore,
    _stats_by_name,
    rank_models,
    select_model,
)
from phylokit_mcp.inputs import InputFileError
from phylokit_mcp.server import (
    compare_trees,
    select_substitution_model,
    simulate_alignment,
)

from .conftest import TRUE_NEWICK


class FakeStat:
    """Constructed rather than simulated, so likelihood and parameter count can
    be varied INDEPENDENTLY — real model fits never let you hold one fixed."""

    def __init__(self, lnL: float, nfp: int) -> None:
        self.lnL = lnL
        self.nfp = nfp


def test_aic_penalises_parameters():
    """Equal fit, more parameters -> worse AIC. The whole point of the criterion."""
    ranked = rank_models(
        {"simple": FakeStat(-100.0, 5), "complex": FakeStat(-100.0, 9)}, 500
    )
    assert ranked[0].name == "simple"
    assert ranked[1].delta == pytest.approx(2 * (9 - 5))


def test_bic_penalises_parameters_more_heavily_than_aic():
    """At n=1000, ln(n) ~ 6.9 per parameter against AIC's 2.

    This is why the criteria disagree, and why the server reports all three.
    """
    # The 4 extra parameters must buy MORE than 4 log-likelihood units to win
    # under AIC (2 per parameter against 2 per lnL unit) and far more than that
    # under BIC. 5 units sits deliberately between the two thresholds; at 3, as
    # an earlier version of this test had it, AIC also prefers the simple model
    # and the test asserts nothing about the difference between the criteria.
    stats = {"simple": FakeStat(-100.0, 5), "complex": FakeStat(-95.0, 9)}
    by_aic = rank_models(stats, 1000, "AIC")[0].name
    by_bic = rank_models(stats, 1000, "BIC")[0].name
    assert by_aic == "complex"
    assert by_bic == "simple"


def test_aic_matches_its_definition():
    ranked = rank_models({"m": FakeStat(-250.0, 7)}, 400)
    assert ranked[0].aic == pytest.approx(2 * 7 - 2 * -250.0)
    assert ranked[0].bic == pytest.approx(7 * math.log(400) - 2 * -250.0)


def test_aicc_is_withheld_when_undefined():
    """n - k - 1 <= 0 makes the correction term negative or infinite.

    Returning a number there would be worse than returning nothing, because it
    would be compared against a well-defined one.
    """
    assert rank_models({"m": FakeStat(-10.0, 20)}, 21)[0].aicc is None
    assert rank_models({"m": FakeStat(-10.0, 5)}, 500)[0].aicc is not None


def test_delta_is_zero_for_the_winner_and_positive_after():
    ranked = rank_models(
        {"a": FakeStat(-100.0, 5), "b": FakeStat(-101.0, 5), "c": FakeStat(-110.0, 5)},
        500,
    )
    assert ranked[0].delta == 0.0
    assert ranked[1].delta > 0
    assert ranked[1].delta < ranked[2].delta


def test_an_entry_without_a_likelihood_is_refused_not_skipped_or_scored_as_zero():
    """Skipped, the model vanished from the ranking with no word; scored as 0
    it would have won. Either way the ranking is not ModelFinder's. Refused,
    by name, beside the same ranking without it."""
    assert [m.name for m in rank_models({"good": FakeStat(-100.0, 5)}, 500)] == ["good"]
    with pytest.raises(RuntimeError) as exc:
        rank_models({"good": FakeStat(-100.0, 5), "broken": object()}, 500)
    assert str(exc.value).startswith(
        "model_finder's statistics for 'broken' have no lnL or nfp (<object object at "
    )
    assert str(exc.value).endswith(
        "), so the model cannot be scored. Leaving it out would rank the other "
        "models as if it had lost; the engine's output format has changed."
    )


@pytest.mark.parametrize("criterion", CRITERIA)
def test_every_advertised_criterion_works(criterion: str):
    ranked = rank_models(
        {"a": FakeStat(-100.0, 5), "b": FakeStat(-140.0, 9)}, 500, criterion
    )
    assert ranked[0].name == "a"


def test_an_unknown_criterion_is_refused():
    with pytest.raises(ValueError, match="criterion must be one of"):
        rank_models({"a": FakeStat(-100.0, 5)}, 500, "AICx")


def test_model_selection_returns_the_runners_up_not_just_a_winner(fasta_easy):
    result = select_substitution_model(
        fasta=fasta_easy, criterion="AIC", seed=1, top_n=5
    )
    assert result["n_models_compared"] > 50
    assert len(result["ranking"]) == 5
    assert result["ranking"][0]["model"] == result["best_model"]
    assert result["ranking"][0]["delta"] == 0.0


def test_a_close_model_choice_is_flagged(fasta_easy):
    """Data simulated under JC do not single out one model.

    Measured: the AIC winner on this fixture is not JC, and several models fall
    within the conventional indistinguishability margin — so reporting the
    winner alone would overstate the comparison.
    """
    result = select_substitution_model(fasta=fasta_easy, criterion="AIC", seed=1)
    assert result["indistinguishable_from_best"], (
        "expected near-ties on JC-simulated data"
    )
    assert "model_choice_is_close" in {w["code"] for w in result["warnings"]}
    ties = [m for m in result["ranking"][1:] if m["delta"] <= DELTA_INDISTINGUISHABLE]
    assert ties


def test_each_model_is_ranked_once_and_never_its_own_runner_up(fasta_easy):
    """piqtree adds the best AIC/AICc/BIC models to `model_stats` a second time,
    under `Model` keys that do not equal their string names. Ranked as is, the
    winner appeared up to three times and was listed as indistinguishable from
    itself (measured on this fixture: TPM2u x3, F81 x2).

    Real engine output, not a constructed dict: the duplication is piqtree's,
    and a constructed dict would only encode a belief about what piqtree returns.
    """
    result = select_substitution_model(
        fasta=fasta_easy, criterion="AIC", seed=1, top_n=1000
    )
    names = [m["model"] for m in result["ranking"]]
    assert len(names) == len(set(names)), sorted(
        n for n in set(names) if names.count(n) > 1
    )
    assert result["n_models_compared"] == len(names)
    assert result["best_model"] not in result["indistinguishable_from_best"]
    # Positive control: deduplicating must not drop the real near-ties. JC
    # generated these data and must still be ranked, and still be close.
    assert "JC" in names
    assert "JC" in result["indistinguishable_from_best"]
    for criterion in CRITERIA:
        assert result["best_by_criterion"][criterion] in names


def test_a_name_reported_twice_with_different_statistics_is_refused():
    """Duplicate keys are collapsed only when they carry the same statistics.

    Two entries under one name that disagree are not something piqtree is
    known to produce; picking one of them would hide it.
    """

    class Key:
        def __init__(self, name: str) -> None:
            self.name = name

        def __str__(self) -> str:
            return self.name

    agreeing = {"m": FakeStat(-100.0, 5), Key("m"): FakeStat(-100.0, 5)}
    assert [m.name for m in rank_models(agreeing, 500)] == ["m"]
    clashing = {"m": FakeStat(-100.0, 5), Key("m"): FakeStat(-90.0, 5)}
    with pytest.raises(RuntimeError, match="twice with different statistics"):
        rank_models(clashing, 500)


def test_criteria_agreement_is_reported(fasta_easy):
    result = select_substitution_model(fasta=fasta_easy, seed=1)
    assert set(result["best_by_criterion"]) == set(CRITERIA)
    expected = len(set(result["best_by_criterion"].values())) == 1
    assert result["criteria_agree"] is expected


def test_simulation_recovers_its_own_tree(easy_alignment):
    """The end-to-end positive control: truth in, truth out.

    If this fails, no result elsewhere in the suite can be trusted, because the
    engine cannot recover a topology it was handed.
    """
    from phylokit_mcp.server import infer_tree

    inferred = infer_tree(
        fasta=easy_alignment["fasta"], model="JC", replicates=20, seed=1
    )
    assert compare_trees(
        newick_a=inferred["newick"], newick_b=easy_alignment["true_newick"]
    )["identical_topology"]


def test_simulation_is_reproducible_under_a_fixed_seed():
    a = simulate_alignment(newick=TRUE_NEWICK, model="JC", length=200, seed=5)
    b = simulate_alignment(newick=TRUE_NEWICK, model="JC", length=200, seed=5)
    assert a["fasta"] == b["fasta"]


def test_simulation_varies_with_the_seed():
    a = simulate_alignment(newick=TRUE_NEWICK, model="JC", length=200, seed=5)
    b = simulate_alignment(newick=TRUE_NEWICK, model="JC", length=200, seed=6)
    assert a["fasta"] != b["fasta"]


def _benchmark_alignment(qid: str) -> str:
    import json
    from pathlib import Path

    key = Path(__file__).parent.parent / "benchmarks" / "agent_qa" / "questions.json"
    (q,) = [q for q in json.loads(key.read_text())["questions"] if q["id"] == qid]
    return q["files"]["alignment.fasta"]


def test_raw_model_stats_equal_piqtrees_own_where_its_call_works(fasta_easy):
    from phylokit_mcp.alignment import parse_fasta, to_cogent3
    from phylokit_mcp.engine import piqtree
    from phylokit_mcp.inference import model_finder_stats

    aln = to_cogent3(parse_fasta(fasta_easy))
    public = piqtree().model_finder(aln, rand_seed=1).model_stats
    ours = model_finder_stats(aln, 1)
    assert ours == {k: v for k, v in public.items() if isinstance(k, str)}
    assert len(ours) > 100


def test_a_best_model_piqtree_cannot_parse_does_not_lose_the_ranking():
    """q23's AIC winner is a name piqtree 0.8.3's make_model rejects; its own
    model_finder fails on it, and ours must still rank every model."""
    from phylokit_mcp.alignment import parse_fasta, to_cogent3
    from phylokit_mcp.engine import piqtree

    fasta = _benchmark_alignment("q23")
    with pytest.raises(ValueError, match="Unknown substitution model"):
        piqtree().model_finder(to_cogent3(parse_fasta(fasta)), rand_seed=1)
    out = select_substitution_model(
        fasta, criterion="BIC", models=["JC", "K2P", "F81+F", "HKY+F"]
    )
    assert out["best_model"] == "F81+F"  # the generating model (questions.json)
    assert len(out["ranking"]) == 4


# Known answers. The tests above check orderings and use `approx` on one model,
# so the nightly (2026-11-08) left 54 mutants of the arithmetic alive: the AICc
# correction term and its guard, the AICc fallback, the skip rules, the
# duplicate check's fields, and every key and rounding in `as_dict`.


def test_aicc_is_its_definition_and_is_reported_down_to_one_spare_site():
    """AICc = AIC + 2k(k+1)/(n-k-1), exactly. It is defined while n-k-1 >= 1:
    at n = k+2 it is a number, at n = k+1 it is withheld."""
    [m] = rank_models({"m": FakeStat(-100.0, 5)}, 500)
    assert (m.aic, m.aicc, m.bic) == (210.0, 210.0 + 60 / 494, 5 * math.log(500) + 200)
    assert m.n_free_parameters == 5
    assert rank_models({"m": FakeStat(-100.0, 5)}, 7)[0].aicc == 210.0 + 60 / 1
    assert rank_models({"m": FakeStat(-100.0, 5)}, 6)[0].aicc is None


def test_aicc_ranks_by_aicc_and_by_iqtrees_floored_aicc_where_undefined():
    """At n=20, b wins on AIC (203 < 204) and loses on AICc (205.67 > 204.71):
    the small-sample correction is what AICc is for. Where AICc is undefined
    (k = n-1) the model is ranked as IQ-TREE ranks it, by
    AIC + 2k(k+1)/max(n-k-1, 1); its AIC alone (the old fallback) ranked the
    most over-parameterised model first (`tests/test_aicc_undefined.py`)."""
    stats = {"a": FakeStat(-100.0, 2), "b": FakeStat(-97.5, 4)}
    assert [(m.name, m.delta) for m in rank_models(stats, 20, "AIC")] == [
        ("b", 0.0),
        ("a", 1.0),
    ]
    by_aicc = rank_models(stats, 20, "AICc")
    assert [m.name for m in by_aicc] == ["a", "b"]
    assert by_aicc[1].delta == (203.0 + 40 / 15) - (204.0 + 12 / 17)

    fallback = rank_models(
        {"undefined": FakeStat(-100.0, 9), "defined": FakeStat(-108.0, 2)}, 10, "AICc"
    )
    assert [(m.name, m.aicc) for m in fallback] == [
        ("defined", 220.0 + 12 / 7),
        ("undefined", None),
    ]
    assert fallback[1].delta == (218.0 + 2 * 9 * 10) - (220.0 + 12 / 7)


def test_an_entry_missing_either_statistic_is_refused_wherever_it_sits():
    """Missing lnL or missing parameter count: either one makes the entry
    unscorable, and the refusal names the one that is missing. Listed first or
    last, after a scorable entry, it is still refused."""

    class OnlyLikelihood:
        lnL = -90.0

        def __repr__(self) -> str:
            return "OnlyLikelihood"

    class OnlyCount:
        nfp = 4

        def __repr__(self) -> str:
            return "OnlyCount"

    good = FakeStat(-100.0, 5)
    assert [m.name for m in rank_models({"good": good}, 500)] == ["good"]
    for bad, missing in ((OnlyLikelihood(), "nfp"), (OnlyCount(), "lnL")):
        for stats in ({"bad": bad, "good": good}, {"good": good, "bad": bad}):
            with pytest.raises(RuntimeError) as exc:
                rank_models(stats, 500)
            assert str(exc.value).startswith(
                f"model_finder's statistics for 'bad' have no {missing} ({bad!r}), "
            )


def test_duplicates_must_agree_on_the_parameter_count_too():
    """Same name, same lnL, different parameter count is a disagreement. Two
    entries with no statistics at all agree (nothing differs), and collapse."""

    class Key:
        def __init__(self, name: str) -> None:
            self.name = name

        def __str__(self) -> str:
            return self.name

    blank, blank_again = object(), object()
    assert _stats_by_name({"m": blank, Key("m"): blank_again}) == {"m": blank}
    with pytest.raises(RuntimeError) as exc:
        _stats_by_name({"m": FakeStat(-100.0, 5), Key("m"): FakeStat(-100.0, 6)})
    assert str(exc.value).startswith(
        "model_finder reported 'm' twice with different statistics: "
    )


def test_a_model_score_reports_every_field_under_its_name_at_its_precision():
    """Every value carries more digits than its rounding keeps, so one more or
    one fewer decimal place, or none, changes the output."""
    score = ModelScore(
        "m", -100.123456789, 5, 210.2469135, 210.368371, 231.3194567, 1.2345678
    )
    assert score.as_dict() == {
        "model": "m",
        "log_likelihood": -100.1235,
        "n_free_parameters": 5,
        "aic": 210.247,
        "aicc": 210.368,
        "bic": 231.319,
        "delta": 1.235,
    }
    undefined = ModelScore("m", -100.0, 20, 240.0, None, 300.0, 0.0)
    assert undefined.as_dict()["aicc"] is None


def test_criteria_disagree_speaks_only_on_a_recorded_disagreement():
    """The advisory fires on `criteria_agree: False` and on nothing else.

    A selection that does not say whether the criteria agree is not evidence
    that they disagree: the advisory stays silent rather than inventing a
    disagreement and then failing to name it.
    """
    best_by = {"AIC": "GTR+G", "AICc": "HKY+G", "BIC": "HKY+G"}
    assert criteria_disagree({"criteria_agree": True, "best_by_criterion": {}}) is None
    assert criteria_disagree({}) is None
    assert criteria_disagree(
        {"criteria_agree": False, "best_by_criterion": best_by}
    ) == {
        "code": "criteria_disagree",
        "message": (
            "AIC, AICc and BIC do not choose the same model: "
            "{'AIC': 'GTR+G', 'AICc': 'HKY+G', 'BIC': 'HKY+G'}. BIC penalises "
            "parameters more heavily, so this pattern usually means the extra "
            "parameters buy a real but small likelihood gain. Which to prefer is "
            "a judgement, not a result the data settle."
        ),
        "best_by_criterion": best_by,
    }


def test_model_choice_is_close_names_the_winner_and_every_near_tie():
    """No near-ties, however the absence is spelled, is silence; any near-tie
    is reported with its count, the margin, the winner and the tied models."""
    for quiet in (
        {},
        {"indistinguishable_from_best": None},
        {"indistinguishable_from_best": []},
    ):
        assert model_choice_is_close({"best_model": "GTR", **quiet}) is None
    ties = ["HKY", "JC"]
    assert model_choice_is_close(
        {"best_model": "GTR", "indistinguishable_from_best": ties}
    ) == {
        "code": "model_choice_is_close",
        "message": (
            "2 model(s) score within 2.0 of the winner (GTR), which is the "
            "conventional line for 'indistinguishable'. Reporting the best "
            "model as THE model overstates what the comparison established."
        ),
        "models": ties,
    }


# --------------------------------------------------------------------------
# select_model and the tool around it, with model_finder replaced
# --------------------------------------------------------------------------

DNA20 = {t: "ACGTACGTACGTACGTACGT" for t in "ABCD"}


def _scripted_model_finder(monkeypatch, stats):
    """model_finder replaced by fixed statistics; the seed it was given is kept."""
    seeds = []

    def fake(aln, seed):
        seeds.append(seed)
        return stats

    monkeypatch.setattr(inference, "model_finder_stats", fake)
    return seeds


def test_select_model_defaults_and_each_criterion_ranks_under_its_own_name(
    monkeypatch,
):
    """At n = 20, b wins on AIC and a on AICc and BIC (values worked out in
    the AICc test above), so a winner looked up under the wrong criterion,
    or a default other than AIC, seed 1 and DNA, shows in the result."""
    seeds = _scripted_model_finder(
        monkeypatch, {"a": FakeStat(-100.0, 2), "b": FakeStat(-97.5, 4)}
    )
    result = select_model(DNA20)
    assert seeds == [1]
    assert (result["criterion"], result["best_model"], result["seed"]) == (
        "AIC",
        "b",
        1,
    )
    assert result["best_by_criterion"] == {"AIC": "b", "AICc": "a", "BIC": "a"}
    assert result["criteria_agree"] is False
    assert "restricted_to" not in result


def test_select_model_ties_at_exactly_the_margin_and_trims_to_top_n(monkeypatch):
    """Seven models one parameter apart at equal likelihood: AIC deltas of
    0, 2, 4 ... 12, exact in floating point. The model at exactly 2.0 is
    indistinguishable; the one at 4.0 is not."""
    stats = {f"k{k}": FakeStat(-100.0, k) for k in range(2, 9)}
    _scripted_model_finder(monkeypatch, stats)
    result = select_model(DNA20)
    assert [m["model"] for m in result["ranking"]] == ["k2", "k3", "k4", "k5", "k6"]
    assert [m["delta"] for m in result["ranking"]] == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert result["indistinguishable_from_best"] == ["k3"]
    assert result["n_models_compared"] == 7
    for top_n in (0, 1):
        assert [m["model"] for m in select_model(DNA20, top_n=top_n)["ranking"]] == [
            "k2"
        ]
    assert len(select_model(DNA20, top_n=6)["ranking"]) == 6


def test_a_named_model_without_statistics_fails_the_call_not_the_ranking(
    monkeypatch,
):
    """The caller's view of a model ModelFinder returned without a parameter
    count. It used to drop out of the ranking while `restricted_to` still
    listed it, so a named model was missing from the answer, with no word, and
    the two left were ranked as if it had lost. The same call without it is
    the positive control."""

    class NoCount:
        lnL = -95.0

        def __repr__(self) -> str:
            return "NoCount"

    stats = {"JC": FakeStat(-100.0, 5), "K2P": FakeStat(-97.0, 6)}  # AIC 210, 206
    _scripted_model_finder(monkeypatch, stats)
    result = select_model(DNA20, models=["JC", "K2P"])
    assert [m["model"] for m in result["ranking"]] == ["K2P", "JC"]
    assert result["n_models_compared"] == 2

    _scripted_model_finder(monkeypatch, {**stats, "GTR+F": NoCount()})
    for models in (["JC", "K2P", "GTR+F"], None):
        with pytest.raises(RuntimeError) as exc:
            select_model(DNA20, models=models)
        assert str(exc.value) == (
            "model_finder's statistics for 'GTR+F' have no nfp (NoCount), so the "
            "model cannot be scored. Leaving it out would rank the other models as "
            "if it had lost; the engine's output format has changed."
        )


def _same_model(a: str, b: str) -> dict:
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


def test_the_default_ranking_says_when_two_names_it_shows_are_one_model(
    monkeypatch,
):
    """Without `models=`, F81 could be named the winner over JC at delta 0 with
    nothing saying they are one model (audit 2026-11-10). F81 and JC here differ
    by 5e-7 in log-likelihood, as twins do in real fits (1e-6 measured); TNe is
    0.002 off at the same parameter count, a different model. HKY and K2P are
    twins too, but below the cut, so they are not the reply's business."""
    stats = {
        "F81": FakeStat(-100.0, 9),
        "JC": FakeStat(-100.0000005, 9),
        "TNe": FakeStat(-100.002, 9),
        "HKY": FakeStat(-100.5, 10),
        "K2P": FakeStat(-100.5, 10),
    }
    _scripted_model_finder(monkeypatch, stats)
    result = select_model(DNA20, top_n=3)
    assert [m["model"] for m in result["ranking"]] == ["F81", "JC", "TNe"]
    assert result["model_warnings"] == [_same_model("F81", "JC")]
    # A twin below the cut is still named when its partner is shown.
    assert select_model(DNA20, top_n=1)["model_warnings"] == [_same_model("F81", "JC")]
    # Both pairs once both are shown; and the restricted path agrees.
    assert select_model(DNA20, top_n=5)["model_warnings"] == [
        _same_model("F81", "JC"),
        _same_model("HKY", "K2P"),
    ]
    restricted = select_model(DNA20, models=["JC", "F81", "TNe"])
    assert restricted["model_warnings"] == [_same_model("JC", "F81")]
    # Positive control: models that are not twins raise nothing.
    del stats["JC"], stats["K2P"]
    assert select_model(DNA20, top_n=5)["model_warnings"] == []


def test_the_default_ranking_flags_f81_beating_jc_on_jc_data():
    """Real engine. Simulated under JC (seed 1, 300 sites), the default call
    ranks bare F81 first and JC second at delta 0: the same model under two
    names. Before 2026-11-10 only `models=` said so."""
    fasta = simulate_alignment(TRUE_NEWICK, model="JC", length=300, seed=1)["fasta"]
    result = select_substitution_model(fasta=fasta, criterion="AIC", seed=1)
    assert [m["model"] for m in result["ranking"][:2]] == ["F81", "JC"]
    same = [w for w in result["warnings"] if w["code"] == "same_model_two_names"]
    assert {frozenset(w["models"]) for w in same} >= {frozenset({"F81", "JC"})}
    # Every pair named is two names the engine scored identically, and is one
    # of IQ-TREE's equal-frequency twins, never two models that merely tie.
    twins = {"F81": "JC", "HKY": "K2P", "TN": "TNe", "GTR": "SYM", "TPM2u": "TPM2"}
    twins.update({"TPM3u": "TPM3", "TIM": "TIMe", "TVM": "TVMe"})
    for w in same:
        a, b = sorted(w["models"], key=lambda n: n.split("+")[0] in twins)
        base_a, _, rest_a = a.partition("+")
        base_b, _, rest_b = b.partition("+")
        assert rest_a == rest_b and twins[base_b] == base_a, w["models"]


def test_select_model_refusals_say_what_to_do(monkeypatch):
    _scripted_model_finder(monkeypatch, {})
    with pytest.raises(ValueError) as exc:
        select_model(DNA20, models=[])
    assert str(exc.value) == "models is empty; omit it to rank every model."
    with pytest.raises(RuntimeError) as exc:
        select_model(DNA20)
    assert str(exc.value) == "model_finder returned no scoreable models."


def _recording_select_model(monkeypatch):
    calls = []

    def fake(seqs, *, criterion, seed, top_n, moltype, models):
        calls.append(
            {
                "criterion": criterion,
                "seed": seed,
                "top_n": top_n,
                "moltype": moltype,
                "models": models,
            }
        )
        return {
            "criterion": criterion,
            "best_model": "m",
            "indistinguishable_from_best": [],
            "best_by_criterion": {c: "m" for c in CRITERIA},
            "criteria_agree": True,
            "seed": seed,
            "model_warnings": [{"code": "from_restrict_models"}],
        }

    monkeypatch.setattr(server, "select_model", fake)
    return calls


def test_the_tool_forwards_every_argument_and_its_defaults(monkeypatch):
    """Each argument reaches select_model as given, and each default as
    documented: the non-default call tells forwarding from a hardcoded
    literal. A protein alignment declared as DNA is refused before anything
    is ranked; declared as protein it is read, summarised and ranked so."""
    calls = _recording_select_model(monkeypatch)
    prot = ">A\nMKLVWQERTY\n>B\nMKLVWQERTF\n>C\nMKLAWQDRTF\n>D\nMRLAWQDKTF\n"
    with pytest.raises(AlignmentError) as exc:
        server.select_substitution_model(fasta=prot)
    assert str(exc.value).startswith(
        "Unrecognised characters for dna: ['E', 'F', 'L', 'Q']."
    )
    assert calls == []
    result = server.select_substitution_model(fasta=prot, sequence_type="protein")
    server.select_substitution_model(
        fasta=prot,
        sequence_type="protein",
        criterion="BIC",
        seed=7,
        top_n=3,
        models=["LG", "WAG"],
    )
    assert calls == [
        {
            "criterion": "AIC",
            "seed": 1,
            "top_n": 5,
            "moltype": "protein",
            "models": None,
        },
        {
            "criterion": "BIC",
            "seed": 7,
            "top_n": 3,
            "moltype": "protein",
            "models": ["LG", "WAG"],
        },
    ]
    assert result["alignment"]["moltype"] == "protein"
    assert "model_warnings" not in result
    assert result["warnings"][-1] == {"code": "from_restrict_models"}


def test_the_tool_passes_the_alignment_and_the_thread_state_to_its_advisories(
    monkeypatch,
):
    """Two identical sequences must be advised on, which needs the alignment
    stats; threads_not_pinned must follow the engine's own answer both ways."""
    _recording_select_model(monkeypatch)
    dup = ">A\nACGTACGTAC\n>B\nACGTACGTAC\n>C\nACGAACGTTC\n>D\nTCGAACGTTA\n"
    for pinned in (True, False):
        monkeypatch.setattr(
            server.engine, "threads_pinned", lambda pinned=pinned: pinned
        )
        codes = [
            w["code"] for w in server.select_substitution_model(fasta=dup)["warnings"]
        ]
        assert "duplicate_sequences" in codes
        assert ("threads_not_pinned" in codes) is not pinned
        assert codes[-1] == "from_restrict_models"


def test_the_tool_refusals_name_the_arguments():
    with pytest.raises(InputFileError) as exc:
        server.select_substitution_model()
    assert str(exc.value) == (
        "Give fasta (the text inline) or fasta_path (the path of a file)."
    )
    with pytest.raises(InputFileError) as exc:
        server.select_substitution_model(fasta=">A\nAC\n", fasta_path="x.fa")
    assert str(exc.value).startswith("Give fasta or fasta_path, not both")
    with pytest.raises(ValueError) as exc:
        server.select_substitution_model(
            fasta=">A\nACGTAC\n>B\nACGAAC\n>C\nTCGAAC\n>D\nTCGATC\n", criterion="aic"
        )
    assert str(exc.value) == (
        "criterion must be one of ('AIC', 'AICc', 'BIC'), got 'aic'"
    )


def test_a_tie_is_judged_on_the_delta_the_reply_prints(monkeypatch):
    """Exactly 2 apart in decimal, 2.0000000000002 in floating point: printed
    as 2.0, so it is within 2.0. One more in the last digit printed, 2.001, is
    not. Positive control: a model clearly inside the line."""
    _scripted_model_finder(
        monkeypatch,
        {
            "best": FakeStat(-1018.1525, 5),
            "inside": FakeStat(-1017.6525, 6),
            "on": FakeStat(-1018.1525, 6),
            "past": FakeStat(-1018.153, 6),
        },
    )
    result = select_model(DNA20)
    assert {m["model"]: m["delta"] for m in result["ranking"]} == {
        "best": 0.0,
        "inside": 1.0,
        "on": 2.0,
        "past": 2.001,
    }
    assert result["indistinguishable_from_best"] == ["inside", "on"]
