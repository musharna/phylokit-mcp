"""Fixed rate-heterogeneity parameters IQ-TREE does not fit as given.

`model_moltype` is the check every tool runs on a model before the engine
(`infer_tree` through `require_model_for`, `simulate_alignment` directly). It
refused non-finite parameters only, and IQ-TREE does not use every finite
value as written (model/rategamma.cpp, measured on piqtree 0.8.3):

- a gamma shape of 0 or less is ESTIMATED instead of fixed: `JC+G{-1}` has
  exactly the log-likelihood of `JC+G`, and `infer_tree` reported the model
  as "JC+G{-1}";
- a gamma shape below IQ-TREE's minimum, 0.02, is fitted as 0.02;
- a large gamma shape makes IQ-TREE's chi-square quantile (AS 91) iterate on
  exp(lnGamma(shape) + ...), whose rounding error grows with the shape: G4 at
  2.7e15-7.2e15 and G16 at 1e15 ran over 60 s, 1e20 ran 605 s, and the server
  holds its one engine lock throughout. Every sampled shape up to 1e12, G2 to
  G32, ran in the usual time;
- a negative free-rate weight is used as a negative share of the sites, and
  its log-likelihood reported.

It also refuses fewer than one rate category, but with an engine error that
reached the caller as a crash.

Each is now refused before the engine. The engine-behaviour tests at the end
call piqtree directly, so a piqtree release that changes any of this is seen.
"""

from __future__ import annotations

from unittest import mock

import piqtree
import pytest
from cogent3 import make_tree
from piqtree.exceptions import IqTreeError

from phylokit_mcp import inference, server
from phylokit_mcp.alignment import parse_fasta, to_cogent3
from phylokit_mcp.inference import model_moltype, require_model_for

from .conftest import TRUE_NEWICK

REFUSED_SHAPES = [
    ("JC+G{-1}", "-1.0"),
    ("JC+G{0}", "0.0"),
    ("JC+G{0.001}", "0.001"),
    ("JC+G4{0.0199}", "0.0199"),
    ("GTR+F+I+G8{0.019999}", "0.019999"),
    ("JC+G{10000000001}", "10000000001.0"),
    ("JC+G{1e20}", "1e+20"),
    ("JC+G16{1e15}", "1000000000000000.0"),
    ("LG+G{-3}", "-3.0"),
]


@pytest.mark.parametrize(("model", "shape"), REFUSED_SHAPES)
def test_a_gamma_shape_iqtree_would_not_fit_as_given_is_refused(model, shape):
    with pytest.raises(ValueError) as exc:
        model_moltype(model)
    assert str(exc.value) == (
        f"Model {model!r} fixes the gamma shape at {shape}, outside the "
        "0.02 to 1e+10 that IQ-TREE fits as given: it estimates a shape of 0 "
        "or less instead of fixing it, fits a smaller one as 0.02, and can run "
        "for many minutes on a larger one. Write '+G' with no value to "
        "estimate the shape."
    )


@pytest.mark.parametrize(
    ("model", "kind"),
    [
        ("JC", "dna"),
        ("JC+G", "dna"),
        ("JC+G{0.02}", "dna"),
        ("JC+G16{10000000000}", "dna"),
        ("GTR+F+I{0.2}+G4{0.5}", "dna"),
        ("LG+G{1000}", "protein"),
        ("JC+R2{0.5,1,0.5,2}", "dna"),
        ("JC+R2{0,1,1,1}", "dna"),
        ("WAG+R3", "protein"),
    ],
)
def test_every_shape_and_weight_iqtree_fits_as_given_is_accepted(model, kind):
    """Positive control, at both ends of the accepted range."""
    assert model_moltype(model) == kind


@pytest.mark.parametrize(
    ("model", "values"),
    [
        ("JC+R2{-0.5,1,1.5,2}", "weights [-0.5, 1.5], rates [1.0, 2.0]"),
        ("JC+R2{0.5,-1,0.5,3}", "weights [0.5, 0.5], rates [-1.0, 3.0]"),
        (
            "LG+I+R3{0.2,0.5,0.3,1,-0.5,2}",
            "weights [0.2, 0.3, -0.5], rates [0.5, 1.0, 2.0]",
        ),
    ],
)
def test_a_negative_free_rate_weight_or_rate_is_refused(model, values):
    with pytest.raises(ValueError) as exc:
        model_moltype(model)
    assert str(exc.value) == (
        f"Model {model!r} fixes a free-rate weight or rate below 0 ({values}). "
        "IQ-TREE fits a negative weight as a negative share of the sites and "
        "reports its likelihood, and refuses a negative rate only once the run "
        "has started. Free-rate weights and rates must be 0 or more."
    )


@pytest.mark.parametrize(
    ("model", "count"),
    [
        ("JC+G0", 0),
        ("JC+R0", 0),
        ("JC+G-1", -1),
        ("JC+G0{0.5}", 0),
        ("GTR+F+I{0.2}+G0", 0),
        ("LG+I+R0", 0),
    ],
)
def test_fewer_than_one_rate_category_is_refused(model, count):
    with pytest.raises(ValueError) as exc:
        model_moltype(model)
    assert str(exc.value) == (
        f"Model {model!r} asks for {count} rate categories. IQ-TREE needs at "
        "least 1; write '+G' or '+R' with no number for its default of 4."
    )


@pytest.mark.parametrize("rates", ["G", "R"])
def test_one_rate_category_is_the_fewest_iqtree_takes(rates):
    """The real engine, called directly: 1 simulates, 0 is IQ-TREE's error."""
    tree = make_tree(TRUE_NEWICK)
    assert model_moltype(f"JC+{rates}1") == "dna"
    aln = piqtree.simulate_alignment(tree, f"JC+{rates}1", length=10, rand_seed=1)
    assert len(aln) == 10
    with pytest.raises(IqTreeError, match="Wrong number of rate categories"):
        piqtree.simulate_alignment(tree, f"JC+{rates}0", length=10, rand_seed=1)


def _fasta(alignment: dict) -> str:
    return alignment["fasta"]


class _EngineReached(Exception):
    pass


def test_infer_tree_refuses_before_the_engine_runs(easy_alignment):
    reached = _EngineReached()
    with (
        mock.patch.object(server, "build_ml_tree", side_effect=reached),
        mock.patch.object(server, "ufboot_tree", side_effect=reached),
    ):
        for model in ("JC+G{-1}", "JC+G{1e20}", "JC+R2{-0.5,1,1.5,2}"):
            with pytest.raises(ValueError, match="fixes "):
                server.infer_tree(_fasta(easy_alignment), model=model, replicates=20)
        # Positive control: an accepted fixed shape reaches the engine.
        with pytest.raises(_EngineReached):
            server.infer_tree(_fasta(easy_alignment), model="JC+G{0.5}", replicates=20)


def test_simulate_alignment_refuses_before_the_engine_runs():
    reached = _EngineReached()
    with mock.patch.object(piqtree, "simulate_alignment", side_effect=reached):
        for model in ("JC+G{0}", "JC+G{5e15}", "JC+R2{0.5,-1,0.5,3}"):
            with pytest.raises(ValueError, match="fixes "):
                server.simulate_alignment(TRUE_NEWICK, model=model, length=50)
        with pytest.raises(_EngineReached):
            server.simulate_alignment(TRUE_NEWICK, model="JC+G{0.02}", length=50)


def test_require_model_for_carries_the_refusal_for_infer_tree():
    with pytest.raises(ValueError, match="gamma shape at -2.0"):
        require_model_for("HKY+G{-2}", "dna")
    require_model_for("HKY+G{2}", "dna")


# The engine behaviour the refusals rest on, on the real engine.


def _fit(alignment: dict, model: str):
    return piqtree.build_tree(
        to_cogent3(parse_fasta(_fasta(alignment)), "dna"),
        model,
        rand_seed=1,
        other_options="-st DNA",
    )


def test_iqtree_estimates_a_non_positive_shape_and_clamps_a_small_one(easy_alignment):
    estimated = _fit(easy_alignment, "JC+G")
    negative = _fit(easy_alignment, "JC+G{-1}")
    assert negative.params["lnL"] == pytest.approx(estimated.params["lnL"], abs=1e-4)
    assert negative.params["RateGamma"]["gamma_shape"] != 1
    assert (
        _fit(easy_alignment, "JC+G{0.001}").params["RateGamma"]["gamma_shape"] == 0.02
    )


def test_the_accepted_edges_are_fitted_exactly_as_given(easy_alignment):
    assert _fit(easy_alignment, "JC+G{0.02}").params["RateGamma"]["gamma_shape"] == 0.02
    big = _fit(easy_alignment, "JC+G16{10000000000}")
    # IQ-TREE writes this one back as the text "1e+10".
    assert float(big.params["RateGamma"]["gamma_shape"]) == 1e10
    freerate = _fit(easy_alignment, "JC+R2{0.5,1,0.5,2}").params["RateFree2"]
    assert freerate["prop"] == "0.5, 0.5"


def test_iqtree_fits_a_negative_free_rate_weight_as_given(easy_alignment):
    fitted = _fit(easy_alignment, "JC+R2{-0.5,1,1.5,2}").params["RateFree2"]
    assert fitted["prop"] == "-0.5, 1.5"


def test_the_bounds_are_iqtrees_floor_and_the_measured_ceiling():
    assert inference.MIN_GAMMA_SHAPE == 0.02
    assert inference.MAX_FIXED_GAMMA_SHAPE == 1e10
