"""`select_substitution_model` refuses a `top_n` that is not an integer, before
ModelFinder runs.

Found by the property tests (`test_fuzz_properties.py`): `top_n` was first read
by `select_model` as `ranked[: max(1, top_n)]`, after every candidate model had
been fitted, so None, a string or a float raised a bare TypeError there. MCP
clients were shielded by the tool's integer schema; a Python caller was not,
and paid for the whole ModelFinder run before the crash. The same class as the
seed and replicates checks of #55, on the argument they missed.

Each refusal is checked with a spy that fails if the engine is reached, beside
the real engine answering the same call with integer values.
"""

from __future__ import annotations

import numpy as np
import pytest

from phylokit_mcp import inference
from phylokit_mcp.server import select_substitution_model


@pytest.mark.parametrize("top_n", [None, "3", 2.0, 2.5, True, [3]])
def test_a_top_n_that_is_not_an_integer_is_refused_before_the_engine(
    fasta_hard, monkeypatch, top_n
):
    def engine_reached(*args, **kwargs):
        raise AssertionError("ModelFinder ran before top_n was checked")

    monkeypatch.setattr(inference, "model_finder_stats", engine_reached)
    with pytest.raises(ValueError) as exc:
        select_substitution_model(fasta=fasta_hard, top_n=top_n)
    assert type(exc.value) is ValueError
    assert str(exc.value) == (
        f"top_n must be an integer (how many ranked models to return), got {top_n!r}."
    )


def test_integer_top_n_values_are_answered_by_the_engine(fasta_hard):
    # Positive controls, on the real engine: a Python int and a numpy integer
    # each cut the ranking, and a value below 1 still returns the best model
    # alone, as before.
    two = select_substitution_model(fasta=fasta_hard, top_n=2)
    assert len(two["ranking"]) == 2
    assert two["ranking"][0]["model"] == two["best_model"]
    assert (
        len(select_substitution_model(fasta=fasta_hard, top_n=np.int64(3))["ranking"])
        == 3
    )
    zero = select_substitution_model(fasta=fasta_hard, top_n=0)
    assert [m["model"] for m in zero["ranking"]] == [zero["best_model"]]
