"""`select_model`'s `models` is checked before ModelFinder runs.

Its first use was in `restrict_models`, after ModelFinder had fitted every
model: a non-string name was a bare `TypeError` ("unhashable type: 'list'")
there, a number "'int' object is not iterable", and a bare string was split
into characters and refused as "did not score ['J', 'C']". The tool schema
shields MCP clients; Python callers were not, the class `top_n` was fixed for
(LESSONS.md, 2026-12-14). A spy fails the test if the engine is reached first.
"""

from __future__ import annotations

from unittest import mock

import pytest

from phylokit_mcp import inference, server

SEQS = {
    "a": "ACGTACGTAAACGTTT",
    "b": "ACGTACGTAAACGTTA",
    "c": "ACGAACGTCAACGTTT",
    "d": "ACCTACGTAAAGGTTT",
}


class _Stat:
    def __init__(self, lnL: float, nfp: int) -> None:
        self.lnL = lnL
        self.nfp = nfp


def _scored(aln, seed):
    return {"JC": _Stat(-100.0, 5), "K2P": _Stat(-99.0, 6), "HKY+F": _Stat(-98.0, 9)}


class _EngineReached(Exception):
    pass


def _engine_reached(aln, seed):
    raise _EngineReached


@pytest.mark.parametrize(
    ("models", "shown"),
    [
        (["JC", ["K2P"]], "[['K2P']]"),
        (["JC", None], "[None]"),
        ([1, "JC", b"K2P"], "[1, b'K2P']"),
        ("JC", "'JC'"),
        (5, "5"),
    ],
)
def test_a_models_argument_that_is_not_names_is_refused_before_the_engine(
    models, shown, monkeypatch
):
    monkeypatch.setattr(inference, "model_finder_stats", _engine_reached)
    with pytest.raises(ValueError) as exc:
        inference.select_model(SEQS, models=models)
    assert "models must be a list of model names" in str(exc.value)
    assert shown in str(exc.value)


def test_the_server_tool_refuses_it_the_same_way(monkeypatch):
    fasta = "".join(f">{k}\n{v}\n" for k, v in SEQS.items())
    monkeypatch.setattr(inference, "model_finder_stats", _engine_reached)
    with pytest.raises(ValueError, match="models must be a list of model names"):
        server.select_substitution_model(fasta=fasta, models=[["JC"]])


@pytest.mark.parametrize(
    "models", [["JC", "K2P"], ("JC", "K2P"), ["K80", "JC"], iter(["JC", "K2P"])]
)
def test_any_iterable_of_names_is_still_ranked(models):
    """Positive control: lists, tuples and a one-shot iterator all work; the
    iterator is read once, not once per use."""
    with mock.patch.object(inference, "model_finder_stats", _scored):
        out = inference.select_model(SEQS, models=models)
    assert sorted(out["restricted_to"]) == ["JC", "K2P"]
    assert out["n_models_compared"] == 2


def test_an_empty_list_is_still_refused_before_the_engine(monkeypatch):
    monkeypatch.setattr(inference, "model_finder_stats", _engine_reached)
    with pytest.raises(ValueError, match="models is empty"):
        inference.select_model(SEQS, models=[])
