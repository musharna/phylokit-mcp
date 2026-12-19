"""`bootstrap_support` stops between replicates once its caller is cancelled.

The real-server test (`test_audit_cancellation.py`) counts engine calls after
an MCP `notifications/cancelled`; this one asserts the loop's side exactly, on
the scripted engine of `test_bootstrap_counts.py`: when `cancelled()` is asked,
how many replicates have run when it says yes, and what is raised.
"""

from __future__ import annotations

import pytest
from cogent3 import make_tree

from phylokit_mcp import bootstrap
from phylokit_mcp.bootstrap import BootstrapCancelled, bootstrap_support

from .test_bootstrap_counts import ML, SEQS, _ScriptedEngine


def _engine(monkeypatch) -> _ScriptedEngine:
    engine = _ScriptedEngine([ML] * 20)
    monkeypatch.setattr(bootstrap, "piqtree", lambda: engine)
    return engine


def test_a_cancelled_call_runs_no_replicate_after_the_cancellation(monkeypatch):
    # Positive control: with no one able to cancel, all 20 replicates run.
    engine = _engine(monkeypatch)
    assert bootstrap.cancel_requested.get() is None
    result = bootstrap_support(SEQS, make_tree(ML), "JC", replicates=20)
    assert result.replicates == 20
    assert len(engine.calls) == 20

    # Asked before every replicate; yes once 3 have run, so the 4th never does.
    engine = _engine(monkeypatch)
    asked: list[int] = []

    def cancelled() -> bool:
        asked.append(len(engine.calls))
        return len(engine.calls) == 3

    token = bootstrap.cancel_requested.set(cancelled)
    try:
        with pytest.raises(
            BootstrapCancelled,
            match=r"\Acancelled after 3 of 20 bootstrap replicates\Z",
        ):
            bootstrap_support(SEQS, make_tree(ML), "JC", replicates=20)
    finally:
        bootstrap.cancel_requested.reset(token)
    assert asked == [0, 1, 2, 3]
    assert len(engine.calls) == 3


def test_a_call_never_cancelled_asks_before_each_replicate_and_finishes(
    monkeypatch,
):
    engine = _engine(monkeypatch)
    asked: list[int] = []

    def cancelled() -> bool:
        asked.append(len(engine.calls))
        return False

    token = bootstrap.cancel_requested.set(cancelled)
    try:
        result = bootstrap_support(SEQS, make_tree(ML), "JC", replicates=20)
    finally:
        bootstrap.cancel_requested.reset(token)
    assert asked == list(range(20))
    assert result.replicates == 20
    assert [c.support for c in result.clades] == [1.0, 1.0, 1.0]


def test_a_cancellation_is_not_a_refusal_of_the_input():
    """Not a ValueError: the server turns those into a refusal the model reads
    as advice about its arguments."""
    assert not issubclass(BootstrapCancelled, ValueError)
