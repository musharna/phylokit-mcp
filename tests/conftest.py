"""Shared fixtures. Most of this suite runs real IQ-TREE, because the failures
worth catching are in what IQ-TREE actually returns, not in what a stub would
be written to return. A few tests replace the engine with a script of trees or
model scores, where a count has to be known in advance to be asserted exactly
(`test_bootstrap_counts.py`, `test_support_annotation.py`, parts of
`test_models.py`); each says so in its docstring.
"""

from __future__ import annotations

import contextlib
import os
import sys

import pytest

# A 7-taxon tree with two clean cherries and a nested group. Balanced enough
# that the true answer is unambiguous, small enough that a 100-replicate
# bootstrap finishes in seconds.
TRUE_NEWICK = (
    "(((A:0.05,B:0.05):0.05,(C:0.05,D:0.05):0.05):0.05,(E:0.05,F:0.05):0.05,G:0.1);"
)

# Clades of TRUE_NEWICK, as canonical splits anchored on taxon "A".
TRUE_CLADES = {"C|D", "E|F", "E|F|G", "C|D|E|F|G"}


def _simulate(length: int, seed: int = 42, model: str = "JC") -> dict:
    from phylokit_mcp.server import simulate_alignment

    return simulate_alignment(newick=TRUE_NEWICK, model=model, length=length, seed=seed)


@pytest.fixture(scope="session")
def easy_alignment() -> dict:
    """Long enough that inference recovers the true tree with full support."""
    return _simulate(length=300)


@pytest.fixture(scope="session")
def hard_alignment() -> dict:
    """Short enough that maximum likelihood gets the topology WRONG.

    This fixture is the point of the suite. At this length the ML tree contains
    a clade that is not in the true tree and misses one that is, while looking
    exactly as authoritative as the easy case. Any test asserting that support
    values are informative needs a case where the topology is actually wrong;
    otherwise it only ever measures the easy regime.
    """
    return _simulate(length=60)


@pytest.fixture(scope="session")
def fasta_easy(easy_alignment: dict) -> str:
    return easy_alignment["fasta"]


@pytest.fixture(scope="session")
def fasta_hard(hard_alignment: dict) -> str:
    return hard_alignment["fasta"]


def pytest_collection_finish():
    """Keep mutmut's statistics mode out of the processes the tests start.

    In that mode every mutated function asks mutmut for its settings, and a
    process started outside mutants/ has none and dies. Without the variable
    mutmut uses its own copy of the mode here, and a child runs the plain code.
    Not sooner: some test files read the variable as they load, to skip.
    """
    if os.environ.get("MUTANT_UNDER_TEST") == "stats":
        del os.environ["MUTANT_UNDER_TEST"]


def pytest_configure():
    """Name mutmut's workers, and import the MCP client under the real stderr."""
    # Under forkserver mutmut leaves its workers untitled, and the nightly finds
    # the mutants its time limit cut off by this title.
    name = os.environ.get("MUTANT_UNDER_TEST", "")
    if "__mutmut_" in name:
        from setproctitle import setproctitle  # installed with mutmut

        setproctitle(f"mutmut: {name}")
    # The MCP client keeps the sys.stderr it was first imported under. In a test
    # that is pytest's own, closed when the session ends, and mutmut runs several
    # sessions in one process.
    with contextlib.redirect_stderr(sys.__stderr__):
        import mcp.client.stdio  # noqa: F401
