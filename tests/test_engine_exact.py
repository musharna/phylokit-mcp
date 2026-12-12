"""`engine`'s accessors called directly, each result compared whole.

A whole-module mutation sweep of `engine` (#51) left 9 of its 62 mutants
alive, all in the three functions here, and all on a path no test took:

- `piqtree`'s refusal when piqtree cannot be imported. Every test runs with
  piqtree installed, so the message could become `None` and nothing failed.
- `engine_version` and `iqtree_version`'s fallback for an engine that does not
  report a version. The real piqtree reports both, so the fallback could
  become `None`, `"XXunknownXX"`, `"UNKNOWN"` or a missing default unseen.

Each test drives the path that was never taken, with an engine that lacks what
the real one has, and in the same test checks the real engine's answer, read
from its own source (the installed metadata and the compiled extension), not
from this module.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import sys

import pytest

from phylokit_mcp import engine

# Written out, not imported: a test that read `engine._INSTALL_HINT` would
# agree with any text it held, `None` included.
INSTALL_HINT = (
    "phylokit-mcp needs piqtree, the official IQ-TREE Python bindings (IQ-TREE 3 in piqtree 0.8).\n"
    "Install it with:  pip install 'piqtree>=0.8,<0.9'\n"
    "piqtree publishes prebuilt wheels for Python 3.12+ on Linux and macOS; if "
    "pip is trying to build from source, check that your Python is 3.12 or newer."
)


def test_a_missing_piqtree_is_refused_with_the_install_hint(monkeypatch):
    """With piqtree not importable, the error names the fix and keeps the
    ImportError as its cause; with it importable, the module is returned and
    cached, so the import runs once."""
    real = importlib.import_module("piqtree")

    monkeypatch.setattr(engine, "_piqtree", None)
    monkeypatch.setitem(sys.modules, "piqtree", None)  # import raises ImportError
    with pytest.raises(RuntimeError) as caught:
        engine.piqtree()
    assert str(caught.value) == INSTALL_HINT
    cause = caught.value.__cause__
    assert type(cause) is ModuleNotFoundError  # what `import` raises for None
    assert str(cause) == "import of piqtree halted; None in sys.modules"
    assert engine._piqtree is None  # a failed import caches nothing

    # Positive control: the same call, piqtree importable, returns the module.
    monkeypatch.setitem(sys.modules, "piqtree", real)
    assert engine.piqtree() is real
    assert engine._piqtree is real
    monkeypatch.delitem(sys.modules, "piqtree")  # cached: no import needed now
    assert engine.piqtree() is real


class _Unversioned:
    """An engine that reports no version of either kind."""


class _Versioned:
    """An engine whose versions are not strings, to see them converted."""

    __version__ = (0, 9)
    __iqtree_version__ = 3.2


def test_engine_version_is_piqtrees_and_unknown_when_the_engine_has_none(
    monkeypatch,
):
    """The real engine reports piqtree's installed version; one that reports
    none is "unknown", lower case, never the text "None"; one that reports a
    non-string is converted with `str`."""
    assert engine.engine_version() == importlib.metadata.version("piqtree")

    monkeypatch.setattr(engine, "piqtree", _Unversioned)
    assert engine.engine_version() == "unknown"
    monkeypatch.setattr(engine, "piqtree", _Versioned)
    assert engine.engine_version() == "(0, 9)"


def test_iqtree_version_is_the_compiled_builds_and_unknown_when_absent(monkeypatch):
    """The real engine reports the IQ-TREE build in piqtree's compiled
    extension (3.x), not piqtree's own version; one that reports none is
    "unknown"; a non-string is converted with `str`."""
    expected = importlib.import_module("_piqtree").__iqtree_version__
    assert engine.iqtree_version() == expected
    assert expected.split(".")[0] == "3"
    assert engine.iqtree_version() != engine.engine_version()

    monkeypatch.setattr(engine, "piqtree", _Unversioned)
    assert engine.iqtree_version() == "unknown"
    monkeypatch.setattr(engine, "piqtree", _Versioned)
    assert engine.iqtree_version() == "3.2"
