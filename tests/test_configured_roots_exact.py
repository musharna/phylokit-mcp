"""`roots.configured_roots`: the roots in force, resolved once per value.

2 of its 16 mutants survived the mutation run (#51), both in the check that
decides when PHYLOKIT_ROOTS is resolved again. The module's rule is that a
value is resolved once, when it is first read, because a policy re-resolved on
every call can itself be re-pointed between the name check and the descriptor
check. No test re-pointed a root after its value was read, so comparing the
cached LIST with the raw value (10, always unequal: every call re-resolves)
passed; and no test changed the value after a first read, so `==` for `!=`
(11, a new value is never resolved and the old roots stay in force) passed.

The test reads one value, re-points the symlink it names, reads it again
(the roots must not move), then sets a new value (the roots must move).
"""

from __future__ import annotations

import os

import pytest

from phylokit_mcp import roots
from phylokit_mcp.roots import ENV, configured_roots, set_roots


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """No roots set in code, no environment value read yet; real paths."""
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(roots, "_env_snapshot", None)
    set_roots(None)
    base = tmp_path.resolve()
    for d in ("x", "y", "z"):
        (base / d).mkdir()
    yield base
    set_roots(None)


def test_a_value_is_resolved_once_and_a_new_value_is_resolved_again(fresh, monkeypatch):
    x, y, z = (str(fresh / d) for d in ("x", "y", "z"))
    link = fresh / "link"
    link.symlink_to(x, target_is_directory=True)

    monkeypatch.setenv(ENV, str(link))
    assert configured_roots() == [x]
    # The link is re-pointed; the value is the same, so the roots are not.
    link.unlink()
    link.symlink_to(y, target_is_directory=True)
    assert configured_roots() == [x]
    assert configured_roots() == [x]

    # A new value is read afresh: the link now leads to y.
    monkeypatch.setenv(ENV, os.pathsep.join([str(link), z]))
    assert configured_roots() == [y, z]
    # Back to the first value, which is new again relative to the last one.
    monkeypatch.setenv(ENV, str(link))
    assert configured_roots() == [y]


def test_blank_entries_are_dropped_and_the_list_returned_is_a_copy(fresh, monkeypatch):
    x, z = str(fresh / "x"), str(fresh / "z")
    monkeypatch.setenv(ENV, os.pathsep.join(["", x, "  ", z, ""]))
    got = configured_roots()
    assert got == [x, z]
    got.append("/elsewhere")
    assert configured_roots() == [x, z]


def test_unset_or_blank_means_unrestricted_and_set_roots_overrides(fresh, monkeypatch):
    x, y = str(fresh / "x"), str(fresh / "y")
    assert configured_roots() is None
    monkeypatch.setenv(ENV, " \t")
    assert configured_roots() is None
    monkeypatch.setenv(ENV, x)
    assert configured_roots() == [x]
    set_roots([str(fresh / "link-free" / ".." / "y")])
    assert configured_roots() == [y]
    set_roots(None)
    assert configured_roots() == [x]
