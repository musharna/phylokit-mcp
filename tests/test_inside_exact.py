"""`roots.inside`: whether a real path is a root or lies under one.

1 of its 5 mutants survived the mutation run (#51): `break` for the
`continue` that skips a root `os.path.commonpath` cannot compare with the
path. On Windows that is a root on another drive, and with `break` every
root listed after it would be ignored, so a path inside a later root would be
refused. CI runs on Linux, where a real path is always absolute and
`commonpath` never raises, so the clause never ran.

The Windows case is driven here through the standard library's real
`ntpath.commonpath`, the `os.path` of Windows, which raises ValueError for
paths on different drives exactly as it does on a Windows host.
"""

from __future__ import annotations

import ntpath
import posixpath
import types

import pytest

from phylokit_mcp import roots
from phylokit_mcp.roots import inside


@pytest.fixture
def windows_paths(monkeypatch):
    """`roots.os.path` is Windows's for the duration of the test."""
    monkeypatch.setattr(roots, "os", types.SimpleNamespace(path=ntpath))


def test_a_root_on_another_drive_is_skipped_not_the_end_of_the_search(
    windows_paths,
):
    with pytest.raises(ValueError, match="^Paths don't have the same drive$"):
        ntpath.commonpath(["C:\\root", "D:\\data\\x.fa"])

    roots_ = ["C:\\root", "D:\\data"]
    # Inside the second root, after a first root that cannot be compared.
    assert inside("D:\\data\\x.fa", roots_) is True
    assert inside("D:\\data", roots_) is True
    # Inside the first.
    assert inside("C:\\root\\sub\\x.fa", roots_) is True
    # On the second root's drive but not under it; on a third drive.
    assert inside("D:\\other\\x.fa", roots_) is False
    assert inside("E:\\data\\x.fa", roots_) is False
    # A root that shares only a prefix of the name is not a parent.
    assert inside("D:\\database\\x.fa", roots_) is False


def test_on_posix_a_path_is_inside_its_own_root_and_not_a_namesakes():
    assert roots.os.path is posixpath
    roots_ = ["/srv/a", "/srv/b"]
    assert inside("/srv/b/x.fa", roots_) is True
    assert inside("/srv/a", roots_) is True
    assert inside("/srv/ab/x.fa", roots_) is False
    assert inside("/srv", roots_) is False
    assert inside("/srv/a/x.fa", []) is False
