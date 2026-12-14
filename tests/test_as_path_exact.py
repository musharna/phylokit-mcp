"""`inputs._as_path`: the refusal for a `~name` the host has no home for.

3 of its 26 mutants survived the mutation run (#51), all in how the refusal
names the `~name` part: `head = path.split("/", 1)[0]`. Every unknown-user
path a test used had one slash (`~nobodyuserxyz/x.fasta`), where splitting at
the LAST slash (15, `rsplit`) gives the same head; a path two directories
deep tells them apart.

Two are equivalent. 14 (`split("/")`) and 17 (`split("/", 2)`): the first
field of a split is the text before the first separator whatever the limit,
so the head is the same for every path; the last test checks this on every
path the other tests use and on generated ones.
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path

import pytest

from phylokit_mcp.inputs import InputFileError, _as_path

USER = "~nobodyuserxyz"


def _cannot_expand(head: str, path: str, param: str) -> str:
    return (
        f"{param}: cannot expand {head!r} in {path!r}: that home directory "
        "cannot be determined on the server's host. Give an absolute path, or "
        f"one relative to the server's working directory, {os.getcwd()}."
    )


@pytest.mark.parametrize(
    "path",
    [USER, f"{USER}/x.fasta", f"{USER}/a/b/x.fasta", f"{USER}/a/", f"{USER}//x"],
)
def test_an_unknown_home_is_named_by_the_part_before_the_first_slash(
    path, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(InputFileError) as exc:
        _as_path(path, "fasta_path", "a file")
    assert type(exc.value) is InputFileError
    assert exc.value.__cause__ is None
    assert str(exc.value) == _cannot_expand(USER, path, "fasta_path")

    # Positive control: the same shape of path under the caller's own home.
    mine = "~" + path[len(USER) :]
    p, shown = _as_path(mine, "fasta_path", "a file")
    assert p == Path(str(tmp_path) + path[len(USER) :])
    assert shown == str(p)


def test_split_with_any_limit_from_one_keeps_the_same_first_field():
    """Why mutants 14 and 17 are equivalent, executed rather than stated."""
    paths = [USER, f"{USER}/x", f"{USER}/a/b/x", f"{USER}/", f"{USER}//x", "/x", ""]
    paths += ["".join(p) for p in itertools.product("~a/", repeat=5)]
    for path in paths:
        first = path.split("/", 1)[0]
        assert path.split("/")[0] == first
        assert path.split("/", 2)[0] == first
