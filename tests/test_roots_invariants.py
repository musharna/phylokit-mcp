"""`roots.py`'s invariants, table-driven (hypothesis is not a dev dependency).

The roots policy is two checks that must agree on every legitimate path and
a set of roots that must not move once resolved:

1. `inside` is a component-prefix test: a path is inside a root when it IS the
   root or every component of the root starts it. The root `/` contains
   everything, and a namesake (`/srv/ab` beside `/srv/a`) is not a child.
2. The name check sees every spelling of one file the same way: `.`, `..`,
   doubled slashes and symlinked directories, once `realpath` has run.
3. The name check and the descriptor check agree on every name the kernel
   accepts, files and directories, under /proc and under F_GETPATH. If they
   disagree on a path nobody moved, the binding check refuses it as "the path
   changed between the check and the open" -- a false refusal of a legal file.
4. Roots given to `set_roots` are resolved when they are set: re-pointing a
   symlink that named a root afterwards does not move the policy.

Each test pairs the accepted cases with the refused ones, so a policy that
refuses everything fails it as surely as one that accepts everything.
"""

from __future__ import annotations

import os
import sys
import unicodedata

import pytest

from phylokit_mcp import roots
from phylokit_mcp.roots import ENV, configured_roots, fd_path, inside, set_roots

from .test_fd_path import _hide_proc, _macos_fcntl


def _prefix_model(real: str, roots_: list[str]) -> bool:
    """The rule `inside` implements, spelled out on path components."""
    parts = [c for c in real.split("/") if c]
    return any(
        parts[: len(r)] == r for r in ([c for c in x.split("/") if c] for x in roots_)
    )


# (real path, roots, expected). Paths here are what `realpath` and the kernel
# return: absolute, no `.` or `..`, no trailing or doubled slash.
INSIDE_TABLE = [
    ("/srv/a", ["/srv/a"], True),  # the root itself
    ("/srv/a/x.fa", ["/srv/a"], True),
    ("/srv/a/b/c/d/x.fa", ["/srv/a"], True),
    ("/srv/ab/x.fa", ["/srv/a"], False),  # namesake sibling
    ("/srv/a b/x.fa", ["/srv/a"], False),  # namesake with a space
    ("/srv", ["/srv/a"], False),  # the root's parent
    ("/", ["/srv/a"], False),
    ("/srv/b/x.fa", ["/srv/a", "/srv/b"], True),  # a later root
    ("/srv/c/x.fa", ["/srv/a", "/srv/b"], False),
    ("/srv/a/x.fa", ["/srv/a", "/srv/a"], True),  # a duplicated root
    ("/srv/a/x.fa", ["/srv/a/x.fa"], True),  # a root that is a file
    ("/srv/a/x.fa.bak", ["/srv/a/x.fa"], False),
    ("/x.fa", ["/"], True),  # `--root /`: everything
    ("/", ["/"], True),
    ("/srv/a/deep/x.fa", ["/"], True),
    ("/données/é.fa", ["/données"], True),  # non-ASCII
    ("/donnees/e.fa", ["/données"], False),
    ("/日本/x.fa", ["/日本"], True),
    ("/srv/a\udcff/x.fa", ["/srv/a\udcff"], True),  # undecodable byte
    ("/srv/a/x.fa", [], False),  # an empty allow-list allows nothing
    ("pipe:[1234]", ["/srv/a"], False),  # what /proc reports for a pipe
    ("anon_inode:[eventfd]", ["/"], False),
]


@pytest.mark.parametrize(("real", "roots_", "expected"), INSIDE_TABLE)
def test_inside_is_a_component_prefix_test(real, roots_, expected):
    assert inside(real, roots_) is expected
    if real.startswith("/"):
        assert _prefix_model(real, roots_) is expected  # the table agrees with the rule


def test_inside_is_order_independent_and_monotone_in_the_roots():
    """Adding a root never takes a path out; reordering changes nothing."""
    paths = [p for p, _, _ in INSIDE_TABLE]
    pool = ["/srv/a", "/srv/b", "/données", "/", "/srv/a/x.fa"]
    for real in paths:
        for i in range(len(pool)):
            some, more = pool[:i], pool[: i + 1]
            verdict = inside(real, some)
            assert verdict <= inside(real, more), (real, some)
            assert verdict is inside(real, some[::-1]), (real, some)


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """root/{in.fa, sub/, alias->sub, out->../outside}, outside/secret.fa."""
    monkeypatch.delenv(ENV, raising=False)
    base = tmp_path.resolve()
    root, outside = base / "root", base / "outside"
    (root / "sub").mkdir(parents=True)
    outside.mkdir()
    (root / "in.fa").write_text(">a\nA\n")
    (root / "sub" / "s.fa").write_text(">a\nA\n")
    (outside / "secret.fa").write_text(">s\nT\n")
    (root / "alias").symlink_to(root / "sub", target_is_directory=True)
    (root / "out").symlink_to(outside, target_is_directory=True)
    yield base, root, outside
    set_roots(None)


def test_every_spelling_of_a_path_gets_the_verdict_of_its_real_path(tree, monkeypatch):
    base, root, outside = tree
    r = str(root)
    accepted = [
        f"{r}/in.fa",
        f"{r}/./in.fa",
        f"{r}//in.fa",
        f"/{r}/in.fa",  # a leading `//`
        f"{r}/sub/../in.fa",
        f"{r}/alias/s.fa",  # a symlinked directory that stays inside
        f"{r}/alias/../in.fa",  # `..` after a link is taken from its target
        f"{r}/out/../root/in.fa",  # out through a link, back in by name
        f"{base}/outside/../root/in.fa",
        f"{r}/sub",
        r,
    ]
    refused = [
        f"{base}/outside/secret.fa",
        f"{r}/../outside/secret.fa",
        f"{r}/out/secret.fa",  # a symlinked directory leading out
        f"{r}/out",
        f"{r}/out/.",
        f"{r}/..",
        f"{base}/root2/in.fa",  # a namesake that does not exist
    ]
    for p in accepted:
        assert inside(os.path.realpath(p), [r]) is True, p
    for p in refused:
        assert inside(os.path.realpath(p), [r]) is False, p

    # Relative spellings, from inside and from outside.
    monkeypatch.chdir(root / "sub")
    assert inside(os.path.realpath("../in.fa"), [r]) is True
    assert inside(os.path.realpath("../../outside/secret.fa"), [r]) is False
    monkeypatch.chdir(outside)
    assert inside(os.path.realpath("secret.fa"), [r]) is False
    assert inside(os.path.realpath("../root/in.fa"), [r]) is True


# Names a Linux file system accepts that a path routine could mangle: spaces
# at either end, a newline, combining characters (NFD), a byte that is not
# UTF-8, a name that LOOKS like /proc's marker for a deleted file, a leading
# dash, a backslash, and a component at the 255-byte limit.
ODD_NAMES = [
    "plain.fa",
    "with space.fa",
    " lead.fa",
    "trail.fa ",
    "new\nline.fa",
    "tab\t.fa",
    unicodedata.normalize("NFC", "é.fa"),
    unicodedata.normalize("NFD", "é-nfd.fa"),
    "日本語.fa",
    "\udcff-not-utf8.fa",
    "x.fa (deleted)",
    "-dash.fa",
    "back\\slash.fa",
    "..dots.fa",
    "a" * 255,
]


@pytest.fixture
def odd(tmp_path):
    """One file and one directory per odd name, in a directory that is odd too."""
    base = tmp_path.resolve() / "dir é \udcfe"
    base.mkdir()
    made = []
    for i, name in enumerate(ODD_NAMES):
        f = base / name
        f.write_text(">a\nA\n")
        d = base / f"d{i}-{name[:200]}"
        d.mkdir()
        made += [f, d]
    return base, made


def _open(p):
    flags = os.O_RDONLY | (os.O_DIRECTORY if p.is_dir() else 0)
    return os.open(p, flags)


def _assert_checks_agree(base, made):
    for p in made:
        fd = _open(p)
        try:
            located = fd_path(fd)
        finally:
            os.close(fd)
        assert located == os.path.realpath(p), repr(p)
        assert inside(located, [str(base)]) is True, repr(p)
        # Inside a sibling root that shares no component, never.
        assert inside(located, [f"{base}x"]) is False, repr(p)


def test_name_and_descriptor_checks_agree_on_odd_names_under_proc(odd):
    base, made = odd
    _assert_checks_agree(base, made)


def test_name_and_descriptor_checks_agree_on_odd_names_under_f_getpath(
    odd, monkeypatch
):
    """The macOS branch: the path comes back as NUL-padded bytes."""
    base, made = odd
    _hide_proc(monkeypatch)
    calls: list = []
    monkeypatch.setitem(sys.modules, "fcntl", _macos_fcntl(calls))
    _assert_checks_agree(base, made)
    assert len(calls) == len(made)


def test_roots_given_to_set_roots_are_resolved_once_when_set(tree, monkeypatch):
    """`--root` through a symlink is the directory the link named WHEN SET.
    Re-pointing the link afterwards must not move the policy; the same holds
    for a relative root and a later change of working directory (piqtree
    chdirs into a temporary directory for every engine call)."""
    base, root, outside = tree
    link = base / "link"
    link.symlink_to(root, target_is_directory=True)
    monkeypatch.chdir(base)
    set_roots([str(link), "outside/../root/sub"])
    assert configured_roots() == [str(root), str(root / "sub")]

    link.unlink()
    link.symlink_to(outside, target_is_directory=True)
    monkeypatch.chdir(outside)
    assert configured_roots() == [str(root), str(root / "sub")]
    assert inside(os.path.realpath(root / "in.fa"), configured_roots()) is True
    assert inside(os.path.realpath(outside / "secret.fa"), configured_roots()) is False

    # A new call to set_roots is a new resolution: now the link leads out.
    set_roots([str(link)])
    assert configured_roots() == [str(outside)]
    # And the copy handed out cannot change the policy.
    got = configured_roots()
    got.append("/")
    assert roots.configured_roots() == [str(outside)]
