"""`inputs._write_new_file_inside`: `out_path` when roots are configured.

14 of this function's 61 mutants survived the nightly mutation run (#51). The
roots tests matched a fragment of each refusal they drove, and drove none for a
missing parent, a failed create or a parent that stops being a directory. They
never read the new file's permission bits, and the suite runs under a UTF-8
locale or in UTF-8 mode, where a write with no encoding gives the same bytes.
Each test here compares a whole message, path, mode or byte string, and every
refusal sits beside a write that succeeds in the same test.

Most paths are given relative to a working directory inside the root, as a
client sharing the server's directory sends them, so every refusal carries the
working-directory note `_as_path` adds to a relative path. Two refusals need a
second process's timing: the parent directory is re-pointed right after
`_require_parent_dir` answers, the last check before it is opened.
"""

from __future__ import annotations

import ast
import codecs
import errno
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from phylokit_mcp import inputs
from phylokit_mcp.inputs import (
    InputFileError,
    PathOutsideRootsError,
    read_path,
    write_new_file,
)
from phylokit_mcp.roots import ENV, CannotLocateDescriptorError, set_roots

TEXT = ">n\nACGT\n"
# Not encodable in ASCII, the C locale's encoding; "α" not in Latin-1 either.
TEXT_U = ">Mus_musculus_Pérez\nACGT\n>Rattus_α\nACGA\n"


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """The only root, holding `sub/`, and `outside`, a sibling of it. Real
    paths, so a path that was resolved can be compared with them."""
    monkeypatch.delenv(ENV, raising=False)
    base = tmp_path.resolve()
    root, outside = base / "root", base / "outside"
    (root / "sub").mkdir(parents=True)
    outside.mkdir()
    set_roots([str(root)])
    yield root, outside
    set_roots(None)


def _rel(path: str, cwd: Path) -> str:
    """How a refusal names `path` given relative to `cwd` (see `_as_path`)."""
    return (
        f"{path} (relative paths resolve against the server's working directory, {cwd})"
    )


def _swap_after_parent_check(monkeypatch, target: Path) -> list:
    """After the check that `target` is a directory passes, run the next queued
    swap, as a second process could in the window before the directory is
    opened. Returns the queue; with nothing queued the check runs untouched."""
    real_check = inputs._require_parent_dir
    queue: list = []

    def check(p, shown, param):
        real_check(p, shown, param)
        if p.parent == target and queue:
            queue.pop(0)()

    monkeypatch.setattr(inputs, "_require_parent_dir", check)
    return queue


def test_the_new_file_holds_the_text_and_its_real_path_is_returned(dirs, monkeypatch):
    root, _ = dirs
    monkeypatch.chdir(root)
    (root / "alias").symlink_to(root / "sub", target_is_directory=True)

    assert write_new_file("a.fa", TEXT, "out_path") == str(root / "a.fa")
    assert (root / "a.fa").read_bytes() == TEXT.encode()
    # Named through a symlinked directory inside the root, the path returned is
    # where the file is, read from the descriptor it was created under.
    written = write_new_file("alias/b.fa", TEXT, "out_path")
    assert written == str(root / "sub" / "b.fa")
    assert (root / "sub" / "b.fa").read_bytes() == TEXT.encode()
    assert sorted(p.name for p in root.iterdir()) == ["a.fa", "alias", "sub"]


@pytest.mark.parametrize(
    ("umask", "mode"), [(0o000, 0o666), (0o022, 0o644), (0o077, 0o600)]
)
def test_the_new_file_is_0o666_less_the_umask_as_open_x_makes_it(dirs, umask, mode):
    """The unconfined branch creates with `open(path, "x")`: 0o666 less the
    umask. Under roots the same 0o666 goes to `os.open`; with no mode argument
    it would be 0o777, and an executable alignment."""
    root, _ = dirs
    old = os.umask(umask)
    try:
        written = write_new_file(str(root / "a.fa"), TEXT, "out_path")
    finally:
        os.umask(old)
    assert written == str(root / "a.fa")
    st = os.stat(written)
    assert stat.S_ISREG(st.st_mode)
    assert stat.S_IMODE(st.st_mode) == mode


# Run in a child started under the C locale with UTF-8 mode off, where open()
# given no encoding writes ASCII. It prints that encoding, the module it
# imported and the path the write returned; paths travel as bytes literals, so
# the child's ASCII file-system encoding cannot change them.
_CHILD = """\
import os
from phylokit_mcp import inputs
with open(os.devnull, "w") as fh:
    print(fh.encoding)
print(ascii(os.fsencode(inputs.__file__)))
written = inputs.write_new_file(os.fsdecode({path!r}), {text!a}, "out_path")
print(ascii(os.fsencode(written)))
"""


def test_the_file_is_utf8_even_where_the_locale_is_not(dirs):
    """`read_path` decodes UTF-8, so `out_path` must write UTF-8 for
    `infer_tree(fasta_path=...)` to read the file back, whatever locale the
    server was started under. This process writes UTF-8 by default whenever it
    runs under a UTF-8 locale or in UTF-8 mode (which a C locale at startup
    turns on), so the second write runs in a real process whose locale
    encoding is not UTF-8.

    The child imports the package this test imported (PYTHONPATH), and
    inherits the environment, so under mutmut it runs the same mutant. It also
    inherits the working directory, which this test does not change: mutmut's
    hook in the child reads its configuration from there."""
    root, _ = dirs
    here = root / "here.fa"
    assert write_new_file(str(here), TEXT_U, "out_path") == str(here)
    assert here.read_bytes() == TEXT_U.encode("utf-8")
    assert read_path(str(here), "fasta_path") == TEXT_U

    there = root / "sub" / "there.fa"
    package_dir = str(Path(inputs.__file__).parent.parent)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LANG", "LC_", "PYTHONUTF8", "PYTHONIOENCODING"))
    }
    env.update(
        LC_ALL="C",
        PYTHONCOERCECLOCALE="0",
        PYTHONPATH=os.pathsep.join(filter(None, [package_dir, env.get("PYTHONPATH")])),
    )
    env[ENV] = str(root)
    script = _CHILD.format(path=os.fsencode(there), text=TEXT_U)
    child = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        errors="backslashreplace",
        timeout=120,  # a guard against a hang, not a budget
        check=False,
    )
    assert child.returncode == 0, child.stderr
    encoding, module, written = child.stdout.splitlines()
    assert codecs.lookup(encoding).name != "utf-8", encoding  # the locale differs
    assert ast.literal_eval(module) == os.fsencode(inputs.__file__)
    assert ast.literal_eval(written) == os.fsencode(there)
    assert there.read_bytes() == TEXT_U.encode("utf-8")
    assert read_path(str(there), "fasta_path") == TEXT_U


def test_a_name_outside_the_roots_is_refused_whole_and_nothing_is_created(
    dirs, monkeypatch
):
    root, outside = dirs
    monkeypatch.chdir(root)
    assert write_new_file("sub/ok.fa", TEXT, "out_path") == str(root / "sub" / "ok.fa")

    for given, shown in (
        (str(outside / "new.fa"), str(outside / "new.fa")),
        ("../outside/new.fa", _rel("../outside/new.fa", root)),
    ):
        with pytest.raises(PathOutsideRootsError) as exc:
            write_new_file(given, TEXT, "out_path")
        assert str(exc.value) == (
            f"out_path: {shown} resolves to {outside / 'new.fa'}, which is "
            f"outside the configured roots {[str(root)]}. This server only "
            f"opens files under those directories ({ENV} / --root)."
        )
    assert list(outside.iterdir()) == []


def test_a_missing_parent_directory_is_refused_whole_and_not_created(dirs, monkeypatch):
    root, _ = dirs
    monkeypatch.chdir(root)
    with pytest.raises(InputFileError) as exc:
        write_new_file("nope/a.fa", TEXT, "out_path")
    assert type(exc.value) is InputFileError
    assert str(exc.value) == (
        f"out_path: no such directory: nope for {_rel('nope/a.fa', root)}."
    )
    assert not (root / "nope").exists()

    assert write_new_file("sub/a.fa", TEXT, "out_path") == str(root / "sub" / "a.fa")


def test_an_existing_name_is_refused_whole_and_left_as_it_was(dirs, monkeypatch):
    """A symlink at the name counts as existing even when it dangles: O_EXCL
    does not follow it, so the file it names is not created either."""
    root, _ = dirs
    monkeypatch.chdir(root)
    assert write_new_file("sub/a.fa", TEXT, "out_path") == str(root / "sub" / "a.fa")
    (root / "sub" / "link.fa").symlink_to(root / "sub" / "target.fa")

    for name in ("sub/a.fa", "sub/link.fa"):
        with pytest.raises(InputFileError) as exc:
            write_new_file(name, ">other\nCCCC\n", "out_path")
        assert type(exc.value) is InputFileError
        assert str(exc.value) == (
            f"out_path: {_rel(name, root)} already exists; give a new path "
            "(it is never overwritten)."
        )
    assert (root / "sub" / "a.fa").read_bytes() == TEXT.encode()
    assert sorted(p.name for p in (root / "sub").iterdir()) == ["a.fa", "link.fa"]


def test_a_name_too_long_for_the_file_system_is_refused_whole(dirs, monkeypatch):
    """The create itself fails, after every check has passed: the refusal is
    the one for an OSError at the create, with the system's own words."""
    root, _ = dirs
    monkeypatch.chdir(root)
    name_max = os.pathconf(root, "PC_NAME_MAX")
    longest, too_long = "a" * name_max, "a" * (name_max + 1)

    assert write_new_file(longest, TEXT, "out_path") == str(root / longest)
    with pytest.raises(InputFileError) as exc:
        write_new_file(too_long, TEXT, "out_path")
    assert type(exc.value) is InputFileError
    assert str(exc.value) == (
        f"out_path: cannot write {_rel(too_long, root)}: "
        f"[Errno {errno.ENAMETOOLONG}] {os.strerror(errno.ENAMETOOLONG)}: "
        f"{too_long!r}."
    )
    assert sorted(p.name for p in root.iterdir()) == [longest, "sub"]


def test_a_parent_swapped_for_a_file_after_the_check_fails_at_its_own_open(
    dirs, monkeypatch
):
    """The directory is opened with O_DIRECTORY, so a parent that stops being
    a directory after its check fails at that open and is named in the
    refusal. Without the flag a regular file would be opened and the create
    under it fail instead, and a FIFO would block the server in open()."""
    root, _ = dirs
    monkeypatch.chdir(root)
    swaps = _swap_after_parent_check(monkeypatch, Path("sub"))
    assert write_new_file("sub/a.fa", TEXT, "out_path") == str(root / "sub" / "a.fa")

    def parent_becomes_a_file():
        (root / "sub").rename(root / "moved")
        (root / "sub").write_text("not a directory\n")

    swaps.append(parent_becomes_a_file)
    with pytest.raises(InputFileError) as exc:
        write_new_file("sub/b.fa", TEXT, "out_path")
    assert swaps == []
    assert type(exc.value) is InputFileError
    assert str(exc.value) == (
        f"out_path: cannot write {_rel('sub/b.fa', root)}: "
        f"[Errno {errno.ENOTDIR}] {os.strerror(errno.ENOTDIR)}: 'sub'."
    )
    assert (root / "sub").read_text() == "not a directory\n"
    assert sorted(p.name for p in (root / "moved").iterdir()) == ["a.fa"]


def test_a_parent_swapped_to_lead_outside_after_the_check_is_refused_whole(
    dirs, monkeypatch
):
    root, outside = dirs
    monkeypatch.chdir(root)
    swaps = _swap_after_parent_check(monkeypatch, Path("sub"))
    assert write_new_file("sub/a.fa", TEXT, "out_path") == str(root / "sub" / "a.fa")

    def parent_leads_outside():
        (root / "sub").rename(root / "moved")
        (root / "sub").symlink_to(outside, target_is_directory=True)

    swaps.append(parent_leads_outside)
    with pytest.raises(PathOutsideRootsError) as exc:
        write_new_file("sub/b.fa", TEXT, "out_path")
    assert swaps == []
    assert str(exc.value) == (
        f"out_path: {_rel('sub/b.fa', root)} was opened as {outside}, which is "
        f"outside the configured roots {[str(root)]}: the path changed between "
        "the check and the open. Nothing was written."
    )
    assert list(outside.iterdir()) == []


def test_a_directory_that_cannot_be_located_is_refused_by_argument_name(
    dirs, monkeypatch
):
    root, _ = dirs
    monkeypatch.chdir(root)
    assert write_new_file("sub/a.fa", TEXT, "out_path") == str(root / "sub" / "a.fa")

    def cannot(fd):
        raise CannotLocateDescriptorError("this platform cannot say where it is")

    monkeypatch.setattr(inputs, "fd_path", cannot)
    with pytest.raises(InputFileError) as exc:
        write_new_file("sub/b.fa", TEXT, "out_path")
    assert type(exc.value) is InputFileError
    assert str(exc.value) == "out_path: this platform cannot say where it is"
    assert sorted(p.name for p in (root / "sub").iterdir()) == ["a.fa"]
