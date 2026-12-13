"""`inputs.write_new_file` with no roots configured, pinned to exact values:
the bytes written, the path returned, and each refusal's whole text.

4 of its 37 mutants survived the mutation run (#51). Under roots the write is
`_write_new_file_inside`'s (`test_write_new_file_inside.py`); this branch is
taken when paths are unrestricted. No test wrote from a process whose locale
encoding is not UTF-8, so dropping `encoding="utf-8"` (26, 29) passed: the
suite runs under a UTF-8 locale or in UTF-8 mode, where the default is UTF-8
too. And no test made the create fail with anything but "already exists", so
that refusal could be the bare word `None` (36).

One survivor is equivalent. 33 (`encoding="UTF-8"`): codec names are looked
up case-insensitively, so it is the same codec and every byte is the same.

Each refusal sits beside a write that succeeds in the same test.
"""

from __future__ import annotations

import ast
import codecs
import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from phylokit_mcp import inputs
from phylokit_mcp.inputs import InputFileError, read_path, write_new_file
from phylokit_mcp.roots import ENV, configured_roots, set_roots

from .test_write_new_file_inside import _CHILD, TEXT, TEXT_U

# The directory pytest was started in, before any test changes it. Under
# mutmut it holds the configuration that mutmut's hook in a child process
# reads, so a child started anywhere else fails before it runs the mutant.
_STARTED_IN = os.getcwd()


@pytest.fixture
def here(tmp_path, monkeypatch):
    """A real working directory, with no roots configured."""
    monkeypatch.delenv(ENV, raising=False)
    set_roots(None)
    assert configured_roots() is None
    base = tmp_path.resolve()
    monkeypatch.chdir(base)
    return base


def test_the_file_is_utf8_even_where_the_locale_is_not(here):
    """As `_write_new_file_inside`'s test of the same name, on this branch:
    the child is started with no roots. It imports the package this test
    imported and inherits the environment, so under mutmut it runs the same
    mutant. It is started in the directory pytest was started in, not in
    this test's working directory: mutmut's hook in the child reads its
    configuration from there."""
    first = here / "here.fa"
    assert write_new_file(str(first), TEXT_U, "out_path") == str(first)
    assert first.read_bytes() == TEXT_U.encode("utf-8")
    assert read_path(str(first), "fasta_path") == TEXT_U

    there = here / "there.fa"
    package_dir = str(Path(inputs.__file__).parent.parent)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LANG", "LC_", "PYTHONUTF8", "PYTHONIOENCODING"))
        and k != ENV
    }
    env.update(
        LC_ALL="C",
        PYTHONCOERCECLOCALE="0",
        PYTHONPATH=os.pathsep.join(filter(None, [package_dir, env.get("PYTHONPATH")])),
    )
    script = _CHILD.format(path=os.fsencode(there), text=TEXT_U)
    child = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", script],
        env=env,
        cwd=_STARTED_IN,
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


def test_a_create_that_fails_is_refused_with_the_kernels_reason(here):
    assert write_new_file("ok.fa", TEXT, "out_path") == str(here / "ok.fa")
    assert (here / "ok.fa").read_text() == TEXT

    # A name longer than the file system allows: the parent exists, the name
    # is new, and the create fails with neither "exists" nor a missing parent.
    too_long = str(here / ("x" * 300))
    with pytest.raises(OSError) as oserr:
        open(too_long, "x").close()
    assert oserr.value.errno == errno.ENAMETOOLONG
    with pytest.raises(InputFileError) as exc:
        write_new_file(too_long, TEXT, "out_path")
    assert type(exc.value) is InputFileError
    assert exc.value.__cause__ is None
    assert str(exc.value) == f"out_path: cannot write {too_long}: {oserr.value}."
    assert sorted(p.name for p in here.iterdir()) == ["ok.fa"]


def test_an_existing_file_or_a_missing_directory_is_refused_whole(here):
    where = f" (relative paths resolve against the server's working directory, {here})"
    assert write_new_file("new.fa", TEXT, "out_path") == str(here / "new.fa")

    with pytest.raises(InputFileError) as exc:
        write_new_file("new.fa", ">other\nA\n", "out_path")
    assert str(exc.value) == (
        f"out_path: new.fa{where} already exists; give a new path (it is never "
        "overwritten)."
    )
    assert (here / "new.fa").read_text() == TEXT

    with pytest.raises(InputFileError) as exc:
        write_new_file("nodir/new.fa", TEXT, "out_path")
    assert str(exc.value) == (
        f"out_path: no such directory: nodir for nodir/new.fa{where}."
    )
    assert sorted(p.name for p in here.iterdir()) == ["new.fa"]


def test_an_empty_or_nul_path_is_refused_as_the_path_of_a_new_file(here):
    assert write_new_file("a.fa", TEXT, "out_path") == str(here / "a.fa")
    with pytest.raises(InputFileError) as exc:
        write_new_file(" ", TEXT, "out_path")
    assert str(exc.value) == "out_path is empty; give the path of a new file."
    with pytest.raises(InputFileError) as exc:
        write_new_file("b\x00.fa", TEXT, "out_path")
    assert str(exc.value) == (
        "out_path contains a NUL byte, which no file name can; give the path of "
        "a new file."
    )
    assert sorted(p.name for p in here.iterdir()) == ["a.fa"]


def test_the_path_returned_is_where_the_file_is(here):
    (here / "real").mkdir()
    (here / "alias").symlink_to(here / "real", target_is_directory=True)
    assert write_new_file("alias/a.fa", TEXT, "out_path") == str(here / "real" / "a.fa")
    assert (here / "real" / "a.fa").read_text() == TEXT
