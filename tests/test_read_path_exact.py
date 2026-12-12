"""`inputs.read_path()` with no roots configured, pinned to exact values: each
refusal's type and whole text, and how much of the file the read asks for.

8 of its 48 mutants survived the nightly mutation run (#51). Under roots the
read is `_read_inside`'s (`test_read_inside_exact.py`); the branch here, taken
when paths are unrestricted, was reached by tests that matched a fragment of
each refusal (`match="is a directory"`, `match="no such file"`), so the
refusals of the `stat` and of `_require_regular_and_small` could name the
path or the parameter as `None` (27, 28). No test gave it a name whose
`stat` is forbidden or fails for another reason, or a file whose read fails
after the `stat`, so each of those three refusals could become the bare word
`None` (24, 25, 42). And no test read a file that grows after the size
check, so the bound on the read could go (39, `read(None)`) or move a byte
(41) without any test seeing it.

Each refusal test reads a legitimate file in the same test, so a read that
refuses everything fails here too.

One survivor is equivalent. 47 (`decode("UTF-8")`): codec names are looked
up case-insensitively, so "UTF-8" is the same codec as "utf-8", and every
text and every refusal is the same.
"""

from __future__ import annotations

import contextlib
import errno
import os
from pathlib import Path

import pytest

from phylokit_mcp import inputs
from phylokit_mcp.inputs import InputFileError, read_path
from phylokit_mcp.roots import ENV, configured_roots, set_roots

from .test_read_inside_exact import _held_to_file_modes


@pytest.fixture
def here(tmp_path, monkeypatch):
    """The working directory, holding `in.fa`, with no roots configured, so
    every read below takes `read_path`'s own branch, not `_read_inside`."""
    monkeypatch.delenv(ENV, raising=False)
    set_roots(None)
    assert configured_roots() is None
    (tmp_path / "in.fa").write_text(">a\nACGT\n")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _shown(relative: str) -> str:
    """How a refusal names a relative path: with the directory it resolved
    against, so a client working elsewhere can see why it missed."""
    return (
        f"{relative} (relative paths resolve against the server's working "
        f"directory, {os.getcwd()})"
    )


def _refusal(path: str, param: str = "fasta_path") -> tuple[type, str]:
    with pytest.raises(InputFileError) as exc:
        read_path(path, param)
    return type(exc.value), str(exc.value)


def test_a_name_whose_stat_fails_is_refused_whole_with_its_reason(here):
    assert read_path("in.fa", "fasta_path") == ">a\nACGT\n"

    assert _refusal("missing.fa") == (
        InputFileError,
        f"fasta_path: no such file: {_shown('missing.fa')}.",
    )
    # A path through a regular file, as if it were a directory, is neither
    # missing nor forbidden: the refusal carries the kernel's own reason.
    with pytest.raises(NotADirectoryError) as oserr:
        os.stat("in.fa/x")
    assert _refusal("in.fa/x", "trees_path") == (
        InputFileError,
        f"trees_path: cannot stat {_shown('in.fa/x')}: {oserr.value}.",
    )
    assert _refusal(str(here / "in.fa" / "x")) == (
        InputFileError,
        (
            f"fasta_path: cannot stat {here / 'in.fa' / 'x'}: "
            f"[Errno {errno.ENOTDIR}] Not a directory: '{here / 'in.fa' / 'x'}'."
        ),
    )


def test_a_name_in_a_directory_the_server_may_not_search_is_refused_whole(here):
    """`stat` needs search permission on every directory on the way, not any
    permission on the file. Both paths are relative to the working directory,
    so the reader must be able to enter it alone: see `_held_to_file_modes`."""
    os.chmod(here, 0o755)
    os.chmod(here / "in.fa", 0o644)
    shut = here / "shut"
    shut.mkdir()
    (shut / "x.fa").write_text(">a\nACGT\n")
    os.chmod(shut, 0o600)  # listable, not searchable
    try:
        with _held_to_file_modes():
            with pytest.raises(PermissionError):
                os.stat("shut/x.fa")  # the input reaches the clause under test
            assert read_path("in.fa", "fasta_path") == ">a\nACGT\n"
            assert _refusal("shut/x.fa") == (
                InputFileError,
                f"fasta_path: permission denied: {_shown('shut/x.fa')}.",
            )
            assert _refusal("shut/x.fa", "trees_path") == (
                InputFileError,
                f"trees_path: permission denied: {_shown('shut/x.fa')}.",
            )
    finally:
        os.chmod(shut, 0o755)


def test_what_was_stat_ed_is_refused_whole_by_its_kind_or_its_size(here, monkeypatch):
    monkeypatch.setattr(inputs, "MAX_INPUT_BYTES", 1000)
    (here / "adir").mkdir()
    os.mkfifo(here / "fifo")  # no writer: refused from its stat, never opened
    at_cap = ">a\n" + "A" * 996 + "\n"
    assert len(at_cap) == 1000
    (here / "at_cap.fa").write_text(at_cap)
    (here / "over.fa").write_text(at_cap + "A")
    assert read_path("at_cap.fa", "fasta_path") == at_cap

    assert _refusal("adir") == (
        InputFileError,
        f"fasta_path: {_shown('adir')} is a directory; give the path of a file.",
    )
    assert _refusal("fifo", "trees_path") == (
        InputFileError,
        f"trees_path: {_shown('fifo')} is not a regular file; give the path of a file.",
    )
    assert _refusal("/dev/zero") == (
        InputFileError,
        "fasta_path: /dev/zero is not a regular file; give the path of a file.",
    )
    assert _refusal("over.fa", "trees_path") == (
        InputFileError,
        (
            f"trees_path: {_shown('over.fa')} is 1,001 bytes; the cap is 1,000 "
            "(the largest alignment the tools accept)."
        ),
    )


def test_a_read_that_fails_after_the_stat_is_refused_whole_with_its_reason(here):
    """/proc/self/mem is a regular file of size 0, so it passes the `stat`.
    Read from offset 0 it reads address 0, which no process maps, and read()
    fails with EIO: a regular file whose read fails on demand. /proc/self/comm
    is read whole by the same route."""
    with open("/proc/self/mem", "rb") as fh, pytest.raises(OSError) as oserr:
        fh.read(1)
    assert oserr.value.errno == errno.EIO

    comm = Path("/proc/self/comm").read_text()
    assert read_path("/proc/self/comm", "fasta_path") == comm
    assert _refusal("/proc/self/mem", "trees_path") == (
        InputFileError,
        f"trees_path: cannot read /proc/self/mem: {oserr.value}.",
    )


def test_a_file_that_grows_after_the_stat_is_read_to_one_byte_past_the_cap(
    here, monkeypatch
):
    """The size is checked on the `stat` before the read, and a file can grow
    in between. The read asks for one byte past the cap, so `read_path` can
    tell a file that grew from one exactly at the cap, and never holds more of
    a growing file than that. Either way past the cap the refusal is the same,
    so the bound is seen in what the read asks for and gets, recorded on the
    real file object the function opens."""
    monkeypatch.setattr(inputs, "MAX_INPUT_BYTES", 1000)
    at_cap = (">a\n" + "A" * 996 + "\n").encode()
    grow = here / "grow.fa"
    real_check = inputs._require_regular_and_small
    appends: list[bytes] = []

    def check_then_grow(st, shown, param):
        real_check(st, shown, param)
        while appends:
            with open(grow, "ab") as fh:
                fh.write(appends.pop())

    reads: list[tuple[tuple, int]] = []

    class Recorded:
        """A real open file, recording each read on it."""

        def __init__(self, fh):
            self._fh = fh

        def read(self, *args):
            data = self._fh.read(*args)
            reads.append((args, len(data)))
            return data

    @contextlib.contextmanager
    def recorded_open(*args, **kwargs):
        with open(*args, **kwargs) as fh:
            yield Recorded(fh)

    monkeypatch.setattr(inputs, "_require_regular_and_small", check_then_grow)
    monkeypatch.setattr(inputs, "open", recorded_open, raising=False)

    # Positive control: at the cap and not growing, the file is read whole.
    grow.write_bytes(at_cap)
    assert read_path("grow.fa", "fasta_path") == at_cap.decode()
    assert reads == [((1001,), 1000)]

    reads.clear()
    appends.append(b"A" * (1 << 20))
    assert _refusal("grow.fa") == (
        InputFileError,
        f"fasta_path: {_shown('grow.fa')} grew past 1,000 bytes while being read.",
    )
    assert grow.stat().st_size == 1000 + (1 << 20)  # it did grow, after the check
    assert reads == [((1001,), 1001)]


def test_a_file_that_is_not_utf8_is_refused_whole_at_the_first_bad_byte(here):
    (here / "latin1.fa").write_bytes(b">a\nAC\xe9GT\n")
    (here / "utf8.fa").write_bytes(">a\nACéGT\n".encode())
    assert read_path("utf8.fa", "fasta_path") == ">a\nACéGT\n"

    assert _refusal("latin1.fa", "trees_path") == (
        InputFileError,
        (
            f"trees_path: {_shown('latin1.fa')} is not UTF-8 text "
            "(invalid continuation byte at byte 5)."
        ),
    )
