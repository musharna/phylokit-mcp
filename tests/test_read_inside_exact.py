"""`inputs._read_inside()`, the read made under configured roots, pinned to
exact values: each refusal's type and whole text, and the exact bytes read.

17 of its 61 mutants survived the nightly mutation run (#51). Its tests
matched a fragment of each refusal (`match=OUTSIDE`, `match="Nothing was
read"`, `match="is a directory"`), so a refusal naming the path or the
parameter as `None`, or with its last sentence wrapped in other text, still
passed. No test opened a file the server may not read, a path through a
regular file, or a file whose read fails, so each of those three refusals
could become the bare word `None`. And every file read was smaller than one
read (1 MiB), so no input decided how the pieces of a larger file are joined,
or where the read stops for a file that grows after the size check: such a
file could be accepted cut at the cap, or read to its end.

Each refusal test reads a legitimate file in the same test, so a read that
refuses everything fails here too.

Three survivors are equivalent. 42 (`left >= 0`): `left` never drops below 0,
and at 0 the extra read asks for 0 bytes and gets b"", which ends the loop
as before. 53 and 54 (reads of 2 MiB): the same bytes arrive in fewer reads.
Mutant 14 (`O_RDONLY & _O_NONBLOCK`, which is plain O_RDONLY) was not a
survivor but a timeout: it opens a FIFO that has no writer without
O_NONBLOCK, so the FIFO tests blocked in `open` until mutmut's deadline.
`test_a_fifo_is_opened_without_blocking_and_a_file_with_the_same_flags`
fails at once on it, naming the open. Under mutmut it is still recorded as a
timeout: the older FIFO tests here, in test_roots.py and in
test_file_inputs.py block before this one runs. Either way it is detected.
"""

from __future__ import annotations

import contextlib
import errno
import os
import pwd
import stat
from pathlib import Path

import pytest

from phylokit_mcp import inputs
from phylokit_mcp.inputs import InputFileError, PathOutsideRootsError, read_path
from phylokit_mcp.roots import ENV, set_roots

READ = 1 << 20  # what `_read_inside` asks the kernel for in one read


@pytest.fixture
def root(tmp_path, monkeypatch):
    """The configured root, holding `in.fa`, and the working directory, so a
    relative path resolves inside it. Its sibling `outside` holds `secret.fa`."""
    monkeypatch.delenv(ENV, raising=False)
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "in.fa").write_text(">a\nACGT\n")
    (outside / "secret.fa").write_text(">s\nTTTT\n")
    monkeypatch.chdir(root)
    set_roots([str(root)])
    yield root
    set_roots(None)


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


def _numbered(n: int) -> str:
    """`n` bytes of numbered lines, so a lost, repeated or reordered piece, or
    anything put between two pieces, changes the text."""
    assert n % 8 == 0
    return "".join(f"{i:07d}\n" for i in range(n // 8))


def test_a_name_outside_the_roots_is_refused_whole_by_the_name_given(root):
    secret = root.parent / "outside" / "secret.fa"
    (root / "link.fa").symlink_to(secret)
    tail = (
        f", which is outside the configured roots {[str(root)]}. This server "
        "only opens files under those directories (PHYLOKIT_ROOTS / --root)."
    )
    assert read_path("in.fa", "fasta_path") == ">a\nACGT\n"

    assert _refusal(str(secret)) == (
        PathOutsideRootsError,
        f"fasta_path: {secret} resolves to {secret}{tail}",
    )
    assert _refusal("../outside/secret.fa", "trees_path") == (
        PathOutsideRootsError,
        f"trees_path: {_shown('../outside/secret.fa')} resolves to {secret}{tail}",
    )
    assert _refusal("link.fa") == (
        PathOutsideRootsError,
        f"fasta_path: {_shown('link.fa')} resolves to {secret}{tail}",
    )


def test_a_name_re_pointed_after_its_check_is_refused_whole_at_the_descriptor(
    root, monkeypatch
):
    """The name check and the open are two system calls, and here the name is
    re-pointed outside between them, as another process could. The refusal
    names the path as given and where the descriptor really is, and says
    nothing of what is there: an outside directory is refused for being
    outside, not for being a directory."""
    outside = root.parent / "outside"
    moving = root / "moving.fa"
    moving.write_text(">m\nACGT\n")
    real_check = inputs._require_name_inside
    swaps: list = []

    def check_then_swap(p, shown, param, roots):
        real_check(p, shown, param, roots)
        while swaps:
            swaps.pop()()

    monkeypatch.setattr(inputs, "_require_name_inside", check_then_swap)
    # Positive control: through the same patched check, nothing swapped.
    assert read_path("moving.fa", "trees_path") == ">m\nACGT\n"

    for target in (outside / "secret.fa", outside):

        def repoint(target=target):
            moving.unlink()
            moving.symlink_to(target)

        swaps.append(repoint)
        assert _refusal("moving.fa", "trees_path") == (
            PathOutsideRootsError,
            (
                f"trees_path: {_shown('moving.fa')} was opened as {target}, which "
                f"is outside the configured roots {[str(root)]}: the path changed "
                "between the check and the open. Nothing was read."
            ),
        )
        moving.unlink()
        moving.write_text(">m\nACGT\n")  # inside again for the next name check


def test_what_was_opened_is_refused_whole_by_its_kind_or_its_size(root, monkeypatch):
    monkeypatch.setattr(inputs, "MAX_INPUT_BYTES", 1000)
    (root / "adir").mkdir()
    os.mkfifo(root / "fifo")  # no writer: opened without blocking, then refused
    at_cap = ">a\n" + "A" * 996 + "\n"
    assert len(at_cap) == 1000
    (root / "at_cap.fa").write_text(at_cap)
    (root / "over.fa").write_text(at_cap + "A")
    assert read_path("at_cap.fa", "fasta_path") == at_cap

    assert _refusal("adir") == (
        InputFileError,
        f"fasta_path: {_shown('adir')} is a directory; give the path of a file.",
    )
    assert _refusal("fifo", "trees_path") == (
        InputFileError,
        f"trees_path: {_shown('fifo')} is not a regular file; give the path of a file.",
    )
    assert _refusal("over.fa") == (
        InputFileError,
        (
            f"fasta_path: {_shown('over.fa')} is 1,001 bytes; the cap is 1,000 "
            "(the largest alignment the tools accept)."
        ),
    )


class _OpenWouldBlockError(Exception):
    """Raised in place of an open that would wait for a FIFO's writer. Not an
    OSError, so `_read_inside` cannot turn it into a refusal."""


def test_a_fifo_is_opened_without_blocking_and_a_file_with_the_same_flags(
    root, monkeypatch
):
    """Opened for reading without O_NONBLOCK, a FIFO with no writer blocks in
    `open` forever, and the server is synchronous. `inputs` is given an `os`
    whose `open` fails at once instead of blocking; every other open goes to
    the real `os.open`, and the flags each open is given are recorded."""
    os.mkfifo(root / "fifo")
    opened: list[tuple[str, int]] = []
    real_open = os.open

    def open_(path, flags, *args, **kwargs):
        opened.append((os.fspath(path), flags))
        is_fifo = os.path.exists(path) and stat.S_ISFIFO(os.stat(path).st_mode)
        if is_fifo and not flags & os.O_NONBLOCK:
            raise _OpenWouldBlockError(path)
        return real_open(path, flags, *args, **kwargs)

    class _Os:
        open = staticmethod(open_)

        def __getattr__(self, name):
            return getattr(os, name)

    monkeypatch.setattr(inputs, "os", _Os())

    flags = os.O_RDONLY | os.O_NONBLOCK
    assert read_path("in.fa", "fasta_path") == ">a\nACGT\n"
    assert _refusal("fifo") == (
        InputFileError,
        f"fasta_path: {_shown('fifo')} is not a regular file; give the path of a file.",
    )
    assert opened == [("in.fa", flags), ("fifo", flags)]


def test_an_open_that_fails_is_refused_whole_with_its_reason(root):
    assert read_path("in.fa", "fasta_path") == ">a\nACGT\n"

    assert _refusal("missing.fa") == (
        InputFileError,
        f"fasta_path: no such file: {_shown('missing.fa')}.",
    )
    # A path through a regular file, as if it were a directory, is neither
    # missing nor forbidden: the refusal carries the kernel's own reason.
    with pytest.raises(NotADirectoryError) as oserr:
        os.open(Path("in.fa/x"), os.O_RDONLY)
    assert _refusal("in.fa/x", "trees_path") == (
        InputFileError,
        f"trees_path: cannot read {_shown('in.fa/x')}: {oserr.value}.",
    )


@contextlib.contextmanager
def _held_to_file_modes():
    """Root reads a file whatever its mode (CAP_DAC_OVERRIDE), so as root the
    block runs with the effective uid and gid of `nobody`. Any other user,
    CI's included, is held to the modes already."""
    if os.geteuid() != 0:
        yield
        return
    nobody = pwd.getpwnam("nobody")
    egid = os.getegid()
    os.setegid(nobody.pw_gid)
    os.seteuid(nobody.pw_uid)
    try:
        yield
    finally:
        os.seteuid(0)
        os.setegid(egid)


def test_a_file_the_server_may_not_read_is_refused_whole_as_permission_denied(root):
    """Both paths are relative to the working directory, the root, so the
    reader must be able to enter the root alone. pytest's directories above
    it admit only their owner, which as root is not `nobody`."""
    os.chmod(root, 0o755)
    os.chmod(root / "in.fa", 0o644)
    (root / "locked.fa").write_text(">a\nACGT\n")
    os.chmod(root / "locked.fa", 0o000)
    with _held_to_file_modes():
        assert read_path("in.fa", "fasta_path") == ">a\nACGT\n"
        assert _refusal("locked.fa") == (
            InputFileError,
            f"fasta_path: permission denied: {_shown('locked.fa')}.",
        )


def test_a_read_that_fails_after_the_open_is_refused_whole_with_its_reason(
    monkeypatch,
):
    """/proc/self/mem is a regular file of size 0, so it passes every check
    made before the read. Read from offset 0 it reads address 0, which no
    process maps, and read() fails with EIO: a regular file whose read fails
    on demand. /proc/self/comm, beside it in the same root, reads."""
    monkeypatch.delenv(ENV, raising=False)
    fd = os.open("/proc/self/mem", os.O_RDONLY)
    try:
        with pytest.raises(OSError) as oserr:
            os.read(fd, 1)
    finally:
        os.close(fd)
    assert oserr.value.errno == errno.EIO

    set_roots(["/proc/self"])
    try:
        comm = Path("/proc/self/comm").read_text()
        assert read_path("/proc/self/comm", "fasta_path") == comm
        assert _refusal("/proc/self/mem", "trees_path") == (
            InputFileError,
            f"trees_path: cannot read /proc/self/mem: {oserr.value}.",
        )
    finally:
        set_roots(None)


def test_a_file_larger_than_one_read_is_returned_whole_and_in_order(root):
    text = _numbered(READ + 8)
    (root / "big.fa").write_text(text)
    assert read_path("big.fa", "fasta_path") == text


def test_a_file_that_grows_after_the_size_check_is_read_to_one_byte_past_the_cap(
    root, monkeypatch
):
    """The size is checked on the descriptor before the read, and a file can
    grow in between. The read stops one byte past the cap, so `read_path` can
    tell a file that grew from one exactly at the cap. With the cap at one
    read's worth, that last byte takes a read of its own."""
    monkeypatch.setattr(inputs, "MAX_INPUT_BYTES", READ)
    numbered = _numbered(READ + 8).encode()
    at_cap, tail = numbered[:READ], numbered[READ:]
    grow = root / "grow.fa"
    real_check = inputs._require_regular_and_small
    appends: list = []

    def check_then_grow(st, shown, param):
        real_check(st, shown, param)
        while appends:
            with open(grow, "ab") as fh:
                fh.write(appends.pop())

    monkeypatch.setattr(inputs, "_require_regular_and_small", check_then_grow)
    # Positive control: at the cap and not growing, the file is read whole.
    grow.write_bytes(at_cap)
    assert read_path("grow.fa", "fasta_path") == at_cap.decode()

    appends.append(tail)
    got = inputs._read_inside(Path("grow.fa"), "grow.fa", "fasta_path", [str(root)])
    assert grow.stat().st_size == READ + 8  # it did grow, after the check
    assert got == numbered[: READ + 1]

    grow.write_bytes(at_cap)
    appends.append(tail)
    assert _refusal("grow.fa") == (
        InputFileError,
        f"fasta_path: {_shown('grow.fa')} grew past 1,048,576 bytes while being read.",
    )
