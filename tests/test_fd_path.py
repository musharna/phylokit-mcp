"""`roots.fd_path`: where an open descriptor lives, asked of the kernel.

On Linux /proc answers and the rest of the function never runs, so the
nightly mutation run found every line after it unobserved (#51). The other
two branches are the ones that decide what happens off Linux:

- macOS: no /proc, so `fcntl(fd, F_GETPATH, buf)` fills `buf` with the path,
  NUL-terminated. CI has no macOS runner, so the branch is driven here with
  /proc hidden and a stand-in `fcntl` module whose `fcntl()` hands the
  descriptor and the buffer to CPython's REAL `fcntl.fcntl` (so a bad
  descriptor, a non-buffer argument or a buffer over CPython's 1024-byte limit
  fails exactly as it would on a Mac) and writes into the returned buffer the
  path the kernel reports through /proc, the way F_GETPATH writes it.
- elsewhere (no `fcntl` module, or one without F_GETPATH): a refusal that
  says why, never a skipped check.

Every refusal test also shows the same descriptor being located when the
platform can answer.
"""

from __future__ import annotations

import errno
import fcntl as real_fcntl_module
import os
import sys
import types

import pytest

from phylokit_mcp.roots import ENV, CannotLocateDescriptorError, fd_path

MACOS_F_GETPATH = 50  # <sys/fcntl.h>
MAXPATHLEN = 1024  # macOS; also CPython's limit on a bytes fcntl argument


def _refusal(fd: int) -> str:
    """The refusal, with the error /proc gave (as `_hide_proc` raises it)."""
    return (
        f"cannot tell where open file descriptor {fd} lives: reading "
        f"/proc/self/fd/{fd} failed ([Errno 2] No such file or directory: "
        f"'/proc/self/fd/{fd}') and this platform has no fcntl F_GETPATH, so the "
        f"configured roots cannot be enforced on it. Run without {ENV} / --root, "
        "or on Linux with /proc mounted, or on macOS."
    )


def _assert_carries_procs_error(exc: CannotLocateDescriptorError, fd: int) -> None:
    """The refusal names /proc's error and chains it: it used to say only
    "this platform cannot report", on Linux too, with the cause discarded."""
    assert str(exc) == _refusal(fd)
    assert isinstance(exc.__cause__, FileNotFoundError)
    assert exc.__cause__.errno == errno.ENOENT
    assert exc.__cause__.filename == f"/proc/self/fd/{fd}"


_real_readlink = os.readlink


@pytest.fixture
def opened(tmp_path):
    """A descriptor on a file whose real path has a space and a non-ASCII
    character, and that path as the kernel reports it."""
    d = tmp_path / "a dir é"
    d.mkdir()
    f = d / "in.fa"
    f.write_text(">a\nACGT\n")
    fd = os.open(f, os.O_RDONLY)
    try:
        yield fd, os.path.realpath(f)
    finally:
        os.close(fd)


def _hide_proc(monkeypatch):
    """Make /proc/self/fd unreadable, as on macOS; other links still resolve."""

    def readlink(path, *args, **kwargs):
        if str(path).startswith("/proc/self/fd/"):
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)
        return _real_readlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "readlink", readlink)


def _macos_fcntl(calls):
    """A `fcntl` module with F_GETPATH, recording each call it gets."""
    mod = types.ModuleType("fcntl")
    mod.F_GETPATH = MACOS_F_GETPATH

    def fcntl(fd, cmd, arg=0):
        calls.append((fd, cmd, arg))
        # The real call validates fd and arg: EBADF, TypeError for None, the
        # ValueError for a buffer over 1024 bytes, an int back for an int arg.
        out = real_fcntl_module.fcntl(fd, real_fcntl_module.F_GETFD, arg)
        if cmd != MACOS_F_GETPATH or not isinstance(out, bytes):
            return out
        path = os.fsencode(_real_readlink(f"/proc/self/fd/{fd}"))
        assert len(path) < len(out)
        return path + out[len(path) :]

    mod.fcntl = fcntl
    return mod


def test_on_linux_proc_answers_with_the_real_path(opened):
    fd, real = opened
    assert fd_path(fd) == real


def test_without_proc_f_getpath_answers_with_the_exact_path(opened, monkeypatch):
    fd, real = opened
    assert fd_path(fd) == real  # /proc, before it is hidden
    calls = []
    _hide_proc(monkeypatch)
    monkeypatch.setitem(sys.modules, "fcntl", _macos_fcntl(calls))

    got = fd_path(fd)

    assert got == real
    assert "\0" not in got
    assert calls == [(fd, MACOS_F_GETPATH, bytes(MAXPATHLEN))]


def test_without_proc_a_bad_descriptor_is_the_kernels_error(opened, monkeypatch):
    """F_GETPATH on a closed descriptor fails in the kernel (EBADF), not in
    fd_path; the open one beside it is still located."""
    fd, real = opened
    _hide_proc(monkeypatch)
    monkeypatch.setitem(sys.modules, "fcntl", _macos_fcntl([]))
    closed = os.dup(fd)
    os.close(closed)
    with pytest.raises(OSError) as exc:
        fd_path(closed)
    assert exc.value.errno == errno.EBADF
    assert fd_path(fd) == real


def test_with_fcntl_but_no_f_getpath_the_check_is_refused(opened, monkeypatch):
    """Linux without /proc mounted: the real fcntl module has no F_GETPATH."""
    fd, real = opened
    assert not hasattr(real_fcntl_module, "F_GETPATH")
    assert sys.modules["fcntl"] is real_fcntl_module
    _hide_proc(monkeypatch)

    with pytest.raises(CannotLocateDescriptorError) as exc:
        fd_path(fd)
    _assert_carries_procs_error(exc.value, fd)

    monkeypatch.setitem(sys.modules, "fcntl", _macos_fcntl([]))
    assert fd_path(fd) == real


def test_with_no_fcntl_module_the_check_is_refused(opened, monkeypatch):
    """Windows: `import fcntl` fails, and so does the containment check, by
    name rather than with a NameError."""
    fd, real = opened
    _hide_proc(monkeypatch)
    monkeypatch.setitem(sys.modules, "fcntl", None)  # import raises ImportError
    with pytest.raises(ImportError):
        import fcntl  # noqa: F401

    with pytest.raises(CannotLocateDescriptorError) as exc:
        fd_path(fd)
    _assert_carries_procs_error(exc.value, fd)
    assert isinstance(exc.value, RuntimeError)

    monkeypatch.undo()
    assert fd_path(fd) == real


def test_the_tool_refusal_without_proc_names_procs_error(tmp_path, monkeypatch):
    """What a caller sees: `fasta_path` under configured roots on Linux with
    /proc not mounted. The refusal used to tell a Linux host to run "on Linux
    or macOS"; it now carries /proc's error. The same read with /proc in place
    is the control."""
    from phylokit_mcp.inputs import InputFileError, read_path
    from phylokit_mcp.roots import set_roots

    f = tmp_path / "in.fa"
    f.write_text(">a\nACGT\n")
    set_roots([str(tmp_path)])
    try:
        assert read_path(str(f), "fasta_path") == ">a\nACGT\n"
        _hide_proc(monkeypatch)
        with pytest.raises(InputFileError) as exc:
            read_path(str(f), "fasta_path")
    finally:
        set_roots(None)
    message = str(exc.value)
    assert message.startswith("fasta_path: cannot tell where open file descriptor ")
    assert "failed ([Errno 2] No such file or directory: '/proc/self/fd/" in message
    assert message.endswith("or on Linux with /proc mounted, or on macOS.")
