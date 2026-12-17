"""Edge inputs to `inputs.py` that escaped as bare errors or left state behind.

Found by a correctness review of the module (2026-12-15). Each refusal is
asserted beside the same call on a legitimate input, which must still work,
and each is run both with no roots and with a root configured, since the two
take different code paths.

- The server's working directory deleted under it: `_as_path` asked for the
  working directory to word a refusal it might never need, so EVERY path,
  absolute ones included, raised a bare FileNotFoundError, which an MCP
  client receives as `Error executing tool` with no reason.
- A write that fails part way (here: a file size limit) left the half-written
  file at `out_path`, and a retry was then refused as "already exists". Text
  with no UTF-8 form left an empty file the same way.
- An `out_path` whose directory cannot be stat'ed (a name too long) raised
  the bare OSError from `Path.is_dir`, which swallows only some errnos.
- A UTF-8 file starting with a byte order mark (Notepad, Excel's "CSV UTF-8")
  was refused as "does not look like FASTA": the mark is the encoding's
  signature, not text, and was passed on as the first character.
- With no roots, the file was stat'ed by name and then opened by name; a FIFO
  put at that name in between was opened blocking and read as the input.
- A path holding a lone surrogate (not one `surrogateescape` makes) raised the
  codec's UnicodeEncodeError, without the parameter's name.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from phylokit_mcp import inputs
from phylokit_mcp.alignment import AlignmentError, parse_fasta
from phylokit_mcp.inputs import InputFileError, read_path, write_new_file
from phylokit_mcp.roots import ENV, configured_roots, set_roots

TEXT = ">a\nACGT\n>b\nACGA\n"
BOM = b"\xef\xbb\xbf"


@pytest.fixture(params=["unrestricted", "roots"])
def base(request, tmp_path, monkeypatch):
    """A real directory to work in: unrestricted, or the only root."""
    monkeypatch.delenv(ENV, raising=False)
    d = tmp_path.resolve()
    set_roots(None if request.param == "unrestricted" else [str(d)])
    request.addfinalizer(lambda: set_roots(None))
    assert (configured_roots() is None) == (request.param == "unrestricted")
    return d


def _refused(call) -> str:
    with pytest.raises(InputFileError) as exc:
        call()
    return str(exc.value)


# --- a deleted working directory ------------------------------------------


def test_absolute_paths_still_work_when_the_working_directory_is_gone(
    base, monkeypatch
):
    (base / "in.fa").write_text(TEXT)
    gone = base / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    with pytest.raises(FileNotFoundError):
        os.getcwd()  # the state under test

    assert read_path(str(base / "in.fa"), "fasta_path") == TEXT
    out = write_new_file(str(base / "out.fa"), TEXT, "out_path")
    assert out == str(base / "out.fa")
    assert (base / "out.fa").read_text() == TEXT

    # A relative path has nothing to resolve against: refused, by name.
    for call in (
        lambda: read_path("in.fa", "fasta_path"),
        lambda: write_new_file("new.fa", TEXT, "out_path"),
    ):
        msg = _refused(call)
        assert "working directory cannot be determined (" in msg, msg
        assert "No such file or directory" in msg, msg  # the real cause
        assert "give an absolute path" in msg, msg
    assert not (base / "new.fa").exists()
    # A `~user` that cannot be expanded is refused without offering the
    # working directory it no longer has.
    msg = _refused(lambda: read_path("~no_such_user_zz/x.fa", "fasta_path"))
    assert msg.endswith(
        "cannot be determined on the server's host. Give an absolute path."
    ), msg


# --- a write that fails part way ------------------------------------------

_FSIZE_CHILD = """\
import os, resource, signal, sys
from phylokit_mcp import inputs, roots
roots.set_roots(None if {root!r} is None else [{root!r}])
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))
small = inputs.write_new_file({small!r}, ">a\\nACGT\\n", "out_path")
print("small", os.path.getsize(small))
try:
    inputs.write_new_file({big!r}, ">a\\n" + "A" * 100_000 + "\\n", "out_path")
except inputs.InputFileError as exc:
    print("refused", str(exc))
else:
    print("written")
print("left", os.path.exists({big!r}))
"""


def test_a_write_that_fails_part_way_leaves_no_file_behind(base):
    """A real short write: RLIMIT_FSIZE makes the kernel refuse every byte
    past 4096 with EFBIG, in a child so the limit does not outlive it."""
    root = None if configured_roots() is None else str(base)
    small, big = str(base / "small.fa"), str(base / "big.fa")
    child = subprocess.run(
        [sys.executable, "-c", _FSIZE_CHILD.format(root=root, small=small, big=big)],
        capture_output=True,
        text=True,
        timeout=120,  # a guard against a hang, not a budget
        check=False,
    )
    assert child.returncode == 0, child.stderr
    lines = child.stdout.splitlines()
    assert lines[0] == "small 8"  # positive control: under the limit, written
    assert lines[1].startswith(f"refused out_path: cannot write {big}: "), lines
    assert "File too large" in lines[1], lines
    assert lines[2] == "left False", lines
    # And the name is free again: the retry the refusal invites succeeds.
    assert write_new_file(big, TEXT, "out_path") == big
    assert Path(big).read_text() == TEXT


def test_text_with_no_utf8_form_is_refused_before_any_file_is_made(base):
    good, bad = base / "good.fa", base / "bad.fa"
    assert write_new_file(str(good), ">Pérez_α\nACGT\n", "out_path") == str(good)
    assert good.read_text(encoding="utf-8") == ">Pérez_α\nACGT\n"

    msg = _refused(lambda: write_new_file(str(bad), ">a\nAC\ud800GT\n", "out_path"))
    assert msg.startswith("out_path: the text to write has no UTF-8 form"), msg
    assert "character 5" in msg, msg
    assert not bad.exists()


def test_a_file_that_was_replaced_after_a_failed_write_is_not_removed(
    base, monkeypatch
):
    """The cleanup removes the file this call created, not whatever holds the
    name by then: an unlink by name alone could delete someone else's file."""
    out = base / "out.fa"
    real_write = os.write

    def fail(fd, data):
        raise OSError(28, "No space left on device")

    # Positive control: no race, so the file this call made is removed.
    monkeypatch.setattr(inputs.os, "write", fail)
    msg = _refused(lambda: write_new_file(str(out), TEXT, "out_path"))
    assert msg.endswith("No space left on device. Nothing was left at that path."), msg
    assert not out.exists()

    def write_then_lose_the_race(fd, data):
        os.rename(out, base / "ours.fa")
        out.write_text("theirs")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(inputs.os, "write", write_then_lose_the_race)
    msg = _refused(lambda: write_new_file(str(out), TEXT, "out_path"))
    monkeypatch.setattr(inputs.os, "write", real_write)
    assert "No space left on device" in msg, msg
    assert out.read_text() == "theirs"  # not ours to remove
    assert "was not removed" in msg, msg


def test_a_partly_written_file_that_vanished_is_reported_not_crashed_on(
    base, monkeypatch
):
    """The cleanup's own failure is part of the refusal, not a second error."""
    out = base / "out.fa"
    real_write = os.write

    def write_then_vanish(fd, data):
        os.rename(out, base / "moved.fa")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(inputs.os, "write", write_then_vanish)
    msg = _refused(lambda: write_new_file(str(out), TEXT, "out_path"))
    monkeypatch.setattr(inputs.os, "write", real_write)
    assert "No space left on device" in msg, msg
    assert "Removing the partly written file failed ([Errno 2]" in msg, msg
    assert not out.exists() and (base / "moved.fa").exists()


# --- an out_path whose directory cannot be stat'ed ------------------------


def test_an_out_path_under_a_name_too_long_is_refused_with_the_reason(base):
    long_dir = base / ("d" * 300)
    with pytest.raises(OSError, match="too long"):
        os.stat(long_dir)
    msg = _refused(lambda: write_new_file(str(long_dir / "x.fa"), TEXT, "out_path"))
    assert msg.startswith("out_path: cannot write "), msg
    assert "File name too long" in msg, msg
    # Positive control: the same directory, a usable name.
    assert write_new_file(str(base / "x.fa"), TEXT, "out_path") == str(base / "x.fa")
    # And a parent that is a file is still "no such directory".
    msg = _refused(
        lambda: write_new_file(str(base / "x.fa" / "y.fa"), TEXT, "out_path")
    )
    assert (
        msg
        == f"out_path: no such directory: {base / 'x.fa'} for {base / 'x.fa' / 'y.fa'}."
    )


# --- a byte order mark ----------------------------------------------------


def test_a_leading_byte_order_mark_is_not_part_of_the_text(base):
    plain, marked = base / "plain.fa", base / "marked.fa"
    plain.write_bytes(TEXT.encode())
    marked.write_bytes(BOM + TEXT.encode())
    assert read_path(str(plain), "fasta_path") == TEXT
    assert read_path(str(marked), "fasta_path") == TEXT
    assert parse_fasta(read_path(str(marked), "fasta_path")) == parse_fasta(TEXT)

    # Only a LEADING mark is a signature; one inside the text is a character,
    # and is passed on for the parser to judge.
    inner = base / "inner.fa"
    inner.write_bytes(TEXT.encode() + BOM + b">c\nACGT\n")
    assert read_path(str(inner), "fasta_path") == TEXT + "﻿>c\nACGT\n"
    with pytest.raises(AlignmentError):
        parse_fasta("﻿" + TEXT)  # the parser refuses what it is handed

    # A bad byte is still located in the FILE, mark included.
    bad = base / "bad.fa"
    bad.write_bytes(BOM + b">a\nAC\xe9GT\n")
    msg = _refused(lambda: read_path(str(bad), "fasta_path"))
    assert msg.endswith("is not UTF-8 text (invalid continuation byte at byte 8)."), msg


# --- a FIFO put at the name between the stat and the open -----------------


def test_a_fifo_swapped_in_after_the_stat_is_refused_not_read(tmp_path, monkeypatch):
    """Unrestricted reads look before they open, so as not to open a device.
    A FIFO renamed over the file after the look used to be opened blocking
    and read to its writer's EOF. A writer is made ready for exactly that
    read, so the old code returns its text instead of hanging the test."""
    monkeypatch.delenv(ENV, raising=False)
    set_roots(None)
    target = tmp_path / "in.fa"
    target.write_text(TEXT)
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    real_stat = os.stat
    swapped = threading.Event()
    wrote: list[object] = []

    def feed():
        try:
            with open(target, "wb") as fh:  # blocks until a reader opens it
                fh.write(b">x\nTTTT\n>y\nTTTA\n")
            wrote.append(True)
        except BrokenPipeError as exc:
            wrote.append(exc)

    writer = threading.Thread(target=feed, daemon=True)

    def stat_then_swap(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        if os.fspath(path) == str(target) and not swapped.is_set():
            swapped.set()
            os.replace(fifo, target)
            writer.start()
        return st

    # Positive control first: a regular file, nothing swapped, read whole.
    assert read_path(str(target), "fasta_path") == TEXT

    monkeypatch.setattr(inputs.os, "stat", stat_then_swap)
    try:
        msg = _refused(lambda: read_path(str(target), "fasta_path"))
    finally:
        monkeypatch.setattr(inputs.os, "stat", real_stat)
        if writer.is_alive():  # release a writer still waiting for a reader
            os.close(os.open(target, os.O_RDONLY | os.O_NONBLOCK))
        writer.join()
    assert swapped.is_set()
    assert (
        msg == f"fasta_path: {target} is not a regular file; give the path of a file."
    )


# --- a path with no file-system form --------------------------------------


def test_a_path_with_a_lone_surrogate_is_refused_by_name(base, monkeypatch):
    monkeypatch.chdir(base)
    # Positive control: a surrogate `surrogateescape` made from a byte that is
    # not UTF-8 IS a file name, and is read and written.
    raw = b"\xff.fa"
    with open(os.fsencode(base) + b"/" + raw, "wb") as fh:
        fh.write(TEXT.encode())
    assert read_path(os.fsdecode(raw), "fasta_path") == TEXT
    out = write_new_file(os.fsdecode(b"\xfe.fa"), TEXT, "out_path")
    assert os.fsencode(out).endswith(b"/\xfe.fa")

    for call in (
        lambda: read_path("\ud800.fa", "fasta_path"),
        lambda: write_new_file("\ud800.fa", TEXT, "out_path"),
    ):
        with pytest.raises(InputFileError) as exc:
            call()
        msg = str(exc.value)
        assert msg.split(" ", 1)[0] in ("fasta_path", "out_path"), msg
        assert "cannot be a file name" in msg, msg
