"""Invariants of `inputs.py`, table-driven over edge inputs, in both modes.

hypothesis is not a locked dev dependency (CI installs it only for
`test_fuzz_properties.py`), so the input space is enumerated: each table row
is a case a generator would be expected to reach, and each invariant is
asserted over every row, with no roots and with a root configured.

1. Round trip: what `write_new_file` writes, `read_path` reads back, for any
   text with a UTF-8 form; a leading U+FEFF is the one exception, and is
   dropped as a byte order mark (pinned here so the exception stays one).
2. Every refusal is an `InputFileError` whose text starts with the parameter
   it is about, never a bare OSError, UnicodeError or RuntimeError, which an
   MCP client sees as `Error executing tool`.
3. A refused write changes nothing on disk, and an existing name of any kind
   is never written through.
4. `text_or_path` takes exactly one of its two arguments.
5. The size cap is exact at its boundary.

Every table also holds accepted rows, so a function that refused everything
would fail the round trip and the counts.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from phylokit_mcp import inputs
from phylokit_mcp.inputs import (
    InputFileError,
    PathOutsideRootsError,
    read_path,
    text_or_path,
    write_new_file,
)
from phylokit_mcp.roots import ENV, configured_roots, set_roots

TEXTS = {
    "empty": "",
    "fasta": ">a\nACGT\n>b\nACGA\n",
    "no final newline": ">a\nACGT",
    "crlf": ">a\r\nACGT\r\n",
    "latin and greek names": ">Mus_musculus_Pérez\nACGT\n>Rattus_α\nACGA\n",
    "astral plane": ">\U0001f9ec\nACGT\n",
    "a mark inside": ">a\nACGT\n﻿>b\nACGA\n",
    "nul inside": ">a\x00\nACGT\n",
    "one byte": "A",
    "whitespace only": " \n\t\n",
    "long line": ">a\n" + "ACGT" * 50_000 + "\n",
}


@pytest.fixture(params=["unrestricted", "roots"])
def base(request, tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    d = tmp_path.resolve()
    set_roots(None if request.param == "unrestricted" else [str(d / "in")])
    request.addfinalizer(lambda: set_roots(None))
    (d / "in").mkdir()
    (d / "out").mkdir()
    monkeypatch.chdir(d / "in")
    assert (configured_roots() is None) == (request.param == "unrestricted")
    return d / "in"


def _entries(d: Path) -> dict[str, bytes | str]:
    """What a directory holds: file bytes, or the kind of anything else."""
    out: dict[str, bytes | str] = {}
    for e in os.scandir(d):
        if e.is_symlink():
            out[e.name] = "link->" + os.readlink(e.path)
        elif e.is_file():
            out[e.name] = Path(e.path).read_bytes()
        else:
            out[e.name] = "dir" if e.is_dir() else "other"
    return out


# 1. round trip ----------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(TEXTS))
def test_what_is_written_is_what_is_read(base, name):
    text = TEXTS[name]
    path = str(base / f"{abs(hash(name))}.fa")
    written = write_new_file(path, text, "out_path")
    assert written == path
    assert Path(path).read_bytes() == text.encode("utf-8")
    assert read_path(path, "fasta_path") == text
    assert text_or_path(None, path, "fasta", "fasta_path") == text


def test_a_leading_feff_is_the_one_text_that_does_not_round_trip(base):
    path = str(base / "marked.fa")
    write_new_file(path, "﻿>a\nACGT\n", "out_path")
    assert read_path(path, "fasta_path") == ">a\nACGT\n"
    # Two leading marks: only the first is the signature.
    path2 = str(base / "twice.fa")
    write_new_file(path2, "﻿﻿>a\n", "out_path")
    assert read_path(path2, "fasta_path") == "﻿>a\n"


# 2. every refusal is an InputFileError naming its parameter ------------------


def _hostile_paths(base: Path) -> dict[str, str]:
    """Paths each read refuses, made real on disk where they need to be."""
    (base / "adir").mkdir()
    (base / "afile").write_text(">a\nACGT\n")
    os.mkfifo(base / "fifo")
    (base / "loop").symlink_to("loop")
    (base / "dangling").symlink_to("nowhere")
    outside = base.parent / "out" / "x.fa"
    outside.write_text(">a\nACGT\n")
    (base / "escape").symlink_to(outside)
    return {
        "empty": "",
        "blank": "   ",
        "nul": "a\x00b",
        "lone surrogate": "\ud800",
        "unknown user": "~no_such_user_zz/x.fa",
        "name too long": "n" * 5000,
        "component too long": "n" * 300 + "/x.fa",
        "missing": "missing.fa",
        "through a file": "afile/x.fa",
        "directory": "adir",
        "fifo": "fifo",
        "symlink loop": "loop",
        "dangling symlink": "dangling",
        "character device": "/dev/null",
        "outside via dotdot": "../out/x.fa",
        "outside via symlink": "escape",
    }


# Rows whose refusal under roots is the outside-the-roots one.
_OUTSIDE = {"character device", "outside via dotdot", "outside via symlink"}


def test_every_read_refusal_is_an_input_file_error_naming_its_parameter(base):
    rows = _hostile_paths(base)
    roots = configured_roots() is not None
    for row, path in rows.items():
        if row in ("outside via symlink", "outside via dotdot") and not roots:
            # Unrestricted, these are just readable files.
            assert read_path(path, "fasta_path") == ">a\nACGT\n", row
            continue
        with pytest.raises(InputFileError) as exc:
            read_path(path, "trees_path")
        msg = str(exc.value)
        assert msg.startswith("trees_path"), (row, msg)
        assert isinstance(exc.value, ValueError)
        if roots and row in _OUTSIDE:
            assert type(exc.value) is PathOutsideRootsError, (row, msg)
        else:
            assert type(exc.value) is InputFileError, (row, msg)
    # Positive control in the same table's directory.
    assert read_path("afile", "trees_path") == ">a\nACGT\n"


def test_every_write_refusal_is_an_input_file_error_and_changes_nothing(base):
    rows = _hostile_paths(base)
    before = _entries(base), _entries(base.parent / "out")
    refused = 0
    for row, path in rows.items():
        if row == "missing":
            continue  # a new name: the one row a write accepts, done last
        with pytest.raises(InputFileError) as exc:
            write_new_file(path, ">z\nTTTT\n", "out_path")
        assert str(exc.value).startswith("out_path"), (row, str(exc.value))
        refused += 1
        assert (_entries(base), _entries(base.parent / "out")) == before, row
    assert refused == len(rows) - 1
    # Positive control: the missing name is a new one, and is written.
    assert write_new_file(rows["missing"], ">z\nTTTT\n", "out_path") == str(
        base / "missing.fa"
    )


@pytest.mark.parametrize(
    "kind", ["file", "empty file", "directory", "symlink", "dangling"]
)
def test_an_existing_name_of_any_kind_is_never_written_through(base, kind):
    target = base / "t"
    pointee = base / "pointee.fa"
    pointee.write_text("keep")
    if kind == "file":
        target.write_text("keep")
    elif kind == "empty file":
        target.write_text("")
    elif kind == "directory":
        target.mkdir()
    elif kind == "symlink":
        target.symlink_to(pointee)
    else:
        target.symlink_to(base / "nowhere.fa")
    before = _entries(base)
    with pytest.raises(InputFileError) as exc:
        write_new_file(str(target), ">z\nTTTT\n", "out_path")
    assert "already exists" in str(exc.value), str(exc.value)
    assert _entries(base) == before
    assert not (base / "nowhere.fa").exists()
    # Positive control: the name next to it is free and is written.
    assert write_new_file(str(base / "t2"), "x", "out_path") == str(base / "t2")


# 4. exactly one of text and path ---------------------------------------------


@pytest.mark.parametrize(
    ("text", "use_path", "expect"),
    [
        (None, False, "refused"),
        ("", False, ""),
        (">a\nACGT\n", False, ">a\nACGT\n"),
        (None, True, "file"),
        ("", True, "refused"),
        (">a\nACGT\n", True, "refused"),
    ],
)
def test_text_or_path_takes_exactly_one(base, text, use_path, expect):
    (base / "f.fa").write_text(">f\nGGGG\n")
    path = "f.fa" if use_path else None
    if expect == "refused":
        with pytest.raises(InputFileError) as exc:
            text_or_path(text, path, "fasta", "fasta_path")
        assert type(exc.value) is InputFileError
        assert "fasta" in str(exc.value) and "fasta_path" in str(exc.value)
    elif expect == "file":
        assert text_or_path(text, path, "fasta", "fasta_path") == ">f\nGGGG\n"
    else:
        assert text_or_path(text, path, "fasta", "fasta_path") == expect


# 5. the size cap at its boundary ---------------------------------------------


@pytest.mark.parametrize(
    ("size", "accepted"), [(0, True), (99, True), (100, True), (101, False)]
)
@pytest.mark.parametrize("bom", [False, True])
def test_the_cap_counts_bytes_on_disk_exactly(base, monkeypatch, size, accepted, bom):
    """The cap is on the file's bytes, a byte order mark included."""
    monkeypatch.setattr(inputs, "MAX_INPUT_BYTES", 100)
    head = b"\xef\xbb\xbf" if bom else b""
    body = b"A" * max(0, size - len(head))
    data = (head + body)[:size] if size >= len(head) else b"A" * size
    assert len(data) == size
    (base / "c.fa").write_bytes(data)
    if accepted:
        expected = data[3:] if data.startswith(b"\xef\xbb\xbf") else data
        assert read_path("c.fa", "fasta_path") == expected.decode()
    else:
        with pytest.raises(InputFileError, match=r"101 bytes; the cap is 100"):
            read_path("c.fa", "fasta_path")
