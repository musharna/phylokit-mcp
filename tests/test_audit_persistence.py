"""Persistence audit: files written by one run, tool or platform and read by
another, partial writes, corrupt or truncated files, and format drift.

The server's on-disk surface is small: `inputs.read_path` reads `fasta_path`
and `trees_path`, `inputs.write_new_file` writes `align_sequences(out_path=)`,
and `msa.align` hands MAFFT a file in a temporary directory. Every test here
drives the real filesystem, and the alignment tests the real MAFFT binary; a
stand-in `mafft` is used only where a working MAFFT never takes the path, and
that test drives the real binary too.

Tests marked `xfail(strict=True)` reproduce a defect found by this audit. Each
fails on its LAST assertion, the one naming the defect; the assertions before
it are the positive control and pass. Strict, so a fix turns them red until the
marker is removed.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from phylokit_mcp import msa
from phylokit_mcp.alignment import AlignmentError, parse_fasta
from phylokit_mcp.inputs import InputFileError, read_path, write_new_file
from phylokit_mcp.roots import ENV, set_roots
from phylokit_mcp.server import align_sequences, compare_trees, map_positions

# Four aligned rows, two informative sites: small enough for map_positions,
# shaped like what align_sequences writes (`>name\nrow\n`, no wrapping).
ALN = ">a\nAC-GT\n>b\nACTGT\n>c\nGCTGA\n>d\nGC-GA\n"
ALN_SEQS = {"a": "AC-GT", "b": "ACTGT", "c": "GCTGA", "d": "GC-GA"}
# Unaligned input whose alignment needs a gap, so MAFFT does real work.
UNALIGNED = ">a\nACGTACGTAC\n>b\nACGTACTAC\n>c\nACGAACGTAC\n>d\nACGAACTAC\n"
TREES = "((a,b),(c,d));\n((a,c),(b,d));\n"
NOT_FASTA = "The alignment does not start with a '>' header line; this does not look like FASTA."


@pytest.fixture(autouse=True)
def _unrestricted_paths(monkeypatch):
    """Roots off, from the environment and from `set_roots`, for every test."""
    monkeypatch.delenv(ENV, raising=False)
    set_roots(None)
    yield
    set_roots(None)


def _real_mafft() -> str:
    exe = shutil.which("mafft")
    assert exe is not None, "MAFFT must be on PATH; this suite does not skip"
    return exe


# --------------------------------------------------------------------------
# Defects (strict xfail)
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "inputs.py:185 decodes with 'utf-8', keeping a UTF-8 byte-order mark, so a "
        "FASTA file saved with a BOM is refused as 'does not look like FASTA'"
    ),
)
def test_a_utf8_fasta_file_with_a_byte_order_mark_reads_like_one_without(tmp_path):
    """Notepad, PowerShell 5's `Out-File -Encoding utf8` and Excel's "UTF-8"
    export all write EF BB BF before the text. `read_path` accepts the file as
    UTF-8, then hands the parser text that starts with U+FEFF, and the parser
    sees no '>' on the first line."""
    plain = tmp_path / "plain.fa"
    plain.write_bytes(ALN.encode("utf-8"))
    assert parse_fasta(read_path(str(plain), "fasta_path")) == ALN_SEQS
    expected = map_positions(
        aligned=True, sequence="a", position=3, fasta_path=str(plain)
    )
    assert expected["rows"] == {
        "a": {"position": 3, "residue": "G"},
        "b": {"position": 4, "residue": "G"},
        "c": {"position": 4, "residue": "G"},
        "d": {"position": 3, "residue": "G"},
    }

    bom = tmp_path / "bom.fa"
    bom.write_bytes(b"\xef\xbb\xbf" + ALN.encode("utf-8"))
    # The bytes are valid UTF-8, so the decode accepts them; whether the mark
    # is then dropped there or by the parser is the fix's choice.
    assert read_path(str(bom), "fasta_path").lstrip("\ufeff") == ALN
    # The defect: the same alignment, refused because of the mark.
    got = map_positions(aligned=True, sequence="a", position=3, fasta_path=str(bom))
    assert got == expected


@pytest.mark.xfail(
    strict=True,
    reason=(
        "inputs.py:185 keeps a UTF-8 byte-order mark, so a trees_path file saved "
        "with one is refused as 'newick_a is not valid Newick'"
    ),
)
def test_a_utf8_trees_file_with_a_byte_order_mark_reads_like_one_without(tmp_path):
    plain = tmp_path / "plain.nwk"
    plain.write_bytes(TREES.encode("utf-8"))
    expected = compare_trees(trees_path=str(plain))
    assert expected["robinson_foulds"] == 2
    assert expected["only_in_a"] == ["c|d"]
    assert expected["only_in_b"] == ["b|d"]
    assert expected["warnings"] == []

    bom = tmp_path / "bom.nwk"
    bom.write_bytes(b"\xef\xbb\xbf" + TREES.encode("utf-8"))
    # Today: TreeInputError("newick_a is not valid Newick: Unexpected '(' ...").
    assert compare_trees(trees_path=str(bom)) == expected


@pytest.mark.xfail(
    strict=True,
    reason=(
        "server.py:488 splits a trees_path file on every ';', including one inside "
        "a quoted Newick label, so two valid trees are counted as four and refused"
    ),
)
def test_a_trees_file_reads_the_trees_the_same_strings_give_inline(tmp_path):
    """A quoted label may hold ';' (Newick quotes exist for exactly this), and
    the inline arguments accept it. The file form of the same two trees must
    give the same answer, not a count of semicolons."""
    a, b = "(('x;1',b),(c,d));", "(('x;1',c),(b,d));"
    inline = compare_trees(newick_a=a, newick_b=b)
    assert inline["robinson_foulds"] == 2
    assert inline["shared_taxa"] == 4
    assert inline["only_in_b"] == ["c|x;1"]

    path = tmp_path / "quoted.nwk"
    path.write_text(f"{a}\n{b}\n", encoding="utf-8")
    # Today: ValueError("trees_path must hold exactly two Newick trees ...; found 4.")
    assert compare_trees(trees_path=str(path)) == inline


def _write_capped(path: Path, text: str, cap: int) -> subprocess.CompletedProcess:
    """`write_new_file` in a child whose file-size limit is `cap` bytes: the
    kernel stops the write part-way with EFBIG, as a full disk stops it with
    ENOSPC. A child, because the limit would also cap this process's files."""
    code = (
        "import resource, signal, sys\n"
        "signal.signal(signal.SIGXFSZ, signal.SIG_IGN)\n"
        f"resource.setrlimit(resource.RLIMIT_FSIZE, ({cap}, {cap}))\n"
        "from phylokit_mcp.inputs import InputFileError, write_new_file\n"
        "try:\n"
        f"    write_new_file({str(path)!r}, {text!r}, 'out_path')\n"
        "except InputFileError as exc:\n"
        "    sys.stdout.write('REFUSED ' + str(exc))\n"
        "else:\n"
        "    sys.stdout.write('WROTE')\n"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "inputs.py:229-236 leaves the partly written out_path file behind when the "
        "write fails, so the retry is refused and the truncated file is readable"
    ),
)
def test_a_write_that_fails_part_way_leaves_no_file_behind(tmp_path):
    rows = "".join(f">t{i}\n{'ACGT' * 25}\n" for i in range(8))
    assert len(rows.encode()) == 840

    # Positive control: the same child, under a limit the text fits in, writes
    # every byte.
    whole = tmp_path / "whole.fa"
    done = _write_capped(whole, rows, cap=4096)
    assert (done.returncode, done.stdout, done.stderr) == (0, "WROTE", "")
    assert whole.read_bytes() == rows.encode()

    part = tmp_path / "part.fa"
    done = _write_capped(part, rows, cap=315)
    assert done.returncode == 0
    assert done.stdout == (
        f"REFUSED out_path: cannot write {part}: [Errno 27] File too large."
    )
    # The caller was told the write failed. A retry of the same call must then
    # be able to succeed, and no other tool may read a fragment as if it were
    # the alignment. Today the first 315 bytes stay: three whole records, which
    # read back as a smaller, well-formed alignment.
    assert not part.exists(), (
        part.stat().st_size,
        list(parse_fasta(read_path(str(part), "fasta_path"))),
    )


def _version_fails_shim(directory: Path, real: str) -> str:
    """A `mafft` that aligns by running the real one and fails `--version`
    the way a broken install does (exit 1, nothing printed)."""
    exe = directory / "mafft"
    exe.write_text(
        f'#!/bin/sh\nif [ "$1" = "--version" ]; then exit 1; fi\nexec "{real}" "$@"\n'
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return str(directory)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "server.py:729 writes out_path before msa.mafft_version() runs at "
        "server.py:737; when that raises, the call fails but the file stays and "
        "the retry is refused as 'already exists'"
    ),
)
def test_align_sequences_that_fails_writes_no_out_path_file(tmp_path, monkeypatch):
    real = _real_mafft()

    # Positive control: with the real MAFFT the file is written and named.
    good = tmp_path / "good.fa"
    ok = align_sequences(UNALIGNED, out_path=str(good))
    assert ok["written_to"] == str(good)
    assert ok["fasta"] is None
    written = parse_fasta(good.read_text(encoding="utf-8"))
    assert {k: v.replace("-", "") for k, v in written.items()} == parse_fasta(UNALIGNED)

    shim = tmp_path / "shim"
    shim.mkdir()
    monkeypatch.setenv(
        "PATH", _version_fails_shim(shim, real) + os.pathsep + os.environ["PATH"]
    )
    bad = tmp_path / "bad.fa"
    with pytest.raises(msa.MafftFailedError) as caught:
        align_sequences(UNALIGNED, out_path=str(bad))
    assert (
        str(caught.value) == f"`{shim / 'mafft'} --version` printed nothing (exit 1)."
    )
    # The call failed, so it must have left nothing. Today `bad` holds the
    # alignment and the same call, retried, is refused because it exists.
    assert not bad.exists()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "alignment.py:91 splits FASTA on str.splitlines(), which also breaks at "
        "U+2028/U+0085/\\f/\\v, so header text after one is read as residues"
    ),
)
def test_a_line_separator_inside_a_header_does_not_add_residues(tmp_path):
    """A FASTA line ends at LF, CRLF or CR. `str.splitlines` also ends one at
    U+2028, U+2029, U+0085 (NEL), \\v, \\f and \\x1c-\\x1e. A description that
    carries one (pasted from a web page or a word processor) is split there,
    and the rest of the description is appended to the sequence, silently when
    it is made of residue letters."""
    _real_mafft()
    clean = tmp_path / "clean.fa"
    clean.write_text(">a\nACGTACGT\n>b\nACGAACGT\n", encoding="utf-8")
    ok = align_sequences(fasta_path=str(clean))
    assert ok["input_lengths"] == {"min": 8, "max": 8}

    noted = tmp_path / "noted.fa"
    noted.write_text(
        ">a sampled at\u2028GATTACA\nACGTACGT\n>b\nACGAACGT\n", encoding="utf-8"
    )
    got = align_sequences(fasta_path=str(noted))
    # Today `a` is read as GATTACAACGTACGT, aligned against b as if it were.
    assert got["input_lengths"] == {"min": 8, "max": 8}


# --------------------------------------------------------------------------
# Pins: behaviour that holds today and must keep holding
# --------------------------------------------------------------------------


def test_out_path_round_trips_into_every_reader_byte_for_byte(tmp_path):
    """What `align_sequences(out_path=)` writes is exactly what it would have
    returned inline, and the next tool reads it back to the same rows."""
    _real_mafft()
    inline = align_sequences(UNALIGNED)
    out = tmp_path / "aln.fa"
    got = align_sequences(UNALIGNED, out_path=str(out))
    assert got["written_to"] == str(out)
    assert got["fasta"] is None
    assert out.read_bytes() == inline["fasta"].encode("utf-8")
    assert out.read_bytes().endswith(b"\n")
    assert b"\r" not in out.read_bytes()
    assert parse_fasta(read_path(str(out), "fasta_path")) == parse_fasta(
        inline["fasta"]
    )
    from_file = map_positions(
        aligned=True, sequence="b", position=7, fasta_path=str(out)
    )
    from_text = map_positions(
        aligned=True, sequence="b", position=7, fasta=inline["fasta"]
    )
    assert from_file == from_text
    assert from_file["rows"]["b"] == {"position": 7, "residue": "T"}


def test_an_existing_file_is_never_touched_by_a_second_write(tmp_path):
    """A file from an earlier run is evidence; a later run must not clobber it,
    and the refusal must not leave it altered in any byte or in its mode."""
    first = tmp_path / "aln.fa"
    assert write_new_file(str(first), ALN, "out_path") == str(first)
    before = first.read_bytes()
    mtime = first.stat().st_mtime_ns
    with pytest.raises(InputFileError) as caught:
        write_new_file(str(first), ">z\nTTTT\n", "out_path")
    assert str(caught.value) == (
        f"out_path: {first} already exists; give a new path (it is never overwritten)."
    )
    assert first.read_bytes() == before == ALN.encode("utf-8")
    assert first.stat().st_mtime_ns == mtime


def test_a_dangling_symlink_at_out_path_is_refused_and_its_target_not_created(tmp_path):
    """O_EXCL does not follow a symlink, so a link left by another run cannot
    redirect the write to wherever it points."""
    target = tmp_path / "elsewhere.fa"
    link = tmp_path / "aln.fa"
    link.symlink_to(target)
    with pytest.raises(InputFileError) as caught:
        write_new_file(str(link), ALN, "out_path")
    assert str(caught.value) == (
        f"out_path: {link} already exists; give a new path (it is never overwritten)."
    )
    assert not target.exists()
    assert link.is_symlink()
    # Positive control: a plain new name in the same directory is written.
    fresh = tmp_path / "fresh.fa"
    assert write_new_file(str(fresh), ALN, "out_path") == str(fresh)
    assert fresh.read_text(encoding="utf-8") == ALN


@pytest.mark.parametrize(
    "newline",
    ["\n", "\r\n", "\r"],
    ids=["unix", "windows", "classic-mac"],
)
@pytest.mark.parametrize("trailing", [True, False], ids=["eol-at-eof", "no-eol-at-eof"])
def test_a_fasta_file_from_any_platform_reads_to_the_same_rows(
    tmp_path, newline, trailing
):
    text = newline.join(
        [">a", "AC-", "GT", ">b", "ACTGT", ">c", "GCTGA", ">d desc", "GC-GA"]
    )
    if trailing:
        text += newline
    path = tmp_path / "x.fa"
    path.write_bytes(text.encode("utf-8"))
    assert parse_fasta(read_path(str(path), "fasta_path")) == ALN_SEQS
    got = map_positions(aligned=True, sequence="a", position=3, fasta_path=str(path))
    assert got["column"] == 4
    assert got["rows"]["c"] == {"position": 4, "residue": "G"}


def test_a_windows_trees_file_compares_like_a_unix_one(tmp_path):
    unix = tmp_path / "u.nwk"
    unix.write_bytes(TREES.encode("utf-8"))
    windows = tmp_path / "w.nwk"
    windows.write_bytes(TREES.replace("\n", "\r\n").encode("utf-8") + b"\r\n\r\n")
    got = compare_trees(trees_path=str(windows))
    assert got == compare_trees(trees_path=str(unix))
    assert got["robinson_foulds"] == 2


@pytest.mark.parametrize(
    ("content", "found"),
    [("((a,b),(c,d));\n", 1), (TREES + "((a,d),(b,c));\n", 3), ("", 0)],
    ids=["one", "three", "empty"],
)
def test_a_trees_file_with_other_than_two_trees_is_refused_with_the_count(
    tmp_path, content, found
):
    path = tmp_path / "t.nwk"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        compare_trees(trees_path=str(path))
    assert str(caught.value) == (
        "trees_path must hold exactly two Newick trees (each ending in ';'), "
        f"tree A then tree B; found {found}."
    )
    path2 = tmp_path / "two.nwk"
    path2.write_text(TREES, encoding="utf-8")
    assert compare_trees(trees_path=str(path2))["robinson_foulds"] == 2


@pytest.mark.parametrize(
    ("cut_after", "message"),
    [
        # Inside the last row: the alignment is ragged, and says which rows.
        (len(ALN) - 3, "Sequences are not all the same length"),
        # After the last header, before its row: an empty sequence.
        (len(ALN) - 6, "Sequences are not all the same length"),
        # Inside a header's '>' alone.
        (len(ALN) - 8, "A FASTA record has an empty name (a bare '>')."),
    ],
    ids=["mid-row", "after-header", "bare-gt"],
)
def test_a_truncated_alignment_file_is_refused_not_read_short(
    tmp_path, cut_after, message
):
    """A file cut short by a crash or a full disk is refused by `infer_tree`'s
    loader; it is never read as a smaller alignment."""
    from phylokit_mcp.server import _load

    whole = tmp_path / "whole.fa"
    whole.write_text(ALN, encoding="utf-8")
    assert _load(read_path(str(whole), "fasta_path")) == ALN_SEQS

    cut = tmp_path / "cut.fa"
    cut.write_bytes(ALN.encode("utf-8")[:cut_after])
    with pytest.raises(AlignmentError) as caught:
        _load(read_path(str(cut), "fasta_path"))
    assert str(caught.value).startswith(message)


def test_a_truncated_alignment_names_the_short_row(tmp_path):
    from phylokit_mcp.server import _load

    cut = tmp_path / "cut.fa"
    cut.write_bytes(ALN.encode("utf-8")[:-3])
    with pytest.raises(AlignmentError) as caught:
        _load(read_path(str(cut), "fasta_path"))
    assert str(caught.value) == (
        "Sequences are not all the same length, so this is not an alignment. "
        "Lengths present — 3 sites: d; 5 sites: a, b, c. If they are unaligned, "
        "run align_sequences first; the tree tools will not guess an alignment."
    )


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        # Latin-1 'é' in a header, from a tool writing the platform default.
        (">a_caf\xe9\nACGT\n".encode("latin-1"), "invalid continuation byte at byte 6"),
        # PowerShell 5's `>` redirection: UTF-16LE with its BOM.
        (">a\nACGT\n".encode("utf-16"), "invalid start byte at byte 0"),
        # A preallocated, never-written file: the same bytes a crash leaves.
        (b"\xff" * 16, "invalid start byte at byte 0"),
    ],
    ids=["latin-1", "utf-16", "0xff-fill"],
)
def test_a_file_in_another_encoding_is_refused_with_the_byte(tmp_path, raw, reason):
    path = tmp_path / "x.fa"
    path.write_bytes(raw)
    with pytest.raises(InputFileError) as caught:
        read_path(str(path), "fasta_path")
    assert str(caught.value) == f"fasta_path: {path} is not UTF-8 text ({reason})."
    # Positive control: the same name, rewritten as UTF-8, is read.
    path.unlink()
    path.write_text(">a\nACGT\n", encoding="utf-8")
    assert read_path(str(path), "fasta_path") == ">a\nACGT\n"


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"", "No sequences found in the input."),
        (b"\x00" * 64, NOT_FASTA),
        (b"\n\n  \n", "No sequences found in the input."),
    ],
    ids=["empty", "nul-fill", "blank-lines"],
)
def test_an_empty_or_zero_filled_file_is_refused_by_the_parser(tmp_path, raw, message):
    """A zero-filled file is valid UTF-8, so the decode passes it; the parser
    is what must refuse it, and by name, not as an empty alignment."""
    path = tmp_path / "x.fa"
    path.write_bytes(raw)
    with pytest.raises(AlignmentError) as caught:
        parse_fasta(read_path(str(path), "fasta_path"))
    assert str(caught.value) == message
    path.write_bytes(ALN.encode("utf-8"))
    assert parse_fasta(read_path(str(path), "fasta_path")) == ALN_SEQS


def test_a_file_changed_between_calls_is_read_again_not_remembered(tmp_path):
    """No tool caches a path's contents: the second call sees the new file."""
    path = tmp_path / "x.fa"
    path.write_text(ALN, encoding="utf-8")
    first = map_positions(aligned=True, sequence="a", position=3, fasta_path=str(path))
    assert first["column"] == 4
    # Same size, same mtime second, different bytes: nothing keyed on stat()
    # could tell the two apart.
    changed = ALN.replace("AC-GT", "A-CGT")
    assert len(changed) == len(ALN)
    st = path.stat()
    path.write_text(changed, encoding="utf-8")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    second = map_positions(aligned=True, sequence="a", position=3, fasta_path=str(path))
    assert second["column"] == 4
    assert second["rows"]["a"] == {"position": 3, "residue": "G"}
    assert second["window"]["rows"]["a"] == "A-CGT"
    assert first["window"]["rows"]["a"] == "AC-GT"


def _mafft_dirs(root: Path) -> list[str]:
    return sorted(
        p.name for p in root.iterdir() if p.name.startswith("phylokit-mafft-")
    )


def test_mafft_temporary_directory_is_removed_after_success_and_failure(
    tmp_path, monkeypatch
):
    """MAFFT's input file lives in a private temporary directory. Neither a
    finished run nor a crashed one may leave it, or a long-lived server fills
    /tmp one alignment at a time."""
    _real_mafft()
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmpdir))
    seen: list[str] = []
    real_popen = subprocess.Popen

    # msa launches MAFFT through Popen (its own process group), so that is the
    # call watched for the working directory MAFFT is given.
    def watching_popen(cmd, *args, **kwargs):
        seen.append(kwargs.get("cwd"))
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(msa.subprocess, "Popen", watching_popen)
    aligned = msa.align(parse_fasta(UNALIGNED))
    assert sorted(aligned) == ["a", "b", "c", "d"]
    assert len(seen) == 1 and Path(seen[0]).parent == tmpdir
    assert Path(seen[0]).name.startswith("phylokit-mafft-")
    assert _mafft_dirs(tmpdir) == []

    crash = tmp_path / "crash"
    crash.mkdir()
    exe = crash / "mafft"
    exe.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(crash) + os.pathsep + os.environ["PATH"])
    with pytest.raises(msa.MafftFailedError):
        msa.align(parse_fasta(UNALIGNED))
    assert len(seen) == 2 and Path(seen[1]).parent == tmpdir
    assert _mafft_dirs(tmpdir) == []
