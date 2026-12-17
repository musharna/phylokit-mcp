"""Audit: time, locale and platform text conventions at the input boundary.

The server has no calendar code: the one clock it reads is `time.monotonic` in
the heartbeat, already driven by `test_with_heartbeat_exact.py`. What it does
have is text and paths that arrive from other platforms and locales:

- files saved by Windows tools (a UTF-8 byte-order mark, UTF-16, cp1252,
  CRLF or bare-CR line endings) read through `fasta_path` and `trees_path`;
- Windows paths judged by `roots.inside` through Windows's own `ntpath`;
- a server started under a locale whose filesystem encoding is not UTF-8,
  driven for real in a child process (the encoding is fixed at interpreter
  start-up, so it cannot be faked in this one).

Each test asserts exact values and holds a positive control: the same input
without the platform's quirk, accepted. Tests marked xfail(strict=True)
reproduce a bug present on the code as it stands; each reason names it.
"""

from __future__ import annotations

import json
import ntpath
import os
import queue
import subprocess
import sys
import tempfile
import threading
import types

import pytest

from phylokit_mcp import roots
from phylokit_mcp.alignment import AlignmentError, parse_fasta, unrecognised_characters
from phylokit_mcp.inputs import InputFileError, read_path
from phylokit_mcp.msa import validate_unaligned
from phylokit_mcp.roots import inside
from phylokit_mcp.server import compare_trees

ROWS = {"a": "ACGT", "b": "ACGA", "c": "ACTT", "d": "ACTA"}
FASTA = "".join(f">{k}\n{v}\n" for k, v in ROWS.items())
TREE_A = "(a,b,(c,d));"
TREE_B = "(a,c,(b,d));"
# compare_trees(TREE_A, TREE_B), asserted whole wherever it is expected.
COMPARED = {
    "robinson_foulds": 2,
    "normalised_robinson_foulds": 1.0,
    "identical_topology": False,
    "n_shared_clades": 0,
    "only_in_a": ["c|d"],
    "only_in_b": ["b|d"],
    "shared_taxa": 4,
    "warnings": [],
}
BOM = "\ufeff"


def _fasta_from_file(tmp_path, name: str, data: bytes) -> dict[str, str]:
    path = tmp_path / name
    path.write_bytes(data)
    return parse_fasta(read_path(str(path), "fasta_path"))


def _parsed_or_refusal(call):
    try:
        return call()
    except (AlignmentError, InputFileError) as exc:
        return f"{type(exc).__name__}: {exc}"


# --- Windows text files read through a path --------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "inputs.py:185 decodes 'utf-8', keeping a Windows UTF-8 BOM as U+FEFF; "
        "parse_fasta then refuses the file as 'does not start with a > header'"
    ),
)
def test_a_fasta_file_saved_with_a_utf8_bom_reads_as_the_same_alignment(tmp_path):
    # Positive control: the same file without the mark, with Windows line ends.
    crlf = FASTA.replace("\n", "\r\n").encode()
    assert _fasta_from_file(tmp_path, "plain.fa", crlf) == ROWS

    # The mark is valid UTF-8 (EF BB BF): the file passes read_path's own
    # UTF-8 check, so it is FASTA in an encoding the tool says it accepts.
    data = (BOM + FASTA).replace("\n", "\r\n").encode()
    assert data[:3] == b"\xef\xbb\xbf"
    got = _parsed_or_refusal(lambda: _fasta_from_file(tmp_path, "bom.fa", data))
    assert got == ROWS


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "inputs.py:185 keeps a UTF-8 BOM; server.py:488 passes it into tree A, "
        "refused as 'not valid Newick: Unexpected \"(\" at char 2'"
    ),
)
def test_a_trees_file_saved_with_a_utf8_bom_compares_as_the_same_trees(tmp_path):
    plain = tmp_path / "plain.nwk"
    plain.write_bytes(f"{TREE_A}\r\n{TREE_B}\r\n".encode())
    assert compare_trees(trees_path=str(plain)) == COMPARED  # positive control

    marked = tmp_path / "bom.nwk"
    marked.write_bytes(f"{BOM}{TREE_A}\r\n{TREE_B}\r\n".encode())
    try:
        got = compare_trees(trees_path=str(marked))
    except ValueError as exc:
        got = f"{type(exc).__name__}: {exc}"
    assert got == COMPARED


def test_lf_crlf_and_bare_cr_files_read_as_one_alignment_and_one_tree_pair(
    tmp_path,
):
    """Unix, Windows and classic Mac line ends, and a mix, read alike."""
    for i, ending in enumerate(["\n", "\r\n", "\r"]):
        text = FASTA.replace("\n", ending)
        assert _fasta_from_file(tmp_path, f"{i}.fa", text.encode()) == ROWS
        trees = tmp_path / f"{i}.nwk"
        trees.write_bytes(f"{TREE_A}{ending}{TREE_B}{ending}".encode())
        assert compare_trees(trees_path=str(trees)) == COMPARED
    mixed = b">a\r\nACGT\n>b\rACGA\r\n>c\nACTT\r>d\r\nACTA"
    assert _fasta_from_file(tmp_path, "mixed.fa", mixed) == ROWS
    # Negative control: text before the first header is still refused, whatever
    # the line ends.
    assert _parsed_or_refusal(
        lambda: _fasta_from_file(tmp_path, "headless.fa", b"\r\nACGT\r\n>a\r\nAC")
    ) == (
        "AlignmentError: The alignment does not start with a '>' header line; "
        "this does not look like FASTA."
    )


@pytest.mark.parametrize(
    ("encoding", "reason", "at"),
    [
        # PowerShell 5.1's `>` and `Out-File` write UTF-16LE with a BOM.
        ("utf-16", "invalid start byte", 0),
        # cp1252 (Windows Western): the accented e is the lone byte E9, at 6.
        ("cp1252", "invalid continuation byte", 6),
    ],
)
def test_a_windows_code_page_file_is_refused_at_its_first_byte_not_misread(
    tmp_path, encoding, reason, at
):
    # A description with an accented word after each name, dropped on parsing.
    text = ">a caf\u00e9 x\nACGT\n>b\nACGA\n>c\nACTT\n>d\nACTA\n"
    bad = tmp_path / "bad.fa"
    bad.write_bytes(text.encode(encoding))
    with pytest.raises(InputFileError) as exc:
        read_path(str(bad), "fasta_path")
    assert type(exc.value) is InputFileError
    assert str(exc.value) == (
        f"fasta_path: {bad} is not UTF-8 text ({reason} at byte {at})."
    )
    # Positive control: the same text saved as UTF-8 reads, accent and all,
    # and the description after the name is dropped by the parser.
    good = tmp_path / "good.fa"
    good.write_bytes(text.encode("utf-8"))
    assert read_path(str(good), "fasta_path") == text
    assert parse_fasta(read_path(str(good), "fasta_path")) == ROWS


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "alignment.py:91 splits on str.splitlines, so U+2028/U+0085 inside a "
        "header ends it there and the rest of the description becomes residues"
    ),
)
@pytest.mark.parametrize("separator", ["\u2028", "\x85"])
def test_a_unicode_line_separator_in_a_header_does_not_become_residues(
    tmp_path, separator
):
    # U+2028 LINE SEPARATOR can arrive in text pasted from a word processor;
    # U+0085 NEXT LINE is EBCDIC's newline after conversion to Unicode. Neither
    # ends a line for Python's own text-file reading (universal newlines: only
    # \n, \r and \r\n), which is what line-by-line FASTA readers iterate.
    text = f">a Homo sapiens{separator}GG\nACGT\n>b\nACGA\n>c\nACTT\n>d\nACTA\n"
    path = tmp_path / "sep.fa"
    path.write_bytes(text.encode("utf-8"))
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    assert lines[0] == f">a Homo sapiens{separator}GG"  # one header line
    # Positive control: the same header with a plain space.
    plain = text.replace(separator, " ")
    assert parse_fasta(plain) == ROWS

    got = _parsed_or_refusal(lambda: parse_fasta(read_path(str(path), "fasta_path")))
    # Today: {'a': 'GGACGT', ...} -- two residues the caller never wrote.
    assert got == ROWS


# --- Windows paths ----------------------------------------------------------


@pytest.fixture
def windows_paths(monkeypatch):
    """`roots.os.path` is Windows's `ntpath` for the duration of the test."""
    monkeypatch.setattr(roots, "os", types.SimpleNamespace(path=ntpath))


def test_windows_roots_compare_case_and_separators_as_windows_does(windows_paths):
    roots_ = ["C:\\Data", "\\\\srv\\share\\runs"]
    # Windows file names are case-insensitive and take either separator.
    assert inside("c:\\data\\x.fa", roots_) is True
    assert inside("C:/Data/sub/x.fa", roots_) is True
    assert inside("C:\\DATA", roots_) is True
    assert inside("\\\\SRV\\Share\\Runs\\x.fa", roots_) is True
    # Negative: a namesake, a parent, another drive, another share.
    assert inside("C:\\Database\\x.fa", roots_) is False
    assert inside("C:\\", roots_) is False
    assert inside("D:\\Data\\x.fa", roots_) is False
    assert inside("\\\\srv\\other\\runs\\x.fa", roots_) is False
    # A drive root holds everything on its drive and nothing on another.
    assert inside("c:\\anything\\x.fa", ["C:\\"]) is True
    assert inside("D:\\anything\\x.fa", ["C:\\"]) is False


@pytest.mark.skipif(os.sep != "/", reason="a POSIX server's reading of the name")
def test_a_windows_path_sent_to_a_posix_server_is_one_relative_name(tmp_path):
    """Not split at the backslashes and not read from a drive: a refusal that
    shows the server's working directory, so the client can tell why."""
    cwd = os.getcwd()
    for given in ["C:\\data\\aln.fa", "data\\aln.fa"]:
        with pytest.raises(InputFileError) as exc:
            read_path(given, "fasta_path")
        assert type(exc.value) is InputFileError
        assert str(exc.value) == (
            f"fasta_path: no such file: {given} (relative paths resolve against "
            f"the server's working directory, {cwd})."
        )
    # Positive control: the same name created literally is that file.
    name = "C:\\data\\aln.fa"
    (tmp_path / name).write_text(FASTA)
    assert read_path(str(tmp_path / name), "fasta_path") == FASTA


# --- locale -----------------------------------------------------------------


def test_everything_align_accepts_is_ascii_so_the_mafft_file_is_locale_free():
    """`msa.align` writes MAFFT's input with `write_text()` and reads its
    output with `text=True`, both in the LOCALE's encoding. That is safe only
    because every name and residue it accepts is ASCII, which every
    ASCII-compatible locale encoding writes the same way. This pins that premise."""
    non_ascii = {chr(i) for i in range(0x80, 0x3000) if not 0xD800 <= i < 0xE000}
    for moltype in ("dna", "protein"):
        assert unrecognised_characters(non_ascii, moltype) == non_ascii
        with pytest.raises(AlignmentError) as exc:
            validate_unaligned({"caf\u00e9": "ACGT", "b": "ACGT"}, moltype)
        assert str(exc.value).startswith("Sequence name 'café' contains characters")
        # Positive control: ASCII names and residues pass.
        validate_unaligned({"cafe": "ACGT", "b": "ACGA"}, moltype)
    with pytest.raises(AlignmentError) as exc:
        validate_unaligned({"a": "AC\u00c7T", "b": "ACGT"}, "dna")
    assert str(exc.value).startswith("Unrecognised characters for dna: ['Ç'].")


# A non-UTF-8 filesystem encoding is fixed when the interpreter starts, so it
# is produced for real: a child under LC_ALL=C with locale coercion and UTF-8
# mode both off, which is what Python does under a non-UTF-8 locale.
ASCII_LOCALE = {
    "PATH": os.environ.get("PATH", ""),
    "LC_ALL": "C",
    "PYTHONUTF8": "0",
    "PYTHONCOERCECLOCALE": "0",
    # Kept when set, so the child imports the package this test run imports.
    **{k: os.environ[k] for k in ("PYTHONPATH",) if k in os.environ},
}

_CHILD = r"""
import json, sys
from phylokit_mcp import inputs, roots
d = sys.argv[1]
out = {"fs": sys.getfilesystemencoding()}
def run(key, fn):
    try:
        out[key] = ["ok", fn()]
    except Exception as exc:
        out[key] = [type(exc).__name__, str(exc)]
for mode, setting in (("open", None), ("roots", [d])):
    roots.set_roots(setting)
    run(mode + ":read_ascii", lambda: inputs.read_path(d + "/plain.fa", "fasta_path"))
    run(mode + ":read", lambda: inputs.read_path(d + "/caf\u00e9.fa", "fasta_path"))
    run(mode + ":write", lambda: inputs.write_new_file(d + "/n\u00e9.fa", "x", "out_path"))
print(json.dumps(out))
"""


def _ascii_locale_child(directory) -> dict:
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(directory)],
        env=ASCII_LOCALE,
        cwd=directory,
        capture_output=True,
        check=True,
        timeout=120,
    )
    out = json.loads(done.stdout)
    if out["fs"] != "ascii":
        pytest.skip(f"this host cannot start Python with an ASCII fs encoding: {out}")
    return out


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "inputs.py:167/229/61 let the codec's UnicodeEncodeError escape for a "
        "non-ASCII path under a non-UTF-8 locale; the refusal names no parameter"
    ),
)
def test_a_non_ascii_path_under_an_ascii_locale_is_refused_by_name(tmp_path):
    # The file exists under its UTF-8 name, as any UTF-8 client created it.
    (tmp_path / "caf\u00e9.fa").write_text(FASTA, encoding="utf-8")
    (tmp_path / "plain.fa").write_text(FASTA, encoding="utf-8")
    out = _ascii_locale_child(tmp_path)
    for mode in ("open", "roots"):
        # Positive control: an ASCII path reads under the same locale.
        assert out[f"{mode}:read_ascii"] == ["ok", FASTA]
    assert not (tmp_path / "n\u00e9.fa").exists()  # nothing was half-written

    for mode in ("open", "roots"):
        # Today: ['UnicodeEncodeError', "'ascii' codec can't encode
        # character '\xe9' in position N: ordinal not in range(128)"].
        assert out[f"{mode}:read"][0] == "InputFileError", out
        assert out[f"{mode}:read"][1].startswith("fasta_path: "), out
        assert out[f"{mode}:write"][0] == "InputFileError", out
        assert out[f"{mode}:write"][1].startswith("out_path: "), out


# Not a speed budget: a server that cannot write its reply (the failure this
# file looks for) stays alive and silent, and a bare readline would wait on it
# for ever. Far above the seconds a reply takes, so only a hang reaches it.
REPLY_DEADLINE_S = 120


def _rpc(proc, replies: queue.Queue, msg):
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    if "id" not in msg:
        return None
    while True:
        try:
            line = replies.get(timeout=REPLY_DEADLINE_S)
        except queue.Empty:
            raise AssertionError(
                f"no reply to {msg['method']} within {REPLY_DEADLINE_S} s"
            ) from None
        if not line:
            raise AssertionError("server closed stdout")
        resp = json.loads(line)
        if resp.get("id") == msg["id"]:
            return resp


def _calls_over_stdio_in_ascii_locale(cwd, calls: list[tuple[str, dict]]) -> list:
    """The real entry point, launched as a client would, under ASCII_LOCALE.

    This side writes and reads UTF-8 explicitly, as an MCP client does; the
    server's own locale is the variable."""
    with tempfile.TemporaryFile(mode="w+") as err:
        proc = subprocess.Popen(
            [sys.executable, "-m", "phylokit_mcp.server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=cwd,
            env=ASCII_LOCALE,
        )
        replies: queue.Queue = queue.Queue()

        def pump() -> None:
            for line in iter(proc.stdout.readline, ""):
                replies.put(line)
            replies.put("")  # end of output, read by _rpc as "closed"

        threading.Thread(target=pump, daemon=True).start()
        try:
            _rpc(proc, replies, {
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "test", "version": "0"}},
            })  # fmt: skip
            _rpc(
                proc, replies, {"jsonrpc": "2.0", "method": "notifications/initialized"}
            )
            return [
                _rpc(
                    proc,
                    replies,
                    {
                        "jsonrpc": "2.0",
                        "id": 2 + i,
                        "method": "tools/call",
                        "params": {"name": name, "arguments": args},
                    },
                )["result"]
                for i, (name, args) in enumerate(calls)
            ]
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise


def test_a_server_under_an_ascii_locale_still_speaks_utf8_both_ways(tmp_path):
    """Non-ASCII in a tool's answer (a tip label) and in a refusal (an em
    dash) reaches the client intact: the SDK re-wraps stdio as UTF-8, so the
    locale's ASCII codec never sees them."""
    results = _calls_over_stdio_in_ascii_locale(
        tmp_path,
        [
            (
                "compare_trees",
                {
                    "newick_a": "(caf\u00e9,b,(c,d));",
                    "newick_b": "(caf\u00e9,c,(b,d));",
                },
            ),
            (
                "map_positions",
                {
                    "aligned": True,
                    "sequence": "a",
                    "position": 1,
                    "fasta": ">a\nAC\n>a\nAC\n",
                },
            ),
        ],
    )
    answered, refused = results
    assert answered.get("isError") is not True, answered
    assert answered["structuredContent"]["only_in_b"] == ["c|caf\u00e9"]
    assert answered["structuredContent"]["robinson_foulds"] == 2
    assert refused["isError"] is True
    assert refused["content"][0]["text"] == (
        "Error executing tool map_positions: Duplicate sequence name 'a'. Names must be unique \u2014 a tree cannot "
        "have two tips with the same label."
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "inputs.py:167 lets UnicodeEncodeError escape under a non-UTF-8 locale; "
        "the client reads the codec's message, with no parameter or path in it"
    ),
)
def test_a_real_server_under_an_ascii_locale_names_the_path_it_cannot_open(
    tmp_path,
):
    (tmp_path / "plain.nwk").write_text(f"{TREE_A}\n{TREE_B}\n", encoding="utf-8")
    (tmp_path / "caf\u00e9.nwk").write_text(f"{TREE_A}\n{TREE_B}\n", encoding="utf-8")
    plain, accented = _calls_over_stdio_in_ascii_locale(
        tmp_path,
        [
            ("compare_trees", {"trees_path": str(tmp_path / "plain.nwk")}),
            ("compare_trees", {"trees_path": str(tmp_path / "caf\u00e9.nwk")}),
        ],
    )
    # Positive control: the same server reads an ASCII path.
    assert plain.get("isError") is not True, plain
    assert plain["structuredContent"]["robinson_foulds"] == 2
    assert accented["isError"] is True
    # Today: "Error executing tool compare_trees: 'ascii' codec can't encode
    # character '\xe9' in position N: ordinal not in range(128)".
    assert accented["content"][0]["text"].startswith(
        "Error executing tool compare_trees: trees_path: "
    ), accented
