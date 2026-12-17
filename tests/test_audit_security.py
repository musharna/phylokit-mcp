"""Security audit: path handling, refusal text, and the MAFFT subprocess.

Each test drives the real thing at its boundary: real files, symlinks and FIFOs
on disk, the real MAFFT binary (through a recording stand-in that execs it),
and the MCP server's own `call_tool` for what a caller is shown. Every refusal
is asserted beside the legitimate path through the same code.

Two tests are strict xfails: each reproduces a defect in the shipped code and
will turn into an XPASS (a failure, under strict) once that defect is fixed.

- A root-confined server's refusal for a path outside the roots names where
  that path's symlinks lead (`os.path.realpath`), so a confined caller can read
  symlink targets anywhere on the host (another process's `/proc/<pid>/cwd`,
  what the server's own descriptors are), and the refusal for an outside name
  that is a symlink differs from the one for a name that does not exist.
  `roots.py` and SECURITY.md both promise the opposite.
- Without roots, `read_path` checks that the path is a regular file with
  `os.stat`, then opens the NAME again with a blocking `open`. A file swapped
  for a FIFO between the two is opened, blocks until a writer appears, and its
  bytes are returned as the file's text. The confined path opens first and
  judges the descriptor, so it is not exposed.
"""

from __future__ import annotations

import os
import shutil
import socket
import stat
import threading
from pathlib import Path

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from phylokit_mcp import inputs
from phylokit_mcp.alignment import AlignmentError, parse_fasta
from phylokit_mcp.inputs import (
    InputFileError,
    PathOutsideRootsError,
    read_path,
    write_new_file,
)
from phylokit_mcp.roots import ENV, configured_roots, set_roots
from phylokit_mcp.server import align_sequences, build_server

from .conftest import TRUE_NEWICK

# Robinson-Foulds distance 4 from TRUE_NEWICK (test_roots.py uses the same pair).
OTHER = "(((A:0.05,C:0.05):0.05,(B:0.05,D:0.05):0.05):0.05,(E:0.05,F:0.05):0.05,G:0.1);"
GOOD = ">a\nACGT\n"
SYMLINK_LEAK = (
    "a refusal for a path outside the roots names where its symlinks lead "
    "(os.path.realpath), disclosing targets outside the roots (inputs.py:161-167)"
)


def _assert_outside_refusal(msg: str, param: str, shown: str, root: Path) -> None:
    """A refusal by the name given, naming the roots. The middle, which today
    is `resolves to <realpath>`, is left free so a fix may reword it."""
    assert msg.startswith(f"{param}: {shown} "), msg
    assert msg.endswith(
        f"outside the configured roots {[str(root)]}. This server only opens "
        f"files under those directories ({ENV} / --root)."
    ), msg


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """A root, a directory outside it, and a third directory that only a
    symlink names: the place a refusal must not disclose. Real paths, so
    the refusals' resolved paths compare exactly."""
    monkeypatch.delenv(ENV, raising=False)
    set_roots(None)
    base = tmp_path.resolve()
    root, outside, hidden = base / "root", base / "outside", base / "hidden-place"
    for d in (root, outside, hidden):
        d.mkdir()
    (root / "in.fa").write_text(GOOD)
    (hidden / "secret.fa").write_text(">s\nTTTT\n")
    yield root, outside, hidden
    set_roots(None)


@pytest.mark.xfail(strict=True, reason=SYMLINK_LEAK)
def test_an_outside_symlink_is_refused_like_a_missing_name_without_its_target(
    dirs,
):
    root, outside, hidden = dirs
    (outside / "a.fa").symlink_to(hidden / "secret.fa")
    (root / "link.nwk").symlink_to(hidden / "trees.nwk")
    (hidden / "trees.nwk").write_text(f"{TRUE_NEWICK}\n{OTHER}\n")
    (root / "trees.nwk").write_text(f"{TRUE_NEWICK}\n{OTHER}\n")

    # Unconfined, the symlink is readable: the refusal below is the policy.
    assert read_path(str(outside / "a.fa"), "fasta_path") == ">s\nTTTT\n"
    set_roots([str(root)])
    assert configured_roots() == [str(root)]
    # Positive control: inside the roots the same call reads.
    assert read_path(str(root / "in.fa"), "fasta_path") == GOOD

    # An outside name that does not exist: refused, by the name given.
    missing = str(outside / "b.fa")
    with pytest.raises(PathOutsideRootsError) as gone:
        read_path(missing, "fasta_path")
    _assert_outside_refusal(str(gone.value), "fasta_path", missing, root)

    # An outside name that IS a symlink: refused too ...
    with pytest.raises(PathOutsideRootsError) as linked:
        read_path(str(outside / "a.fa"), "fasta_path")
    _assert_outside_refusal(
        str(linked.value), "fasta_path", str(outside / "a.fa"), root
    )
    # ... and the caller is shown what the server sees, through the server:
    # a symlink inside the root that leads out is refused with its target.
    mcp = build_server()

    async def run():
        ok = await mcp.call_tool(
            "compare_trees", {"trees_path": str(root / "trees.nwk")}
        )
        with pytest.raises(ToolError) as via_server:
            await mcp.call_tool("compare_trees", {"trees_path": str(root / "link.nwk")})
        return ok, str(via_server.value)

    ok, served = anyio.run(run)
    assert ok.structured_content["robinson_foulds"] == 4
    assert "outside the configured roots" in served

    # The defect: both refusals name the directory only the symlinks lead to.
    assert str(hidden) not in str(linked.value)
    assert str(hidden) not in served
    # The contract (roots.py, SECURITY.md): the refusal is the same whether
    # the outside name exists or not.
    assert str(linked.value).replace("a.fa", "b.fa") == str(gone.value)


@pytest.mark.xfail(strict=True, reason=SYMLINK_LEAK)
def test_an_out_path_symlinked_outside_is_refused_without_its_target(dirs):
    root, outside, hidden = dirs
    target = hidden / "new.fa"
    (outside / "out.fa").symlink_to(target)  # dangling: names a file to create
    set_roots([str(root)])

    # Positive control: a new file inside the root is created.
    assert write_new_file(str(root / "new.fa"), GOOD, "out_path") == str(
        root / "new.fa"
    )
    assert (root / "new.fa").read_text() == GOOD

    missing = str(outside / "none.fa")
    with pytest.raises(PathOutsideRootsError) as gone:
        write_new_file(missing, GOOD, "out_path")
    _assert_outside_refusal(str(gone.value), "out_path", missing, root)

    with pytest.raises(PathOutsideRootsError) as linked:
        write_new_file(str(outside / "out.fa"), GOOD, "out_path")
    _assert_outside_refusal(
        str(linked.value), "out_path", str(outside / "out.fa"), root
    )
    # Nothing was created where the symlink leads.
    assert not target.exists()
    assert sorted(p.name for p in hidden.iterdir()) == ["secret.fa"]

    # The defect: the refusal names the symlink's target.
    assert str(target) not in str(linked.value)
    assert str(linked.value).replace("out.fa", "none.fa") == str(gone.value)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "unconfined read_path stats the name, then opens it again with a "
        "blocking open: a file swapped for a FIFO in between is read, not "
        "refused (inputs.py:266-277)"
    ),
)
def test_a_file_swapped_for_a_fifo_after_the_stat_is_refused_not_read(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(ENV, raising=False)
    set_roots(None)
    path = tmp_path / "in.fa"
    path.write_text(GOOD)

    # Positive controls: a regular file is read; a FIFO present from the start
    # is refused by kind before it is opened.
    assert read_path(str(path), "fasta_path") == GOOD
    early = tmp_path / "early-fifo"
    os.mkfifo(early)
    with pytest.raises(InputFileError) as exc:
        read_path(str(early), "fasta_path")
    assert str(exc.value) == (
        f"fasta_path: {early} is not a regular file; give the path of a file."
    )

    # The race, made deterministic: the kind check passes on the regular file,
    # then the name is replaced by a FIFO before the open. A writer feeds the
    # FIFO so that the blocking open returns instead of hanging this test.
    def write() -> None:
        try:
            with open(path, "w") as fh:
                fh.write(">fifo\nGGGG\n")
        except BrokenPipeError:  # a reader that refused and closed: also fine
            pass

    writer = threading.Thread(target=write, daemon=True)
    real_check = inputs._require_regular_and_small

    def check_then_swap(st, shown, param):
        real_check(st, shown, param)
        path.unlink()
        os.mkfifo(path)
        writer.start()

    monkeypatch.setattr(inputs, "_require_regular_and_small", check_then_swap)
    try:
        got: str = read_path(str(path), "fasta_path")
    except InputFileError as refused:
        got = str(refused)
    finally:
        # Release a writer still waiting for a reader, if the read never
        # opened the FIFO; the daemon thread then ends on its own.
        try:
            os.close(os.open(path, os.O_RDONLY | os.O_NONBLOCK))
        except OSError:
            pass

    assert stat.S_ISFIFO(os.lstat(path).st_mode)
    # Today: ">fifo\nGGGG\n", the FIFO's bytes returned as the file's text.
    assert got == f"fasta_path: {path} is not a regular file; give the path of a file."


def test_a_url_shaped_path_is_a_local_file_name_and_nothing_is_fetched(
    tmp_path, monkeypatch
):
    """No tool fetches a URL: `fasta_path="http://..."` names a file under the
    server's working directory (POSIX collapses the `//`), and no socket is
    ever connected for it."""
    monkeypatch.delenv(ENV, raising=False)
    set_roots(None)
    monkeypatch.chdir(tmp_path)
    cwd = os.getcwd()

    def no_network(*args, **kwargs):
        raise AssertionError(f"a path argument opened a connection: {args!r}")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)

    where = f"(relative paths resolve against the server's working directory, {cwd})"
    for url, shown in (
        ("http://127.0.0.1:9/x.fa", "http:/127.0.0.1:9/x.fa"),
        ("file:///etc/hostname", "file:/etc/hostname"),
    ):
        with pytest.raises(InputFileError) as exc:
            read_path(url, "fasta_path")
        assert str(exc.value) == f"fasta_path: no such file: {shown} {where}."

    # Positive control: the same string reads the local file it names.
    local = tmp_path / "http:" / "127.0.0.1:9"
    local.mkdir(parents=True)
    (local / "x.fa").write_text(GOOD)
    assert read_path("http://127.0.0.1:9/x.fa", "fasta_path") == GOOD


def _recording_mafft(tmp_path: Path, log: Path) -> Path:
    """A `mafft` on PATH that records each alignment call, then execs the real
    binary. `--version` goes straight through, unrecorded."""
    real = shutil.which("mafft")
    assert real, "this test needs the real MAFFT on PATH"
    shim = tmp_path / "shim"
    shim.mkdir()
    exe = shim / "mafft"
    exe.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = --version ]; then exec "{real}" "$@"; fi\n'
        f'echo call >> "{log}/calls"\n'
        f'printf "%s\\n" "$@" > "{log}/argv"\n'
        'for a in "$@"; do last="$a"; done\n'
        f'stat -c %a "$(dirname "$last")" > "{log}/dirmode"\n'
        f'dirname "$last" > "{log}/dir"\n'
        f'if [ -e "{log}/fail" ]; then echo forced >&2; exit 3; fi\n'
        f'exec "{real}" "$@"\n'
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return shim


def test_mafft_gets_fixed_options_and_a_private_file_whatever_the_names(
    tmp_path, monkeypatch
):
    """Names that read as MAFFT options never reach its command line, the
    input file lives in a directory only the server's user can enter, and that
    directory is gone afterwards, whether MAFFT succeeded or failed."""
    log = tmp_path / "log"
    log.mkdir()
    shim = _recording_mafft(tmp_path, log)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])

    rows = {
        "--version": "ACGTACGTAC",
        "-o": "ACGTACTAC",
        "--thread": "ACGTTACGTAC",
        ".": "ACGAACGTAC",
    }
    fasta = "".join(f">{n}\n{s}\n" for n, s in rows.items())
    out = parse_fasta(align_sequences(fasta)["fasta"])
    assert list(out) == list(rows)
    assert {n: r.replace("-", "") for n, r in out.items()} == rows

    argv = (log / "argv").read_text().splitlines()
    tmp = Path((log / "dir").read_text().strip())
    assert argv == [
        "--auto",
        "--thread",
        "1",
        "--preservecase",
        "--inputorder",
        "--nuc",
        str(tmp / "input.fasta"),
    ]
    assert tmp.name.startswith("phylokit-mafft-")
    assert (log / "dirmode").read_text().strip() == "700"
    assert not tmp.exists()

    # A failing run: the error carries MAFFT's stderr, and the private
    # directory is removed all the same.
    (log / "fail").touch()
    with pytest.raises(RuntimeError, match=r"MAFFT exited 3\. [\s\S]*forced"):
        align_sequences(fasta)
    failed_in = Path((log / "dir").read_text().strip())
    assert failed_in != tmp
    assert failed_in.name.startswith("phylokit-mafft-")
    assert not failed_in.exists()
    assert (log / "calls").read_text() == "call\ncall\n"


@pytest.mark.parametrize("name", ["a;b", "a$(id)", "a`id`", "a|b", "a&b", "a>b"])
def test_a_name_a_shell_would_interpret_is_refused_before_mafft_runs(
    name, tmp_path, monkeypatch
):
    log = tmp_path / "log"
    log.mkdir()
    shim = _recording_mafft(tmp_path, log)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])

    # Positive control: the same call with a plain name reaches MAFFT once.
    plain = ">ok\nACGTACGTAC\n>b\nACGTACTAC\n"
    assert parse_fasta(align_sequences(plain)["fasta"])["ok"] == "ACGTACGTAC"
    assert (log / "calls").read_text() == "call\n"

    with pytest.raises(AlignmentError) as exc:
        align_sequences(plain.replace(">ok", f">{name}"))
    assert str(exc.value) == (
        f"Sequence name {name!r} contains characters that are unsafe in Newick "
        "(the tree format uses ,:;() as syntax). Use letters, digits, "
        "underscore, dot or hyphen."
    )
    # MAFFT was not started again.
    assert (log / "calls").read_text() == "call\n"
