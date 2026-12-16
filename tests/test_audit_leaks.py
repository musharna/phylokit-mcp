"""Resource leaks: descriptors, files, temporary directories and processes
left behind by a tool, on the path that succeeds and on each path that fails.

Every check here compares the whole set before and after (the open descriptor
numbers, the names in a directory), not a count that a close elsewhere could
balance. Each leak detector has a control that shows it sees a planted leak,
because a detector that never fires passes on leaky code too.

The tests marked xfail(strict=True) reproduce leaks this audit found and did
not fix (no source module was edited in it). Each fails on its last assertion,
the leak, and only there: `raises=AssertionError` keeps a broken setup from
being counted as the expected failure.

Linux only, like the CI that runs it: descriptors and processes are read from
/proc.
"""

from __future__ import annotations

import gc
import json
import os
import random
import resource
import signal
import stat
import subprocess
import sys
import tempfile
import uuid
import warnings
from pathlib import Path
from typing import Self

import pytest

from phylokit_mcp import inputs, msa, roots
from phylokit_mcp.alignment import AlignmentError, parse_fasta
from phylokit_mcp.inputs import InputFileError, PathOutsideRootsError
from phylokit_mcp.server import align_sequences, simulate_alignment

from .conftest import TRUE_NEWICK

PAIR = ">a\nACGTACGTAC\n>b\nACGTACTAC\n"
PAIR_ALIGNED = ">a\nACGTACGTAC\n>b\nACGTAC-TAC\n"


def open_fds() -> dict[int, str]:
    """Every descriptor this process holds, with what it points at."""
    out = {}
    for name in os.listdir("/proc/self/fd"):
        try:
            out[int(name)] = os.readlink(f"/proc/self/fd/{name}")
        except FileNotFoundError:  # the descriptor listdir itself used
            continue
    return out


class NoLeak:
    """Fails if the block leaves a descriptor open or raises a ResourceWarning.

    `gc.collect()` runs before the second look so that an unclosed file
    object's finaliser fires inside the block, where its warning is recorded,
    rather than at some later test.
    """

    def __enter__(self) -> Self:
        gc.collect()
        self.before = open_fds()
        self._warnings = warnings.catch_warnings(record=True)
        self.caught = self._warnings.__enter__()
        warnings.simplefilter("always", ResourceWarning)
        return self

    def __exit__(self, *exc) -> None:
        gc.collect()
        self._warnings.__exit__(*exc)
        self.leaked = {
            fd: where for fd, where in open_fds().items() if fd not in self.before
        }
        self.warned = [
            str(w.message) for w in self.caught if w.category is ResourceWarning
        ]


def test_the_leak_detector_sees_a_leaked_descriptor_and_an_unclosed_file(tmp_path):
    """Control for `NoLeak`: a planted leak of each kind is seen, a clean block is not."""
    f = tmp_path / "f"
    f.write_text("x")

    with NoLeak() as clean:
        fd = os.open(f, os.O_RDONLY)
        os.close(fd)
    assert (clean.leaked, clean.warned) == ({}, [])

    with NoLeak() as raw:
        fd = os.open(f, os.O_RDONLY)
    try:
        assert raw.leaked == {fd: str(f)}
        assert raw.warned == []
    finally:
        os.close(fd)

    with NoLeak() as unclosed:
        open(f).read()  # noqa: SIM115 - the leak under test
    assert unclosed.leaked == {}
    assert len(unclosed.warned) == 1 and str(f) in unclosed.warned[0]


@pytest.fixture(autouse=True)
def no_roots_from_the_environment(monkeypatch):
    """Each test starts with no roots and leaves none set, whatever the shell has."""
    monkeypatch.delenv(roots.ENV, raising=False)
    roots.set_roots(None)
    yield
    roots.set_roots(None)


@pytest.fixture
def restricted(tmp_path):
    """Roots set to `tmp_path/inside`, unset again afterwards."""
    inside = tmp_path / "inside"
    inside.mkdir()
    roots.set_roots([str(inside)])
    try:
        yield inside
    finally:
        roots.set_roots(None)


def _read_outcomes(base: Path, monkeypatch) -> dict[str, str]:
    """`read_path` on one file per outcome under `base`; text or refusal for each."""
    good = base / "good.fasta"
    good.write_text(PAIR)
    (base / "dir").mkdir()
    os.mkfifo(base / "fifo")
    (base / "latin1.fasta").write_bytes(b">a\n\xe9\n")
    big = base / "big.fasta"
    big.write_text("A" * 65)
    out = {}
    for case in ["good.fasta", "missing.fasta", "dir", "fifo", "latin1.fasta"]:
        try:
            out[case] = inputs.read_path(str(base / case), "fasta_path")
        except InputFileError as exc:
            out[case] = f"refused: {exc}"
    with monkeypatch.context() as m:
        m.setattr(inputs, "MAX_INPUT_BYTES", 64)
        try:
            out["big.fasta"] = inputs.read_path(str(big), "fasta_path")
        except InputFileError as exc:
            out["big.fasta"] = f"refused: {exc}"
    return out


def _expected_reads(base: Path) -> dict[str, str]:
    return {
        "good.fasta": PAIR,
        "missing.fasta": f"refused: fasta_path: no such file: {base}/missing.fasta.",
        "dir": f"refused: fasta_path: {base}/dir is a directory; give the path of a file.",
        "fifo": f"refused: fasta_path: {base}/fifo is not a regular file; give the path of a file.",
        "latin1.fasta": (
            f"refused: fasta_path: {base}/latin1.fasta is not UTF-8 text "
            "(invalid continuation byte at byte 3)."
        ),
        "big.fasta": f"refused: fasta_path: {base}/big.fasta is 65 bytes; the cap is 64 (the largest alignment the tools accept).",
    }


def test_read_path_without_roots_closes_what_it_opens_on_every_outcome(
    tmp_path, monkeypatch
):
    """One read that succeeds and five refusals, none leaving a descriptor."""
    with NoLeak() as watch:
        got = _read_outcomes(tmp_path, monkeypatch)
    assert got == _expected_reads(tmp_path)
    assert (watch.leaked, watch.warned) == ({}, [])


def test_read_path_under_roots_closes_what_it_opens_on_every_outcome(
    restricted, tmp_path, monkeypatch
):
    """The descriptor path (`_read_inside`), including both containment refusals.

    The escape through a symlink is refused on the name, before any open; the
    one where the directory is swapped after the name check is refused on the
    descriptor, after the open, so that is the refusal that has a descriptor
    to close. The swap is made by `fd_path` reporting the descriptor elsewhere.
    """
    outside = tmp_path / "outside.fasta"
    outside.write_text(PAIR)
    (restricted / "link.fasta").symlink_to(outside)
    with NoLeak() as watch:
        got = _read_outcomes(restricted, monkeypatch)
        with pytest.raises(PathOutsideRootsError) as by_name:
            inputs.read_path(str(restricted / "link.fasta"), "fasta_path")
        with monkeypatch.context() as m:
            m.setattr(inputs, "fd_path", lambda fd: str(outside))
            with pytest.raises(PathOutsideRootsError) as by_fd:
                inputs.read_path(str(restricted / "good.fasta"), "fasta_path")
    assert got == _expected_reads(restricted)
    assert str(by_name.value) == (
        f"fasta_path: {restricted}/link.fasta resolves to {outside}, which is "
        f"outside the configured roots {[str(restricted)]}. This server only opens "
        "files under those directories (PHYLOKIT_ROOTS / --root)."
    )
    assert str(by_fd.value) == (
        f"fasta_path: {restricted}/good.fasta was opened as {outside}, which is "
        f"outside the configured roots {[str(restricted)]}: the path changed "
        "between the check and the open. Nothing was read."
    )
    assert (watch.leaked, watch.warned) == ({}, [])


@pytest.mark.parametrize("under_roots", [False, True], ids=["unrestricted", "roots"])
def test_write_new_file_closes_what_it_opens_on_every_outcome(
    under_roots, tmp_path, monkeypatch
):
    """A new file written, an existing one refused, a missing parent refused."""
    base = tmp_path / "inside"
    base.mkdir()
    roots.set_roots([str(base)] if under_roots else None)
    try:
        with NoLeak() as watch:
            written = inputs.write_new_file(str(base / "new.fasta"), PAIR, "out_path")
            refusals = []
            for target in [base / "new.fasta", base / "nowhere" / "x.fasta"]:
                with pytest.raises(InputFileError) as refused:
                    inputs.write_new_file(str(target), "other", "out_path")
                refusals.append(str(refused.value))
    finally:
        roots.set_roots(None)
    assert written == str(base / "new.fasta")
    assert (base / "new.fasta").read_text() == PAIR
    assert refusals == [
        f"out_path: {base}/new.fasta already exists; give a new path (it is never overwritten).",
        f"out_path: no such directory: {base}/nowhere for {base}/nowhere/x.fasta.",
    ]
    assert sorted(os.listdir(base)) == ["new.fasta"]
    assert (watch.leaked, watch.warned) == ({}, [])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "write_new_file leaves a truncated file behind when the write fails "
        "(EFBIG/ENOSPC), so the path is then refused as 'already exists'"
    ),
)
@pytest.mark.parametrize("under_roots", [False, True], ids=["unrestricted", "roots"])
def test_a_write_that_fails_leaves_no_partial_file(under_roots, tmp_path):
    """The file size limit makes the kernel refuse the write past 100 bytes.

    RLIMIT_FSIZE is the real failure a full disk gives (the write returns short,
    then fails), without needing a full disk. CPython ignores SIGXFSZ, so the
    write fails with EFBIG instead of killing the process. The caller is told
    "cannot write"; what it is not told is that the first 100 bytes, a
    well-formed FASTA header and a truncated row, now sit at the path, and the
    retry it is invited to make with the same path is refused.

    Positive control: the same text at the same path, without the limit, is
    written whole and its path returned.
    """
    base = tmp_path / "inside"
    base.mkdir()
    target = base / "out.fasta"
    text = ">a\n" + "A" * 10_000 + "\n"
    roots.set_roots([str(base)] if under_roots else None)
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    try:
        with NoLeak() as watch:
            resource.setrlimit(resource.RLIMIT_FSIZE, (100, hard))
            try:
                with pytest.raises(InputFileError) as refused:
                    inputs.write_new_file(str(target), text, "out_path")
            finally:
                resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        assert str(refused.value) == (
            f"out_path: cannot write {target}: [Errno 27] File too large."
        )
        assert (watch.leaked, watch.warned) == ({}, [])
        left = target.read_bytes() if target.exists() else None
        if left is not None:
            # What the leak is: a prefix of the text, not the text.
            assert left == text.encode()[:100]
            target.unlink()
        assert inputs.write_new_file(str(target), text, "out_path") == str(target)
        assert target.read_text() == text
    finally:
        roots.set_roots(None)
    assert left is None, f"a {len(left)}-byte partial file was left at {target}"


def _stand_in(directory: Path, body: str) -> str:
    """A `mafft` on PATH ahead of the real one; returns the new PATH."""
    directory.mkdir()
    exe = directory / "mafft"
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return f"{directory}{os.pathsep}{os.environ['PATH']}"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "align_sequences writes out_path before asking MAFFT its version, so a "
        "failing `mafft --version` errors the call and leaves the file behind"
    ),
)
def test_a_failed_align_sequences_leaves_no_out_path_file(tmp_path, monkeypatch):
    """The real MAFFT aligns; only `mafft --version` fails, after the write.

    The stand-in passes every alignment through to the real binary and answers
    `--version` with nothing, which `mafft_version` reports as MafftFailedError
    (a RuntimeError, so through the protocol a bare "Error executing tool").
    The alignment is already on disk by then. A caller that fixes MAFFT and
    retries with the same `out_path` is refused: "already exists".

    Positive control: the real MAFFT alone writes the alignment to a fresh path
    and returns that path.
    """
    real = msa.find_mafft()
    assert real, "this test needs the real MAFFT on PATH"

    fresh = tmp_path / "fresh.fasta"
    ok = align_sequences(PAIR, out_path=str(fresh))
    assert (ok["fasta"], ok["written_to"]) == (None, str(fresh))
    assert fresh.read_text() == PAIR_ALIGNED

    out = tmp_path / "out.fasta"
    with monkeypatch.context() as m:
        m.setenv(
            "PATH",
            _stand_in(
                tmp_path / "shim",
                f'if [ "$1" = "--version" ]; then exit 0; fi\nexec "{real}" "$@"\n',
            ),
        )
        shim = msa.find_mafft()
        with pytest.raises(msa.MafftFailedError) as failed:
            align_sequences(PAIR, out_path=str(out))
    assert str(failed.value) == f"`{shim} --version` printed nothing (exit 0)."
    assert out.exists() is False, (
        f"the failed call left {out} holding {out.read_text()!r}"
    )


def _processes_marked(mark: str) -> list[int]:
    """Live processes whose environment carries `mark`."""
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/environ", "rb") as fh:
                if mark.encode() in fh.read():
                    pids.append(int(entry))
        except OSError:  # gone, or not ours to read
            continue
    return pids


@pytest.fixture
def mark(monkeypatch):
    """An environment entry unique to this test, which every child inherits.

    Any process still carrying it at teardown is killed, so a leak one test
    finds cannot run on into the next.
    """
    value = uuid.uuid4().hex
    monkeypatch.setenv("PHYLOKIT_AUDIT_MARK", value)
    entry = f"PHYLOKIT_AUDIT_MARK={value}"
    yield entry
    for pid in _processes_marked(entry):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            continue


def test_the_process_scan_sees_a_marked_child(mark):
    """Control for `_processes_marked`: a child started with the mark is found."""
    child = subprocess.Popen(["sleep", "30"], stdin=subprocess.DEVNULL)
    try:
        assert _processes_marked(mark) == [child.pid]
    finally:
        child.kill()
        child.wait()
    assert _processes_marked(mark) == []


@pytest.fixture
def private_tmp(tmp_path, monkeypatch):
    """TMPDIR, for this process and for MAFFT, pointed at an empty directory."""
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    return tmp


def test_a_successful_alignment_leaves_no_temporary_files_or_processes(
    private_tmp, mark
):
    """`align` removes its own directory and MAFFT, exiting normally, removes
    its own. No MAFFT process outlives the call, and no descriptor stays open.

    Not covered: a real MAFFT that exits non-zero. Every input that would make
    it do so is refused by `validate_unaligned` first, and a stand-in would
    test the stand-in's cleanup, not MAFFT's.
    """
    with NoLeak() as watch:
        assert msa.align(parse_fasta(PAIR)) == parse_fasta(PAIR_ALIGNED)
    assert os.listdir(private_tmp) == []
    assert _processes_marked(mark) == []
    assert (watch.leaked, watch.warned) == ({}, [])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "msa.align's timeout SIGKILLs the mafft script, whose exit trap never "
        "runs, so MAFFT's own $TMPDIR/mafft.* directory (a copy of the input "
        "sequences) is left behind on every timeout"
    ),
)
def test_a_timed_out_alignment_leaves_no_temporary_directory(
    private_tmp, mark, monkeypatch
):
    """The real MAFFT, given random sequences it needs minutes for, and 1 s.

    MAFFT is a shell script: it makes `$TMPDIR/mafft.XXXXXXXXXX` at startup,
    copies the input there, and removes it from a trap on EXIT and SIGTERM.
    `subprocess.run(timeout=...)` sends SIGKILL, which no trap sees, so the
    directory stays. The server's own `phylokit-mafft-*` directory is removed;
    only MAFFT's is not. 40 random sequences of 1,000 bases took MAFFT over a
    minute here; the cap is 1 s, so the timeout, asserted below by its exact
    refusal, is not a race.

    Positive control: the same TMPDIR is left empty by a real alignment that
    finishes (`test_a_successful_alignment_leaves_no_temporary_files_or_processes`
    runs that in its own directory, so it is repeated here in this one).
    """
    assert msa.align(parse_fasta(PAIR)) == parse_fasta(PAIR_ALIGNED)
    assert os.listdir(private_tmp) == []

    rng = random.Random(0)
    seqs = {
        f"s{i}": "".join(rng.choice("ACGT") for _ in range(1000)) for i in range(40)
    }
    monkeypatch.setattr(msa, "TIMEOUT_SECONDS", 1.0)
    with pytest.raises(AlignmentError) as timed_out:
        msa.align(seqs)
    assert str(timed_out.value) == (
        "MAFFT did not finish within 1.0 s on 40 sequences. This server is "
        "synchronous; align an input this large outside it."
    )
    left = sorted(os.listdir(private_tmp))
    assert [n for n in left if n.startswith("phylokit-mafft-")] == []
    assert left == [], f"MAFFT's temporary directory survived the timeout: {left}"


def test_an_engine_refusal_restores_cwd_stdio_and_removes_its_workdir(private_tmp):
    """piqtree chdirs into a temporary directory and points fds 1 and 2 at
    /dev/null for each engine call. On the path where IQ-TREE raises (a mean
    branch length of 10 or more, which simulate_alignment passes on as a
    refusal), all three must be put back: a call left in a deleted directory
    broke every later call (server.py's module docstring).

    Positive control: a simulation that succeeds leaves the same state.
    """

    def state() -> tuple:
        return (os.getcwd(), open_fds(), os.listdir(private_tmp))

    before = state()
    ok = simulate_alignment(newick=TRUE_NEWICK, model="JC", length=50, seed=1)
    assert len(parse_fasta(ok["fasta"])) == 7
    assert state() == before

    long = "((a:20,b:20):20,(c:20,d:20):20);"
    with NoLeak() as watch, pytest.raises(ValueError) as refused:
        simulate_alignment(newick=long, model="JC", length=50, seed=1)
    assert str(refused.value) == (
        "IQ-TREE will not simulate along this tree: Extremely long mean branch "
        "length (17.1429). It refuses a mean branch length of 10 substitutions "
        "per site or more; lengths in generations or years must be rescaled first."
    )
    assert state() == before
    assert (watch.leaked, watch.warned) == ({}, [])


def _send(proc: subprocess.Popen, message: dict) -> None:
    assert proc.stdin is not None
    proc.stdin.write((json.dumps(message) + "\n").encode())
    proc.stdin.flush()


def _rpc(proc: subprocess.Popen, message: dict) -> dict:
    """Send a request and return its reply, skipping any notification before it."""
    assert proc.stdout is not None and proc.stderr is not None
    _send(proc, message)
    while True:
        line = proc.stdout.readline()
        assert line, f"the server closed its stdout: {proc.stderr.read().decode()}"
        reply = json.loads(line)
        if reply.get("id") == message["id"]:
            return reply


def _python_child(*args: str) -> subprocess.Popen:
    """A Python child that fails on any ResourceWarning, in this checkout."""
    return subprocess.Popen(
        [sys.executable, "-X", "dev", "-W", "error::ResourceWarning", *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def test_the_stdio_server_exits_cleanly_on_eof_after_calls_that_succeed_and_fail(
    tmp_path,
):
    """The real server process: one tool call that succeeds, one refused after
    reading a file, then stdin closed. It must exit 0 by itself, with no
    ResourceWarning (`-X dev -W error::ResourceWarning`) on its stderr.

    Control: a child that leaks a file under the same flags does report it.
    """
    leaky = _python_child("-c", "f = open('/dev/null'); del f")
    _, err = leaky.communicate(timeout=60)
    assert "ResourceWarning: unclosed file" in err.decode()

    latin1 = tmp_path / "latin1.fasta"
    latin1.write_bytes(b">a\n\xe9\n")
    proc = _python_child("-m", "phylokit_mcp.server")
    try:
        init = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "audit", "version": "0"},
                },
            },
        )
        assert init["result"]["serverInfo"]["name"] == "phylokit-mcp"
        _send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        compared = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "compare_trees",
                    "arguments": {"newick_a": TRUE_NEWICK, "newick_b": TRUE_NEWICK},
                },
            },
        )
        refused = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "infer_tree",
                    "arguments": {"fasta_path": str(latin1)},
                },
            },
        )
        # communicate() closes stdin (the EOF) and drains both pipes while it
        # waits, so a chatty stderr cannot stall the exit being waited for.
        _, raw_err = proc.communicate(timeout=60)
        code, err = proc.returncode, raw_err.decode()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    assert compared["result"]["isError"] is False
    assert compared["result"]["structuredContent"] == {
        "robinson_foulds": 0,
        "normalised_robinson_foulds": 0.0,
        "identical_topology": True,
        "n_shared_clades": 4,
        "only_in_a": [],
        "only_in_b": [],
        "shared_taxa": 7,
        "warnings": [],
    }
    assert refused["result"]["isError"] is True
    assert refused["result"]["content"][0]["text"] == (
        f"Error executing tool infer_tree: fasta_path: {latin1} is not UTF-8 "
        "text (invalid continuation byte at byte 3)."
    )
    assert code == 0, err
    assert "ResourceWarning" not in err, err
