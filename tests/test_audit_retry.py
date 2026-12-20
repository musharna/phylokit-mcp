"""Retry and idempotency: the same call twice, a resume after a call that died
part-way, and a failure path driven until it is exhausted.

Each test drives the real thing at its boundary: the real MAFFT binary (a
stand-in on PATH only to reach a fault a working MAFFT never shows, and it
hands the real alignment work to the real binary), the real filesystem with a
real kernel file-size limit in a child process, real IQ-TREE through piqtree,
and the server's own request handling in this process.

The tests marked `xfail(strict=True, raises=AssertionError)` reproduce bugs
found by this audit. Each fails on an assertion that names the bug; any other
exception (the setup not reaching the fault at all) is a real failure, not
an expected one. When a bug is fixed the test passes, strict turns that into
a failure, and the marker comes off.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from phylokit_mcp import msa, server
from phylokit_mcp import roots as roots_mod
from phylokit_mcp.alignment import AlignmentError, parse_fasta
from phylokit_mcp.inputs import InputFileError, read_path, write_new_file

from .conftest import TRUE_NEWICK

# Four unaligned sequences: b is two residues short, so MAFFT has to gap it.
UNALIGNED = (
    ">a\nACGTACGTACGGTT\n>b\nACGTACGTTTGG\n>c\nACGTTCGTACGGTT\n>d\nACGAACGTACGGTA\n"
)
RAGGED = ">a\nACGTACGTAA\n>b\nACGTACGT\n>c\nTCGAACGTAA\n>d\nTCGAACGTAA\n"
# Mean branch length 20: IQ-TREE's own refusal, raised from inside piqtree's
# engine wrapper -- after it has chdir'ed and pointed fds 1 and 2 at /dev/null.
LONG_BRANCHES = "((A:20,B:20):20,(C:20,D:20):20,E:20);"
LONG_BRANCHES_REFUSAL = (
    "IQ-TREE will not simulate along this tree: Extremely long mean branch "
    "length (20). It refuses a mean branch length of 10 substitutions per site "
    "or more; lengths in generations or years must be rescaled first."
)


def _real_mafft() -> str:
    exe = shutil.which("mafft")
    assert exe is not None, "these tests drive the real MAFFT; put it on PATH"
    return exe


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


def _shim(directory: Path, body: str) -> Path:
    directory.mkdir()
    exe = directory / "mafft"
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


# --------------------------------------------------------------------------
# align_sequences(out_path=...) is not idempotent by design: a second call to
# the same path is refused. That makes every way a FIRST call can fail after
# creating the file a call that cannot be retried.
# --------------------------------------------------------------------------


def test_the_same_alignment_twice_is_identical_and_a_second_write_is_refused(
    tmp_path,
):
    """Inline twice: the same bytes. To a file twice: the second is refused
    with the exact message, and the first file is left byte-for-byte alone."""
    first = server.align_sequences(UNALIGNED)
    second = server.align_sequences(UNALIGNED)
    assert first["fasta"] == second["fasta"]
    assert first["alignment"] == second["alignment"]
    assert parse_fasta(first["fasta"]) == {
        "a": "ACGTACGTACGGTT",
        "b": "ACGTACGTTTGG--",
        "c": "ACGTTCGTACGGTT",
        "d": "ACGAACGTACGGTA",
    }

    target = tmp_path / "aln.fasta"
    written = server.align_sequences(UNALIGNED, out_path=str(target))
    assert written["fasta"] is None
    assert written["written_to"] == str(target.resolve())
    assert target.read_text() == first["fasta"]
    before = target.stat()

    with pytest.raises(InputFileError) as again:
        server.align_sequences(UNALIGNED, out_path=str(target))
    assert str(again.value) == (
        f"out_path: {target} already exists; give a new path (it is never overwritten)."
    )
    after = target.stat()
    assert target.read_text() == first["fasta"]
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )


def test_a_call_that_fails_after_writing_out_path_leaves_nothing_to_block_a_retry(
    monkeypatch, tmp_path
):
    """Regression test. Found by this audit as a strict xfail: align_sequences
    wrote out_path and then ran `mafft --version`, so a failing version probe
    left the file behind. Fixed by #161, which probes before the write.

    A MAFFT whose `--version` prints nothing is the "installed but broken"
    state `capabilities` already reports. Here it aligns correctly (the real
    binary does the work) and only the version probe fails. The caller gets a
    masked crash ("Error executing tool align_sequences") and no result, so it
    retries -- and the retry is refused because the first call's file exists.
    The invariant: a call either returns `written_to`, or fails and leaves no
    file at `out_path`.
    """
    real = _real_mafft()
    inline = server.align_sequences(UNALIGNED)["fasta"]

    # Positive control: through the real binary, out_path holds the alignment.
    good = tmp_path / "good.fasta"
    assert server.align_sequences(UNALIGNED, out_path=str(good))["written_to"] == (
        str(good.resolve())
    )
    assert good.read_text() == inline

    shim = _shim(
        tmp_path / "shim",
        f'if [ "$1" = --version ]; then exit 0; fi\nexec {real} "$@"\n',
    )
    target = tmp_path / "aln.fasta"
    with monkeypatch.context() as m:
        m.setenv("PATH", str(shim.parent) + os.pathsep + os.environ["PATH"])
        try:
            out = server.align_sequences(UNALIGNED, out_path=str(target))
        except msa.MafftFailedError as exc:
            assert str(exc) == f"`{shim} --version` printed nothing (exit 0)."
            assert not target.exists(), (
                f"the call failed ({exc}) but left {target} behind "
                f"({target.stat().st_size} bytes): the retry will be refused"
            )
        else:
            assert out["written_to"] == str(target.resolve())
            assert target.read_text() == inline
            return

    # The retry, with MAFFT working again, must succeed at the same path.
    out = server.align_sequences(UNALIGNED, out_path=str(target))
    assert out["written_to"] == str(target.resolve())
    assert target.read_text() == inline


_WRITE_UNDER_A_SIZE_LIMIT = r"""
import json, os, resource, signal, sys
from phylokit_mcp import roots
from phylokit_mcp.inputs import InputFileError, write_new_file

directory, use_roots = sys.argv[1], sys.argv[2] == "roots"
if use_roots:
    roots.set_roots([directory])
small = ">a\nACGT\n"
large = ">a\n" + "ACGT" * 250 + "\n"
report = {}
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (100, hard))

ok = os.path.join(directory, "small.fasta")
report["small"] = [write_new_file(ok, small, "out_path"), open(ok).read()]

target = os.path.join(directory, "large.fasta")
try:
    write_new_file(target, large, "out_path")
    report["first"] = "written"
except InputFileError as exc:
    report["first"] = str(exc)
report["left_behind"] = (
    os.path.getsize(target) if os.path.exists(target) else None
)

resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
try:
    report["retry"] = write_new_file(target, large, "out_path")
    report["retry_text_ok"] = open(target).read() == large
except InputFileError as exc:
    report["retry"] = str(exc)
print(json.dumps(report))
"""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "write_new_file leaves a truncated file at the path when the write "
        "fails after the create, and the retry is refused as 'already exists'"
    ),
)
@pytest.mark.parametrize("mode", ["unrestricted", "roots"])
def test_a_write_that_fails_part_way_leaves_no_truncated_file(tmp_path, mode):
    """inputs.py:228-236 (no roots) and inputs.py:260-271 (roots).

    The file is created with O_EXCL, then written. When the write fails --
    here a real kernel file-size limit (RLIMIT_FSIZE, 100 bytes) in a child
    process, the same EFBIG/ENOSPC path a full disk takes -- the refusal says
    "cannot write", but the first 100 bytes stay on disk under the caller's
    name. The retry is then refused as "already exists", and the truncated
    file is what a later `fasta_path` would read.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _WRITE_UNDER_A_SIZE_LIMIT, str(tmp_path), mode],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    real = os.path.realpath(tmp_path)

    # Positive control: under the limit, the write succeeds and reads back.
    assert report["small"] == [os.path.join(real, "small.fasta"), ">a\nACGT\n"]
    target = tmp_path / "large.fasta"
    assert report["first"] == (
        f"out_path: cannot write {target}: [Errno 27] File too large."
    )
    assert report["left_behind"] is None, (
        f"the write was refused but left {report['left_behind']} bytes at {target}"
    )
    assert report["retry"] == os.path.join(real, "large.fasta")
    assert report["retry_text_ok"] is True


# --------------------------------------------------------------------------
# MAFFT's wall-clock cap, and repeated aligner failures.
# --------------------------------------------------------------------------


def _alive(pid: int) -> bool:
    """Whether `pid` is still running: absent or a zombie counts as dead."""
    try:
        stat_line = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat_line.rsplit(")", 1)[1].split()[0] != "Z"


def _survivors(pids: list[int], deadline_s: float) -> list[int]:
    """Poll until every pid is dead or the deadline passes; return the rest.

    The deadline bounds only a FAILING run: a fixed process group is already
    dead on the first look, and the loop returns at once.
    """
    end = time.monotonic() + deadline_s
    while True:
        alive = [p for p in pids if _alive(p)]
        if not alive or time.monotonic() > end:
            return alive
        time.sleep(0.05)


def test_retries_past_the_cap_never_pile_up_aligner_stages(monkeypatch, tmp_path):
    """A caller told "did not finish" retries. Three timeouts in a row must
    each end their whole MAFFT process tree and leave nothing behind, so the
    retries never compete with the stages of the attempts before them.

    The stand-in is built like the real `mafft` (a script that makes its
    scratch with `mktemp -d` under $TMPDIR and runs the aligner stage as a
    child whose output goes to its scratch, not to MAFFT's pipes), but its
    stage never finishes on its own. So every attempt is past the cap however
    fast the host is: the trigger does not depend on a timing estimate. A
    host too slow to start the stage within the cap fails loudly on the
    missing pid file, never quietly. The positive control is the real binary,
    under the same cap and temp root.
    """
    _real_mafft()
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_root))
    monkeypatch.setattr(msa, "TIMEOUT_SECONDS", 1)
    log = tmp_path / "log"
    log.mkdir()
    mktemp = shutil.which("mktemp")
    assert mktemp is not None
    # Attempt n (counted from the pid files already in `log`) records its
    # stage's pid in `log/stage-n`; the stage then sleeps, as a process of
    # its own, until something kills it. Single quotes: `$$` and `$0` are the
    # stage's own, not the outer script's.
    stage = f"echo $$ > {log}/stage-$0; exec /bin/sleep 600"
    stand_in = _shim(
        tmp_path / "slow",
        f"scratch=$({mktemp} -d -t mafft.XXXXXXXXXX)\n"
        f"n=$(ls {log} | wc -l)\n"
        f'/bin/sh -c \'{stage}\' "$n" > "$scratch/stage.log" 2>&1\n',
    )
    seqs = parse_fasta(UNALIGNED)

    stages: list[int] = []
    # Pids already seen dead are never signalled: the number can be reused by
    # then. On CI one was, by something `kill` could not reach (ProcessLookupError
    # after `_alive` read its /proc entry), failing a run whose checks had passed.
    seen_dead: set[int] = set()
    try:
        with monkeypatch.context() as m:
            m.setenv("PATH", str(stand_in.parent) + os.pathsep + os.environ["PATH"])
            for attempt in range(3):
                with pytest.raises(AlignmentError) as refused:
                    msa.align(seqs)
                assert str(refused.value) == (
                    "MAFFT did not finish within 1 s on 4 sequences. This server "
                    "is synchronous; align an input this large outside it."
                )
                pid_file = log / f"stage-{attempt}"
                if not pid_file.exists():
                    raise RuntimeError(f"attempt {attempt} never started its stage")
                stages.append(int(pid_file.read_text()))
                assert _survivors(stages, 10) == [], (
                    f"after attempt {attempt}, aligner stages still running: "
                    f"{[p for p in stages if _alive(p)]}"
                )
                seen_dead.update(stages)
                assert os.listdir(temp_root) == [], "the attempt left files behind"
        assert sorted(os.listdir(log)) == ["stage-0", "stage-1", "stage-2"]
    finally:
        for pid in stages:
            if pid not in seen_dead and _alive(pid):
                os.kill(pid, signal.SIGKILL)

    # Positive control: the real binary, under the same 1 s cap and temp root,
    # finishes on the same input and leaves nothing behind.
    assert msa.align(seqs)["b"] == "ACGTACGTTTGG--"
    assert os.listdir(temp_root) == []


def test_repeated_aligner_crashes_leak_no_temp_dir_or_descriptor(monkeypatch, tmp_path):
    """Twenty crashes in a row (a MAFFT that exits 3) each refuse with the same
    exact message and leave nothing behind: no `phylokit-mafft-*` dir, no open
    descriptor. Then the real binary, under the same temp root, still aligns."""
    _real_mafft()
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_root))
    crash = _shim(tmp_path / "crash", "echo 'segfault in tbfast' >&2\nexit 3\n")
    seqs = parse_fasta(UNALIGNED)
    fds = _open_fds()

    # Each call's input file is in its own fresh dir, so the one part of the
    # message that may differ between attempts is that dir's random suffix.
    private = re.compile(re.escape(str(temp_root)) + r"/phylokit-mafft-[^/']+/")
    messages = set()
    with monkeypatch.context() as m:
        m.setenv("PATH", str(crash.parent))
        for _ in range(20):
            with pytest.raises(msa.MafftFailedError) as failed:
                msa.align(seqs)
            messages.add(private.sub("<tmp>/", str(failed.value)))
    cmd = [str(crash), *msa.mafft_args("dna"), "<tmp>/input.fasta"]
    assert messages == {
        f"MAFFT exited 3. Command: {cmd}. stderr:\nsegfault in tbfast\n"
    }
    assert os.listdir(temp_root) == []
    assert _open_fds() == fds

    # Positive control: the real binary, same temp root, same input.
    assert msa.align(seqs)["b"] == "ACGTACGTTTGG--"
    assert os.listdir(temp_root) == []
    assert _open_fds() == fds


# --------------------------------------------------------------------------
# A call that dies inside the engine, and the calls that come after it.
# --------------------------------------------------------------------------


def test_an_engine_refusal_mid_call_leaves_the_process_fit_for_the_next_call(
    monkeypatch, tmp_path
):
    """IQ-TREE's long-branch refusal is raised from inside piqtree's wrapper,
    while the process is chdir'ed into a temp dir and fds 1 and 2 point at
    /dev/null. Twice in a row it must give the same refusal, and afterwards the
    working directory, fds 1 and 2, the descriptor count and the engine lock
    must be as they were -- so a relative `fasta_path`, read against the
    working directory, still resolves on the next call."""
    monkeypatch.chdir(tmp_path)
    cwd = os.getcwd()
    out_id = (os.fstat(1).st_dev, os.fstat(1).st_ino)
    err_id = (os.fstat(2).st_dev, os.fstat(2).st_ino)
    fds = _open_fds()

    for _ in range(2):
        with pytest.raises(ValueError) as refused:
            server.simulate_alignment(LONG_BRANCHES)
        assert str(refused.value) == LONG_BRANCHES_REFUSAL
        assert os.getcwd() == cwd
        assert (os.fstat(1).st_dev, os.fstat(1).st_ino) == out_id
        assert (os.fstat(2).st_dev, os.fstat(2).st_ino) == err_id
        assert _open_fds() == fds
        assert not server._ENGINE_LOCK.locked()

    # The next call, through the server, with a path relative to the cwd.
    simulated = server.simulate_alignment(TRUE_NEWICK, length=300, seed=42)
    Path("aln.fasta").write_text(simulated["fasta"])
    mcp = server.build_server()

    async def run():
        with pytest.raises(ToolError) as tool_refused:
            await mcp.call_tool("simulate_alignment", {"newick": LONG_BRANCHES})
        result = await mcp.call_tool(
            "infer_tree", {"fasta_path": "aln.fasta", "replicates": 20, "seed": 3}
        )
        return tool_refused.value, result

    tool_refused, result = anyio.run(run)
    assert str(tool_refused) == (
        f"Error executing tool simulate_alignment: {LONG_BRANCHES_REFUSAL}"
    )
    structured = result.structured_content
    assert structured["support"]["replicates"] == 20
    assert sorted(c["clade"] for c in structured["support"]["clades"]) == [
        "C|D",
        "C|D|E|F|G",
        "E|F",
        "E|F|G",
    ]
    assert os.getcwd() == cwd
    assert not server._ENGINE_LOCK.locked()


def test_a_crashed_call_releases_the_engine_lock_for_the_retry(monkeypatch, tmp_path):
    """Through the server: a crash (not a refusal) in one call, then the same
    call again, then a refusal, then the real thing. The crash is masked the
    same way both times, the lock is free after each, and the call after the
    crash runs to completion instead of waiting on a lock no one holds."""
    _real_mafft()
    crash = _shim(tmp_path / "crash", "echo 'segfault in tbfast' >&2\nexit 3\n")
    mcp = server.build_server()

    async def call(args: dict):
        return await mcp.call_tool("align_sequences", args)

    async def run():
        seen = []
        with monkeypatch.context() as m:
            m.setenv("PATH", str(crash.parent))
            for _ in range(2):
                with pytest.raises(UnexpectedToolError) as crashed:
                    await call({"fasta": UNALIGNED})
                seen.append(str(crashed.value))
                assert not server._ENGINE_LOCK.locked()
        with pytest.raises(ToolError) as refused:
            await call({"fasta": ">a\nAC-GT\n>b\nACGT\n"})
        seen.append(str(refused.value))
        assert not server._ENGINE_LOCK.locked()
        with anyio.fail_after(120):
            seen.append(await call({"fasta": UNALIGNED}))
        return seen

    first, second, refusal, ok = anyio.run(run)
    assert first == second == "Error executing tool align_sequences"
    assert refusal.startswith(
        "Error executing tool align_sequences: Input contains gap or "
        "missing-data characters ['-']."
    )
    assert parse_fasta(ok.structured_content["fasta"])["b"] == "ACGTACGTTTGG--"
    assert not server._ENGINE_LOCK.locked()


def test_repeated_refusals_under_roots_leak_no_descriptor(monkeypatch, tmp_path):
    """Path refusals driven fifty times each, under configured roots, where
    every one of them opens a descriptor before refusing: a directory, a FIFO,
    and a write onto an existing file. A leak of one descriptor per refusal
    would exhaust a long-lived server; the count must not move."""
    real = os.path.realpath(tmp_path)
    monkeypatch.setattr(roots_mod, "_roots", [real])
    (tmp_path / "sub").mkdir()
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    existing = tmp_path / "existing.fasta"
    existing.write_text(">a\nACGT\n")
    fds = _open_fds()

    for _ in range(50):
        with pytest.raises(InputFileError) as directory:
            read_path(str(tmp_path / "sub"), "fasta_path")
        with pytest.raises(InputFileError) as not_regular:
            read_path(str(fifo), "fasta_path")
        with pytest.raises(InputFileError) as exists:
            write_new_file(str(existing), ">b\nTTTT\n", "out_path")
    assert str(directory.value) == (
        f"fasta_path: {tmp_path / 'sub'} is a directory; give the path of a file."
    )
    assert str(not_regular.value) == (
        f"fasta_path: {fifo} is not a regular file; give the path of a file."
    )
    assert str(exists.value) == (
        f"out_path: {existing} already exists; give a new path (it is never "
        "overwritten)."
    )
    assert _open_fds() == fds
    assert existing.read_text() == ">a\nACGT\n"

    # Positive control: the legitimate read and write still work, and leak nothing.
    assert read_path(str(existing), "fasta_path") == ">a\nACGT\n"
    new = tmp_path / "new.fasta"
    assert write_new_file(str(new), ">b\nTTTT\n", "out_path") == os.path.join(
        real, "new.fasta"
    )
    assert new.read_text() == ">b\nTTTT\n"
    assert _open_fds() == fds
