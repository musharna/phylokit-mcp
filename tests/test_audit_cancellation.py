"""Cancellation and interruption: what a cut-short call leaves behind.

Each test interrupts a real operation. A MAFFT timeout, a SIGINT, a file write
that the kernel stops part-way, an MCP `notifications/cancelled`, a client
that closes stdin. The test then looks at what is left: files in the
temporary directory, a half-written output, the process's working directory
and file descriptors, and the engine lock. Every interruption drives the real
thing (real MAFFT, real IQ-TREE, a real server process, a real rlimit). A test
that replaces part of it says which part, and why.

The tests marked `xfail(strict=True)` reproduce bugs that are still open. Each
asserts the correct behaviour. When the bug is fixed the test passes, and
strict mode then fails the run until the marker is removed.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from phylokit_mcp import msa
from phylokit_mcp.alignment import AlignmentError, parse_fasta
from phylokit_mcp.server import align_sequences, infer_tree

from .conftest import TRUE_CLADES

# The tests run real MAFFT. CI installs it with scripts/guardrails-setup.sh, so
# a runner without it fails here; it does not skip.
REAL_MAFFT = shutil.which("mafft")

SMALL = {"a": "ACGTACGTAC", "b": "ACGTACTAC", "c": "ACGTTCGTAC", "d": "ACCTACGTAC"}
SMALL_FASTA = "".join(f">{nm}\n{s}\n" for nm, s in SMALL.items())


def _slow_input() -> dict[str, str]:
    """150 random 3,000-site sequences. MAFFT --auto ran over 600 s on them on
    the host this was written on, and it makes its own temporary directory
    within the first few milliseconds, so a cap of 2 s ends the run after the
    directory exists and long before the alignment does."""
    rng = random.Random(1)
    return {
        f"s{i}": "".join(rng.choice("ACGT") for _ in range(3000)) for i in range(150)
    }


@pytest.fixture
def scratch(tmp_path, monkeypatch) -> Path:
    """One empty directory as both this process's and MAFFT's temp dir.

    `tempfile.tempdir` is where `msa.align` makes its private directory.
    `TMPDIR` is where the `mafft` script makes its own (`mktemp -dt`), unless
    MAFFT_TMPDIR is set, so that variable is cleared too. Anything left in the
    directory after a call was left by that call.
    """
    d = tmp_path / "scratch"
    d.mkdir()
    monkeypatch.setenv("TMPDIR", str(d))
    monkeypatch.delenv("MAFFT_TMPDIR", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(d))
    return d


@contextlib.contextmanager
def _sigint_when(ready):
    """Send this process a real SIGINT once `ready()` is true, inside the block.

    The handler raises KeyboardInterrupt only while the block runs. A signal
    that loses the race with the end of the block is dropped, so it cannot
    escape into pytest and end the session. The trigger is a state, not a
    delay: the poll stops when the state it waits for exists.
    """
    armed = threading.Event()
    armed.set()
    fired = threading.Event()

    def handler(signum, frame):
        if armed.is_set():
            raise KeyboardInterrupt

    def watch():
        while armed.is_set():
            if ready():
                if armed.is_set():
                    fired.set()
                    os.kill(os.getpid(), signal.SIGINT)
                return
            time.sleep(0.005)

    previous = signal.signal(signal.SIGINT, handler)
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield fired
    finally:
        armed.clear()
        watcher.join(timeout=30)
        signal.signal(signal.SIGINT, previous)


# --- MAFFT cut short ---------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "msa.align's timeout SIGKILLs the mafft script, so its trap never runs and "
        "$TMPDIR/mafft.* (holding the caller's sequences) is left behind"
    ),
)
def test_a_mafft_timeout_leaves_no_temporary_files(scratch, monkeypatch):
    # Positive control: an alignment that finishes leaves nothing behind.
    aligned = msa.align(SMALL)
    assert {nm: row.replace("-", "") for nm, row in aligned.items()} == SMALL
    assert sorted(os.listdir(scratch)) == []

    monkeypatch.setattr(msa, "TIMEOUT_SECONDS", 2)
    with pytest.raises(AlignmentError) as exc:
        msa.align(_slow_input())
    assert str(exc.value) == (
        "MAFFT did not finish within 2 s on 150 sequences. This server is "
        "synchronous; align an input this large outside it."
    )
    # The bug: the script's own working directory, `mafft.XXXXXXXXXX`, with
    # `infile` and `orig` (copies of every input sequence) in it, is still here.
    assert sorted(os.listdir(scratch)) == []


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a KeyboardInterrupt during msa.align SIGKILLs the mafft script, leaving "
        "$TMPDIR/mafft.* with the caller's sequences in it"
    ),
)
def test_an_interrupted_alignment_leaves_no_temporary_files(scratch):
    aligned = msa.align(SMALL)
    assert {nm: row.replace("-", "") for nm, row in aligned.items()} == SMALL
    assert sorted(os.listdir(scratch)) == []

    def mafft_started() -> bool:
        return any(n.startswith("mafft.") for n in os.listdir(scratch))

    with pytest.raises(KeyboardInterrupt), _sigint_when(mafft_started) as fired:
        msa.align(_slow_input())
    assert fired.is_set()
    # subprocess.run answers the interrupt with process.kill(): SIGKILL, which
    # the script's `trap removetmpfile 0 15` cannot see.
    assert sorted(os.listdir(scratch)) == []


@pytest.mark.xfail(
    strict=True,
    reason=(
        "align_sequences writes out_path before asking `mafft --version`, so a "
        "version timeout fails the call and leaves the file, and a retry is refused"
    ),
)
def test_a_version_timeout_does_not_leave_out_path_written(tmp_path, monkeypatch):
    """The alignment itself is real MAFFT's. The stand-in only hangs on
    `--version`, the one invocation a broken install can hang on alone. It
    delegates every other call to the real binary."""
    assert REAL_MAFFT is not None
    real_path = os.environ["PATH"]

    # Positive control first, with the real binary: the file is written and
    # the result names it.
    good = tmp_path / "good.fasta"
    result = align_sequences(SMALL_FASTA, out_path=str(good))
    assert result["fasta"] is None
    assert result["written_to"] == str(good.resolve())
    rows = parse_fasta(good.read_text())
    assert {nm: row.replace("-", "") for nm, row in rows.items()} == SMALL
    assert len({len(r) for r in rows.values()}) == 1

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "mafft"
    exe.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then exec /bin/sleep 5; fi\n'
        f'exec "{REAL_MAFFT}" "$@"\n'
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{real_path}")
    monkeypatch.setattr(msa, "VERSION_TIMEOUT_SECONDS", 0.5)

    out = tmp_path / "out.fasta"
    try:
        result = align_sequences(SMALL_FASTA, out_path=str(out))
    except msa.MafftFailedError as exc:
        assert str(exc) == f"`{exe} --version` did not answer within 0.5 s."
        result = None
    if result is None:
        # The caller was told the call failed (through MCP, as a masked crash),
        # so nothing it asked for may exist. Today the alignment is on disk.
        # The same call again is then refused: "already exists".
        assert not out.exists()
    else:
        assert result["written_to"] == str(out.resolve())


# --- A write stopped part-way -----------------------------------------------

_WRITE_CHILD = r"""
import json, os, resource, signal, sys
from phylokit_mcp import roots
from phylokit_mcp.inputs import InputFileError, write_new_file

d, use_roots = sys.argv[1], sys.argv[2] == "roots"
if use_roots:
    roots.set_roots([d])
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))
out = {}
small = os.path.join(d, "small.fasta")
out["small"] = write_new_file(small, ">a\nACGT\n", "out_path")
big = os.path.join(d, "big.fasta")
try:
    write_new_file(big, ">a\n" + "ACGT" * 5000 + "\n", "out_path")
    out["big"] = "written"
except InputFileError as exc:
    out["big"] = str(exc)
print(json.dumps(out))
"""


@pytest.mark.parametrize("mode", ["no-roots", "roots"])
@pytest.mark.xfail(
    strict=True,
    reason=(
        "write_new_file leaves a truncated file when the write fails part-way "
        "(EFBIG/ENOSPC), then refuses the retry as 'already exists'"
    ),
)
def test_a_write_that_fails_part_way_leaves_no_partial_file(tmp_path, mode):
    """RLIMIT_FSIZE makes the kernel stop the write at 4,096 bytes with EFBIG,
    the same partial-write path a full disk takes. It runs in a child process
    so the limit cannot reach pytest. The child starts in this process's
    working directory, where mutmut finds its configuration."""
    done = subprocess.run(
        [sys.executable, "-c", _WRITE_CHILD, str(tmp_path), mode],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    big = tmp_path / "big.fasta"
    # Positive control: under the same limit a file that fits is written whole.
    assert out["small"] == str((tmp_path / "small.fasta").resolve())
    assert (tmp_path / "small.fasta").read_text() == ">a\nACGT\n"
    assert out["big"] == (f"out_path: cannot write {big}: [Errno 27] File too large.")
    # The bug: the refusal says it cannot write, and 4,096 bytes of a FASTA
    # are on disk under the requested name.
    assert not big.exists()


# --- An engine call interrupted in process -----------------------------------


TRIALS = 8


def _fd_ids() -> dict[int, tuple[int, int]]:
    return {fd: (os.fstat(fd).st_dev, os.fstat(fd).st_ino) for fd in (1, 2)}


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a SIGINT during an engine call can land in piqtree's restoring finally "
        "(iqtree/_decorator.py), leaving a deleted cwd, fds 1/2 on /dev/null or a "
        "piqtree_* temp dir"
    ),
)
def test_keyboard_interrupt_during_an_engine_call_restores_cwd_and_fds(
    fasta_easy, tmp_path, monkeypatch
):
    """piqtree chdirs into a temporary directory and points fds 1 and 2 at
    /dev/null for each engine call, and puts both back in a `finally`. A SIGINT
    that arrives while IQ-TREE runs is raised at Python's next check for
    signals, and often that check falls inside the `finally`, which then stops
    part-way. Over 60 interrupts on piqtree 0.8.3: 15 left the process in the
    deleted directory (every later engine call fails in `Path.cwd()`), 9 left
    fds 1 and 2 on /dev/null, 37 left a piqtree_* directory after gc, and 8
    were clean. So the test interrupts TRIALS calls and requires every one to be
    clean. It puts the cwd and fds back after each one, because a broken state
    would otherwise break every test after this one in the session.

    The server is not exposed: its engine calls run on worker threads, and
    Python delivers signals only to the main thread. The importable tool
    functions are, wherever they are called on the main thread."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.chdir(os.getcwd())
    home = os.getcwd()
    fds = _fd_ids()

    def in_engine() -> bool:
        try:
            return Path(os.getcwd()).name.startswith("piqtree_")
        except FileNotFoundError:
            return False

    outcomes = []
    for _ in range(TRIALS):
        saved = {fd: os.dup(fd) for fd in (1, 2)}
        try:
            with pytest.raises(KeyboardInterrupt), _sigint_when(in_engine) as fired:
                infer_tree(fasta_easy, model="JC", replicates=1000, seed=1)
            assert fired.is_set()
            try:
                cwd_kept = os.getcwd() == home
            except FileNotFoundError:
                cwd_kept = False
            outcomes.append(
                {
                    "cwd_kept": cwd_kept,
                    "fds_kept": _fd_ids() == fds,
                    "left": sorted(os.listdir(tmp_path)),
                }
            )
        finally:
            for fd, dup in saved.items():
                os.dup2(dup, fd)
                os.close(dup)
            os.chdir(home)
            for leftover in os.listdir(tmp_path):
                shutil.rmtree(tmp_path / leftover, ignore_errors=True)

    # Positive control: with the state put back, the next call is whole.
    result = infer_tree(fasta_easy, model="JC", replicates=20, seed=1)
    assert result["support"]["replicates"] == 20
    assert {c["clade"] for c in result["support"]["clades"]} == TRUE_CLADES
    assert os.getcwd() == home

    clean = {"cwd_kept": True, "fds_kept": True, "left": []}
    assert outcomes == [clean] * TRIALS


# --- A real server process ---------------------------------------------------

# The real entry point, with piqtree's `build_tree` wrapped to append a line
# to a log per finished call. The engine and the transport are both real; the
# count is the only addition. `engine` is imported first, as server.py does, so
# threads are pinned before piqtree loads.
_COUNTING_SERVER = r"""
import os, sys
from phylokit_mcp import engine
import piqtree
log = os.environ["PHYLOKIT_TEST_BUILD_LOG"]
real = piqtree.build_tree
def counted(*args, **kwargs):
    tree = real(*args, **kwargs)
    with open(log, "a") as fh:
        fh.write("1\n")
    return tree
piqtree.build_tree = counted
from phylokit_mcp.server import main
sys.argv = ["phylokit-mcp"]
main()
"""

# A hang guard only, not a budget: every wait below ends as soon as the
# message it waits for arrives.
GUARD_S = 600


class _Server:
    def __init__(self, tmp_path: Path, stderr):
        self.log = tmp_path / "builds.log"
        self.log.write_text("")
        self.tmp = tmp_path / "server-tmp"
        self.tmp.mkdir()
        self.stderr = stderr
        env = {
            **os.environ,
            "PHYLOKIT_HEARTBEAT_S": "0.25",
            "PHYLOKIT_TEST_BUILD_LOG": str(self.log),
            "TMPDIR": str(self.tmp),
        }
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _COUNTING_SERVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        self.send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0"},
                },
            }
        )
        self.wait_for(lambda m: m.get("id") == 1)
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def builds(self) -> int:
        return len(self.log.read_text().splitlines())

    def send(self, msg: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def call(self, rid: int, name: str, args: dict, token: str | None = None):
        params: dict = {"name": name, "arguments": args}
        if token is not None:
            params["_meta"] = {"progressToken": token}
        self.send(
            {"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": params}
        )

    def wait_for(self, pred) -> dict:
        assert self.proc.stdout is not None
        sel = selectors.DefaultSelector()
        sel.register(self.proc.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + GUARD_S
        try:
            while time.monotonic() < deadline:
                if not sel.select(timeout=deadline - time.monotonic()):
                    break
                line = self.proc.stdout.readline()
                if not line:
                    break
                if not line.startswith("{"):
                    continue
                msg = json.loads(line)
                if pred(msg):
                    return msg
        finally:
            sel.close()
        self.stderr.seek(0)
        raise AssertionError(
            f"no matching message; server stderr:\n{self.stderr.read()[-2000:]}"
        )

    def close(self) -> int | None:
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            self.proc.stdin.close()
        try:
            return self.proc.wait(timeout=GUARD_S)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=30)
            return None


def _progress_or_reply(token: str, rid: int):
    """The first progress for `token`, or the reply to `rid` if that comes
    first: a call that fails at once must end the wait, not run out the guard."""

    def pred(msg: dict) -> bool:
        return msg.get("id") == rid or (
            msg.get("method") == "notifications/progress"
            and msg["params"]["progressToken"] == token
        )

    return pred


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a cancelled infer_tree runs every remaining bootstrap replicate under "
        "_ENGINE_LOCK, so the next call waits for the whole cancelled run"
    ),
)
def test_a_cancelled_infer_tree_stops_and_frees_the_server(fasta_easy, tmp_path):
    """MCP's `notifications/cancelled` says the receiver SHOULD stop
    processing. At 89 taxa a 100-replicate bootstrap is over an hour
    (INSTRUCTIONS), and every call after a cancelled one queues behind it,
    even `compare_trees`, which never touches the engine. Engine calls are
    counted, not timed: each nonparametric replicate is one `build_tree`."""
    with tempfile.TemporaryFile(mode="w+") as stderr:
        server = _Server(tmp_path, stderr)
        try:
            # Positive control: an uncancelled call is 1 ML search + 20 replicates.
            server.call(
                2, "infer_tree", {"fasta": fasta_easy, "model": "JC", "replicates": 20}
            )
            done = server.wait_for(lambda m: m.get("id") == 2)
            assert done["result"]["structuredContent"]["support"]["replicates"] == 20
            assert server.builds() == 21

            server.call(
                3,
                "infer_tree",
                {"fasta": fasta_easy, "model": "JC", "replicates": 200},
                token="tok3",
            )
            first = server.wait_for(_progress_or_reply("tok3", 3))
            assert first.get("method") == "notifications/progress", first
            server.send(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": 3, "reason": "user cancelled"},
                }
            )
            at_cancel = server.builds()
            server.call(
                4,
                "compare_trees",
                {"newick_a": "((a,b),(c,d));", "newick_b": "((a,c),(b,d));"},
            )
            answer = server.wait_for(lambda m: m.get("id") == 4)
            at_answer = server.builds()
        finally:
            server.close()

    assert answer["result"]["structuredContent"] == {
        "robinson_foulds": 2,
        "normalised_robinson_foulds": 1.0,
        "identical_topology": False,
        "n_shared_clades": 0,
        "only_in_a": ["c|d"],
        "only_in_b": ["b|d"],
        "shared_taxa": 4,
        "warnings": [],
    }
    # At most the replicate already inside IQ-TREE may finish after the
    # cancellation. Today all of the remaining replicates run first.
    assert at_answer - at_cancel <= 1, (at_cancel, at_answer)


def test_a_client_closing_stdin_mid_call_lets_the_server_exit_clean(
    fasta_easy, tmp_path
):
    """The MCP stdio shutdown starts with the client closing stdin; a server
    that does not exit then is killed, and a kill mid-call runs none of the
    cleanup in piqtree or MAFFT. This server must exit by itself, with status
    0, leaving nothing in its temporary directory."""
    with tempfile.TemporaryFile(mode="w+") as stderr:
        server = _Server(tmp_path, stderr)
        try:
            server.call(
                2,
                "infer_tree",
                {"fasta": fasta_easy, "model": "JC", "replicates": 20},
                token="tok2",
            )
            # Positive control: the call is running (it reports progress) when
            # stdin closes.
            progress = server.wait_for(_progress_or_reply("tok2", 2))
            assert progress.get("method") == "notifications/progress", progress
            assert progress["params"]["progress"] > 0
            at_close = server.builds()
        finally:
            status = server.close()
    assert status == 0
    assert sorted(os.listdir(server.tmp)) == []
    builds = server.builds()
    # Today the call runs to its end (1 ML search + 20 replicates). A fix that
    # stops work at disconnect may let only the replicate in flight finish.
    assert builds == 21 or builds <= at_close + 1, (at_close, builds)
