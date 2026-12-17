"""State and lifecycle audit: how a call starts, runs, ends, fails, is cancelled
and is retried, and what each ending leaves behind for the next call.

The server's state is small but process-wide: `_ENGINE_LOCK` (one engine call
at a time), the helper thread `_with_heartbeat` runs a call on, the working
directory and fds 1/2 that piqtree swaps for the length of a call, the roots
policy in `roots.py`, the lazily imported piqtree module in `engine.py`, and
the files `out_path` creates. Each test drives one lifecycle to every ending
it has and asserts what the next call finds, beside a positive control in the
same test.

The tests marked `xfail(strict=True)` reproduce a bug found by this audit; the
reason names it. They are seen to fail on the current code for that reason,
and strict means a fix turns them into failures until the mark is removed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import types

import anyio
import anyio.to_thread
import pytest
from mcp import Client
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from phylokit_mcp import engine, roots, server
from phylokit_mcp.alignment import AlignmentError, parse_fasta
from phylokit_mcp.inputs import PathOutsideRootsError, read_path

from .conftest import TRUE_NEWICK

# The bound on every wait in this file; no call here comes near it.
QUIET_S = 30.0

RAGGED = ">a\nACGTACGTAA\n>b\nACGTACGT\n>c\nTCGAACGTAA\n>d\nTCGAACGTAA\n"
PAIR = {"newick_a": TRUE_NEWICK, "newick_b": TRUE_NEWICK}
# Unaligned, so MAFFT has gaps to place; four rows, so infer_tree could take it.
UNALIGNED = ">a\nACGTACGTAAGG\n>b\nACGTACGTGG\n>c\nTCGAACGTAAGG\n>d\nTCGAACGTAAGGT\n"


class Session:
    """The session under a real Context: records each beat instead of sending it."""

    def __init__(self) -> None:
        self.sent: list[tuple] = []

    async def report_progress(self, progress, total=None, message=None) -> None:
        self.sent.append((progress, total, message))


def context_with(session: Session) -> Context:
    """The SDK's Context with a request behind it, so the heartbeat path runs."""
    return Context(request_context=types.SimpleNamespace(session=session))


def _fds() -> list[str]:
    return [os.readlink(f"/proc/self/fd/{fd}") for fd in (0, 1, 2)]


class Abort(BaseException):
    """Not an Exception, so neither the refusal net nor `except Exception` takes it."""


def test_the_engine_lock_is_held_for_the_call_and_free_after_every_ending(monkeypatch):
    """Return, refusal, crash and BaseException, inline and on the heartbeat path.

    `_surfaces_refusals` takes `_ENGINE_LOCK` for the whole call. Whichever way
    the call ends, the lock must be free afterwards, or every later call queues
    forever behind a call that is over. A refusal (ValueError) reaches the
    caller as a ToolError carrying its text whole and chaining the original; a
    crash and a BaseException reach the caller as themselves. The positive
    control is the call that returns, before and after the failures.
    """
    lock = server._ENGINE_LOCK
    seen: list[bool] = []
    refusal = AlignmentError("Sequences are not all the same length.")
    crash = RuntimeError("engine fell over")
    stop = Abort("stop")

    def tool(outcome: str) -> str:
        seen.append(lock.locked())
        if outcome == "refuse":
            raise refusal
        if outcome == "crash":
            raise crash
        if outcome == "abort":
            raise stop
        return "tree"

    wrapped = server._surfaces_refusals(tool)

    def drive(ctx) -> list[object]:
        out: list[object] = []
        for outcome in ("return", "refuse", "crash", "abort", "return"):
            try:
                out.append(wrapped(outcome, ctx=ctx))
            except ToolError as exc:
                out.append(("ToolError", str(exc), exc.__cause__ is refusal))
            except RuntimeError as exc:
                out.append(("RuntimeError", exc is crash))
            except Abort as exc:
                out.append(("Abort", exc is stop))
            out.append(lock.locked())
        return out

    expected = [
        "tree",
        False,
        ("ToolError", "Sequences are not all the same length.", True),
        False,
        ("RuntimeError", True),
        False,
        ("Abort", True),
        False,
        "tree",
        False,
    ]
    assert drive(None) == expected
    assert seen == [True] * 5

    # The same five endings through the helper thread a real request gets.
    monkeypatch.setattr(server, "HEARTBEAT_S", QUIET_S)
    seen.clear()
    session = Session()
    assert anyio.run(
        anyio.to_thread.run_sync, lambda: drive(context_with(session))
    ) == (expected)
    assert seen == [True] * 5
    assert session.sent == []
    assert not lock.locked()


def test_a_refused_call_repeated_is_refused_alike_and_the_next_call_runs():
    """A refusal is a terminal state of that call only, and the same every time.

    Through an SDK client and the server's own request handling: the same
    ragged alignment sent twice is refused twice with the same whole text, and
    a valid call sent after both returns exactly what a direct call returns.
    """
    with pytest.raises(AlignmentError) as direct:
        server.infer_tree(fasta=RAGGED)
    reason = str(direct.value)
    expected = dict(server.compare_trees(**PAIR))

    async def run():
        async with Client(server.build_server(), mode="legacy") as client:
            first = await client.call_tool("infer_tree", {"fasta": RAGGED})
            second = await client.call_tool("infer_tree", {"fasta": RAGGED})
            after = await client.call_tool("compare_trees", PAIR)
            return first, second, after

    first, second, after = anyio.run(run)
    texts = []
    for refused in (first, second):
        assert refused.is_error
        assert len(refused.content) == 1
        texts.append(refused.content[0].text)
    assert texts[0] == texts[1]
    assert reason in texts[0]
    assert not after.is_error, after
    assert after.structured_content == expected
    assert not server._ENGINE_LOCK.locked()


def test_a_client_that_cancels_mid_call_does_not_orphan_the_work(monkeypatch):
    """Cancelled is not finished: the server answers only once the work is done.

    The client gives up on a `compare_trees` queued behind the engine lock,
    after hearing beats that show the server is in its heartbeat loop. The
    server-side call must not end while its work is still pending (the test
    still holds the lock), and when it does end, the helper thread is gone and
    the lock free. The positive control is the next call on the same client,
    which returns the comparison whole.
    """
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.05)
    lock = server._ENGINE_LOCK
    real = server._with_heartbeat
    released = threading.Event()
    ended = threading.Event()
    at_end: list[tuple] = []

    def traced(call, ctx, name):
        try:
            return real(call, ctx, name)
        finally:
            if name == "compare_trees" and not ended.is_set():
                helpers = [
                    t.name
                    for t in threading.enumerate()
                    if t.name == "phylokit-compare_trees"
                ]
                at_end.append((released.is_set(), helpers))
                ended.set()

    monkeypatch.setattr(server, "_with_heartbeat", traced)
    expected = dict(server.compare_trees(**PAIR))

    async def run():
        async with Client(server.build_server(), mode="legacy") as client:
            assert lock.acquire(blocking=False), "the engine lock is already held"
            try:
                beats = anyio.Event()
                heard: list[float] = []

                async def on_progress(progress, total, message) -> None:
                    heard.append(progress)
                    if len(heard) >= 2:
                        beats.set()

                with anyio.fail_after(QUIET_S):
                    async with anyio.create_task_group() as tg:

                        async def call() -> None:
                            await client.call_tool(
                                "compare_trees", PAIR, progress_callback=on_progress
                            )
                            # Answered while the lock is still held here: the
                            # work cannot have run. Stop waiting for beats.
                            answered_early.append(True)
                            beats.set()

                        answered_early: list[bool] = []
                        tg.start_soon(call)
                        await beats.wait()
                        tg.cancel_scope.cancel()
                assert (answered_early, ended.is_set(), len(heard) >= 2) == (
                    [],
                    False,
                    True,
                ), "the server answered before its work ran"
            finally:
                released.set()
                lock.release()
            assert await anyio.to_thread.run_sync(ended.wait, QUIET_S)
            return await client.call_tool("compare_trees", PAIR)

    after = anyio.run(run)
    assert at_end == [(True, [])]
    assert not after.is_error, after
    assert after.structured_content == expected
    assert not lock.locked()


_STDIO_CLIENT = textwrap.dedent(
    """
    import json, subprocess, sys
    pair = json.loads(sys.argv[1])
    proc = subprocess.Popen(
        [sys.executable, "-m", "phylokit_mcp.server"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, bufsize=1,
    )
    def send(m):
        proc.stdin.write(json.dumps(m) + "\\n")
        proc.stdin.flush()
    def recv(i):
        while True:
            line = proc.stdout.readline()
            if not line:
                raise SystemExit("server closed stdout")
            r = json.loads(line)
            if r.get("id") == i:
                return r
    send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2024-11-05", "capabilities": {},
        "clientInfo": {"name": "audit", "version": "0"}}})
    recv(1)
    send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    send({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": "compare_trees", "arguments": pair, "_meta": {"progressToken": "p"}}})
    r = recv(2)["result"]
    proc.stdin.close()
    proc.wait(timeout=30)
    print(json.dumps([r.get("isError") is True, r["content"][0]["text"]]))
    """
)


def _compare_over_stdio(heartbeat: str) -> tuple[bool, str]:
    """One `compare_trees` from a real stdio client, server started with
    PHYLOKIT_HEARTBEAT_S=`heartbeat`: (is_error, first content text)."""
    env = {**os.environ, "PHYLOKIT_HEARTBEAT_S": heartbeat}
    done = subprocess.run(
        [sys.executable, "-c", _STDIO_CLIENT, json.dumps(PAIR)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=True,
    )
    is_error, text = json.loads(done.stdout.strip().splitlines()[-1])
    return is_error, text


@pytest.mark.xfail(
    strict=True,
    reason=(
        "server.py:865/898: PHYLOKIT_HEARTBEAT_S of inf, nan or above ~9.2e9 "
        "makes Thread.join raise, so every tool call over stdio fails"
    ),
)
def test_a_heartbeat_interval_join_cannot_take_still_lets_calls_run():
    """The server, started for real with a heartbeat interval `Thread.join`
    cannot wait for, must still answer a tool call.

    `HEARTBEAT_S` is `float()` of the environment variable, unchecked, and is
    passed to `worker.join`. `inf` (a natural "never beat") and any value over
    about 9.2e9 s raise OverflowError there, which the client sees as the bare
    "Error executing tool compare_trees"; `nan` raises ValueError, which the
    refusal net then reports as if the caller's arguments were at fault
    ("Invalid value NaN (not a number)"). Every call fails, with or without a
    progress token, because the heartbeat path runs for any real request.
    The positive control is the same server and call with the default 15.
    """
    ok_error, ok_text = _compare_over_stdio("15")
    assert ok_error is False
    assert json.loads(ok_text)["robinson_foulds"] == 0

    outcomes = {value: _compare_over_stdio(value) for value in ("inf", "nan", "1e10")}
    assert {value: is_error for value, (is_error, _) in outcomes.items()} == {
        "inf": False,
        "nan": False,
        "1e10": False,
    }, outcomes


@pytest.mark.xfail(
    strict=True,
    reason=(
        "server.py:898: with an interval join cannot take, _with_heartbeat "
        "raises while the call keeps running on its helper thread"
    ),
)
def test_the_caller_is_never_answered_while_the_work_still_runs(monkeypatch):
    """When `_with_heartbeat` returns or raises, the work it started is over.

    Its docstring makes the promise for a failing beat ("fails the call, but
    only after the work has finished and released the lock"), and the cancel
    test above holds it for a cancelled client. An interval `Thread.join`
    rejects breaks it: the loop raises at its first `join` while the helper
    thread is still running the call, which here still holds the engine lock.
    The positive control is the same call with an ordinary interval.
    """

    def run_with(interval: float) -> tuple[object, bool, bool]:
        monkeypatch.setattr(server, "HEARTBEAT_S", interval)
        go = threading.Event()
        helper: list[threading.Thread] = []

        def work() -> str:
            helper.append(threading.current_thread())
            with server._ENGINE_LOCK:
                assert go.wait(QUIET_S)
                return "tree"

        # The work is let go a moment after it starts, from another thread,
        # so a `_with_heartbeat` that waits for it returns "tree".
        def let_go() -> None:
            go.wait(0.2)
            go.set()

        releaser = threading.Thread(target=let_go, daemon=True)
        releaser.start()
        try:
            outcome: object = server._with_heartbeat(
                work, context_with(Session()), "infer_tree"
            )
        except Exception as exc:  # noqa: BLE001 - the outcome is what is compared
            outcome = type(exc).__name__
        running = bool(helper) and helper[0].is_alive()
        locked = server._ENGINE_LOCK.locked()
        go.set()
        releaser.join(QUIET_S)
        if helper:
            helper[0].join(QUIET_S)
        return outcome, running, locked

    assert run_with(QUIET_S) == ("tree", False, False)
    assert run_with(float("inf")) == ("tree", False, False)


_SHIM = """#!/bin/sh
if [ "$1" = "--version" ]; then exit 1; fi
exec "{real}" "$@"
"""


@pytest.mark.xfail(
    strict=True,
    reason=(
        "server.py:729/738: align_sequences writes out_path, then crashes "
        "reading `mafft --version`; the file stays and a retry is refused"
    ),
)
def test_align_sequences_that_fails_after_writing_can_be_retried(monkeypatch, tmp_path):
    """A failed call must not leave the state that refuses its own retry.

    A MAFFT whose `--version` prints nothing is a state the server names:
    `capabilities` reports it as `aligner_error` ("installed and broken"). In
    that state `align_sequences(out_path=...)` aligns, writes the new file,
    and only then reads the version for its `engine` block, which raises
    MafftFailedError: a crash, so the client sees only "Error executing tool".
    The file is on disk all the same, so the same call retried once MAFFT is
    fixed is refused with "already exists". Either the call succeeds, or it
    fails and leaves nothing behind. The positive control is the same call
    with the real MAFFT, to a fresh path, which writes and says where.
    """
    real = shutil.which("mafft")
    assert real, "this test needs the real MAFFT on PATH"
    fresh = tmp_path / "fresh.fa"
    out = server.align_sequences(fasta=UNALIGNED, out_path=str(fresh))
    assert (out["fasta"], out["written_to"]) == (None, str(fresh))
    assert list(parse_fasta(fresh.read_text())) == ["a", "b", "c", "d"]

    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "mafft").write_text(_SHIM.format(real=real))
    (shim / "mafft").chmod(0o755)
    target = tmp_path / "out.fa"
    raised = None
    with monkeypatch.context() as m:
        m.setenv("PATH", f"{shim}{os.pathsep}{os.environ['PATH']}")
        try:
            got = server.align_sequences(fasta=UNALIGNED, out_path=str(target))
            first: tuple = ("written", got["written_to"])
        except Exception as exc:  # noqa: BLE001 - the state left behind is what is compared
            first = ("raised", target.exists())
            raised = f"{type(exc).__name__}: {exc}"
    assert first in {("written", str(target)), ("raised", False)}, (first, raised)
    if first[0] == "raised":
        retried = server.align_sequences(fasta=UNALIGNED, out_path=str(target))
        assert retried["written_to"] == str(target)


_PARTIAL_WRITE = textwrap.dedent(
    """
    import json, os, resource, signal, sys
    from phylokit_mcp import roots
    from phylokit_mcp.inputs import InputFileError, write_new_file
    base = sys.argv[1]
    text = ">a\\n" + "ACGT" * 50 + "\\n"
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    out = {}
    for label, policy in (("open", None), ("roots", [base])):
        roots.set_roots(policy)
        path = os.path.join(base, label + ".fa")
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (16, hard))
        try:
            small = write_new_file(os.path.join(base, label + "-small.fa"), ">a\\nAC\\n", "out_path")
            try:
                write_new_file(path, text, "out_path")
                failed = None
            except InputFileError as exc:
                failed = str(exc)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        left = os.path.getsize(path) if os.path.exists(path) else None
        try:
            retried = write_new_file(path, text, "out_path")
            whole = open(retried).read() == text
        except InputFileError as exc:
            retried, whole = str(exc), False
        out[label] = {"small": open(small).read(), "failed": failed, "left": left,
                      "retried": retried, "whole": whole}
    print(json.dumps(out))
    """
)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "inputs.py:229-236/261-271: a write that fails partway leaves a "
        "truncated out_path file, and the retry is refused as existing"
    ),
)
@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_FSIZE/EFBIG as on Linux")
def test_a_write_that_fails_partway_leaves_no_partial_file(tmp_path):
    """Failed means not written: no truncated file for a later call to read.

    `write_new_file` creates the file (O_EXCL), then writes. A write that
    fails partway (disk full, a file-size limit; here RLIMIT_FSIZE of 16
    bytes, in a child process so the limit binds nothing else) is refused as
    "cannot write ... File too large", but the first 16 bytes stay on disk
    under the name the caller gave. A retry to the same path is refused as
    "already exists", and `infer_tree(fasta_path=...)` would read the
    truncated alignment. Both branches fail alike: without roots and under
    them. The positive control is in the same child: a write that fits under
    the limit succeeds, and the retry writes the whole text.
    """
    base = tmp_path.resolve()
    done = subprocess.run(
        [sys.executable, "-c", _PARTIAL_WRITE, str(base)],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    got = json.loads(done.stdout.strip().splitlines()[-1])
    for label in ("open", "roots"):
        path = str(base / f"{label}.fa")
        assert got[label]["small"] == ">a\nAC\n"
        assert got[label]["failed"] == (
            f"out_path: cannot write {path}: [Errno 27] File too large."
        )
        assert (got[label]["left"], got[label]["retried"], got[label]["whole"]) == (
            None,
            path,
            True,
        ), got[label]


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_an_engine_error_leaves_cwd_and_stdio_as_they_were(tmp_path, monkeypatch):
    """piqtree chdirs and swaps fds 1/2 for a call: an engine ERROR must undo both.

    `simulate_alignment` on a tree IQ-TREE refuses (mean branch length 10.5)
    fails inside the engine, after piqtree has changed directory and pointed
    fds 1/2 at /dev/null. Afterwards the process must be where it was, with
    the fds it had: a relative path resolves against the working directory,
    so a call left in piqtree's deleted temporary directory fails every later
    relative path. Sent twice (a repeated failure) and then followed by a
    `compare_trees` that reads a relative `trees_path`: the positive control
    that the process is still usable, with the exact comparison.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "trees.nwk").write_text(f"{TRUE_NEWICK}\n{TRUE_NEWICK}\n")
    over = "(a:10.5,b:10.5,c:10.5,d:10.5);"
    cwd, fds = os.getcwd(), _fds()
    with pytest.raises(ValueError) as direct:
        server.simulate_alignment(over, length=20, seed=1)
    assert (os.getcwd(), _fds()) == (cwd, fds)
    expected = dict(server.compare_trees(trees_path="trees.nwk"))
    assert expected["robinson_foulds"] == 0

    mcp = server.build_server()
    texts = []
    for _ in range(2):
        with pytest.raises(ToolError) as refused:
            anyio.run(
                mcp.call_tool, "simulate_alignment", {"newick": over, "length": 20}
            )
        texts.append(str(refused.value))
        assert (os.getcwd(), _fds()) == (cwd, fds)
    assert texts == [f"Error executing tool simulate_alignment: {direct.value}"] * 2
    after = anyio.run(mcp.call_tool, "compare_trees", {"trees_path": "trees.nwk"})
    assert after.structured_content == expected
    assert not server._ENGINE_LOCK.locked()


def test_piqtree_import_failure_is_not_cached_and_success_is(monkeypatch):
    """engine.piqtree(): unloaded, failed (stays unloaded), loaded (stays loaded).

    A failed import must not be remembered as a module, so a repeat fails the
    same way and a later working import succeeds; a successful one is kept, so
    a later broken `sys.modules` entry does not reach a caller. The positive
    control is the real module, returned and cached.
    """
    real = engine.piqtree()
    monkeypatch.setattr(engine, "_piqtree", None)
    monkeypatch.setitem(sys.modules, "piqtree", None)  # makes `import piqtree` fail
    for _ in range(2):
        with pytest.raises(RuntimeError) as missing:
            engine.piqtree()
        assert str(missing.value) == engine._INSTALL_HINT
        assert type(missing.value.__cause__) is ModuleNotFoundError
        assert engine._piqtree is None

    sys.modules["piqtree"] = real
    assert engine.piqtree() is real
    assert engine._piqtree is real
    sys.modules["piqtree"] = None
    assert engine.piqtree() is real


def test_roots_are_fixed_when_set_and_replaced_or_cleared_whole(tmp_path, monkeypatch):
    """set_roots: relative roots resolve once, at set time; a second set replaces.

    A root given relative is resolved against the working directory when it is
    set, not on every read: a chdir afterwards does not move it, so the same
    file stays readable and the same outside file stays refused. A second
    `set_roots` replaces the first rather than adding to it, and `None` goes
    back to the environment, here unset, so every path is open again.
    """
    monkeypatch.delenv(roots.ENV, raising=False)
    monkeypatch.setattr(roots, "_env_snapshot", None)
    base = tmp_path.resolve()
    for d in ("a", "b", "elsewhere"):
        (base / d).mkdir()
        (base / d / "x.fa").write_text(f">{d}\nACGT\n")
    a, b = str(base / "a"), str(base / "b")
    monkeypatch.chdir(base)
    try:
        roots.set_roots(["a"])
        monkeypatch.chdir(base / "elsewhere")
        assert roots.configured_roots() == [a]
        assert read_path(os.path.join(a, "x.fa"), "fasta_path") == ">a\nACGT\n"
        # "x.fa" here is elsewhere/x.fa: the cwd moved, the root did not.
        with pytest.raises(PathOutsideRootsError) as outside:
            read_path("x.fa", "fasta_path")
        assert str(outside.value) == (
            f"fasta_path: x.fa (relative paths resolve against the server's working "
            f"directory, {base / 'elsewhere'}) resolves to {base / 'elsewhere' / 'x.fa'}, "
            f"which is outside the configured roots [{a!r}]. This server only opens "
            f"files under those directories ({roots.ENV} / --root)."
        )

        roots.set_roots([b])
        assert roots.configured_roots() == [b]
        with pytest.raises(PathOutsideRootsError, match="outside the configured roots"):
            read_path(os.path.join(a, "x.fa"), "fasta_path")
        assert read_path(os.path.join(b, "x.fa"), "fasta_path") == ">b\nACGT\n"
    finally:
        roots.set_roots(None)
    assert roots.configured_roots() is None
    assert read_path("x.fa", "fasta_path") == ">elsewhere\nACGT\n"
