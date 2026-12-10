"""`server._with_heartbeat`, compared exactly: what each beat sends, which
thread runs the call, and what reaches the caller when something fails.

The nightly mutation run (#51) left 19 of its 52 mutants alive. An in-process
`mcp.call_tool` has a Context with no request, so it returns at the first
line; the one direct test drove the loop but matched a fragment of the failure
message; and `tests/test_mcp_protocol.py`, which watches real beats arrive,
runs the server in a child process that imports the package from the checkout,
where no mutant is ever active. So no test read a beat's value, total or
message, the helper thread's name or daemon flag, or an interval of exactly 0.

The stand-ins are as small as the checks allow. The Context is the SDK's own,
so `Context.report_progress` is the real one: only the session under it,
which would write the notification to the wire, records it instead. The clock
is a list of readings, so each beat's value is known in advance. The last test
drives the real thing end to end in this process: an SDK client, the server's
own request handling, and a real notification for every beat.
"""

from __future__ import annotations

import threading
import types
from itertools import pairwise

import anyio
import anyio.to_thread
import pytest
from mcp import Client
from mcp.server.mcpserver import Context

from phylokit_mcp import server
from phylokit_mcp.alignment import AlignmentError

from .conftest import TRUE_NEWICK

RAGGED = ">a\nACGTACGTAA\n>b\nACGTACGT\n>c\nTCGAACGTAA\n>d\nTCGAACGTAA\n"

# An interval no call in this file comes near, and the bound on every wait in it.
QUIET_S = 30.0


class Abort(BaseException):
    """Not an Exception: the helper thread hands back even this."""


class Clock:
    """`time` as `_with_heartbeat` reads it: each `monotonic()` is the next reading."""

    def __init__(self, *readings: float) -> None:
        self.readings = list(readings)

    def monotonic(self) -> float:
        assert self.readings, "the clock was read more often than this test allows"
        return self.readings.pop(0)


class Session:
    """The session under a real Context: records each beat instead of sending it.

    `on_send(n)` runs once the n-th beat is recorded; `fail`, if given, is then
    raised in place of a send.
    """

    def __init__(self, on_send=None, fail: BaseException | None = None) -> None:
        self.sent: list[tuple] = []
        self.on_send = on_send
        self.fail = fail

    async def report_progress(self, progress, total=None, message=None) -> None:
        self.sent.append((progress, total, message))
        if self.on_send is not None:
            self.on_send(len(self.sent))
        if self.fail is not None:
            raise self.fail


class Work:
    """A call that runs until a beat ends it, then returns "tree"."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.thread: threading.Thread | None = None

    def __call__(self) -> str:
        self.thread = threading.current_thread()
        self.started.set()
        assert self.release.wait(QUIET_S), "the beat that ends this call never came"
        return "tree"

    def end(self) -> None:
        """Let the call return, and wait until its thread has: no beat can follow."""
        assert self.started.wait(QUIET_S)
        self.release.set()
        assert self.thread is not None
        self.thread.join(QUIET_S)
        assert not self.thread.is_alive()


def context_with(session: Session) -> Context:
    """The SDK's Context, with a request behind it whose session is `session`."""
    return Context(request_context=types.SimpleNamespace(session=session))


def on_a_worker(fn):
    """Run `fn` as the server does, on an anyio worker thread, so a beat can be sent."""
    return anyio.run(anyio.to_thread.run_sync, fn)


def test_with_no_one_to_tell_the_call_runs_inline_and_nothing_is_sent(monkeypatch):
    """No context, a context with no request, or an interval of 0 or below.

    Each runs the call on the caller's own thread and sends nothing. 0 is the
    edge: run there, the loop would `join(0)` and send a beat on every pass, as
    fast as it can go. The positive control is a context with a request and an
    interval above 0, which runs the same call on a helper thread.
    """
    session = Session()
    caller = threading.current_thread()

    def run(ctx) -> list[threading.Thread]:
        ran_on: list[threading.Thread] = []

        def call() -> str:
            ran_on.append(threading.current_thread())
            return "tree"

        assert server._with_heartbeat(call, ctx, "infer_tree") == "tree"
        return ran_on

    for case, ctx, interval in [
        ("no context", None, QUIET_S),
        ("a context with no request", Context(), QUIET_S),
        ("an interval of 0", context_with(session), 0.0),
        ("an interval below 0", context_with(session), -1.0),
    ]:
        monkeypatch.setattr(server, "HEARTBEAT_S", interval)
        assert run(ctx) == [caller], case

    monkeypatch.setattr(server, "HEARTBEAT_S", QUIET_S)
    [helper] = run(context_with(session))
    assert helper is not caller
    assert session.sent == []


def test_the_call_runs_on_a_daemon_thread_named_for_the_tool(monkeypatch):
    """Named `phylokit-<tool>` and a daemon, whoever starts it.

    The name is how the engine call is found in a thread dump; a daemon is not
    waited for at interpreter exit. The caller here is not a daemon, and nor is
    the server's (anyio's worker threads take the flag of the thread that starts
    them), so a helper that took its caller's flag instead of setting its own
    would not be one. The call returns only once the helper has finished, and a
    call that ends before the first interval sends no beat.
    """
    monkeypatch.setattr(server, "HEARTBEAT_S", QUIET_S)
    session = Session()
    seen: dict = {}

    def call() -> str:
        seen["helper"] = threading.current_thread()
        return "tree"

    def caller() -> None:
        try:
            seen["out"] = server._with_heartbeat(
                call, context_with(session), "infer_tree"
            )
            seen["helper_alive_at_return"] = seen["helper"].is_alive()
        except BaseException as exc:  # noqa: BLE001 - re-raised below, on the test's thread
            seen["error"] = exc

    thread = threading.Thread(target=caller, daemon=False)
    thread.start()
    thread.join(QUIET_S)
    assert not thread.is_alive()
    if "error" in seen:
        raise seen["error"]
    helper = seen["helper"]
    assert seen["out"] == "tree"
    assert helper is not thread and not thread.daemon
    assert (helper.name, helper.daemon) == ("phylokit-infer_tree", True)
    assert seen["helper_alive_at_return"] is False
    assert session.sent == []


def test_each_beat_sends_the_seconds_elapsed_and_says_so(monkeypatch):
    """Two beats, read off the clock at 1.375 s and 2.625 s, compared whole.

    The value is the elapsed seconds, unrounded; the total is None, since the
    length of a call is not known in advance; the message names the tool and
    the whole seconds. The call ends inside the second beat, so there are
    exactly two, and the call's own value comes back.
    """
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.01)
    monkeypatch.setattr(server, "time", Clock(100.0, 101.375, 102.625))
    work = Work()
    session = Session(on_send=lambda n: work.end() if n == 2 else None)

    out = on_a_worker(
        lambda: server._with_heartbeat(work, context_with(session), "infer_tree")
    )

    assert out == "tree"
    assert session.sent == [
        (1.375, None, "infer_tree still running, 1 s"),
        (2.625, None, "infer_tree still running, 3 s"),
    ]


def test_beats_closer_than_a_tenth_of_a_second_still_increase(monkeypatch):
    """Readings 1/16 s apart send two values 1/16 s apart, not one value twice.

    The protocol requires each progress value to exceed the one before. Rounded
    to a tenth of a second, two beats less than 0.1 s apart could send the same
    value: with the interval at 0.05 s, an SDK client in this process received
    0.1, 0.1, 0.2. The message still gives whole seconds. The positive control
    is a pair of readings a whole second apart, which reads the same either way.
    """
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.05)

    def beats(*readings: float) -> list[tuple]:
        monkeypatch.setattr(server, "time", Clock(*readings))
        work = Work()
        session = Session(on_send=lambda n: work.end() if n == 2 else None)
        out = on_a_worker(
            lambda: server._with_heartbeat(work, context_with(session), "infer_tree")
        )
        assert out == "tree"
        return session.sent

    assert beats(100.0, 101.0, 102.0) == [
        (1.0, None, "infer_tree still running, 1 s"),
        (2.0, None, "infer_tree still running, 2 s"),
    ]
    assert beats(100.0, 100.0625, 100.125) == [
        (0.0625, None, "infer_tree still running, 0 s"),
        (0.125, None, "infer_tree still running, 0 s"),
    ]


def test_a_beat_that_cannot_be_sent_fails_the_call_with_the_whole_reason(monkeypatch):
    """The error names the tool, the time and the cause, and chains the cause.

    The call ends while the beat is being sent, so there is exactly one, and
    the send then fails. That the error waits for a call still running is
    `tests/test_concurrent_calls.py`'s check. The positive control is in the
    same test: the same call with a session that sends returns its value.
    """
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.01)
    gone = ConnectionResetError("client went away")

    monkeypatch.setattr(server, "time", Clock(100.0, 101.375))
    work = Work()
    session = Session(on_send=lambda n: work.end(), fail=gone)
    with pytest.raises(RuntimeError) as caught:
        on_a_worker(
            lambda: server._with_heartbeat(work, context_with(session), "infer_tree")
        )
    assert str(caught.value) == (
        "infer_tree: progress notification failed after 1 s "
        "(ConnectionResetError: client went away); the call ran to completion "
        "but its result was not returned."
    )
    assert caught.value.__cause__ is gone
    assert session.sent == [(1.375, None, "infer_tree still running, 1 s")]

    monkeypatch.setattr(server, "time", Clock(100.0, 101.375))
    work = Work()
    session = Session(on_send=lambda n: work.end())
    out = on_a_worker(
        lambda: server._with_heartbeat(work, context_with(session), "infer_tree")
    )
    assert out == "tree"
    assert session.sent == [(1.375, None, "infer_tree still running, 1 s")]


def test_what_the_call_raises_reaches_the_caller_as_itself(monkeypatch):
    """A refusal, and even a BaseException, arrive on the caller's thread unchanged.

    The refusal has to arrive as the ValueError it is: the tool wrapper turns
    only a ValueError into a message the client reads, and anything else into a
    bare "Error executing tool". The positive control is the same context with a
    call that returns.
    """
    monkeypatch.setattr(server, "HEARTBEAT_S", QUIET_S)
    session = Session()
    ctx = context_with(session)

    refusal = AlignmentError("Sequences are not all the same length.")

    def refuse() -> str:
        raise refusal

    with pytest.raises(AlignmentError) as refused:
        server._with_heartbeat(refuse, ctx, "infer_tree")
    assert refused.value is refusal

    stop = Abort("stop")

    def abort() -> str:
        raise stop

    with pytest.raises(Abort) as aborted:
        server._with_heartbeat(abort, ctx, "infer_tree")
    assert aborted.value is stop

    assert server._with_heartbeat(lambda: "tree", ctx, "infer_tree") == "tree"
    assert session.sent == []


def test_a_real_client_hears_every_beat_and_reads_a_refusal_whole(monkeypatch):
    """The SDK end to end in this process: client, request handling, notifications.

    `compare_trees` queues behind the engine lock, which this test holds until
    the client has heard three beats: the wait is when a client with an idle
    timeout needs them. Every beat has no total and says how long, the values
    only increase, and the trees' comparison then arrives whole. A ragged
    alignment sent through the same client is refused, and the refusal's whole
    text reaches the client, where a crash would show only "Error executing tool".
    """
    # Under 0.1 s, where values rounded to a tenth of a second repeated.
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.05)
    pair = {"newick_a": TRUE_NEWICK, "newick_b": TRUE_NEWICK}
    expected = dict(server.compare_trees(**pair))
    with pytest.raises(AlignmentError) as direct:
        server.infer_tree(fasta=RAGGED)
    reason = str(direct.value)

    lock = server._ENGINE_LOCK
    beats: list[tuple] = []

    async def run():
        async with Client(server.build_server(), mode="legacy") as client:
            assert lock.acquire(blocking=False), "the engine lock is already held"
            held = True

            async def on_progress(progress, total, message) -> None:
                nonlocal held
                beats.append((progress, total, message))
                if len(beats) == 3 and held:
                    held = False
                    lock.release()

            try:
                with anyio.fail_after(QUIET_S):
                    compared = await client.call_tool(
                        "compare_trees", pair, progress_callback=on_progress
                    )
            finally:
                if held:
                    lock.release()
            # Checked before the next call: a heartbeat that never stops after
            # the work ends would hold that call, and this client, forever.
            assert not compared.is_error, compared
            refused = await client.call_tool("infer_tree", {"fasta": RAGGED})
            return compared, refused

    compared, refused = anyio.run(run)

    assert compared.structured_content == expected
    assert len(beats) >= 3, beats
    values = [progress for progress, _, _ in beats]
    assert all(a < b for a, b in pairwise(values)), values
    assert [total for _, total, _ in beats] == [None] * len(beats)
    assert [message for _, _, message in beats] == [
        f"compare_trees still running, {round(v)} s" for v in values
    ]

    assert refused.is_error
    assert len(refused.content) == 1 and reason in refused.content[0].text, refused
    assert not lock.locked()
