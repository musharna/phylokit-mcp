"""A burst of tool calls is capped at anyio's worker-thread limit, and every
call in it still sends progress.

Review of #211: its first fix for the 41st call's silence gave every call a
worker thread of its own (`anyio.CapacityLimiter(1)` per call), so the pool's
cap of 40 was gone and a burst of N calls held N threads, each blocked on
`_ENGINE_LOCK` for as long as the call ahead ran. `_as_tool` now keeps the
shared pool, and a call waiting for a thread beats from the event loop until
its thread starts and `_with_heartbeat` takes over.
"""

from __future__ import annotations

import threading
from itertools import pairwise

import anyio
import anyio.to_thread
from mcp import Client
from mcp.server.mcpserver import MCPServer

from phylokit_mcp import server

from .conftest import TRUE_NEWICK

PAIR = {"newick_a": TRUE_NEWICK, "newick_b": TRUE_NEWICK}
# Only a hang guard: every wait below ends on a state, not on this.
HANG_S = 300


def _helpers(name: str) -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == f"phylokit-{name}"]


def test_a_burst_past_the_thread_limit_holds_no_more_threads_and_every_call_beats(
    monkeypatch,
):
    """With the engine lock held, the pool's limit plus two `compare_trees`
    calls: each call beats, the queued ones too, while no more calls hold a
    worker thread (and its heartbeat helper) than the limit. Seen failing on
    the per-call limiter: 42 helper threads for a limit of 40. Positive
    control: once the lock is free every call answers in full."""
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.01)
    expected = dict(server.compare_trees(**PAIR))
    lock = server._ENGINE_LOCK
    beats: dict[int, int] = {}
    results: dict[int, object] = {}
    seen: dict[str, int] = {}

    async def run() -> None:
        limiter = anyio.to_thread.current_default_thread_limiter()
        slots = int(limiter.total_tokens)
        n = seen["n"] = slots + 2
        beats.update({i: 0 for i in range(n)})
        async with Client(server.build_server(), mode="legacy") as client:
            assert lock.acquire(blocking=False), "the engine lock is already held"
            held = True

            async def call(i: int) -> None:
                async def on_progress(*_a) -> None:
                    beats[i] += 1

                results[i] = await client.call_tool(
                    "compare_trees", PAIR, progress_callback=on_progress
                )

            try:
                async with anyio.create_task_group() as tg:
                    for i in range(n):
                        tg.start_soon(call, i)
                    with anyio.fail_after(HANG_S):
                        while min(beats.values()) < 3:
                            await anyio.sleep(0.005)
                    seen["slots"] = slots
                    seen["helpers"] = len(_helpers("compare_trees"))
                    seen["borrowed"] = int(limiter.borrowed_tokens)
                    lock.release()
                    held = False
            finally:
                if held:
                    lock.release()

    anyio.run(run)

    n = seen["n"]
    assert sorted(results) == list(range(n))
    assert all(r.structured_content == expected for r in results.values())
    assert min(beats.values()) >= 3
    assert not server._ENGINE_LOCK.locked()
    # The cap: as many calls hold a thread as the pool lends, and no more.
    assert seen["helpers"] == seen["slots"], seen
    assert seen["borrowed"] == seen["slots"], seen


def test_a_queued_calls_progress_rises_across_the_wait_for_a_thread(monkeypatch):
    """A call that waits for a worker thread, then runs: its beats name both
    stages and their values only increase, as the protocol requires of one
    progress token. Seen failing with `_with_heartbeat` counting from its own
    start: the first beat after the thread started went back to ~0.01.

    The pool is cut to one thread for this loop (anyio's limiter is per
    event loop), and two calls of a tool that waits on an Event go in, so the
    second queues behind the first."""
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.01)
    gates = {"first": threading.Event(), "second": threading.Event()}

    def hold(which: str) -> str:
        assert gates[which].wait(HANG_S), f"{which} was never released"
        return which

    mcp = MCPServer("queued")
    mcp.tool(structured_output=True)(server._as_tool(hold))
    sent: dict[str, list[tuple[float, str]]] = {"first": [], "second": []}
    results: dict[str, object] = {}

    def stage(which: str, word: str) -> int:
        return sum(1 for _, m in sent[which] if word in m)

    async def run() -> None:
        anyio.to_thread.current_default_thread_limiter().total_tokens = 1
        async with Client(mcp, mode="legacy") as client:

            async def call(which: str) -> None:
                async def on_progress(progress, _total, message) -> None:
                    sent[which].append((progress, message or ""))

                results[which] = await client.call_tool(
                    "hold", {"which": which}, progress_callback=on_progress
                )

            async with anyio.create_task_group() as tg:
                tg.start_soon(call, "first")
                with anyio.fail_after(HANG_S):
                    while stage("first", "still running") < 1:
                        await anyio.sleep(0.005)
                tg.start_soon(call, "second")
                with anyio.fail_after(HANG_S):
                    while stage("second", "queued") < 3:
                        await anyio.sleep(0.005)
                gates["first"].set()
                with anyio.fail_after(HANG_S):
                    while stage("second", "still running") < 3:
                        await anyio.sleep(0.005)
                gates["second"].set()

    anyio.run(run)

    # Positive control: both calls answer.
    assert results["first"].structured_content == {"result": "first"}
    assert results["second"].structured_content == {"result": "second"}
    # The second call beat while queued, then while running, rising throughout.
    messages = [m for _, m in sent["second"]]
    last_queued = max(i for i, m in enumerate(messages) if "queued" in m)
    assert all("still running" in m for m in messages[last_queued + 1 :])
    values = [v for v, _ in sent["second"]]
    assert all(b > a for a, b in pairwise(values)), values
