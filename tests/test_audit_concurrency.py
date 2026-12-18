"""Concurrency audit: parallel calls, shared files, cancellation, interruption.

Every tool call takes `server._ENGINE_LOCK`, because piqtree's engine wrapper
chdirs into a temporary directory and points fds 1 and 2 at /dev/null for the
length of a call. `tests/test_concurrent_calls.py` covers parallel calls made
in-process (`mcp.call_tool`), which have no request and so never reach the
heartbeat. The tests here go through a real client session (`mcp.Client`
in-memory, or the server as a child process), where `_with_heartbeat` runs the
work on a helper thread and takes the lock there.

Two tests are strict xfails. Each one reproduces a defect in the current code;
its `reason` names the defect, and its docstring says what the caller sees.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from itertools import pairwise

import anyio
import anyio.to_thread
import pytest
from mcp import Client

from phylokit_mcp import msa, server
from phylokit_mcp.alignment import AlignmentError

from .conftest import TRUE_NEWICK

# Four rows, one of them short: every tree tool refuses it before the engine.
RAGGED = ">a\nACGTACGT\n>b\nACGTACG\n>c\nACGTACGT\n>d\nACGTACGT\n"
# Mean branch length 20: IQ-TREE's own refusal, raised from inside the engine
# wrapper, so the chdir and the fd swap are in effect when it fails.
LONG_NEWICK = "((A:20,B:20):20,(C:20,D:20):20);"
PAIR = {"newick_a": TRUE_NEWICK, "newick_b": TRUE_NEWICK}
# Only a hang guard: every wait below ends on a state, not on this.
HANG_S = 300


def _fd_identity(fd: int) -> tuple[int, int]:
    st = os.fstat(fd)
    return st.st_dev, st.st_ino


def _phylokit_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("phylokit-")]


def test_parallel_session_calls_each_get_their_own_answer_and_leave_the_process_intact(
    tmp_path, monkeypatch, fasta_easy
):
    """Eight calls sent together through one client session, with progress.

    Each one waits for the lock on its own helper thread while it heartbeats.
    Three read a RELATIVE `fasta_path`, which resolves against the server's
    working directory only if no engine call is inside piqtree's temporary
    directory at the time; one fails inside the engine (IQ-TREE's long-branch
    refusal), and one is refused before it. Afterwards the working directory,
    fds 1 and 2 and the lock are what they were, and every answer is the
    answer the same call gives on its own.
    """
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.01)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "aln.fasta").write_text(fasta_easy)

    expected_compare = dict(server.compare_trees(**PAIR))
    sim_args = {"newick": TRUE_NEWICK, "length": 100, "seed": 7}
    expected_sim = dict(server.simulate_alignment(**sim_args))
    with pytest.raises(AlignmentError) as ragged:
        server.infer_tree(fasta=RAGGED)
    with pytest.raises(ValueError) as long_branches:
        server.simulate_alignment(newick=LONG_NEWICK, length=50)
    assert str(long_branches.value).startswith(
        "IQ-TREE will not simulate along this tree: Extremely long mean branch length"
    )
    expected_alignment = dict(
        server.select_substitution_model(fasta_path="aln.fasta", top_n=1)["alignment"]
    )

    cwd = os.getcwd()
    fds = (_fd_identity(1), _fd_identity(2))

    calls = [
        ("infer_tree", {"fasta_path": "aln.fasta", "model": m, "replicates": 20})
        for m in ("JC", "K2P", "HKY")
    ] + [
        ("select_substitution_model", {"fasta_path": "aln.fasta", "top_n": 1}),
        ("compare_trees", PAIR),
        ("simulate_alignment", sim_args),
        ("simulate_alignment", {"newick": LONG_NEWICK, "length": 50}),
        ("infer_tree", {"fasta": RAGGED}),
    ]
    results: dict[int, object] = {}
    beats: dict[int, list[float]] = {i: [] for i in range(len(calls))}

    async def run() -> None:
        async with Client(server.build_server(), mode="legacy") as client:

            async def call(i: int, name: str, args: dict) -> None:
                async def on_progress(progress, total, message) -> None:
                    beats[i].append(progress)

                results[i] = await client.call_tool(
                    name, args, progress_callback=on_progress
                )

            # The lock is held until every call has sent a beat while queued,
            # so that each one's heartbeat is checked by state, not by how
            # long the calls ahead of it happened to take.
            lock = server._ENGINE_LOCK
            assert lock.acquire(blocking=False), "the engine lock is already held"
            held = True
            try:
                with anyio.fail_after(HANG_S):
                    async with anyio.create_task_group() as tg:
                        for i, (name, args) in enumerate(calls):
                            tg.start_soon(call, i, name, args)
                        while not all(beats.values()):
                            await anyio.sleep(0.005)
                        lock.release()
                        held = False
            finally:
                if held:
                    lock.release()

    anyio.run(run)

    # Positive control: every valid call answered, with its own answer.
    assert sorted(results) == list(range(len(calls)))
    for i in range(4):
        assert not results[i].is_error, results[i]
        assert results[i].structured_content["alignment"] == expected_alignment
    assert [results[i].structured_content["model"] for i in range(3)] == [
        "JC",
        "K2P",
        "HKY",
    ]
    assert results[4].structured_content == expected_compare
    assert results[5].structured_content == expected_sim

    # The refusals, whole, and only to their own calls.
    assert results[6].is_error
    assert [c.text for c in results[6].content] == [
        f"Error executing tool simulate_alignment: {long_branches.value}"
    ]
    assert results[7].is_error
    assert [c.text for c in results[7].content] == [
        f"Error executing tool infer_tree: {ragged.value}"
    ]

    # The process is as it was.
    assert os.getcwd() == cwd
    assert (_fd_identity(1), _fd_identity(2)) == fds
    assert not server._ENGINE_LOCK.locked()
    assert _phylokit_threads() == []
    # Every call sent heartbeats while queued, and each call's values increase.
    assert all(beats.values()), beats
    for values in beats.values():
        assert all(a < b for a, b in pairwise(values)), values


# The child for the cross-process race. It says "ready", waits for one line on
# stdin so every child starts writing at the same moment, then reports per path
# either "ok:<returned path>" or the refusal text.
_RACER = """
import json, sys
from phylokit_mcp.inputs import InputFileError, write_new_file
ident, paths = sys.argv[1], json.loads(sys.argv[2])
text = (ident + "\\n") * 20000
print("ready", flush=True)
sys.stdin.readline()
out = []
for p in paths:
    try:
        out.append("ok:" + write_new_file(p, text, "out_path"))
    except InputFileError as exc:
        out.append(str(exc))
print(json.dumps(out), flush=True)
"""


@pytest.mark.parametrize("with_roots", [False, True], ids=["unrestricted", "roots"])
def test_processes_racing_for_one_out_path_leave_one_whole_file_each(
    tmp_path, with_roots
):
    """Six server processes write the same twenty new paths at once.

    `write_new_file` promises a path is never overwritten, atomically, so two
    servers (two clients, or two sessions of one) given the same `out_path`
    must end with exactly one writer's whole text, and every other writer
    refused by name. A check-then-write would let two succeed, and their text
    would interleave or one would silently replace the other.
    """
    out = tmp_path / "out"
    out.mkdir()
    real_out = os.path.realpath(out)
    paths = [str(out / f"aln{i}.fasta") for i in range(20)]
    env = dict(os.environ)
    env.pop("PHYLOKIT_ROOTS", None)
    if with_roots:
        env["PHYLOKIT_ROOTS"] = str(tmp_path)
    idents = [f"writer{k}" for k in range(6)]
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _RACER, ident, json.dumps(paths)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            text=True,
        )
        for ident in idents
    ]
    try:
        for p in procs:
            assert p.stdout.readline() == "ready\n"
        for p in procs:
            p.stdin.write("go\n")
            p.stdin.flush()
        reports = [json.loads(p.stdout.readline()) for p in procs]
    finally:
        for p in procs:
            p.stdin.close()
            p.wait(HANG_S)
    assert [p.returncode for p in procs] == [0] * len(procs)

    for j, path in enumerate(paths):
        outcomes = [r[j] for r in reports]
        winners = [k for k, o in enumerate(outcomes) if o.startswith("ok:")]
        # Positive control: the path was written, by exactly one process, and
        # it reports where the file is.
        assert len(winners) == 1, outcomes
        (w,) = winners
        assert outcomes[w] == f"ok:{os.path.join(real_out, f'aln{j}.fasta')}"
        # Every other process was refused, by name, and nothing was merged.
        refusal = (
            f"out_path: {path} already exists; give a new path (it is never "
            "overwritten)."
        )
        assert [o for k, o in enumerate(outcomes) if k != w] == [refusal] * (
            len(procs) - 1
        )
        with open(path) as fh:
            assert fh.read() == f"{idents[w]}\n" * 20000
    assert sorted(os.listdir(out)) == sorted(f"aln{i}.fasta" for i in range(20))


@pytest.mark.skipif(shutil.which("mafft") is None, reason="needs MAFFT on PATH")
def test_parallel_align_sequences_to_one_out_path_write_it_once(tmp_path, monkeypatch):
    """Two `align_sequences` calls in one turn, both naming the same new file.

    One writes the alignment and says where; the other is refused with the
    whole reason, and the file holds the first call's alignment unchanged.
    """
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.01)
    seqs = {
        "a": "ACGTACGTTTGACCA",
        "b": "ACGTACGTTGACCA",
        "c": "ACGAACGTTTGACCAG",
        "d": "ACGTACTTTGACCA",
    }
    unaligned = "".join(f">{k}\n{v}\n" for k, v in seqs.items())
    want = "".join(f">{k}\n{v}\n" for k, v in msa.align(seqs).items())
    target = tmp_path / "aligned.fasta"
    results: list = []

    async def run() -> None:
        async with Client(server.build_server(), mode="legacy") as client:

            async def call() -> None:
                async def on_progress(*_a) -> None:
                    pass

                results.append(
                    await client.call_tool(
                        "align_sequences",
                        {"fasta": unaligned, "out_path": str(target)},
                        progress_callback=on_progress,
                    )
                )

            with anyio.fail_after(HANG_S):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(call)
                    tg.start_soon(call)

    anyio.run(run)

    ok = [r for r in results if not r.is_error]
    refused = [r for r in results if r.is_error]
    assert len(ok) == 1 and len(refused) == 1, results
    assert ok[0].structured_content["written_to"] == os.path.realpath(target)
    assert ok[0].structured_content["fasta"] is None
    refusal = (
        f"Error executing tool align_sequences: out_path: {target} already "
        "exists; give a new path (it is never overwritten)."
    )
    assert [c.text for c in refused[0].content] == [refusal]
    assert target.read_text() == want
    assert not server._ENGINE_LOCK.locked()


def test_a_call_its_client_cancels_while_queued_frees_the_lock_and_the_next_call_answers(
    monkeypatch,
):
    """Cancel a call while it waits for the lock, then call again.

    The cancelled call's work has a helper thread waiting on the lock. Once the
    lock is free that thread runs and ends: no helper thread or worker-thread
    slot is left behind, the lock is free, and the next call returns the same
    answer a call made on its own does.
    """
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.01)
    expected = dict(server.compare_trees(**PAIR))
    lock = server._ENGINE_LOCK
    limiter = anyio.to_thread.current_default_thread_limiter
    beats: list[float] = []
    seen: dict[str, object] = {}

    async def run():
        async with Client(server.build_server(), mode="legacy") as client:
            assert lock.acquire(blocking=False), "the engine lock is already held"
            try:

                async def on_progress(progress, *_a) -> None:
                    beats.append(progress)

                # The hang guard is outside the scope the test cancels, so a
                # heartbeat that never fires fails here instead of spinning.
                with anyio.fail_after(HANG_S):
                    with anyio.CancelScope() as scope:
                        async with anyio.create_task_group() as tg:

                            async def cancel_after_three_beats() -> None:
                                while len(beats) < 3:
                                    await anyio.sleep(0.005)
                                scope.cancel()

                            tg.start_soon(cancel_after_three_beats)
                            await client.call_tool(
                                "compare_trees", PAIR, progress_callback=on_progress
                            )
                seen["cancelled"] = scope.cancelled_caught
                seen["helpers_while_held"] = [t.name for t in _phylokit_threads()]
            finally:
                lock.release()
            for t in _phylokit_threads():
                await anyio.to_thread.run_sync(t.join, HANG_S)
            with anyio.fail_after(HANG_S):
                while limiter().borrowed_tokens:
                    await anyio.sleep(0.005)
            # Checked before the next call: a call queued behind a lock nobody
            # releases blocks a thread that no cancellation can reach, and the
            # client would wait on it forever.
            seen["locked_after"] = lock.locked()
            if seen["locked_after"]:
                return None
            return await client.call_tool("compare_trees", PAIR)

    after = anyio.run(run)

    assert seen["cancelled"] is True
    assert seen["helpers_while_held"] == ["phylokit-compare_trees"]
    assert seen["locked_after"] is False
    # Positive control: the next call answers in full.
    assert not after.is_error
    assert after.structured_content == expected
    assert _phylokit_threads() == []
    assert not lock.locked()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "server._with_heartbeat runs inside anyio's 40-thread worker pool, so "
        "calls queued past the 40th send no progress while they wait"
    ),
)
def test_every_queued_call_heartbeats_even_past_the_worker_thread_limit(monkeypatch):
    """server.py:19-20 promises progress "while it runs or queues for the lock".

    The heartbeat loop lives on the `anyio.to_thread` worker MCPServer gives a
    sync tool, and anyio lends at most 40 of those at once (its default
    limiter). With the engine busy, the 41st and later calls of one turn wait
    for a worker slot with nothing to send their progress: they are silent for
    as long as the call ahead of them runs (hours, for an `infer_tree` on 89
    taxa), and a client with an idle timeout aborts them while every earlier
    call keeps beating. Reproduced: with the lock held, 42 `compare_trees`
    calls, the first 40 sent 5 beats each and calls 40 and 41 sent none.
    """
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.01)
    expected = dict(server.compare_trees(**PAIR))
    lock = server._ENGINE_LOCK
    beats: dict[int, int] = {}
    results: dict[int, object] = {}
    silent: list[int] = []
    sizes: dict[str, int] = {}

    async def run() -> None:
        # anyio's limiter belongs to the running loop, so it is read here.
        slots = int(anyio.to_thread.current_default_thread_limiter().total_tokens)
        n = sizes["n"] = slots + 2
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
                    # Wait until as many calls as there are worker slots have
                    # each sent three beats: by then every queued call has had
                    # three heartbeat intervals to send its first.
                    with anyio.fail_after(HANG_S):
                        while sum(1 for b in beats.values() if b >= 3) < slots:
                            await anyio.sleep(0.005)
                    silent.extend(i for i, b in beats.items() if b == 0)
                    lock.release()
                    held = False
            finally:
                if held:
                    lock.release()

    anyio.run(run)

    # Positive control: every call, the silent ones included, answers in full
    # once the lock is free.
    n = sizes["n"]
    assert sorted(results) == list(range(n))
    assert all(r.structured_content == expected for r in results.values())
    assert not lock.locked()
    # The defect: some calls were queued and silent.
    assert silent == []


_INIT = {
    "jsonrpc": "2.0",
    "id": 0,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "audit", "version": "0"},
    },
}


@pytest.mark.xfail(
    strict=True,
    reason=(
        "SIGTERM during an engine call leaves piqtree's scratch directory "
        "(checkpoint, log, tree files) in TMPDIR"
    ),
)
def test_sigterm_during_an_engine_call_leaves_no_scratch_directory(
    tmp_path, fasta_easy
):
    """A stdio MCP client shuts a server down by closing stdin and then sending
    SIGTERM (the MCP lifecycle). While a tool runs, the server does not stop on
    the closed stdin: the call runs on. SIGTERM then ends the process with
    Python's default action, so the `finally` in piqtree's engine wrapper,
    which removes its `piqtree_*` working directory, never runs. Reproduced on
    `infer_tree(support_method="ufboot", replicates=10000)`: the directory
    stayed, holding `build_tree_1.ckp.gz`, `.log`, `.treefile`, `.bionj` and
    `.mldist` for the caller's alignment, and every interrupted call adds one.
    (Closing stdin first changes nothing: a 1000-replicate nonparametric call
    was still running 60 s after it, and SIGKILL leaves the same directory.)
    This test sends SIGTERM alone, as a client does once its wait runs out.
    """
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    env = dict(os.environ, TMPDIR=str(scratch))
    proc = subprocess.Popen(
        [sys.executable, "-m", "phylokit_mcp.server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        text=True,
    )

    def send(message: dict) -> None:
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()

    def ufboot(i: int, replicates: int) -> dict:
        args = {
            "fasta": fasta_easy,
            "model": "JC",
            "support_method": "ufboot",
            "replicates": replicates,
        }
        params = {"name": "infer_tree", "arguments": args}
        return {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": params}

    try:
        send(_INIT)
        assert json.loads(proc.stdout.readline())["id"] == 0
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        # Positive control: a call that runs to the end leaves nothing behind.
        send(ufboot(1, 1000))
        done = json.loads(proc.stdout.readline())
        assert done["id"] == 1
        assert done["result"]["isError"] is False
        assert done["result"]["structuredContent"]["support"]["replicates"] == 1000
        assert os.listdir(scratch) == []

        # A call of about two seconds; signal it once its directory exists.
        send(ufboot(2, 10000))
        deadline = time.monotonic() + HANG_S
        while not os.listdir(scratch):
            assert proc.poll() is None, "the server exited during the call"
            assert time.monotonic() < deadline, "the engine call never started"
            time.sleep(0.005)
        running = os.listdir(scratch)
        proc.send_signal(signal.SIGTERM)
        proc.wait(HANG_S)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert len(running) == 1 and running[0].startswith("piqtree_"), running
    assert os.listdir(scratch) == []
