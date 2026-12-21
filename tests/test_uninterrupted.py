"""`engine.uninterrupted`: a signal during an engine call is acted on after it.

piqtree puts the working directory and fds 1 and 2 back in a `finally`, and a
Python signal handler that raises inside it left them where they were. The
audit (`tests/test_audit_cancellation.py`) sends SIGINTs at a running search and
hits that `finally` by chance. Here the signal is raised from inside it, at the
same line on every run: the wrapper flushes `sys.stdout` first thing in the
`finally`, so a stdout whose `flush` raises the signal is the interrupt.
Nothing here waits or sleeps.
"""

from __future__ import annotations

import os
import shutil
import signal
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from phylokit_mcp import engine
from phylokit_mcp.alignment import parse_fasta, to_cogent3
from phylokit_mcp.inference import build_ml_tree, model_finder_stats
from phylokit_mcp.server import simulate_alignment

from .conftest import TRUE_NEWICK


class _Stopped(Exception):
    """Raised by a test's own signal handler."""


@pytest.fixture
def handlers():
    """The SIGINT and SIGTERM handlers, put back after the test."""
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    for signum, handler in before.items():
        signal.signal(signum, handler)


def test_a_handler_that_raises_runs_once_the_call_has_ended(handlers):
    ended = []

    def call(value, *, interrupts):
        for _ in range(interrupts):
            signal.raise_signal(signal.SIGINT)
        ended.append(value)
        return value

    # Positive control: with no signal, the call's own answer. And the control
    # on the harness: called directly, the same interrupt cuts the call short.
    assert engine.uninterrupted(call, "whole", interrupts=0) == "whole"
    with pytest.raises(KeyboardInterrupt):
        call("cut short", interrupts=1)
    assert ended == ["whole"]

    with pytest.raises(KeyboardInterrupt):
        engine.uninterrupted(call, "held", interrupts=2)
    assert ended == ["whole", "held"]
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_every_held_signal_reaches_its_own_handler_with_its_frame(handlers):
    """SIGTERM's handler raises, and SIGINT's must run all the same. A signal
    set to its default action is left alone: only Python handlers are held."""
    seen = []

    def stop(signum, frame):
        seen.append((signum, frame.f_code.co_name))
        raise _Stopped(signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    default = signal.getsignal(signal.SIGUSR1)
    assert default is signal.SIG_DFL

    def call():
        signal.raise_signal(signal.SIGTERM)
        signal.raise_signal(signal.SIGINT)
        assert signal.getsignal(signal.SIGUSR1) is default
        assert seen == []

    with pytest.raises(_Stopped):
        engine.uninterrupted(call)
    assert sorted(seen) == [(signal.SIGINT, "call"), (signal.SIGTERM, "call")]
    assert signal.getsignal(signal.SIGTERM) is stop
    assert signal.getsignal(signal.SIGINT) is stop


def test_the_calls_own_error_passes_and_the_handlers_are_put_back(handlers):
    def fail():
        raise _Stopped("the call's own")

    with pytest.raises(_Stopped, match="the call's own"):
        engine.uninterrupted(fail)
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_off_the_main_thread_the_call_runs_with_the_handlers_untouched(handlers):
    """The server's engine calls run on worker threads, where Python refuses to
    set a handler and never runs one."""
    got = []

    def call():
        return signal.getsignal(signal.SIGINT)

    worker = threading.Thread(target=lambda: got.append(engine.uninterrupted(call)))
    worker.start()
    worker.join()
    assert got == [signal.default_int_handler]
    # Positive control: on the main thread the same call sees it held.
    assert engine.uninterrupted(call) is not signal.default_int_handler


class _InterruptingStdout:
    """A stdout whose first flush inside piqtree's scratch directory raises
    SIGINT. The first flush there is the first line of the `finally`."""

    def __init__(self):
        self.fired = False

    def fileno(self) -> int:
        return 1

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        if not self.fired and Path.cwd().name.startswith("piqtree_"):
            self.fired = True
            signal.raise_signal(signal.SIGINT)


ENGINE_CALLS = {
    "build_tree": lambda seqs: build_ml_tree(seqs, "JC"),
    "search_again": lambda seqs: engine._search_again(
        to_cogent3(seqs), "JC", 1, "-st DNA", None
    ),
    "model_finder": lambda seqs: model_finder_stats(to_cogent3(seqs), 1),
    "simulate_alignment": lambda seqs: simulate_alignment(TRUE_NEWICK, length=20),
}


@pytest.mark.parametrize("name", sorted(ENGINE_CALLS))
def test_an_interrupt_inside_piqtrees_finally_leaves_the_process_as_it_was(
    name, handlers, easy_alignment, tmp_path, monkeypatch
):
    """Every call this package makes into IQ-TREE, on the real engine."""
    call = ENGINE_CALLS[name]
    seqs = parse_fasta(easy_alignment["fasta"])
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    home = os.getcwd()
    fds = {fd: os.fstat(fd) for fd in (1, 2)}
    saved = {fd: os.dup(fd) for fd in (1, 2)}
    stdout = _InterruptingStdout()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stdout", stdout)
            with pytest.raises(KeyboardInterrupt):
                call(seqs)
        assert stdout.fired
        assert os.getcwd() == home
        assert {fd: os.path.sameopenfile(fd, saved[fd]) for fd in (1, 2)} == {
            1: True,
            2: True,
        }
        assert {fd: os.fstat(fd).st_ino for fd in (1, 2)} == {
            fd: st.st_ino for fd, st in fds.items()
        }
        assert os.listdir(tmp_path) == []
    finally:
        # A broken state would break every later test in the session.
        for fd, dup in saved.items():
            os.dup2(dup, fd)
            os.close(dup)
        os.chdir(home)
        for leftover in os.listdir(tmp_path):
            shutil.rmtree(tmp_path / leftover, ignore_errors=True)
    # Positive control: the same call, not interrupted, answers.
    assert call(seqs) is not None
