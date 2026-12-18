"""`PHYLOKIT_HEARTBEAT_S` is checked when the server starts, not on each call.

`_with_heartbeat` waits on its helper thread with `worker.join(HEARTBEAT_S)`.
`float()` reads "nan", "inf" and "1e300" without complaint, and `join` then
raises (ValueError for NaN, OverflowError past `threading.TIMEOUT_MAX`) on the
caller's thread, after the helper thread has started the call and taken the
engine lock. So every tool call a client made failed, with "Invalid value NaN
(not a number)" or a masked crash, while the engine went on running a call
whose result nobody would receive: the outcome the function's docstring says
it was written to prevent. The server started normally, so nothing said why.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading

import pytest

from phylokit_mcp import server

MESSAGE = (
    "PHYLOKIT_HEARTBEAT_S must be a number of seconds, at most {max:.0f}, or 0 "
    "or less to send no heartbeat; got {raw!r}."
)


@pytest.mark.parametrize("raw", ["nan", "NaN", "inf", "+inf", "1e300"])
def test_an_interval_join_cannot_wait_is_refused(raw):
    with pytest.raises(ValueError) as exc:
        server._heartbeat_interval(raw)
    assert str(exc.value) == MESSAGE.format(max=threading.TIMEOUT_MAX, raw=raw)


@pytest.mark.parametrize(
    ("raw", "value"),
    [("15", 15.0), ("0.25", 0.25), ("0", 0.0), ("-1", -1.0), ("-inf", -float("inf"))],
)
def test_an_interval_join_can_wait_or_an_off_switch_is_read_as_given(raw, value):
    assert server._heartbeat_interval(raw) == value


def test_the_largest_wait_join_accepts_is_accepted():
    raw = repr(threading.TIMEOUT_MAX)
    assert server._heartbeat_interval(raw) == threading.TIMEOUT_MAX
    # The largest wait is one `join` takes, on a thread still running, as the
    # heartbeat's worker is: this returns once the thread ends.
    finished = threading.Event()
    t = threading.Thread(target=finished.wait)
    t.start()
    threading.Timer(0.05, finished.set).start()
    t.join(threading.TIMEOUT_MAX)
    assert not t.is_alive()


@pytest.mark.parametrize(
    ("timeout", "error"),
    [(threading.TIMEOUT_MAX * 2, OverflowError), (float("nan"), ValueError)],
    ids=["past TIMEOUT_MAX", "nan"],
)
def test_join_itself_refuses_what_the_interval_check_refuses(timeout, error):
    """The refusal's line is `join`'s own, asked of a RUNNING thread.

    A finished thread is no evidence: Python 3.12's `join` returns at once for
    one, whatever the timeout. And on 3.12 a `join` that raises marks the
    running thread stopped (its bpo-45274 cleanup releases the thread's lock),
    so every later `join` of it returns at once too: one thread per value.
    """
    finished = threading.Event()
    t = threading.Thread(target=finished.wait)
    t.start()
    try:
        with pytest.raises(error):
            t.join(timeout)
    finally:
        finished.set()


@pytest.mark.parametrize("raw", ["nan", "inf", "0.25"])
def test_the_server_process_reads_the_variable_at_start(raw):
    """The real boundary: a child process importing the server with the variable set."""
    env = {**os.environ, "PHYLOKIT_HEARTBEAT_S": raw}
    done = subprocess.run(
        [sys.executable, "-c", "import phylokit_mcp.server as s; print(s.HEARTBEAT_S)"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    if raw == "0.25":
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "0.25"
    else:
        assert done.returncode != 0
        assert MESSAGE.format(max=threading.TIMEOUT_MAX, raw=raw) in done.stderr
