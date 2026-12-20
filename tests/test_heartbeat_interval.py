"""`PHYLOKIT_HEARTBEAT_S`: what the server reads, and what `join` is given.

`_with_heartbeat` waits on its helper thread with `worker.join(...)`.
`float()` reads "nan", "inf" and "1e300" without complaint, and `join` raises
on each (ValueError for NaN, OverflowError past `threading.TIMEOUT_MAX`) on
the caller's thread, after the helper thread has started the call and taken
the engine lock. So every tool call a client made failed, with "Invalid value
NaN (not a number)" or a masked crash, while the engine went on running a call
whose result nobody would receive.

Such an interval is now kept as written and sends no beat: `join` is given
None, which waits for the work to end. Text that is not a number is refused
by the variable's name at start, and a blank value means unset, as a blank
PHYLOKIT_ROOTS does. The client-level checks are in the audit suites
(`test_audit_config.py`, `test_audit_sharedstate.py`,
`test_audit_statemachine.py`).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading

import pytest

from phylokit_mcp import server

MESSAGE = (
    "PHYLOKIT_HEARTBEAT_S must be a number of seconds (e.g. 15), or 0 or less "
    "to send no heartbeat; got {raw!r}."
)


@pytest.mark.parametrize("raw", ["nan", "NaN", "inf", "+inf", "1e300"])
def test_an_interval_join_cannot_wait_is_read_as_given_and_sends_no_beat(raw):
    # Positive control: an interval join can take is the wait it is given.
    assert server._beat_wait(server._heartbeat_interval("15")) == 15.0
    value = server._heartbeat_interval(raw)
    assert repr(value) == repr(float(raw))
    assert server._beat_wait(value) is None


@pytest.mark.parametrize(
    ("raw", "value"),
    [("15", 15.0), ("0.25", 0.25), ("0", 0.0), ("-1", -1.0), ("-inf", -float("inf"))],
)
def test_an_interval_join_can_wait_or_an_off_switch_is_read_as_given(raw, value):
    assert server._heartbeat_interval(raw) == value


def test_the_largest_wait_join_accepts_is_accepted():
    raw = repr(threading.TIMEOUT_MAX)
    assert server._heartbeat_interval(raw) == threading.TIMEOUT_MAX
    assert server._beat_wait(threading.TIMEOUT_MAX) == threading.TIMEOUT_MAX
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
def test_join_itself_refuses_what_beat_wait_does_not_pass_it(timeout, error):
    """The line `_beat_wait` draws is `join`'s own, asked of a RUNNING thread.

    A finished thread is no evidence: Python 3.12's `join` returns at once for
    one, whatever the timeout. And on 3.12 a `join` that raises marks the
    running thread stopped (its bpo-45274 cleanup releases the thread's lock),
    so every later `join` of it returns at once too: one thread per value.
    """
    assert server._beat_wait(timeout) is None
    finished = threading.Event()
    t = threading.Thread(target=finished.wait)
    t.start()
    try:
        with pytest.raises(error):
            t.join(timeout)
    finally:
        finished.set()


@pytest.mark.parametrize("raw", ["15s", "fifteen", "1,5"])
def test_text_that_is_not_a_number_is_refused_by_the_variables_name(raw):
    assert server._heartbeat_interval("15") == 15.0
    with pytest.raises(ValueError) as exc:
        server._heartbeat_interval(raw)
    assert str(exc.value) == MESSAGE.format(raw=raw)


@pytest.mark.parametrize("raw", ["", "  ", "\t"])
def test_a_blank_interval_means_unset(raw):
    assert server._heartbeat_interval(raw) == server._heartbeat_interval(
        server._DEFAULT_HEARTBEAT
    )
    assert server._heartbeat_interval(raw) == 15.0


@pytest.mark.parametrize(
    ("raw", "shown"), [("nan", "nan"), ("inf", "inf"), ("0.25", "0.25"), ("", "15.0")]
)
def test_the_server_process_reads_the_variable_at_start(raw, shown):
    """The real boundary: a child process importing the server with the variable set."""

    def start(value: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable,
                "-c",
                "import phylokit_mcp.server as s; print(s.HEARTBEAT_S)",
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "PHYLOKIT_HEARTBEAT_S": value},
            timeout=120,
            check=False,
        )

    done = start(raw)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == shown
    # The refusal, in the same process boundary: by name, at start.
    bad = start("15s")
    assert bad.returncode != 0
    assert MESSAGE.format(raw="15s") in bad.stderr.strip().splitlines()[-1]
