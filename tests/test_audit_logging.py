"""Audit: what the server logs on success and on failure, and what it must not.

phylokit-mcp has no logging of its own. Every line in its log comes from the
MCP SDK's `MCPServer`, which logs to stderr (fd 2) under the logger
`mcp.server.mcpserver.server`:

- a refusal (a ValueError, which `_surfaces_refusals` turns into ToolError) at
  INFO, as `Tool %r failed: %r`, with no traceback;
- arguments that fail the input schema at INFO, as `Tool %r rejected
  arguments: %r`, naming the fields and never their values;
- a crash (anything else) at ERROR via `logger.exception`, with the traceback,
  while the client is told only `Error executing tool <name>`.

For a crash the log is the only place the reason survives, so these tests pin
that it does survive, with enough context to act on: the tool's name, the
original exception and its message, and the frame that raised it, even though
the call ran on `_with_heartbeat`'s helper thread. They also pin the other
direction: what the caller sends (taxon names, file paths, file contents that
are not FASTA, a value that failed validation) does not reach the log on the
paths that promise it will not.

The in-process tests drive a real `Client` against `build_server()`, because the
logging happens in the SDK's request handler, not in the tool functions a direct
call reaches. The two `stdio` tests launch the real entry point and read its
real stderr: a log is another process's file layout, and a fixture would only
encode what the handler is believed to write.

MAFFT is replaced by a shell script on PATH where a test needs it to fail on
demand. The script aligns nothing: it returns its input, which is a valid
alignment of equal-length ungapped rows, and fails with exit 3 and a known
stderr line when the input holds the `boom` row. It keys on the residues, not
the name: `msa.align` gives MAFFT positional stand-in names, never the
caller's.
"""

from __future__ import annotations

import json
import logging
import os
import re
import selectors
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, TextIO

import anyio
import pytest
from mcp.client.client import Client

from phylokit_mcp import server
from phylokit_mcp.msa import MafftFailedError

from .conftest import TRUE_NEWICK

SDK_LOGGER = "mcp.server.mcpserver.server"

# Equal length and ungapped, so the fake MAFFT's echo is a valid alignment of
# them and `msa.align`'s checks (names, order, residues) all pass.
ROWS = {
    "Danio_PII_7741": "ACGTACGTAAGG",
    "b": "ACGTACGTTAGG",
    "c": "TCGAACGTAAGC",
    "d": "TCGAACGTATGC",
}
FASTA = "".join(f">{n}\n{s}\n" for n, s in ROWS.items())
BOOM_ROW = "GGGGCCCCAAAA"
BOOM_FASTA = FASTA + f">boom\n{BOOM_ROW}\n"
FAKE_STDERR = "fake-mafft: out of memory at node 7"

FAKE_MAFFT = f"""#!/bin/sh
if [ "$1" = "--version" ]; then echo "v7.999 (fake)" >&2; exit 0; fi
for last; do :; done
if grep -qx '{BOOM_ROW}' "$last"; then echo "{FAKE_STDERR}" >&2; exit 3; fi
cat "$last"
"""


@pytest.fixture
def fake_mafft(tmp_path, monkeypatch) -> Path:
    """A MAFFT stand-in first on PATH; returns its path."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "mafft"
    exe.write_text(FAKE_MAFFT)
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return exe


def _call(name: str, arguments: dict[str, Any]):
    async def go():
        async with Client(server.build_server()) as c:
            return await c.call_tool(name, arguments)

    return anyio.run(go)


def _sdk_records(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == SDK_LOGGER]


def _everything_logged(caplog) -> str:
    """Every record's message, plus its formatted traceback when it has one."""
    parts = []
    for r in caplog.records:
        parts.append(r.getMessage())
        if r.exc_info:
            parts.append("".join(traceback.format_exception(*r.exc_info)))
    return "\n".join(parts)


def _text(result) -> str:
    assert len(result.content) == 1, result.content
    return result.content[0].text


# --- refusals ---------------------------------------------------------------


def test_a_refusal_is_logged_once_at_info_with_the_tool_and_the_whole_reason(caplog):
    caplog.set_level(logging.DEBUG)
    reason = (
        "Only 3 shared taxa; at least 4 are needed for an unrooted tree to "
        "have any internal edge to compare."
    )
    expected = f"Error executing tool compare_trees: {reason}"

    refused = _call("compare_trees", {"newick_a": "(a,b,c);", "newick_b": "(a,b,c);"})

    assert refused.is_error is True
    assert _text(refused) == expected
    records = _sdk_records(caplog)
    assert [(r.levelno, r.msg, r.args) for r in records] == [
        (logging.INFO, "Tool %r failed: %r", ("compare_trees", expected))
    ]
    assert records[0].getMessage() == f"Tool 'compare_trees' failed: {expected!r}"
    # A refusal is the caller's input at fault, not a crash: no traceback.
    assert records[0].exc_info is None

    # Positive control: the valid call succeeds and the SDK logs nothing for it.
    caplog.clear()
    ok = _call("compare_trees", {"newick_a": TRUE_NEWICK, "newick_b": TRUE_NEWICK})
    assert ok.is_error is False
    assert ok.structured_content["robinson_foulds"] == 0
    assert ok.structured_content["identical_topology"] is True
    assert _sdk_records(caplog) == []


def test_arguments_that_fail_the_schema_are_logged_by_field_name_never_by_value(
    caplog,
):
    """The value is the caller's data; the log carries only where it went wrong."""
    caplog.set_level(logging.DEBUG)
    secret = "ghp_R3dact3dT0kenValue9981"

    rejected = _call("infer_tree", {"fasta": FASTA, "replicates": secret})

    assert rejected.is_error is True
    assert _text(rejected).startswith(
        "Error executing tool infer_tree: 1 validation error for infer_treeArguments\n"
        "replicates\n"
    )
    records = _sdk_records(caplog)
    assert [(r.levelno, r.getMessage()) for r in records] == [
        (logging.INFO, "Tool 'infer_tree' rejected arguments: ['replicates']")
    ]
    assert secret not in _everything_logged(caplog)

    # Positive control: the same value, passed where a string is the schema's
    # type, is accepted by the schema and refused by the tool, and THAT refusal
    # carries the value in the logged reason (it is the tool's own message).
    caplog.clear()
    refused = _call("infer_tree", {"fasta": FASTA, "model": secret, "replicates": 20})
    assert refused.is_error is True
    [record] = _sdk_records(caplog)
    assert record.levelno == logging.INFO
    assert record.msg == "Tool %r failed: %r"
    assert record.args[0] == "infer_tree"
    assert secret in record.args[1]


@pytest.mark.parametrize(
    "tool, extra",
    [
        ("infer_tree", {}),
        ("select_substitution_model", {}),
        ("align_sequences", {}),
        ("map_positions", {"aligned": True, "column": 1}),
    ],
)
def test_a_fasta_path_that_is_not_fasta_is_refused_without_its_contents_in_the_log(
    tool, extra, tmp_path, caplog
):
    """SECURITY.md: "A FASTA file that does not start with `>` is refused
    without quoting it." The refusal is logged at INFO, so that promise is also
    the promise that a credentials file named by mistake (or by an injected
    prompt) does not end up in the server's log."""
    caplog.set_level(logging.DEBUG)
    key = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYzEXAMPLEKEY"
    secrets_file = tmp_path / "credentials"
    secrets_file.write_text(
        f"[default]\naws_access_key_id = AKIAZZZZEXAMPLE\naws_secret_access_key = {key}\n"
    )

    refused = _call(tool, {"fasta_path": str(secrets_file), **extra})

    expected = (
        f"Error executing tool {tool}: The alignment does not start with a '>' "
        "header line; this does not look like FASTA."
    )
    assert refused.is_error is True
    assert _text(refused) == expected
    assert [(r.levelno, r.args) for r in _sdk_records(caplog)] == [
        (logging.INFO, (tool, expected))
    ]
    logged = _everything_logged(caplog)
    assert key not in logged
    assert "AKIAZZZZEXAMPLE" not in logged
    assert "aws_secret_access_key" not in logged

    # Positive control: a real FASTA file in the same directory is read.
    good = tmp_path / "rows.fasta"
    good.write_text(FASTA)
    caplog.clear()
    ok = _call("map_positions", {"aligned": True, "column": 1, "fasta_path": str(good)})
    assert ok.is_error is False
    assert ok.structured_content["column"] == 1
    assert _sdk_records(caplog) == []


# --- success ----------------------------------------------------------------


def test_a_successful_call_logs_none_of_the_callers_names_paths_or_residues(
    tmp_path, caplog
):
    """Nothing is logged on success at any level, so nothing of the caller's is."""
    caplog.set_level(logging.DEBUG)
    path = tmp_path / "patient_cohort_0420.fasta"
    path.write_text(FASTA)

    ok = _call(
        "map_positions",
        {
            "aligned": True,
            "fasta_path": str(path),
            "sequence": "Danio_PII_7741",
            "position": 3,
        },
    )

    assert ok.is_error is False
    assert ok.structured_content["column"] == 3
    assert ok.structured_content["rows"]["Danio_PII_7741"] == {
        "position": 3,
        "residue": "G",
    }
    logged = _everything_logged(caplog)
    assert "Danio_PII_7741" not in logged
    assert "patient_cohort_0420" not in logged
    assert ROWS["Danio_PII_7741"] not in logged
    assert [r for r in caplog.records if r.levelno >= logging.INFO] == []

    # Positive control: the same name, in a call that is refused, IS in the log,
    # so the capture above was live and would have seen it.
    caplog.clear()
    refused = _call(
        "map_positions",
        {
            "aligned": True,
            "fasta_path": str(path),
            "sequence": "Danio_PII_7741",
            "position": 99,
        },
    )
    assert refused.is_error is True
    assert "Danio_PII_7741" in _everything_logged(caplog)


# --- crashes ----------------------------------------------------------------


def test_a_crash_is_logged_with_its_cause_and_frame_while_the_client_sees_only_the_tool(
    fake_mafft, caplog, monkeypatch
):
    caplog.set_level(logging.DEBUG)
    # A real client request with heartbeats on: the call runs on the helper
    # thread, whatever PHYLOKIT_HEARTBEAT_S this suite was started with.
    monkeypatch.setattr(server, "HEARTBEAT_S", 15.0)

    crashed = _call("align_sequences", {"fasta": BOOM_FASTA})

    assert crashed.is_error is True
    assert _text(crashed) == "Error executing tool align_sequences"
    [record] = _sdk_records(caplog)
    assert record.levelno == logging.ERROR
    assert (
        record.getMessage() == "Tool 'align_sequences' raised an unexpected exception"
    )
    assert record.exc_info is not None
    cause = record.exc_info[1].__cause__
    assert type(cause) is MafftFailedError
    message = str(cause)
    assert message.startswith(f"MAFFT exited 3. Command: ['{fake_mafft}', ")
    assert message.endswith(f"stderr:\n{FAKE_STDERR}\n")
    # The raising frame survives the hop through `_with_heartbeat`'s helper
    # thread: the traceback runs through its `target` and ends in `msa.align`.
    frames = [
        (Path(f.filename).name, f.name)
        for f in traceback.extract_tb(cause.__traceback__)
    ]
    assert ("server.py", "target") in frames
    assert frames[-1] == ("msa.py", "align")
    # What MAFFT said stays on the server.
    assert FAKE_STDERR not in _text(crashed)

    # Positive control: the same stand-in aligns input without `boom`, and
    # nothing is logged for it.
    caplog.clear()
    ok = _call("align_sequences", {"fasta": FASTA})
    assert ok.is_error is False
    assert ok.structured_content["fasta"] == FASTA
    assert _sdk_records(caplog) == []


# --- the real process -------------------------------------------------------

STDIO_TIMEOUT = 180


@pytest.fixture
def stderr_file():
    """The server's stderr, in a file: a pipe nobody drains blocks the server."""
    with tempfile.TemporaryFile(mode="w+") as f:
        yield f


class _Stdio:
    """The real entry point over stdio, with stderr kept in a file to read."""

    def __init__(self, env: dict[str, str], stderr: TextIO):
        self.stderr = stderr
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "phylokit_mcp.server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.stdin, self.stdout = self.proc.stdin, self.proc.stdout
        self.responses: dict[Any, dict] = {}
        self.progress: list[dict] = []
        self._sel = selectors.DefaultSelector()
        self._sel.register(self.stdout, selectors.EVENT_READ)

    def send(self, msg: dict) -> None:
        self.stdin.write(json.dumps(msg) + "\n")
        self.stdin.flush()

    def pump(self, done, timeout: float = STDIO_TIMEOUT) -> None:
        """Read messages until `done()` is true; fail with stderr if it never is."""
        deadline = time.monotonic() + timeout
        while not done():
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._sel.select(timeout=remaining):
                break
            line = self.stdout.readline()
            if not line:
                break
            if not line.startswith("{"):
                continue
            msg = json.loads(line)
            if "id" in msg and "method" not in msg:
                self.responses[msg["id"]] = msg
            elif msg.get("method") == "notifications/progress":
                self.progress.append(msg["params"])
        if not done():
            pytest.fail(
                f"server did not get there within {timeout} s; responses "
                f"{sorted(map(str, self.responses))}; stderr:\n{self.log()[-3000:]}"
            )

    def call(self, rid: int, name: str, arguments: dict, token: str | None = None):
        params: dict[str, Any] = {"name": name, "arguments": arguments}
        if token is not None:
            params["_meta"] = {"progressToken": token}
        self.send(
            {"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": params}
        )

    def handshake(self) -> None:
        self.send(
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "audit-logging", "version": "0"},
                },
            }
        )
        self.pump(lambda: 0 in self.responses)
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def log(self) -> str:
        self.stderr.flush()
        self.stderr.seek(0)
        return self.stderr.read()

    def close(self, kill: bool = False) -> None:
        if kill:
            self.proc.kill()
        if not self.stdin.closed:
            self.stdin.close()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self._sel.close()
        self.stdout.close()


def _squash(text: str) -> str:
    """The log with all whitespace removed: rich wraps long lines at 80 columns."""
    return re.sub(r"\s+", "", text)


def _env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PHYLOKIT_ROOTS", None)
    env.update(extra)
    return env


def _result(resp: dict) -> tuple[bool, str]:
    assert "result" in resp, resp
    content = resp["result"]["content"]
    return resp["result"].get("isError", False), content[0]["text"]


def test_stdio_a_crash_reaches_the_real_stderr_with_its_traceback(
    fake_mafft, stderr_file
):
    """The real server, the real handler, the real fd 2."""
    s = _Stdio(_env(), stderr_file)  # PATH carries the fake MAFFT, from the fixture
    try:
        s.handshake()
        s.call(1, "align_sequences", {"fasta": BOOM_FASTA})
        s.call(2, "compare_trees", {"newick_a": "(a,b,c);", "newick_b": "(a,b,c);"})
        s.call(3, "align_sequences", {"fasta": FASTA})
        s.pump(lambda: {1, 2, 3} <= s.responses.keys())
        assert _result(s.responses[1]) == (True, "Error executing tool align_sequences")
        is_error, text = _result(s.responses[2])
        assert is_error is True
        assert text.startswith(
            "Error executing tool compare_trees: Only 3 shared taxa;"
        )
        # Positive control: the stand-in works when not told to fail.
        assert _result(s.responses[3])[0] is False
        assert json.loads(_result(s.responses[3])[1])["fasta"] == FASTA
    finally:
        log = s.log()
        s.close()
    flat = _squash(log)
    for needle in (
        "Tool'align_sequences'raisedanunexpectedexception",
        "MafftFailedError",
        "MAFFTexited3",
        _squash(FAKE_STDERR),
        "Tool'compare_trees'failed",
    ):
        assert needle in flat, (needle, log[-3000:])
    # Exactly one crash and one refusal were logged; the success logged nothing.
    assert flat.count("raisedanunexpectedexception") == 1
    assert flat.count("Tool'compare_trees'failed") == 1
    assert "Tool'align_sequences'failed" not in flat


# Measured on this container, after the engine is warm: 2 of 30 rejections sent
# during a 300-site infer_tree were lost, twice over. A line is lost only when
# the event loop writes it in the window where fd 2 is /dev/null, so the share
# depends on the host; at 7% the chance that none of 200 is lost is 5e-7.
MAX_REJECTIONS = 200


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "log lines the SDK writes while another call is inside the engine are lost: "
        "piqtree points fd 2 at /dev/null process-wide, and the log handler writes to fd 2"
    ),
)
def test_stdio_a_failure_logged_while_another_call_is_in_the_engine_reaches_stderr(
    fasta_easy, stderr_file
):
    """Schema rejections sent while an `infer_tree` runs; each must be logged.

    piqtree's engine wrapper points file descriptors 1 and 2 at /dev/null for
    the length of every engine call (server.py's module docstring). The stdio
    transport escapes that for fd 1 by serving JSON-RPC from a private
    duplicate; the SDK's log handler (`configure_logging`: a rich Console on
    sys.stderr) has no such escape. A schema rejection is logged in the event
    loop at once, without waiting for `_ENGINE_LOCK`, so one sent while another
    client call is in the engine is written to /dev/null. The same holds for a
    refusal or crash logged after its call released the lock to a queued call.

    Controls, each failing the test outright (pytest.fail, not an assertion,
    so a broken control cannot pass as the expected failure): the same
    rejection is logged when nothing else is running, and the `infer_tree` was
    still running, past its first heartbeat, after the last rejection answered.
    """
    s = _Stdio(_env(PHYLOKIT_HEARTBEAT_S="0.2"), stderr_file)
    try:
        s.handshake()
        bad = {"aligned": "not-a-bool", "fasta": FASTA, "column": 1}
        line = "Tool'map_positions'rejectedarguments:['aligned']"

        s.call(1, "map_positions", bad)
        s.pump(lambda: 1 in s.responses)
        if _squash(s.log()).count(line) != 1:
            pytest.fail(
                f"control: an idle server did not log the rejection:\n{s.log()}"
            )

        # piqtree is imported lazily, on the first engine call. Without this the
        # rejections below land during that import, before any fd is swapped,
        # and the test measures nothing (seen: 30 of 30 logged).
        s.call(2, "capabilities", {})
        s.pump(lambda: 2 in s.responses)

        s.call(3, "infer_tree", {"fasta": fasta_easy, "replicates": 1000}, token="t3")
        s.pump(lambda: any(p["progressToken"] == "t3" for p in s.progress))
        sent = 0
        for rid in range(10, 10 + MAX_REJECTIONS):
            s.call(rid, "map_positions", bad)
            s.pump(lambda rid=rid: rid in s.responses)
            if _result(s.responses[rid])[0] is not True:
                pytest.fail(f"control: rejection {rid} was not an error result")
            sent += 1
            # The SDK logs before it sends the response, so by now the line is
            # written, or it never will be. Stop at the first one missing.
            if _squash(s.log()).count(line) - 1 < sent:
                break
        if 3 in s.responses:
            pytest.fail("control: infer_tree finished before the rejections ended")

        logged = _squash(s.log()).count(line) - 1
        assert logged == sent, (
            f"{sent - logged} of {sent} rejections never reached stderr"
        )
    finally:
        # The 1000-replicate run is still going; nothing more is wanted from it.
        s.close(kill=True)
