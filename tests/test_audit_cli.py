"""The command line as a user and an MCP client meet it: the installed console
script and `python -m phylokit_mcp.server`, run as real processes.

`test_main_exact.py` drives `main` in-process with the server stubbed out;
`test_roots.py` drives the path policy. Neither starts the console script, and
neither asks what the PROCESS does with its streams and exit status, which is
all a client config or a shell sees: usage errors must reach stderr with exit
2 and leave stdout (the JSON-RPC channel) empty; a clean EOF must exit 0 with
nothing on either stream; and `--root` must confine what it says it confines,
however a client config spells its value.

Three behaviours here are bugs and are kept as strict xfails, each with a
positive control that runs first so a failure is the bug, not the harness:

- `--root ""` (a client config whose `${VAR}` expanded to nothing) is taken as
  the working directory, `/` for a client that launches from it, so the server
  reads anything while its operator believes it is confined. The same empty
  value in PHYLOKIT_ROOTS is treated as "no policy".
- `--root ~/data` from a JSON `args` array (no shell to expand it) is not
  tilde-expanded, though every tool path is (`inputs.py`), so the root is
  `<cwd>/~/data` and every file under ~/data is refused.
- Ctrl-C does not stop an idle server; it runs on until stdin closes, then
  dumps a KeyboardInterrupt traceback.
"""

from __future__ import annotations

import json
import os
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from phylokit_mcp.roots import ENV

from .conftest import TRUE_NEWICK

OTHER = "(((A:0.05,C:0.05):0.05,(B:0.05,D:0.05):0.05):0.05,(E:0.05,F:0.05):0.05,G:0.1);"
TREES = f"{TRUE_NEWICK}\n{OTHER}\n"
OUTSIDE = "outside the configured roots"
SCRIPT = Path(sys.executable).parent / "phylokit-mcp"
USAGE = "usage: phylokit-mcp [-h] [--root DIR]\n"
# A hang must not outlive the suite; this is a ceiling, not a measurement.
CEILING = 120

HELP = (
    "usage: phylokit-mcp [-h] [--root DIR] "
    "Phylogenetic inference as an MCP server (stdio). "
    "options: "
    "-h, --help show this help message and exit "
    "--root DIR only open fasta_path and trees_path files, and only create "
    "out_path files, under DIR (repeatable; also PHYLOKIT_ROOTS, "
    "os.pathsep-separated). Unset: open any path the host user can."
)


def _env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != ENV}
    env.update(extra)
    return env


def _run(args: list[str], *, cwd=None, env=None) -> subprocess.CompletedProcess:
    """The console script to completion, stdin at EOF."""
    return subprocess.run(
        [str(SCRIPT), *args],
        check=False,  # the exit status is what is under test
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env if env is not None else _env(),
        timeout=CEILING,
    )


class _Session:
    """A real server over stdio. `exited` is set if it ended before serving."""

    def __init__(self, args: list[str], *, cwd, env=None) -> None:
        # Owned by the session and closed in close(): it outlives this call.
        self.err = tempfile.TemporaryFile(mode="w+")  # noqa: SIM115
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "phylokit_mcp.server", *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.err,
            text=True,
            bufsize=1,
            cwd=cwd,
            env=env if env is not None else _env(),
        )
        self.next_id = 1
        self.exited: int | None = None
        self.final_stderr = ""  # set by close(), once the process has exited
        reply = self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "audit", "version": "0"},
            },
        )
        if reply is None:
            self.exited = self.proc.wait(timeout=CEILING)
            return
        self.server_name = reply["result"]["serverInfo"]["name"]
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, msg: dict) -> bool:
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            return False
        return True

    def _request(self, method: str, params: dict) -> dict | None:
        """The reply, or None if the server closed stdout first."""
        rid = self.next_id
        self.next_id += 1
        if not self._send(
            {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
        ):
            return None
        stdout = self.proc.stdout
        assert stdout is not None
        sel = selectors.DefaultSelector()
        sel.register(stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + CEILING
        try:
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or not sel.select(left):
                    raise AssertionError(f"no reply to {method} in {CEILING}s")
                line = stdout.readline()
                if not line:
                    return None
                resp = json.loads(line)
                if resp.get("id") == rid:
                    return resp
        finally:
            sel.close()

    def compare(self, trees_path: str) -> dict:
        reply = self._request(
            "tools/call",
            {"name": "compare_trees", "arguments": {"trees_path": trees_path}},
        )
        assert reply is not None, self.stderr()
        return reply["result"]

    def stderr(self) -> str:
        self.err.seek(0)
        return self.err.read()

    def close(self) -> int:
        """Close stdin (the EOF a client ends a session with), wait for the
        exit, and keep everything the process wrote to stderr, shutdown
        included, in `final_stderr`. Every pipe and file is closed after.

        stderr is read only once the process has exited: read before, it
        cannot show what the shutdown itself printed. Idempotent."""
        if self.err.closed:
            return self.proc.returncode
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                try:
                    self.proc.stdin.close()
                except BrokenPipeError:
                    pass
            try:
                rc = self.proc.wait(timeout=CEILING)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise
            self.final_stderr = self.stderr()
            return rc
        finally:
            if self.proc.stdout:
                self.proc.stdout.close()
            self.err.close()


def _read_ok(result: dict) -> bool:
    return result.get("isError") is not True and (
        result["structuredContent"]["robinson_foulds"] == 4
    )


def _refused(result: dict) -> bool:
    return result.get("isError") is True and OUTSIDE in result["content"][0]["text"]


@pytest.fixture
def layout(tmp_path):
    """root/ and outside/, siblings, each holding the same two-tree file."""
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "trees.nwk").write_text(TREES)
    (outside / "trees.nwk").write_text(TREES)
    return root.resolve(), outside.resolve()


# --- streams and exit status -------------------------------------------------


def test_the_console_script_prints_help_on_stdout_and_exits_zero():
    assert SCRIPT.is_file(), f"console script not installed at {SCRIPT}"
    done = _run(["--help"])
    assert (done.returncode, done.stderr) == (0, "")
    assert " ".join(done.stdout.split()) == HELP
    # -h is the same option, not a prefix match of something else.
    short = _run(["-h"])
    assert (short.returncode, short.stdout, short.stderr) == (0, done.stdout, "")


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--roots", "/data"], "unrecognized arguments: --roots /data"),
        (["/data"], "unrecognized arguments: /data"),
        (["--version"], "unrecognized arguments: --version"),
        (["--root"], "argument --root: expected one argument"),
        (["--root", "/data", "-x"], "unrecognized arguments: -x"),
    ],
)
def test_a_usage_error_exits_2_on_stderr_and_leaves_stdout_empty(argv, message):
    """stdout is the JSON-RPC channel: a usage line there is what a client
    would try to parse as its first message."""
    done = _run(argv)
    assert done.returncode == 2
    assert done.stdout == ""
    assert done.stderr == f"{USAGE}phylokit-mcp: error: {message}\n"
    # Positive control: --root with its value starts, serves, and on EOF exits
    # cleanly, with nothing on either stream.
    ok = _run(["--root", "/data"])
    assert (ok.returncode, ok.stdout, ok.stderr) == (0, "", "")


def test_eof_on_stdin_exits_zero_and_silent_after_a_handshake(tmp_path):
    """A client ends a stdio server by closing its stdin. That must be a clean
    exit with nothing on stderr: a traceback here is what a client log shows
    as a server crash on every shutdown. stderr is read after the exit, so it
    holds what the shutdown printed, not only what preceded it."""
    idle = _run([], cwd=tmp_path)
    assert (idle.returncode, idle.stdout, idle.stderr) == (0, "", "")

    s = _Session([], cwd=tmp_path)
    assert s.exited is None
    assert s.server_name == "phylokit-mcp"
    rc = s.close()  # sends the EOF and waits for the exit
    assert (rc, s.final_stderr) == (0, "")


# --- --root as a process sees it ---------------------------------------------


def test_root_on_the_command_line_overrides_the_environment(layout):
    """Both set: the flag is the policy, the variable is ignored. Each half is
    checked against the other, so neither refusal is a missing file."""
    root, outside = layout
    env = _env(**{ENV: str(outside)})

    s = _Session(["--root", str(root)], cwd=root, env=env)
    try:
        assert s.exited is None
        assert _read_ok(s.compare(str(root / "trees.nwk")))
        assert _refused(s.compare(str(outside / "trees.nwk")))
    finally:
        assert s.close() == 0

    # Positive control: the same environment alone does confine, to outside/.
    s = _Session([], cwd=root, env=env)
    try:
        assert _read_ok(s.compare(str(outside / "trees.nwk")))
        assert _refused(s.compare(str(root / "trees.nwk")))
    finally:
        assert s.close() == 0


def test_a_relative_root_is_resolved_against_the_launch_directory(layout):
    root, outside = layout
    s = _Session(["--root", "root"], cwd=root.parent)
    try:
        assert _read_ok(s.compare(str(root / "trees.nwk")))
        assert _refused(s.compare(str(outside / "trees.nwk")))
        # Relative tool paths resolve against the same directory.
        assert _read_ok(s.compare("root/trees.nwk"))
        assert _refused(s.compare("outside/trees.nwk"))
    finally:
        assert s.close() == 0


@pytest.mark.xfail(
    strict=True,
    reason="--root '' is taken as the working directory ('/' under a client), "
    "so an empty root confines nothing; PHYLOKIT_ROOTS='' means no policy",
)
def test_an_empty_root_does_not_open_the_whole_filesystem(layout):
    """A client config `"args": ["--root", "${DATA}"]` with DATA unset passes
    an empty string. Launched from `/`, as desktop clients commonly launch
    servers, the root becomes `/` and every file is "inside" it.

    Fix-agnostic: refusing to start, or refusing the outside read, both pass.
    """
    root, outside = layout
    # Positive control: from the same cwd, a real root confines, so a refusal
    # is visible to this harness.
    s = _Session(["--root", str(root)], cwd="/")
    try:
        assert _read_ok(s.compare(str(root / "trees.nwk")))
        assert _refused(s.compare(str(outside / "trees.nwk")))
    finally:
        assert s.close() == 0

    s = _Session(["--root", ""], cwd="/")
    if s.exited is not None:
        s.close()
        assert s.exited == 2, s.final_stderr
        assert "--root" in s.final_stderr
        return
    try:
        got = s.compare(str(outside / "trees.nwk"))
    finally:
        s.close()
    assert not _read_ok(got), "an empty --root let the server read outside/"


@pytest.mark.xfail(
    strict=True,
    reason="a root spelled '~/data' (no shell, as in a JSON client config) is not "
    "tilde-expanded though tool paths are, so every file under ~/data is refused",
)
@pytest.mark.parametrize("how", ["flag", "env"])
def test_a_root_spelled_with_a_tilde_means_the_home_directory(tmp_path, how):
    home = (tmp_path / "home").resolve()
    (home / "data").mkdir(parents=True)
    (home / "data" / "trees.nwk").write_text(TREES)
    (home / "elsewhere").mkdir()
    (home / "elsewhere" / "trees.nwk").write_text(TREES)

    def session(spelled: str) -> _Session:
        if how == "flag":
            return _Session(["--root", spelled], cwd=tmp_path, env=_env(HOME=str(home)))
        return _Session([], cwd=tmp_path, env=_env(HOME=str(home), **{ENV: spelled}))

    # Positive control: the root spelled out in full admits the tool path
    # spelled with a tilde, so `~` in a tool path is expanded, and refuses a
    # sibling, so the root is enforced.
    s = session(str(home / "data"))
    try:
        assert _read_ok(s.compare("~/data/trees.nwk"))
        assert _refused(s.compare("~/elsewhere/trees.nwk"))
    finally:
        assert s.close() == 0

    s = session("~/data")
    try:
        inside = s.compare("~/data/trees.nwk")
        sibling = s.compare("~/elsewhere/trees.nwk")
    finally:
        assert s.close() == 0
    assert _refused(sibling)
    assert _read_ok(inside), inside["content"][0]["text"]


# --- interrupt -----------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="Ctrl-C (SIGINT) does not stop an idle server: it runs on until stdin "
    "closes, then prints a KeyboardInterrupt traceback",
)
def test_ctrl_c_stops_an_idle_server_without_a_traceback(tmp_path):
    """mcp's stdio transport reads stdin in a worker thread; SIGINT cancels the
    event loop, which then waits on that blocked read. Measured: two SIGINTs
    10 s apart, still running; stdin closed, exit -2 with a 34-line traceback.
    SIGTERM, by contrast, ends it at once (the control below)."""
    s = _Session([], cwd=tmp_path)
    # Positive control: the server is up and serving before it is signalled,
    # and the harness sees a signalled server exit.
    assert s.exited is None
    assert s.server_name == "phylokit-mcp"
    s.proc.send_signal(signal.SIGTERM)
    assert s.proc.wait(timeout=CEILING) == -signal.SIGTERM
    assert s.close() == -signal.SIGTERM
    assert s.final_stderr == ""

    s = _Session([], cwd=tmp_path)
    assert s.exited is None
    s.proc.send_signal(signal.SIGINT)
    try:
        rc = s.proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        rc = None
    # Frees a blocked read if it is still running; either way, stderr is read
    # after the exit, so it holds whatever the shutdown printed.
    s.close()
    err = s.final_stderr
    assert rc is not None, "still running 30 s after SIGINT"
    # Died of the signal, or exited 128+SIGINT: either is the convention.
    assert rc in (-signal.SIGINT, 128 + signal.SIGINT), (rc, err[-500:])
    assert "Traceback" not in err, err[-500:]
