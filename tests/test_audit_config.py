"""Audit of the server's configuration surface: every knob a host sets.

There are four, and no config file:

- `--root DIR` (repeatable) and `PHYLOKIT_ROOTS` (`os.pathsep`-separated):
  the allow-list for `fasta_path`, `trees_path` and `out_path` (`roots.py`).
  `--root` replaces the environment; it is not merged with it.
- `PHYLOKIT_HEARTBEAT_S`: seconds between progress notifications, read once
  when `server.py` is imported. 0 or less turns the heartbeat off.
- `OMP_NUM_THREADS` / `MKL_NUM_THREADS`: set to "1" by `engine.py` before
  piqtree loads, unless the host already set them; `threads_pinned` reports
  whether OMP is 1.

Each knob is checked through the real entry point at least once (a child
`python -m phylokit_mcp.server` spoken to over stdio, or a child interpreter
importing the package), because these values are read from a process's
environment and argv, which an in-process test can only imitate.

The xfail(strict=True) tests are bugs found by this audit; each reason says
what the caller sees. They assert the behaviour a fix must produce, and are
written so that either reasonable fix (refuse at startup, naming the setting,
or accept and serve) passes them.
"""

from __future__ import annotations

import json
import os
import selectors
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from phylokit_mcp import roots, server
from phylokit_mcp.inputs import PathOutsideRootsError, read_path
from phylokit_mcp.roots import ENV, configured_roots, set_roots

HEARTBEAT_ENV = "PHYLOKIT_HEARTBEAT_S"
TREE = "((A,B),(C,D),E);"
SAME_TREES = {"newick_a": TREE, "newick_b": TREE}
# compare_trees on two copies of TREE, as the server returns it.
SAME_RESULT = {
    "robinson_foulds": 0,
    "normalised_robinson_foulds": 0.0,
    "identical_topology": True,
    "n_shared_clades": 2,
    "only_in_a": [],
    "only_in_b": [],
    "shared_taxa": 5,
    "warnings": [],
}
# How the SDK prefixes a ToolError's text on the wire.
TOOL_ERROR = "Error executing tool compare_trees: "
# A server that does not answer in this long is hung, not slow: it imports
# the package and answers a five-taxon compare_trees.
SERVER_TIMEOUT = 120


def _child_env(**overrides: str | None) -> dict[str, str]:
    """This process's environment with none of the knobs under test set,
    then `overrides` (None deletes)."""
    env = dict(os.environ)
    for name in (ENV, HEARTBEAT_ENV):
        env.pop(name, None)
    for name, value in overrides.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    return env


def _call_real_server(
    env: dict[str, str],
    tool: str,
    arguments: dict,
    args: tuple[str, ...] = (),
    cwd: str | None = None,
) -> dict:
    """Start `python -m phylokit_mcp.server`, initialise, make one tool call.

    Returns {"result": <the tools/call result>} if the server answered, or
    {"exit": <code>, "stderr": <text>} if it exited before answering. stdin
    stays open until the answer arrives, so the server's own EOF shutdown
    cannot race the reply.
    """
    with tempfile.TemporaryFile(mode="w+") as err:
        proc = subprocess.Popen(
            [sys.executable, "-m", "phylokit_mcp.server", *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            bufsize=1,
            env=env,
            cwd=cwd,
        )
        stdin, stdout = proc.stdin, proc.stdout
        assert stdin is not None and stdout is not None
        sel = selectors.DefaultSelector()
        sel.register(stdout, selectors.EVENT_READ)

        def send(msg: dict) -> None:
            stdin.write(json.dumps(msg) + "\n")
            stdin.flush()

        def answer(wanted: int) -> dict | None:
            deadline = time.monotonic() + SERVER_TIMEOUT
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or not sel.select(timeout=left):
                    raise AssertionError(
                        f"no answer to id {wanted} in {SERVER_TIMEOUT}s"
                    )
                line = stdout.readline()
                if not line:
                    return None
                if line.startswith("{"):
                    msg = json.loads(line)
                    if msg.get("id") == wanted:
                        return msg

        try:
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "audit", "version": "0"},
                    },
                }
            )
            reply = None
            if answer(1) is not None:
                send({"jsonrpc": "2.0", "method": "notifications/initialized"})
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": tool, "arguments": arguments},
                    }
                )
                reply = answer(2)
        except OSError:  # the server exited while being written to
            reply = None
        finally:
            sel.close()
            try:
                stdin.close()
            except BrokenPipeError:
                pass
            try:
                code = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = proc.wait()
        if reply is not None:
            return {"result": reply["result"]}
        err.seek(0)
        return {"exit": code, "stderr": err.read()}


def _last_line(text: str) -> str:
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _assert_serves_same_trees(outcome: dict) -> None:
    assert "result" in outcome, outcome
    assert outcome["result"]["isError"] is False, outcome["result"]
    assert outcome["result"]["structuredContent"] == SAME_RESULT


def _assert_refused_by_name_or_serves(outcome: dict, name: str) -> None:
    """The contract for a bad value of a setting: the server either refuses to
    start, saying which setting is wrong in the error itself (a traceback's
    echo of the source line does not count), or it starts and serves."""
    if "exit" in outcome:
        assert outcome["exit"] != 0, outcome
        assert name in _last_line(outcome["stderr"]), outcome["stderr"][-600:]
    else:
        _assert_serves_same_trees(outcome)


def _child_python(code: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        check=False,  # the caller asserts the return code with stderr shown
        env=env,
        capture_output=True,
        text=True,
        timeout=SERVER_TIMEOUT,
    )


# --------------------------------------------------------------------------
# PHYLOKIT_HEARTBEAT_S
# --------------------------------------------------------------------------


def test_heartbeat_default_is_15_and_a_set_value_is_parsed_as_seconds():
    code = "from phylokit_mcp import server; print(repr(server.HEARTBEAT_S))"
    seen = {}
    for value in (None, "0.25", " 2 ", "0", "-5"):
        proc = _child_python(code, _child_env(**{HEARTBEAT_ENV: value}))
        assert proc.returncode == 0, proc.stderr
        seen[value] = proc.stdout.strip()
    assert seen == {
        None: "15.0",
        "0.25": "0.25",
        " 2 ": "2.0",
        "0": "0.0",
        "-5": "-5.0",
    }


def test_heartbeat_zero_or_negative_turns_it_off_and_the_call_runs_inline(monkeypatch):
    """At 0 or below the work runs on the calling thread (no helper thread,
    no progress); above 0 it runs on a helper named after the tool. Both
    return the work's value."""

    class WithRequest:
        request_context = object()

        async def report_progress(self, *a, **k):  # pragma: no cover - never reached
            raise AssertionError("no progress at these settings")

    def work() -> str:
        return threading.current_thread().name

    here = threading.current_thread().name
    for off in (0.0, -5.0):
        monkeypatch.setattr(server, "HEARTBEAT_S", off)
        assert server._with_heartbeat(work, WithRequest(), "tool") == here
    monkeypatch.setattr(server, "HEARTBEAT_S", 60.0)
    assert server._with_heartbeat(work, WithRequest(), "tool") == "phylokit-tool"


@pytest.mark.parametrize("value", [None, "15", "0", "-5"])
def test_heartbeat_valid_settings_serve_a_real_call(value):
    _assert_serves_same_trees(
        _call_real_server(
            _child_env(**{HEARTBEAT_ENV: value}), "compare_trees", SAME_TREES
        )
    )


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(
            "nan",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "PHYLOKIT_HEARTBEAT_S=nan is accepted at startup, then every "
                    "tool call over stdio fails with 'Invalid value NaN (not a "
                    "number)' from Thread.join, reported as a refusal"
                ),
            ),
        ),
        pytest.param(
            "inf",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "PHYLOKIT_HEARTBEAT_S=inf is accepted at startup, then every "
                    "tool call fails with a bare 'Error executing tool <name>' "
                    "(OverflowError in Thread.join)"
                ),
            ),
        ),
        pytest.param(
            "1e300",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "PHYLOKIT_HEARTBEAT_S=1e300 is accepted at startup, then every "
                    "tool call fails with a bare 'Error executing tool <name>' "
                    "(OverflowError in Thread.join)"
                ),
            ),
        ),
    ],
)
def test_a_heartbeat_the_server_starts_with_does_not_fail_every_call(value):
    # Positive control: the same call on the same harness, default heartbeat.
    _assert_serves_same_trees(
        _call_real_server(_child_env(), "compare_trees", SAME_TREES)
    )
    outcome = _call_real_server(
        _child_env(**{HEARTBEAT_ENV: value}), "compare_trees", SAME_TREES
    )
    _assert_refused_by_name_or_serves(outcome, HEARTBEAT_ENV)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(
            "",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "PHYLOKIT_HEARTBEAT_S set but blank crashes the server at "
                    "import with \"could not convert string to float: ''\", "
                    "which does not name the variable (a blank PHYLOKIT_ROOTS "
                    "means unset)"
                ),
            ),
        ),
        pytest.param(
            "15s",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "PHYLOKIT_HEARTBEAT_S=15s crashes the server at import with "
                    "\"could not convert string to float: '15s'\", which does "
                    "not name the variable"
                ),
            ),
        ),
    ],
)
def test_an_unparseable_heartbeat_is_refused_by_name_or_ignored(value):
    _assert_serves_same_trees(
        _call_real_server(
            _child_env(**{HEARTBEAT_ENV: "15"}), "compare_trees", SAME_TREES
        )
    )
    outcome = _call_real_server(
        _child_env(**{HEARTBEAT_ENV: value}), "compare_trees", SAME_TREES
    )
    _assert_refused_by_name_or_serves(outcome, HEARTBEAT_ENV)


# --------------------------------------------------------------------------
# --root / PHYLOKIT_ROOTS
# --------------------------------------------------------------------------


@pytest.fixture
def fresh_roots(monkeypatch):
    """No roots set in code and no environment value read yet."""
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(roots, "_env_snapshot", None)
    set_roots(None)
    yield
    set_roots(None)


@pytest.fixture
def two_dirs(tmp_path):
    """Two sibling directories, real paths, each holding a two-tree file."""
    base = tmp_path.resolve()
    a, b = base / "a", base / "b"
    for d in (a, b):
        d.mkdir()
        (d / "t.nwk").write_text(f"{TREE}\n{TREE}\n")
    return a, b


def _outside_message(path: Path, root_list: list[str]) -> str:
    return (
        f"trees_path: {path} resolves to {path}, which is outside the configured "
        f"roots {root_list}. This server only opens files under those "
        f"directories ({ENV} / --root)."
    )


def test_root_flag_replaces_the_environment_in_a_real_server(two_dirs):
    """--root wins over PHYLOKIT_ROOTS and is not merged with it: with the env
    naming a and the flag naming b, a file in a is refused. The env alone
    admits a and refuses b. Each refusal is the exact text the caller sees."""
    a, b = two_dirs

    env_only = _child_env(**{ENV: str(a)})
    _assert_serves_same_trees(
        _call_real_server(env_only, "compare_trees", {"trees_path": str(a / "t.nwk")})
    )
    refused = _call_real_server(
        env_only, "compare_trees", {"trees_path": str(b / "t.nwk")}
    )
    assert refused["result"]["isError"] is True
    assert refused["result"]["content"] == [
        {"type": "text", "text": TOOL_ERROR + _outside_message(b / "t.nwk", [str(a)])}
    ]

    both = ("--root", str(b))
    _assert_serves_same_trees(
        _call_real_server(
            env_only, "compare_trees", {"trees_path": str(b / "t.nwk")}, args=both
        )
    )
    refused = _call_real_server(
        env_only, "compare_trees", {"trees_path": str(a / "t.nwk")}, args=both
    )
    assert refused["result"]["isError"] is True
    assert refused["result"]["content"] == [
        {"type": "text", "text": TOOL_ERROR + _outside_message(a / "t.nwk", [str(b)])}
    ]


def test_main_resolves_each_root_once_against_the_startup_directory(
    fresh_roots, two_dirs, monkeypatch
):
    """`main` with the real `set_roots` (only the server stubbed): relative
    roots resolve against the working directory at startup, keep their order,
    win over the environment, and do not move when the directory changes."""
    a, b = two_dirs
    (a / "data").mkdir()
    monkeypatch.setenv(ENV, str(b))
    assert configured_roots() == [str(b)]

    class Stub:
        def run(self) -> None:
            pass

    monkeypatch.setattr(server, "build_server", Stub)
    monkeypatch.chdir(a)
    monkeypatch.setattr(
        sys, "argv", ["phylokit-mcp", "--root", "data", "--root", str(b)]
    )
    server.main()
    assert configured_roots() == [str(a / "data"), str(b)]
    monkeypatch.chdir(b)
    assert configured_roots() == [str(a / "data"), str(b)]


def test_a_relative_env_root_resolves_when_first_read_and_stays(
    fresh_roots, two_dirs, monkeypatch
):
    a, b = two_dirs
    for d in (a, b):
        (d / "data").mkdir()
        (d / "data" / "x.fa").write_text(">x\nACGT\n")
    monkeypatch.chdir(a)
    monkeypatch.setenv(ENV, "data")
    assert configured_roots() == [str(a / "data")]
    monkeypatch.chdir(b)
    assert configured_roots() == [str(a / "data")]
    # The root binds the file under a/, not the one now under ./data.
    assert read_path(str(a / "data" / "x.fa"), "fasta_path") == ">x\nACGT\n"
    with pytest.raises(PathOutsideRootsError) as exc:
        read_path("data/x.fa", "fasta_path")
    assert str(exc.value) == (
        f"fasta_path: data/x.fa (relative paths resolve against the server's "
        f"working directory, {b}) resolves to {b / 'data' / 'x.fa'}, which is "
        f"outside the configured roots {[str(a / 'data')]}. This server only "
        f"opens files under those directories ({ENV} / --root)."
    )


def test_separators_only_confine_to_nothing_while_blank_means_unrestricted(
    fresh_roots, two_dirs, monkeypatch
):
    """A value of only separators names zero roots and is NOT treated as
    unset: it fails closed. A blank value is unset."""
    a, _ = two_dirs
    target = a / "t.nwk"
    monkeypatch.setenv(ENV, "   ")
    assert configured_roots() is None
    assert read_path(str(target), "trees_path") == f"{TREE}\n{TREE}\n"

    for value in (os.pathsep, os.pathsep * 3, f" {os.pathsep} "):
        monkeypatch.setenv(ENV, value)
        assert configured_roots() == []
        with pytest.raises(PathOutsideRootsError) as exc:
            read_path(str(target), "trees_path")
        assert str(exc.value) == _outside_message(target, [])


def test_a_root_that_does_not_exist_yet_refuses_until_it_is_created(
    fresh_roots, tmp_path, monkeypatch
):
    base = tmp_path.resolve()
    later = base / "later"
    monkeypatch.setenv(ENV, str(later))
    assert configured_roots() == [str(later)]
    with pytest.raises(PathOutsideRootsError) as exc:
        read_path(str(base / "t.nwk"), "trees_path")
    assert str(exc.value) == _outside_message(base / "t.nwk", [str(later)])
    later.mkdir()
    (later / "t.nwk").write_text(TREE)
    assert read_path(str(later / "t.nwk"), "trees_path") == TREE


def test_a_file_named_as_a_root_admits_that_file_and_nothing_beside_it(
    fresh_roots, two_dirs, monkeypatch
):
    a, _ = two_dirs
    (a / "other.nwk").write_text(TREE)
    monkeypatch.setenv(ENV, str(a / "t.nwk"))
    assert read_path(str(a / "t.nwk"), "trees_path") == f"{TREE}\n{TREE}\n"
    with pytest.raises(PathOutsideRootsError) as exc:
        read_path(str(a / "other.nwk"), "trees_path")
    assert str(exc.value) == _outside_message(a / "other.nwk", [str(a / "t.nwk")])


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a root written '~/data' (PHYLOKIT_ROOTS or --root, from a client "
        "config with no shell) is not expanded: it becomes <cwd>/~/data and "
        "every path under the home directory is refused, though fasta_path "
        "itself expands '~'"
    ),
)
def test_a_tilde_root_means_the_home_directory_like_a_tilde_path(
    fresh_roots, tmp_path, monkeypatch
):
    home = tmp_path.resolve() / "home"
    elsewhere = tmp_path.resolve() / "cwd"
    (home / "data").mkdir(parents=True)
    elsewhere.mkdir()
    (home / "data" / "x.fa").write_text(">x\nACGT\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(elsewhere)

    # Positive control: unconfined, a path argument's '~' is the home directory.
    assert read_path("~/data/x.fa", "fasta_path") == ">x\nACGT\n"
    # And an absolute root admits it.
    set_roots([str(home / "data")])
    assert read_path("~/data/x.fa", "fasta_path") == ">x\nACGT\n"
    set_roots(None)

    monkeypatch.setenv(ENV, "~/data")
    assert configured_roots() == [str(home / "data")]
    assert read_path("~/data/x.fa", "fasta_path") == ">x\nACGT\n"
    set_roots(["~/data"])
    assert configured_roots() == [str(home / "data")]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "--root '' (e.g. an unset variable in a client config) silently "
        "becomes the server's working directory -- and with cwd '/', a root "
        "that admits every path -- while a blank PHYLOKIT_ROOTS entry is dropped"
    ),
)
def test_a_blank_root_flag_is_not_the_working_directory(
    fresh_roots, two_dirs, monkeypatch, capsys
):
    a, b = two_dirs

    class Stub:
        def run(self) -> None:
            pass

    monkeypatch.setattr(server, "build_server", Stub)
    monkeypatch.chdir(a)

    # Positive controls: a blank environment entry is dropped, and a real
    # flag confines to its directory.
    monkeypatch.setenv(ENV, os.pathsep.join(["", str(b)]))
    assert configured_roots() == [str(b)]
    monkeypatch.delenv(ENV)
    monkeypatch.setattr(sys, "argv", ["phylokit-mcp", "--root", str(b)])
    server.main()
    assert configured_roots() == [str(b)]
    set_roots(None)

    monkeypatch.setattr(sys, "argv", ["phylokit-mcp", "--root", ""])
    try:
        server.main()
    except SystemExit as exc:
        # Refused at startup, by argparse: usage error, naming the option.
        assert exc.code == 2
        assert "--root" in capsys.readouterr().err
        return
    assert str(a) not in (configured_roots() or [])


# --------------------------------------------------------------------------
# OMP_NUM_THREADS / MKL_NUM_THREADS
# --------------------------------------------------------------------------

_THREADS_PROBE = (
    "import os, sys\n"
    "from phylokit_mcp import server\n"
    "before = 'piqtree' in sys.modules\n"
    "server.engine.piqtree()\n"
    "print(before, os.environ.get('OMP_NUM_THREADS'), "
    "os.environ.get('MKL_NUM_THREADS'), server.capabilities()['threads_pinned'])\n"
)


def test_threads_are_pinned_to_1_unless_the_host_set_them_and_that_is_reported():
    """Unset, both become "1" before piqtree loads and capabilities says
    pinned. A value the host set is kept, never overwritten, and an OMP value
    other than "1" is reported as not pinned."""
    seen = {}
    for omp, mkl in ((None, None), ("4", None), (None, "8"), ("1", "1")):
        env = _child_env(OMP_NUM_THREADS=omp, MKL_NUM_THREADS=mkl)
        proc = _child_python(_THREADS_PROBE, env)
        assert proc.returncode == 0, proc.stderr
        seen[(omp, mkl)] = proc.stdout.strip()
    assert seen == {
        (None, None): "False 1 1 True",
        ("4", None): "False 4 1 False",
        (None, "8"): "False 1 8 True",
        ("1", "1"): "False 1 1 True",
    }
