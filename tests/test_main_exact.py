"""`server.main`, the console script, called in this process.

Every other test that runs `main` starts it in a child process
(`test_build_server_exact.py`, `test_mcp_protocol.py`), and mutmut's stats pass
records only the tests that call a function in the process it watches, so all
31 of `main`'s mutants were "no tests" in the sweep of #51: the program name,
the description, the `--root` option's name, action, metavar and help, and
what reaches `set_roots` could all change unseen.

Here `main` runs with a stand-in for the server (so nothing is served) and a
recorder for `set_roots`, and its help text is compared whole. The help is
compared with its whitespace collapsed: argparse wraps it to the terminal's
width, which is the host's, not this code's.
"""

from __future__ import annotations

import sys

import pytest

from phylokit_mcp import roots, server

HELP = (
    "usage: phylokit-mcp [-h] [--root DIR] "
    "Phylogenetic inference as an MCP server (stdio). "
    "options: "
    "-h, --help show this help message and exit "
    "--root DIR only open fasta_path and trees_path files, and only create "
    "out_path files, under DIR (repeatable; also PHYLOKIT_ROOTS, "
    "os.pathsep-separated). Unset: open any path the host user can."
)


class _Server:
    def __init__(self, served: list[str]) -> None:
        self.served = served

    def run(self) -> None:
        self.served.append("run")


@pytest.fixture
def harness(monkeypatch):
    """`main` with its server and `set_roots` replaced by recorders.

    argv[0] is a name `main` does not use, so a program name taken from it
    instead of `prog` shows in the usage line."""
    calls: dict[str, list] = {"set_roots": [], "served": []}
    monkeypatch.setattr(roots, "set_roots", calls["set_roots"].append)
    monkeypatch.setattr(server, "build_server", lambda: _Server(calls["served"]))

    def run(*argv: str) -> dict[str, list]:
        monkeypatch.setattr(sys, "argv", ["not-the-prog-name", *argv])
        server.main()
        return calls

    return run


def test_the_help_text_word_for_word(harness, capsys):
    with pytest.raises(SystemExit) as exc:
        harness("--help")
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert " ".join(out.split()) == HELP


def test_each_root_reaches_set_roots_in_order_and_the_server_runs(harness):
    assert harness("--root", "/data/a", "--root", "/data/b") == {
        "set_roots": [["/data/a", "/data/b"]],
        "served": ["run"],
    }


def test_no_root_leaves_the_roots_alone_and_the_server_runs(harness):
    assert harness() == {"set_roots": [], "served": ["run"]}


def test_an_unknown_option_is_refused_by_name_and_serves_nothing(harness, capsys):
    with pytest.raises(SystemExit) as exc:
        harness("--roots", "/data/a")
    assert exc.value.code == 2
    err = " ".join(capsys.readouterr().err.split())
    assert err == (
        "usage: phylokit-mcp [-h] [--root DIR] "
        "phylokit-mcp: error: unrecognized arguments: --roots /data/a"
    )
    # Positive control: the option as spelled is accepted, and serves.
    assert harness("--root", "/data/a") == {
        "set_roots": [["/data/a"]],
        "served": ["run"],
    }
