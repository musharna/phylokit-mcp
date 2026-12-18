"""`python -m phylokit_mcp.server` starts the server, checked in this process.

The module's docstring says this entry point must work, not just the console
script, and `tests/test_main_exact.py` drives it in a child process, which no
coverage or mutation run in this process can see. Here the module is run as
`__main__` with `runpy`, and only the transport is replaced.
"""

from __future__ import annotations

import runpy
import sys

from mcp.server.mcpserver import MCPServer


def test_running_the_module_as_main_starts_the_server(monkeypatch):
    started: list[str] = []
    monkeypatch.setattr(
        MCPServer, "run", lambda self, *a, **k: started.append(self.name)
    )
    monkeypatch.setattr(sys, "argv", ["phylokit-mcp"])
    # Run a fresh copy, as `python -m` does; monkeypatch puts the imported
    # module back afterwards.
    monkeypatch.delitem(sys.modules, "phylokit_mcp.server", raising=False)
    runpy.run_module("phylokit_mcp.server", run_name="__main__")
    assert started == ["phylokit-mcp"]


def test_importing_the_module_starts_nothing(monkeypatch):
    # Positive control for the guard: the same module run under its own name
    # defines the server and does not start it.
    started: list[str] = []
    monkeypatch.setattr(
        MCPServer, "run", lambda self, *a, **k: started.append(self.name)
    )
    monkeypatch.setattr(sys, "argv", ["phylokit-mcp"])
    # Run a fresh copy, as `python -m` does; monkeypatch puts the imported
    # module back afterwards.
    monkeypatch.delitem(sys.modules, "phylokit_mcp.server", raising=False)
    namespace = runpy.run_module("phylokit_mcp.server", run_name="phylokit_mcp.server")
    assert callable(namespace["main"])
    assert started == []
