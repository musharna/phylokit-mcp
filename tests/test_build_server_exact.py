"""What `build_server` publishes, compared whole: the handshake and every tool.

Written for the 81 of `build_server`'s 105 mutants that survived the nightly
run (#51). The tests that build a server checked that the seven tools exist,
that each has an input schema and a description, and the server's name and
version. None read what a client reads before it calls anything: each tool's
title, its behaviour hints, whether it publishes the schema of its result, and
the server's instructions. So a title blanked or recased, a hint dropped (an
absent `destructiveHint` or `openWorldHint` reads as true, the protocol's
default), the instructions left out, or a tool published without its result
schema all went unobserved.

For these seven tools `structured_output=True` publishes nothing that None, or
no argument, would not: the SDK derives a TypedDict result's schema either way.
What True adds is a guard. A result type with no JSON Schema stops the server
being built, where None registers that tool with no output schema, notes it in
an INFO log line, and returns its results as JSON text with no
`structuredContent`. So the 14 mutants that pass None or drop the argument
publish the same tool list as the original, and one test swaps one tool at a
time for a stand-in whose result type has no schema.

The handshake and the tool list are read through the SDK's own client, in
process, and once more from the real entry point over stdio. Each tool's input
schema is left out: it is the tool function's own signature, not something
`build_server` chooses.
"""

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import tomllib
from pathlib import Path
from typing import Any, TypedDict

import anyio
import pytest
from mcp.client.client import Client
from mcp.server.mcpserver.exceptions import InvalidSignature

from phylokit_mcp import server
from phylokit_mcp.server import (
    AlignResult,
    CapabilitiesResult,
    CompareResult,
    ModelResult,
    PositionsResult,
    SimulationResult,
    TreeResult,
)

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"

# The hints a client reads to decide, without asking, whether a call is safe to
# make or to retry.
READ_ONLY = {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}
# align_sequences is not read-only, since `out_path` can create a file, and not
# destructive, since an existing file is refused rather than overwritten. It
# does not claim to be idempotent.
CREATES_A_FILE = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": False,
}

# Per tool: its title, its hints, and the TypedDict its result schema is
# built from.
TOOLS = {
    "infer_tree": (
        "Infer a phylogenetic tree with bootstrap support",
        READ_ONLY,
        TreeResult,
    ),
    "select_substitution_model": (
        "Rank substitution models, with the margin over the runners-up",
        READ_ONLY,
        ModelResult,
    ),
    "compare_trees": ("Compare two tree topologies", READ_ONLY, CompareResult),
    "simulate_alignment": (
        "Simulate an alignment from a known tree",
        READ_ONLY,
        SimulationResult,
    ),
    "align_sequences": (
        "Align sequences with MAFFT, ready for infer_tree",
        CREATES_A_FILE,
        AlignResult,
    ),
    "map_positions": (
        "Map a residue to its alignment column and across sequences",
        READ_ONLY,
        PositionsResult,
    ),
    "capabilities": ("Engine capabilities and limits", READ_ONLY, CapabilitiesResult),
}

# The keys of a listed tool that come from the tool function itself, compared
# on their own below or not at all.
FROM_THE_FUNCTION = ("description", "inputSchema", "outputSchema")


def _declared_version() -> str:
    """The version pyproject declares: the one source independent of the code."""
    declared = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    assert declared  # "" == "" would pass for an unversioned server
    return declared


def _wire(model) -> dict[str, Any]:
    """A protocol model as it goes over the wire: camelCase, unset fields left out."""
    return model.model_dump(by_alias=True, mode="json", exclude_none=True)


def _shape(schema: dict[str, Any] | None) -> tuple | None:
    """What a client plans around in an output schema: its type and title, the
    fields a result may hold and the fields it always holds."""
    if schema is None:
        return None
    return (
        schema["type"],
        schema["title"],
        sorted(schema["properties"]),
        sorted(schema.get("required", [])),
    )


def _shape_of(result: type) -> tuple:
    """`_shape` of the schema of the TypedDict `result`."""
    return (
        "object",
        result.__name__,
        sorted(result.__required_keys__ | result.__optional_keys__),
        sorted(result.__required_keys__),
    )


def _assert_tools_published_whole(tools: list[dict[str, Any]]) -> None:
    """`tools`, as a client receives them, are the seven tools with their
    titles and hints, each docstring as its description, and each result
    type's schema as its output schema."""
    by_name = {t["name"]: t for t in tools}
    assert len(by_name) == len(tools), [t["name"] for t in tools]
    assert {
        name: {k: v for k, v in t.items() if k not in FROM_THE_FUNCTION}
        for name, t in by_name.items()
    } == {
        name: {"name": name, "title": title, "annotations": hints}
        for name, (title, hints, _) in TOOLS.items()
    }
    for name, (_, _, result) in TOOLS.items():
        assert by_name[name]["description"] == getattr(server, name).__doc__, name
        assert _shape(by_name[name].get("outputSchema")) == _shape_of(result), name


def _connect():
    """The handshake and the tool list, read through the SDK's client."""

    async def go():
        async with Client(server.build_server()) as client:
            listed = await client.list_tools()
            return client.server_info, client.instructions, listed.tools

    return anyio.run(go)


def test_the_handshake_names_the_server_its_version_and_its_instructions():
    """`serverInfo` whole, and the instructions a client hands its model before
    the first call: they are where the server says that a topology without
    support is not a result, and which bootstrap line each method uses."""
    assert server.INSTRUCTIONS.strip()  # None == None would pass otherwise
    info, instructions, _ = _connect()
    assert _wire(info) == {"name": "phylokit-mcp", "version": _declared_version()}
    assert instructions == server.INSTRUCTIONS


def test_each_tool_is_listed_with_its_title_hints_and_result_schema():
    """Every tool as `tools/list` gives it, compared whole but for the input
    schema. An absent hint is not "unknown" to a client: the protocol gives it
    a default, and destructiveHint and openWorldHint default to true."""
    _, _, tools = _connect()
    _assert_tools_published_whole([_wire(t) for t in tools])


class _Opaque:
    """A class pydantic has no JSON Schema for."""


class _Unpublishable(TypedDict):
    tree: _Opaque


class _Publishable(TypedDict):
    tree: str


def _stand_in(name: str, result: type):
    """A tool named `name` that takes nothing and declares `result` as its
    result type. Registration reads only its name, docstring and signature."""

    def tool():
        raise AssertionError("registration must not call the tool")

    tool.__annotations__ = {"return": result}
    tool.__name__ = tool.__qualname__ = name
    return tool


@pytest.mark.parametrize("name", list(TOOLS))
def test_a_result_type_without_a_schema_stops_the_server_being_built(name, monkeypatch):
    """One tool at a time swapped for a stand-in, whose result type is first a
    TypedDict pydantic can describe and then one it cannot. Only the result
    type differs between the two, so the refusal is the result type's doing.
    The SDK's message is not compared whole: its wording is the SDK's, so only
    the two names this test chose are read from it."""
    monkeypatch.setattr(server, name, _stand_in(name, _Publishable))
    built = {t.name: t for t in anyio.run(server.build_server().list_tools)}
    assert sorted(built) == sorted(TOOLS)
    assert _shape(built[name].output_schema) == _shape_of(_Publishable)

    monkeypatch.setattr(server, name, _stand_in(name, _Unpublishable))
    with pytest.raises(InvalidSignature) as refused:
        server.build_server()
    assert type(refused.value) is InvalidSignature
    assert name in str(refused.value)
    assert _Unpublishable.__qualname__ in str(refused.value)


# A guard against a hang, not a budget: the server answers `initialize` once
# it has imported piqtree and cogent3, which takes seconds on a loaded host.
HANG_GUARD_S = 180


def _ask(proc, lines: queue.Queue, err, request: dict[str, Any]) -> dict[str, Any]:
    """Send one request; return its result once the line answering it arrives."""
    proc.stdin.write(json.dumps(request) + "\n")
    proc.stdin.flush()
    while True:
        try:
            line = lines.get(timeout=HANG_GUARD_S)
        except queue.Empty:
            line = None
        if line is None:  # the guard fired, or the server closed stdout
            err.seek(0)
            raise AssertionError(
                f"no answer to {request['method']}; server stderr:\n"
                f"{err.read()[-2000:]}"
            )
        if line.startswith("{"):
            answer = json.loads(line)
            if answer.get("id") == request["id"]:
                assert "result" in answer, answer
                return answer["result"]


def _over_stdio() -> tuple[dict[str, Any], dict[str, Any]]:
    """`initialize` and `tools/list` answered by a real server process.

    The child runs the console script's entry point, `phylokit_mcp.server:main`,
    as `uvx phylokit-mcp` does. Not `python -m phylokit_mcp.server`: run that
    way the module is `__main__`, and mutmut picks the active mutant by module
    name, so a `-m` child serves the original code under every mutant of
    server.py. The child imports the package this test imported (PYTHONPATH),
    and inherits the environment and the working directory, so under mutmut it
    serves the same mutant. Lines are read on a thread: a reader that waits on
    the pipe can miss a line already buffered behind the one it read.
    """
    package_dir = str(Path(server.__file__).resolve().parent.parent)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, [package_dir, os.environ.get("PYTHONPATH")])
        ),
    }
    # stderr goes to a file: a pipe nobody drains can fill and stall the server.
    with tempfile.TemporaryFile(mode="w+") as err:
        proc = subprocess.Popen(
            [sys.executable, "-c", "from phylokit_mcp.server import main; main()"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            bufsize=1,
            env=env,
        )
        lines: queue.Queue = queue.Queue()

        def read() -> None:
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=read, daemon=True).start()
        try:
            init = _ask(
                proc,
                lines,
                err,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "0"},
                    },
                },
            )
            proc.stdin.write(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
                + "\n"
            )
            listed = _ask(
                proc, lines, err, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
            )
        finally:
            # EOF only now, with both answers in hand: closed earlier, the
            # server's shutdown races its answer to tools/list.
            proc.stdin.close()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return init, listed


def test_the_real_entry_point_publishes_the_same_handshake_and_tools():
    """The same comparisons over stdio, from the process a client launches."""
    init, listed = _over_stdio()
    assert init.get("serverInfo") == {
        "name": "phylokit-mcp",
        "version": _declared_version(),
    }
    assert init.get("instructions") == server.INSTRUCTIONS
    assert "nextCursor" not in listed  # all seven on one page
    _assert_tools_published_whole(listed["tools"])
