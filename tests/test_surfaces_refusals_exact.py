"""`server._surfaces_refusals` called directly, on a stand-in tool.

Four of its mutants survived the whole-module sweep of #51. Every tool is called
by keyword (MCP always does, and so do the unit tests), so dropping the
positional arguments it forwards passed (1). And no test read the signature it
publishes: the SDK finds the Context parameter from `__annotations__` and skips
`ctx` by name when it builds the input schema, so `ctx` could lose its
annotation (8, 12) or its default, which makes it a REQUIRED keyword in the
signature (11), and every tool still served. The signature is the wrapper's own
claim about how it may be called, so it is compared whole here, and checked
against the calls it admits.

No `from __future__ import annotations` here: like server.py, the stand-in's
annotations are evaluated, so the signature shows types, not strings.
"""

import inspect

import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from phylokit_mcp import server
from phylokit_mcp.alignment import AlignmentError


def tool(a: int, b: str, *, c: float = 0.5) -> dict:
    """A stand-in tool: positional, keyword-only and defaulted parameters."""
    return {"a": a, "b": b, "c": c, "locked": server._ENGINE_LOCK.locked()}


def refuses(why: str) -> dict:
    raise AlignmentError(why)


def crashes() -> dict:
    raise TypeError("a bug, not a refusal")


def test_positional_and_keyword_arguments_reach_the_tool_under_the_lock():
    wrapped = server._surfaces_refusals(tool)
    assert wrapped(1, "x", c=2.0) == {"a": 1, "b": "x", "c": 2.0, "locked": True}
    assert wrapped(3, b="y") == {"a": 3, "b": "y", "c": 0.5, "locked": True}
    assert wrapped(a=4, b="z", ctx=None) == {
        "a": 4,
        "b": "z",
        "c": 0.5,
        "locked": True,
    }
    assert server._ENGINE_LOCK.locked() is False


def test_the_published_signature_is_the_tools_plus_an_optional_ctx():
    wrapped = server._surfaces_refusals(tool)
    sig = inspect.signature(wrapped)
    assert str(sig) == (
        "(a: int, b: str, *, c: float = 0.5, "
        "ctx: mcp.server.mcpserver.context.Context | None = None) -> dict"
    )
    ctx = sig.parameters["ctx"]
    assert ctx.kind is inspect.Parameter.KEYWORD_ONLY
    assert ctx.default is None
    assert ctx.annotation == Context | None
    # The signature admits the calls the wrapper itself accepts: without ctx,
    # and with it. A ctx with no default would make the first one fail.
    assert sig.bind(1, "x").arguments == {"a": 1, "b": "x"}
    assert sig.bind(1, "x", ctx=None).arguments == {"a": 1, "b": "x", "ctx": None}
    with pytest.raises(TypeError) as exc:
        sig.bind(1, "x", 2.0)
    assert str(exc.value) == "too many positional arguments"
    assert wrapped.__annotations__ == {
        "a": int,
        "b": str,
        "c": float,
        "return": dict,
        "ctx": Context | None,
    }
    assert wrapped.__name__ == "tool"
    assert wrapped.__doc__ == tool.__doc__


def test_a_refusal_becomes_a_tool_error_with_its_text_and_a_bug_does_not():
    wrapped = server._surfaces_refusals(refuses)
    with pytest.raises(ToolError) as exc:
        wrapped("rows are not all the same length")
    assert str(exc.value) == "rows are not all the same length"
    assert type(exc.value.__cause__) is AlignmentError
    assert str(exc.value.__cause__) == "rows are not all the same length"

    with pytest.raises(TypeError) as bug:
        server._surfaces_refusals(crashes)()
    assert str(bug.value) == "a bug, not a refusal"

    # Positive control: the same wrapper returns a valid call's value.
    assert server._surfaces_refusals(tool)(1, "x") == {
        "a": 1,
        "b": "x",
        "c": 0.5,
        "locked": True,
    }
