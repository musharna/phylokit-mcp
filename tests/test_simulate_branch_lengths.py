"""`simulate_alignment` refuses branch lengths the simulator cannot honour.

Found by the property tests (`test_fuzz_properties.py`): `simulate_alignment`
checked that every edge HAD a length, never what the length was, so IQ-TREE
was the first to judge each value. An infinite length, or a mean of 10 or more,
came back as piqtree's IqTreeError, which an MCP client receives as a masked
crash; a negative or NaN length was simulated as 0 while `true_newick` reported
the value given, so the "true tree" was not the tree simulated.

Each refusal sits beside an accepted tree. The mean-length limit is IQ-TREE's
own, judged by the engine and passed on, and is checked against the engine on
both sides, so a piqtree that moves or rewords it fails here.
"""

from __future__ import annotations

import anyio
import pytest
from cogent3 import make_tree
from mcp.client.client import Client
from piqtree.exceptions import IqTreeError

from phylokit_mcp import engine, server
from phylokit_mcp.alignment import parse_fasta
from phylokit_mcp.server import simulate_alignment

UNUSABLE = (
    "IQ-TREE simulates a negative or NaN length as 0 and cannot read an "
    "infinite one, so the tree returned as the true tree would not be the tree "
    "simulated."
)
TOO_LONG = (
    "It refuses a mean branch length of 10 substitutions per site or more; "
    "lengths in generations or years must be rescaled first."
)


def _refusal(newick: str) -> str:
    with pytest.raises(ValueError) as exc:
        simulate_alignment(newick, length=20, seed=1)
    assert type(exc.value) is ValueError
    return str(exc.value)


def test_non_finite_and_negative_lengths_are_refused_beside_zero_accepted():
    assert _refusal("(a:inf,b:0.1,c:0.1,d:0.1);") == (
        f"1 branch length(s) are not finite and non-negative ([inf]). {UNUSABLE}"
    )
    assert _refusal("((a:nan,b:0.1):-0.5,c:0.1,d:-1);") == (
        "3 branch length(s) are not finite and non-negative "
        f"([nan, -0.5, -1.0]). {UNUSABLE}"
    )
    # The root's length counts, as it does in IQ-TREE's own mean.
    assert _refusal("((a:0.1,b:0.1):0.1,c:0.1,d:0.1):-inf;") == (
        f"1 branch length(s) are not finite and non-negative ([-inf]). {UNUSABLE}"
    )
    # Positive control: zero is a length, and a tree of them simulates.
    zero = "((a:0.0,b:0.0):0.0,c:0.0,d:0.0);"
    r = simulate_alignment(zero, length=20, seed=1)
    assert r["true_newick"] == zero
    assert len(set(parse_fasta(r["fasta"]).values())) == 1


def test_the_engine_simulates_nan_and_negative_lengths_as_zero():
    """Why those two are refused rather than passed on: piqtree returns the
    same sequences for them as for a zero, with no error."""
    pt = engine.piqtree()

    def tip_a(length: str) -> str:
        tree = make_tree(f"(a:{length},b:0.3,c:0.3,d:0.3);")
        aln = pt.simulate_alignment(tree=tree, model="JC", length=200, rand_seed=7)
        return str(aln.get_seq("a"))

    zero = tip_a("0")
    assert tip_a("nan") == zero
    assert tip_a("-1") == zero
    # Positive control: a real length changes the sequence.
    assert tip_a("1") != zero


def test_the_engines_long_branch_refusal_is_passed_on_beside_its_limit():
    over = "(a:10.5,b:10.5,c:10.5,d:10.5);"
    at_limit = "(a:10,b:10,c:10,d:10);"
    under = "(a:9.99,b:9.99,c:9.99,d:9.99);"
    with pytest.raises(ValueError) as exc:
        simulate_alignment(over, length=20, seed=1)
    assert type(exc.value) is ValueError
    assert str(exc.value) == (
        "IQ-TREE will not simulate along this tree: Extremely long mean branch "
        f"length (10.5). {TOO_LONG}"
    )
    assert type(exc.value.__cause__) is IqTreeError
    # The count is the engine's, not re-derived here: a two-way root adds an
    # edge of length 0, so six edges of 10.5 average 9 and simulate, and the
    # root's own length, when written, counts (106 over 7 edges).
    simulate_alignment("((a:10.5,b:10.5):10.5,(c:10.5,d:10.5):10.5);", length=20)
    with pytest.raises(ValueError, match=r"length \(15\.1429\)\. It refuses"):
        simulate_alignment("((a:1,b:1):1,(c:1,d:1):1):100;", length=20)
    # The engine itself, on both sides of the limit: 10 is refused.
    pt = engine.piqtree()
    for refused in (over, at_limit):
        with pytest.raises(IqTreeError, match="^Extremely long mean branch length"):
            pt.simulate_alignment(
                tree=make_tree(refused), model="JC", length=20, rand_seed=1
            )
    pt.simulate_alignment(tree=make_tree(under), model="JC", length=20, rand_seed=1)
    with pytest.raises(ValueError, match=r"length \(10\)\. It refuses"):
        simulate_alignment(at_limit, length=20, seed=1)
    # Positive control: just under the limit, the tool simulates.
    r = simulate_alignment(under, length=20, seed=1)
    assert r["true_newick"] == under


def test_any_other_engine_error_stays_a_crash(monkeypatch):
    """Only the long-branch refusal is the caller's; an engine failure with
    any other text is not relabelled as bad input."""
    pt = engine.piqtree()

    def failing(**kwargs):
        raise IqTreeError("something else went wrong")

    monkeypatch.setattr(pt, "simulate_alignment", failing)
    with pytest.raises(IqTreeError, match="^something else went wrong$"):
        simulate_alignment("(a:0.1,b:0.1,c:0.1,d:0.1);", length=20)


def test_an_infinite_length_reaches_an_mcp_caller_as_a_refusal():
    async def go():
        async with Client(server.build_server()) as c:
            return [
                await c.call_tool(
                    "simulate_alignment",
                    {"newick": f"(a:{n},b:0.1,c:0.1,d:0.1);", "length": 20},
                )
                for n in ("inf", "0.1")
            ]

    refused, simulated = anyio.run(go)
    assert refused.is_error
    assert refused.content[0].text == (
        "Error executing tool simulate_alignment: 1 branch length(s) are not "
        f"finite and non-negative ([inf]). {UNUSABLE}"
    )
    assert not simulated.is_error


def test_the_refusal_does_not_depend_on_piqtree_exposing_its_exceptions_module(
    monkeypatch,
):
    """Review of #155: the catch named `pt.exceptions.IqTreeError`, an attribute
    that exists only because some piqtree submodule happens to import
    `piqtree.exceptions`; this file's own import of it would have hidden its
    absence. With the attribute gone, the catch's own expression raised
    AttributeError in place of the refusal."""
    monkeypatch.delattr(engine.piqtree(), "exceptions")
    with pytest.raises(ValueError) as exc:
        simulate_alignment("(a:10.5,b:10.5,c:10.5,d:10.5);", length=20, seed=1)
    assert type(exc.value) is ValueError
    assert str(exc.value).startswith(
        "IQ-TREE will not simulate along this tree: Extremely long mean branch "
        "length (10.5). "
    )
    # Positive control: without the attribute, a usable tree still simulates.
    simulate_alignment("(a:0.1,b:0.1,c:0.1,d:0.1);", length=20, seed=1)
