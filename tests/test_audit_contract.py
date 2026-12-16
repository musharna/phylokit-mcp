"""Contract audit: what each tool says it accepts and returns, against what it does.

Written by a test-only audit (no source module edited). Each test drives the
real code: the tool functions by direct import, and the MCP surface through the
SDK's own in-process client, so the SDK's argument coercion and output
validation run exactly as they do for a client. Simulations run real IQ-TREE.

The tests marked `xfail(strict=True, raises=AssertionError)` reproduce a bug
found by the audit: each asserts the documented behaviour, fails today on an
assertion (not on an unrelated exception), and will XPASS, failing the suite,
once the bug is fixed, so the marker has to come off with the fix. Every one
carries a positive control showing the legitimate path still works.
"""

from __future__ import annotations

import typing
from typing import Any

import anyio
import pytest
from mcp.client.client import Client

from phylokit_mcp import server
from phylokit_mcp.alignment import AlignmentError, parse_fasta
from phylokit_mcp.newick import parse_newick
from phylokit_mcp.server import (
    AlignResult,
    CapabilitiesResult,
    CompareResult,
    ModelResult,
    PositionsResult,
    SimulationResult,
    TreeResult,
    align_sequences,
    capabilities,
    compare_trees,
    map_positions,
    simulate_alignment,
)

RESULT_TYPES = {
    "infer_tree": TreeResult,
    "select_substitution_model": ModelResult,
    "compare_trees": CompareResult,
    "simulate_alignment": SimulationResult,
    "align_sequences": AlignResult,
    "map_positions": PositionsResult,
    "capabilities": CapabilitiesResult,
}

# A 5-taxon tree; `{tip}` is replaced by the label under test.
TREE5 = "(({tip}:0.1,b:0.1):0.1,c:0.1,(d:0.1,e:0.1):0.1);"

# Two rows, the first with a gap at column 3.
ROWS2 = ">s1\nAC-GT\n>s2\nACAGT\n"


def _call(tool: str, args: dict[str, Any]):
    async def go():
        async with Client(server.build_server()) as c:
            return await c.call_tool(tool, args)

    return anyio.run(go)


def _list_tools():
    async def go():
        async with Client(server.build_server()) as c:
            return (await c.list_tools()).tools

    return {t.name: t for t in anyio.run(go)}


def _text(result) -> str:
    return result.content[0].text if result.content else ""


def _fasta_names(fasta: str) -> list[str]:
    return sorted(parse_fasta(fasta))


def _tips(newick: str) -> list[str]:
    return sorted(parse_newick(newick).get_tip_names())


# ---------------------------------------------------------------------------
# Published schemas against the declared types
# ---------------------------------------------------------------------------


def test_every_output_schema_requires_exactly_the_result_types_required_keys():
    """A client trusts `outputSchema.required`: every key it lists must always
    be present, and a key it omits may be absent. Each tool's published list is
    compared with its TypedDict's own required keys, and the optional keys with
    the TypedDict's NotRequired ones (ModelResult's `restricted_to` and
    `resolved_names`, CapabilitiesResult's `substitution_models`)."""
    tools = _list_tools()
    assert sorted(tools) == sorted(RESULT_TYPES)
    for name, result_type in RESULT_TYPES.items():
        schema = tools[name].output_schema
        assert schema is not None, name
        assert sorted(schema["required"]) == sorted(result_type.__required_keys__)
        assert sorted(schema["properties"]) == sorted(
            typing.get_type_hints(result_type)
        )
    # The optional keys, named: the only three in the surface.
    assert ModelResult.__optional_keys__ == {"restricted_to", "resolved_names"}
    assert CapabilitiesResult.__optional_keys__ == {"substitution_models"}
    for name in RESULT_TYPES.keys() - {"select_substitution_model", "capabilities"}:
        assert RESULT_TYPES[name].__optional_keys__ == frozenset(), name


def test_input_schemas_require_exactly_the_arguments_without_a_default():
    """Each tool's `inputSchema.required` names the parameters a call cannot
    omit, and a call omitting one is refused by the SDK before the tool runs;
    a call giving it runs."""
    tools = _list_tools()
    required = {
        name: sorted(t.input_schema.get("required", [])) for name, t in tools.items()
    }
    assert required == {
        "infer_tree": [],
        "select_substitution_model": [],
        "compare_trees": [],
        "simulate_alignment": ["newick"],
        "align_sequences": [],
        "map_positions": ["aligned"],
        "capabilities": [],
    }
    # `ctx`, injected by the SDK, is never part of the published input.
    for t in tools.values():
        assert "ctx" not in t.input_schema["properties"], t.name
    assert tools["infer_tree"].input_schema["properties"]["support_method"]["enum"] == [
        "bootstrap",
        "ufboot",
    ]

    missing = _call("map_positions", {"column": 1, "fasta": ROWS2})
    assert missing.is_error
    assert "aligned\n  Field required" in _text(missing)
    given = _call("map_positions", {"aligned": True, "column": 1, "fasta": ROWS2})
    assert not given.is_error, _text(given)
    assert given.structured_content["column"] == 1


def test_structured_content_is_the_direct_return_value_exactly():
    """What a client receives as `structuredContent` is what the tool function
    returns, key for key, after the SDK validates it against the result type:
    nothing dropped, renamed or coerced. A refused call carries no
    structured content and its reason in the text."""
    a = "((a,b),(c,d),e);"
    b = "((a,c),(b,d),e);"
    r = _call("compare_trees", {"newick_a": a, "newick_b": b})
    assert not r.is_error, _text(r)
    assert r.structured_content == compare_trees(a, b)
    assert r.structured_content == {
        "robinson_foulds": 4,
        "normalised_robinson_foulds": 1.0,
        "identical_topology": False,
        "n_shared_clades": 0,
        "only_in_a": ["c|d", "c|d|e"],
        "only_in_b": ["b|d", "b|d|e"],
        "shared_taxa": 5,
        "warnings": [],
    }

    r = _call("map_positions", {"aligned": True, "column": 3, "fasta": ROWS2})
    assert not r.is_error, _text(r)
    assert r.structured_content == map_positions(True, column=3, fasta=ROWS2)
    assert r.structured_content["rows"] == {
        "s1": {"position": None, "residue": "-", "between": [2, 3]},
        "s2": {"position": 3, "residue": "A"},
    }

    r = _call("capabilities", {"include_models": True})
    assert not r.is_error, _text(r)
    assert r.structured_content == capabilities(include_models=True)
    assert (
        len(r.structured_content["substitution_models"])
        == (r.structured_content["n_substitution_models"])
    )

    refused = _call("compare_trees", {"newick_a": a})
    assert refused.is_error
    assert refused.structured_content is None
    assert _text(refused) == (
        "Error executing tool compare_trees: Give both newick_a and newick_b, "
        "or trees_path."
    )


def test_align_sequences_refuses_outside_the_published_sequence_count_limits():
    """`capabilities.limits` publishes 2 and 200 as the bounds of
    `align_sequences`; one sequence and 201 are refused by count, before MAFFT
    is looked for, and 2 and 200 pass the count check (reaching MAFFT, or its
    install refusal on a host without it)."""
    limits = capabilities()["limits"]
    assert (limits["min_sequences_to_align"], limits["max_taxa"]) == (2, 200)

    def fasta(n: int) -> str:
        return "".join(f">s{i}\nACGTACGTAC\n" for i in range(n))

    for n, needle in (
        (1, "Need at least 2 sequences to align, got 1."),
        (201, "Got 201 sequences; this server caps at 200."),
    ):
        with pytest.raises(AlignmentError) as exc:
            align_sequences(fasta(n))
        assert str(exc.value) == needle

    from phylokit_mcp import msa

    for n in (2, 200):
        msa.validate_unaligned(parse_fasta(fasta(n)), "dna")  # does not raise


# ---------------------------------------------------------------------------
# simulate_alignment: a tip label the parser accepts and IQ-TREE misreads
# ---------------------------------------------------------------------------


def _simulated_names_match_or_refused(label: str) -> None:
    newick = TREE5.format(tip=label)
    try:
        out = simulate_alignment(newick, length=50, seed=3)
    except ValueError as exc:
        # A refusal is a correct fix too, if it names the label.
        assert parse_newick(newick).get_tip_names()[0] in str(exc), str(exc)
        return
    assert _fasta_names(out["fasta"]) == _tips(out["true_newick"]), (
        f"simulated FASTA names {_fasta_names(out['fasta'])} are not the tips "
        f"of true_newick {_tips(out['true_newick'])}"
    )
    assert out["alignment"]["n_taxa"] == 5


def test_simulate_alignment_rows_are_the_true_trees_tips_for_plain_labels():
    """Positive control for the two xfail groups below: with unquoted labels
    the FASTA rows are exactly the tips of `true_newick`."""
    out = simulate_alignment(TREE5.format(tip="a"), length=50, seed=3)
    assert _fasta_names(out["fasta"]) == ["a", "b", "c", "d", "e"]
    assert _tips(out["true_newick"]) == ["a", "b", "c", "d", "e"]
    assert out["alignment"]["n_taxa"] == 5
    _simulated_names_match_or_refused("x_y")
    _simulated_names_match_or_refused("x.y")


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "simulate_alignment passes quoted Newick labels to IQ-TREE, which does "
        "not read quotes: 'p,q' is simulated as two taxa, 'x[y]' as x, 'x''y' "
        "as x_y, while true_newick reports the labels given"
    ),
)
@pytest.mark.parametrize("label", ["'p,q'", "'x[y]'", "'x''y'"])
def test_simulate_alignment_rows_match_true_newick_for_quoted_labels(label):
    """Seen failing: for `'p,q'` the FASTA has 6 rows (p, q, b, c, d, e) and
    `alignment.n_taxa` is 6, from a 5-tip tree whose `true_newick` still names
    `p,q`. The positive-control workflow (simulate, infer, compare back) then
    compares trees on different taxa without any warning from this tool."""
    _simulated_names_match_or_refused(label)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "simulate_alignment accepts a quoted label with a space, ':' or ';' "
        "that IQ-TREE's Newick reader rejects, and its IqTreeError reaches the "
        "client as the masked 'Error executing tool simulate_alignment'"
    ),
)
@pytest.mark.parametrize("label", ["'x y'", "'h:1'", "'a;b'"])
def test_simulate_alignment_quoted_label_is_simulated_or_refused_by_name(label):
    """Seen failing: the call ends in piqtree's IqTreeError ("Expecting ')',
    but found 'y' instead"), which is not the long-branch refusal the tool
    translates, so it is re-raised and the client sees only the masked text.
    Valid Newick that parse_newick accepted is a caller input: it should be
    simulated, or refused with its reason."""
    plain = _call("simulate_alignment", {"newick": TREE5.format(tip="a"), "length": 50})
    assert not plain.is_error, _text(plain)
    assert _fasta_names(plain.structured_content["fasta"]) == ["a", "b", "c", "d", "e"]

    r = _call("simulate_alignment", {"newick": TREE5.format(tip=label), "length": 50})
    if r.is_error:
        assert _text(r) != "Error executing tool simulate_alignment", (
            f"{label}: refused as a masked crash, reason dropped"
        )
        return
    sc = r.structured_content
    assert _fasta_names(sc["fasta"]) == _tips(sc["true_newick"])


# ---------------------------------------------------------------------------
# compare_trees: trees_path is read differently from the same trees inline
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "compare_trees' trees_path splits the file on every ';', including one "
        "inside a quoted label or a [comment], so two valid trees are refused "
        "as 'found 4' (or 3) though the same text inline compares"
    ),
)
@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("(('x;y',b),(c,d));", "(('x;y',c),(b,d));"),
        ("((a,b)[note; here],(c,d));", "((a,c),(b,d));"),
    ],
    ids=["quoted-label", "comment"],
)
def test_trees_path_reads_the_same_two_trees_as_the_inline_arguments(tmp_path, a, b):
    """Seen failing: `trees_path must hold exactly two Newick trees ...; found
    4.` (3 for the comment case). The inline call is the positive control: both strings are valid Newick
    and compare. A file of two trees without `;` inside them reads the same as
    inline, also checked here."""
    inline = compare_trees(a, b)
    assert inline["robinson_foulds"] == 2
    assert inline["shared_taxa"] == 4

    plain = tmp_path / "plain.nwk"
    plain.write_text("((a,b),(c,d));\n((a,c),(b,d));\n")
    assert compare_trees(trees_path=str(plain)) == compare_trees(
        "((a,b),(c,d));", "((a,c),(b,d));"
    )

    path = tmp_path / "trees.nwk"
    path.write_text(f"{a}\n{b}\n")
    try:
        from_file = compare_trees(trees_path=str(path))
    except ValueError as exc:
        raise AssertionError(f"trees_path refused two valid trees: {exc}") from exc
    assert from_file == inline


# ---------------------------------------------------------------------------
# The MCP argument layer: what the SDK does to an argument before the tool
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "over MCP an integer argument given JSON true is coerced to 1 before the "
        "tool's own check: simulate_alignment(seed=true) runs with seed 1, though "
        "the schema says integer and engine.is_integer refuses bool"
    ),
)
def test_integer_arguments_refuse_a_boolean_over_mcp():
    """Seen failing: `seed: true` and `length: true` return a simulation (seed
    1, length 1). The direct call refuses `True` by design (engine.is_integer:
    "took True as 1" was a bug), and the published input schema says
    `"type": "integer"`, which JSON `true` is not; only the transport accepts
    it. The positive control is seed 1 over MCP, and the direct refusal."""
    newick = TREE5.format(tip="a")
    assert (
        _call(
            "simulate_alignment", {"newick": newick, "length": 10, "seed": 1}
        ).structured_content["seed"]
        == 1
    )
    with pytest.raises(ValueError) as exc:
        simulate_alignment(newick, length=10, seed=True)
    assert str(exc.value) == (
        "seed must be an integer between 0 and 2147483647 (IQ-TREE takes a "
        "32-bit signed seed), got True."
    )
    schema = _list_tools()["simulate_alignment"].input_schema["properties"]
    assert schema["seed"]["type"] == "integer"

    for arg in ("seed", "length"):
        args = {"newick": newick, "length": 10, "seed": 1, arg: True}
        r = _call("simulate_alignment", args)
        assert r.is_error, f"{arg}=true accepted: {r.structured_content!r:.120}"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        'over MCP a nullable string argument given the string "null" is read '
        "as absent (the SDK JSON-decodes it), so map_positions cannot address a "
        "sequence named null and refuses with 'position needs sequence'"
    ),
)
def test_a_sequence_named_null_can_be_addressed_over_mcp():
    """Seen failing: `Error executing tool map_positions: position needs
    sequence: the row the residue is in.` The schema declares `sequence` a
    string and the FASTA has a row named `null`; the direct call answers, and
    so does the same call over MCP for the row `s2` (positive controls)."""
    fasta = ">null\nAC-GT\n>s2\nACAGT\n"
    direct = map_positions(True, sequence="null", position=3, fasta=fasta)
    assert direct["column"] == 4
    assert direct["rows"]["s2"] == {"position": 4, "residue": "G"}

    other = _call(
        "map_positions",
        {"aligned": True, "sequence": "s2", "position": 3, "fasta": fasta},
    )
    assert not other.is_error, _text(other)
    assert other.structured_content["column"] == 3

    r = _call(
        "map_positions",
        {"aligned": True, "sequence": "null", "position": 3, "fasta": fasta},
    )
    assert not r.is_error, _text(r)
    assert r.structured_content == direct


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        'over MCP fasta_path="null" (a file named null) is read as absent, '
        "so the call is refused with 'Give fasta ... or fasta_path'"
    ),
)
def test_a_file_named_null_can_be_passed_as_fasta_path_over_mcp(tmp_path, monkeypatch):
    """Seen failing: `Give fasta (the text inline) or fasta_path (the path of a
    file).`, to a call that gave fasta_path. The same file under another name is
    the positive control."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "null").write_text(ROWS2)
    (tmp_path / "rows").write_text(ROWS2)
    expected = map_positions(True, column=3, fasta=ROWS2)
    assert map_positions(True, column=3, fasta_path="null") == expected

    other = _call("map_positions", {"aligned": True, "column": 3, "fasta_path": "rows"})
    assert not other.is_error, _text(other)
    assert other.structured_content == expected

    r = _call("map_positions", {"aligned": True, "column": 3, "fasta_path": "null"})
    assert not r.is_error, _text(r)
    assert r.structured_content == expected


# ---------------------------------------------------------------------------
# map_positions called directly: its count arguments
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "map_positions checks position and column with isinstance(int), so True "
        "is taken as 1 and echoed as query.position=True; every other count "
        "argument refuses bool (engine.is_integer)"
    ),
)
@pytest.mark.parametrize("arg", ["position", "column"])
def test_map_positions_refuses_a_boolean_position_or_column(arg):
    """Seen failing: `map_positions(True, sequence="s1", position=True, ...)`
    returns column 1 with `query.position` True. Positive control: the
    integer 1 maps to column 1."""
    kwargs = {"sequence": "s1"} if arg == "position" else {}
    ok = map_positions(True, fasta=ROWS2, **kwargs, **{arg: 1})
    assert ok["column"] == 1
    assert ok["query"][arg] == 1
    assert ok["rows"]["s1"] == {"position": 1, "residue": "A"}

    try:
        got = map_positions(True, fasta=ROWS2, **kwargs, **{arg: True})
    except AlignmentError as exc:
        assert "got True" in str(exc), str(exc)
        return
    raise AssertionError(
        f"{arg}=True accepted: column {got['column']}, query {got['query']}"
    )
