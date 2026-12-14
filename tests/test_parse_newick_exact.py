"""`parse_newick()` pinned to exact values: the tree it returns, and each
refusal's whole text, each refusal beside an accepted input.

14 of its 30 mutants survived the nightly mutation run (#51). No test gave it a
tree with an unnamed tip, so that refusal could stop firing, carry no message,
report twice the count, or change its last sentence. The repeated-tip refusal
was matched by two fragments ("more than once", "['a']"), so the sentence
after the names could change, and no input repeated more than eight names, so
the cut at eight could move. And no test read a refusal raised under the
default label, which is what names `simulate_alignment`'s `newick` argument,
so the default could change.

Each test here compares a whole value (the tree, its tip names, a refusal's
text), and each refusal sits beside an input that is accepted, so a parser that
refuses everything fails too. The last test drives the server through an MCP
client, where the label is the name of the argument the caller set.
"""

from __future__ import annotations

import anyio
import pytest
from cogent3 import make_tree
from cogent3.parse.newick import TreeParseError
from mcp.client.client import Client

from phylokit_mcp import server
from phylokit_mcp.newick import TreeInputError, parse_newick

UNNAMED = "Every tip needs a label, or the trees cannot be compared taxon by taxon."
REPEATED = (
    "A tree cannot hold one taxon at two places; the parser would otherwise "
    "rename the repeat (e.g. 'a' -> 'a.2') and the result would describe a "
    "taxon that is not in your data."
)


def _refusal(text: str, *label: str) -> TreeInputError:
    with pytest.raises(TreeInputError) as exc:
        parse_newick(text, *label)
    return exc.value


def test_a_tree_is_returned_whole_once_its_surrounding_whitespace_is_stripped():
    tree = parse_newick(" \n((a:0.1,b:0.2):0.3,(c:0.4,d:0.5):0.6,e:0.7);\t\n")
    assert tree.get_newick(with_distances=True) == (
        "((a:0.1,b:0.2):0.3,(c:0.4,d:0.5):0.6,e:0.7);"
    )
    assert tree.get_tip_names() == ["a", "b", "c", "d", "e"]


def test_an_underscore_in_a_tip_label_is_kept_not_read_as_a_space():
    # The Newick standard reads an unquoted '_' as a space, but the server
    # keeps it: tip names become FASTA names, and a FASTA name ends at its
    # first space.
    tree = parse_newick("((Homo_sapiens,Pan_troglodytes),(c,d),e);")
    assert tree.get_tip_names() == ["Homo_sapiens", "Pan_troglodytes", "c", "d", "e"]


def test_empty_or_blank_text_is_refused_under_the_label_it_is_given():
    # No label given: the default, which names simulate_alignment's argument.
    assert str(_refusal("")) == "newick is empty."
    assert str(_refusal(" \n\t ", "newick_b")) == "newick_b is empty."
    # Positive control: two characters are a tree, of one tip named 'a'.
    assert parse_newick("a;", "newick_b").get_tip_names() == ["a"]


def test_malformed_newick_is_refused_with_the_parsers_own_reason():
    text = "((a,b),(c,d),e"
    with pytest.raises(TreeParseError) as parser:
        make_tree(text)
    # The text is stripped before it is parsed: padded as it is here, the
    # parser would report a position on a second line instead.
    exc = _refusal(f"  {text}\n", "newick_a")
    assert str(exc) == f"newick_a is not valid Newick: {parser.value}"
    assert type(exc.__cause__) is TreeParseError
    assert str(exc.__cause__) == str(parser.value)
    assert str(_refusal(text)) == f"newick is not valid Newick: {parser.value}"
    # Positive control: closed, the same text is a tree.
    tree = parse_newick(f"{text});", "newick_a")
    assert tree.get_tip_names() == ["a", "b", "c", "d", "e"]


def test_unnamed_tips_are_counted_and_refused_whole():
    assert str(_refusal("((,b),(c,d),e);", "newick_a")) == (
        f"newick_a has 1 unnamed tip(s). {UNNAMED}"
    )
    # An empty slot, an empty quoted label and a length with no label are
    # three tips with no name.
    assert str(_refusal("((,''),(:0.1,d),e);")) == (
        f"newick has 3 unnamed tip(s). {UNNAMED}"
    )
    # Positive control: internal nodes need no label, and '0', a label that
    # reads as false once it is a number, is a name.
    tree = parse_newick("((0,b),(c,d),e);", "newick_a")
    assert tree.get_tip_names() == ["0", "b", "c", "d", "e"]


def test_repeated_tips_are_refused_whole_naming_the_first_eight_sorted():
    # Nine names repeated, written in reverse order, 'i' three times; 'a2'
    # once, which sorts between 'a' and 'b'.
    text = "((i,i),(h,h),(g,g),(f,f),(e,e),(d,d),(c,c),(b,b),(a,a),i,a2);"
    assert str(_refusal(text, "newick_b")) == (
        "newick_b names the same tip more than once: "
        f"['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']. {REPEATED}"
    )
    assert str(_refusal("((a,a),(c,d),e);")) == (
        f"newick names the same tip more than once: ['a']. {REPEATED}"
    )
    # Positive control: names are compared exactly, so names that differ in
    # case or share a prefix are different tips.
    tree = parse_newick("((a,A),(a2,b),c);", "newick_b")
    assert tree.get_tip_names() == ["a", "A", "a2", "b", "c"]


def test_the_refusals_reach_an_mcp_caller_whole_under_the_argument_name():
    """`simulate_alignment` passes no label, so the default must be the name of
    its argument, `newick`; `compare_trees` passes its own two names."""
    tree = "((a:1,b:1):1,(c:1,d:1):1,e:1);"

    async def go():
        async with Client(server.build_server()) as c:
            return [
                await c.call_tool(
                    "simulate_alignment",
                    {"newick": "((:1,b:1):1,(c:1,d:1):1,e:1);", "length": 20},
                ),
                await c.call_tool("simulate_alignment", {"newick": tree, "length": 20}),
                await c.call_tool(
                    "compare_trees",
                    {"newick_a": tree, "newick_b": "((a:1,a:1):1,(c:1,d:1):1,e:1);"},
                ),
                await c.call_tool(
                    "compare_trees", {"newick_a": tree, "newick_b": tree}
                ),
            ]

    unnamed, simulated, repeated, compared = anyio.run(go)
    assert unnamed.is_error
    assert unnamed.content[0].text == (
        "Error executing tool simulate_alignment: newick has 1 unnamed tip(s). "
        f"{UNNAMED}"
    )
    assert repeated.is_error
    assert repeated.content[0].text == (
        "Error executing tool compare_trees: newick_b names the same tip more "
        f"than once: ['a']. {REPEATED}"
    )
    # Positive controls: the same calls with every tip named once.
    assert not simulated.is_error
    assert simulated.structured_content["alignment"]["n_taxa"] == 5
    assert not compared.is_error
    assert compared.structured_content["robinson_foulds"] == 0


TRAILING_COLON = (
    "is not valid Newick: it ends with ':', which must be followed by a branch "
    "length (e.g. 'a:0.1')."
)


def test_text_ending_in_a_colon_is_refused_not_raised_as_a_type_error():
    """Found by the property tests (`test_fuzz_properties.py`): cogent3's parser
    reads the token after ':' as the length, and at the end of the text it
    calls `float(None)`, so `"(:"` and a tree cut off after its last ':' raised
    a bare TypeError, which an MCP client receives as a masked crash."""
    assert str(_refusal("(:")) == f"newick {TRAILING_COLON}"
    exc = _refusal("((a:1,b:1):1,(c:1,d:1)):  \n", "newick_b")
    assert str(exc) == f"newick_b {TRAILING_COLON}"
    assert type(exc.__cause__) is TypeError
    # Positive controls: with the length it introduces, the same text is a
    # tree; and a ':' followed by anything but a number is still the parser's
    # own refusal, not this one.
    tree = parse_newick("((a:1,b:1):1,(c:1,d:1)):0.5;", "newick_b")
    assert tree.get_tip_names() == ["a", "b", "c", "d"]
    with pytest.raises(TreeParseError) as parser:
        make_tree("((a:1,b:1):1,(c:1,d:1)):;")
    assert str(_refusal("((a:1,b:1):1,(c:1,d:1)):;")) == (
        f"newick is not valid Newick: {parser.value}"
    )


def test_a_type_error_from_the_parser_on_other_text_is_not_relabelled(monkeypatch):
    """Only the one input that is the caller's fault is translated: any other
    TypeError from the parser is a bug, and is raised as one."""
    import cogent3

    def broken(text):
        raise TypeError("a bug in the parser")

    monkeypatch.setattr(cogent3, "make_tree", broken)
    with pytest.raises(TypeError, match="^a bug in the parser$"):
        parse_newick("((a,b),(c,d));")
    assert str(_refusal("((a,b),(c,d)):")) == f"newick {TRAILING_COLON}"


def test_a_trailing_colon_reaches_an_mcp_caller_as_a_refusal():
    async def go():
        async with Client(server.build_server()) as c:
            return [
                await c.call_tool(
                    "compare_trees",
                    {"newick_a": "((a,b),(c,d),e);", "newick_b": "((a,b),(c,d),e):"},
                ),
                await c.call_tool(
                    "compare_trees",
                    {"newick_a": "((a,b),(c,d),e);", "newick_b": "((a,c),(b,d),e);"},
                ),
            ]

    refused, compared = anyio.run(go)
    assert refused.is_error
    assert refused.content[0].text == (
        f"Error executing tool compare_trees: newick_b {TRAILING_COLON}"
    )
    # Positive control: the same call with a complete tree is answered.
    assert not compared.is_error
    assert compared.structured_content["robinson_foulds"] == 4
