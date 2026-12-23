"""`simulate_alignment` and the tip labels IQ-TREE cannot carry through.

piqtree hands IQ-TREE the tree as Newick text, and IQ-TREE reads a tip label
its own way (piqtree 0.8.3, every ASCII character measured below): letters,
digits and `_-./|` verbatim; any other printable character other than
`(),:;[]` and space becomes `_`; whitespace, control characters, non-ASCII
and `():;[]` stop its parser. A `,` inside a quoted label splits the tip in
two. Before the fix:

- `'a b'`, `'é'` or `'a:b'` was IQ-TREE's IqTreeError, which an MCP client
  received as `Error executing tool` with no reason;
- `'a,b'` simulated a 5-taxon alignment (`a`, `b`, ...) from a 4-tip tree;
- `a+b` beside `a#b`, or beside `a_b`, both became `a_b`, and the second row
  overwrote the first: 3 sequences came back for a 4-tip tree.

- `a+b` alone came back as a row `a_b` beside a `true_newick` tip `a+b`;
- `a|b` and `a/b` came back as written, but `infer_tree` refuses those names,
  so the output could not be fed back in.

In each case `true_newick` named tips the alignment did not carry, or the
alignment could not go where the tool says it goes. Each is now a refusal
naming the labels, before the engine runs: the labels simulated are those
`infer_tree` takes, letters, digits and `_-.`.
"""

from __future__ import annotations

import re

import pytest

from phylokit_mcp import server

# The characters IQ-TREE keeps verbatim, and the ones it reads as `_`.
VERBATIM = set("-./0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz|")
# Of those it keeps, the two that infer_tree refuses in a sequence name.
NOT_A_NAME = set("/|")
RENAMED = set("!\"#$%&'*+<=>?@\\^`{}~\x7f")
# What stops IQ-TREE's parser, or makes it read one label as two.
UNREADABLE = {chr(c) for c in range(1, 32)} | set(" ():;[],") | {"é", "α"}


def _tree(label: str, other: str = "c") -> str:
    quoted = "'" + label.replace("'", "''") + "'"
    return f"(({quoted}:0.1,{other}:0.1):0.1,(d:0.1,e:0.1):0.1);"


def _names(result: dict) -> list[str]:
    return [ln[1:] for ln in result["fasta"].splitlines() if ln.startswith(">")]


def test_the_character_classes_cover_ascii_and_do_not_overlap():
    ascii_ = {chr(c) for c in range(1, 128)}
    assert ascii_ - {"\n"} <= VERBATIM | RENAMED | UNREADABLE
    assert not VERBATIM & RENAMED
    assert not VERBATIM & UNREADABLE
    assert not RENAMED & UNREADABLE


def _name(value):
    """A test name without a backslash (tests/test_mutmut_copy.py says why)."""
    return ascii(value).replace("\\", "/")


@pytest.mark.parametrize("ch", sorted(UNREADABLE - {"\n"}), ids=_name)
def test_a_label_iqtree_cannot_read_is_refused_before_the_engine(ch, monkeypatch):
    label = f"a{ch}b"
    tree = _tree(label)
    # The label reaches the tool intact: it is the engine that cannot read it.
    assert label in server.parse_newick(tree).get_tip_names()

    def engine_must_not_run(*_a, **_k):
        raise AssertionError("the engine was reached")

    monkeypatch.setattr(
        server.engine.piqtree(), "simulate_alignment", engine_must_not_run
    )
    with pytest.raises(ValueError) as exc:
        server.simulate_alignment(tree, "JC", 20, 1)
    assert str(exc.value) == (
        f"Tip label(s) {[label]} cannot be passed to IQ-TREE: its tree reader "
        "stops at, or splits a label on, whitespace, control characters, "
        "non-ASCII characters and any of ( ) , : ; [ ]. Rename those tips; "
        "letters, digits and _ - . / | are kept as written."
    )


@pytest.mark.parametrize("ch", [" ", ",", ":", "é"], ids=_name)
def test_the_engine_itself_fails_or_misreads_those_labels(ch, monkeypatch):
    """What the check stands in front of: the real engine, given the label."""
    from piqtree.exceptions import IqTreeError

    monkeypatch.setattr(server, "_refuse_unreadable_tip_labels", lambda tips: None)
    tree = _tree(f"a{ch}b")
    if ch == ",":
        # Read as two tips: five rows for a four-tip tree.
        assert sorted(_names(server.simulate_alignment(tree, "JC", 20, 1))) == list(
            "abcde"
        )
    else:
        with pytest.raises(IqTreeError):
            server.simulate_alignment(tree, "JC", 20, 1)


@pytest.mark.parametrize(
    ("first", "second"),
    [("a+b", "a#b"), ("a+b", "a_b"), ("a'b", 'a"b'), ("x{1}", "x_1_")],
)
def test_labels_iqtree_would_read_as_one_name_are_refused(first, second):
    tree = _tree(first, other=f"'{second.replace(chr(39), chr(39) * 2)}'")
    assert {first, second} <= set(server.parse_newick(tree).get_tip_names())
    with pytest.raises(ValueError) as exc:
        server.simulate_alignment(tree, "JC", 20, 1)
    assert str(exc.value) == (
        "IQ-TREE reads any character other than letters, digits and _ - . / | "
        "as '_', so these tip labels would become one name and all but one of "
        f"their sequences would be lost: {sorted([first, second])}. Rename them "
        "apart."
    )


def test_the_engine_itself_merges_those_labels(monkeypatch):
    monkeypatch.setattr(server, "_refuse_unreadable_tip_labels", lambda tips: None)
    result = server.simulate_alignment(_tree("a+b", other="a#b"), "JC", 20, 1)
    # Four tips in, three sequences out: what the refusal prevents.
    assert sorted(_names(result)) == ["a_b", "d", "e"]


@pytest.mark.parametrize("ch", sorted(VERBATIM - NOT_A_NAME), ids=_name)
def test_a_label_iqtree_keeps_is_simulated_under_its_own_name(ch):
    label = f"a{ch}b"
    result = server.simulate_alignment(_tree(label), "JC", 20, 1)
    assert sorted(_names(result)) == sorted([label, "c", "d", "e"])
    assert label in server.parse_newick(result["true_newick"]).get_tip_names()
    # The output is a valid infer_tree input, under the same names.
    assert server._load(result["fasta"], "dna") == server.parse_fasta(result["fasta"])


@pytest.mark.parametrize("ch", sorted(RENAMED | NOT_A_NAME), ids=_name)
def test_a_label_renamed_or_not_a_sequence_name_is_refused_before_the_engine(
    ch, monkeypatch
):
    label = f"a{ch}b"
    tree = _tree(label)
    assert label in server.parse_newick(tree).get_tip_names()

    def engine_must_not_run(*_a, **_k):
        raise AssertionError("the engine was reached")

    monkeypatch.setattr(
        server.engine.piqtree(), "simulate_alignment", engine_must_not_run
    )
    with pytest.raises(ValueError) as exc:
        server.simulate_alignment(tree, "JC", 20, 1)
    assert str(exc.value) == (
        f"Tip label(s) {[label]} would not name the simulated sequences as "
        "written: IQ-TREE reads any character other than letters, digits and "
        "_ - . / | as '_', and infer_tree takes sequence names of letters, "
        "digits and _ - . only, so the alignment could not be matched to "
        "true_newick or fed back in. Rename those tips using letters, digits "
        "and _ - . only."
    )


@pytest.mark.parametrize("ch", sorted(RENAMED | NOT_A_NAME), ids=_name)
def test_the_engine_itself_renames_or_keeps_those_labels(ch, monkeypatch):
    """What the refusal stands in front of: the real engine, given the label,
    returns a row infer_tree cannot take or one not named as the tip."""
    monkeypatch.setattr(server, "_refuse_unreadable_tip_labels", lambda tips: None)
    label = f"a{ch}b"
    result = server.simulate_alignment(_tree(label), "JC", 20, 1)
    as_read = re.sub(r"[^A-Za-z0-9_\-./|]", "_", label)
    assert sorted(_names(result)) == sorted([as_read, "c", "d", "e"])
    if ch in NOT_A_NAME:
        # Kept as written, so infer_tree refuses the row's name.
        assert as_read == label
        with pytest.raises(server.AlignmentError, match=r"^Sequence name 'a.b' "):
            server._load(result["fasta"], "dna")
    else:
        # Renamed: the row is not named as the tip of true_newick.
        assert as_read == "a_b"
        assert label in server.parse_newick(result["true_newick"]).get_tip_names()
