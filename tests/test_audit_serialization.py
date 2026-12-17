"""Serialization round trips: what the tools write, read back.

The tools speak three formats. Newick goes out (`true_newick`, the four
`newick*` strings of `infer_tree`) and comes back in (`compare_trees`,
`simulate_alignment`, `trees_path`); FASTA goes out (`simulate_alignment`,
`align_sequences`, `out_path`) and comes back in (`fasta`, `fasta_path`); and
every result crosses JSON-RPC as `structuredContent` and as JSON text. Each
test here writes a value in one of them and reads it back through the server's
own reader, comparing whole values, with the case that must still work beside
the one that must not change.

Tests marked `xfail(strict=True)` reproduce a defect found by this audit; the
reason names it, and the test passes once it is fixed (strict: an unexpected
pass fails the run, so a fix cannot go unnoticed). Each uses `raises=` where
the failure is an exception, so it can fail only for the stated reason.
"""

from __future__ import annotations

import json
import math

import pytest
from cogent3 import make_tree
from piqtree.exceptions import IqTreeError

from phylokit_mcp.alignment import parse_fasta
from phylokit_mcp.bootstrap import STRONG_SUPPORT, WEAK_SUPPORT
from phylokit_mcp.inputs import read_path, write_new_file
from phylokit_mcp.newick import parse_newick
from phylokit_mcp.server import (
    _annotate,
    align_sequences,
    compare_trees,
    infer_tree,
    map_positions,
    simulate_alignment,
)
from phylokit_mcp.splits import canonical_splits, splits_to_newick

from .test_hostile_tool_arguments import _over_stdio

# Written out, not imported, so a change to the constants is seen here.
SUPPORTED_LINE = 0.70
STRONG_LINE = 0.95


def _tip_lengths(newick: str) -> dict[str, float]:
    return {t.name: t.length for t in parse_newick(newick).tips()}


# --------------------------------------------------------------------------
# Newick and FASTA written by the tools, read back by the tools
# --------------------------------------------------------------------------


def test_simulated_rows_and_true_newick_read_back_as_the_tree_simulated():
    """`simulate_alignment` writes FASTA and a Newick string; both are read
    back with the server's own readers. Every name and every branch length
    must come back exactly, including lengths at full double precision and in
    exponent form, which a fixed-precision writer would round."""
    given = "((a_b:0.123456789012345,x-1:1e-12):0.1,(A.B:2.5e-07,c:0.3):0.05,d:0.2);"
    out = simulate_alignment(given, model="JC", length=40, seed=7)

    rows = parse_fasta(out["fasta"])
    assert sorted(rows) == ["A.B", "a_b", "c", "d", "x-1"]
    assert {len(r) for r in rows.values()} == {40}
    assert out["alignment"]["n_taxa"] == 5
    assert out["alignment"]["n_sites"] == 40

    assert _tip_lengths(out["true_newick"]) == {
        "a_b": 0.123456789012345,
        "x-1": 1e-12,
        "A.B": 2.5e-07,
        "c": 0.3,
        "d": 0.2,
    }
    same = compare_trees(out["true_newick"], given)
    assert (same["robinson_foulds"], same["identical_topology"]) == (0, True)
    # The comparison can see a difference: a tree that moves `c` is not it.
    other = compare_trees(out["true_newick"], "((a_b,c),(A.B,x-1),d);")
    assert (other["robinson_foulds"], other["identical_topology"]) == (4, False)


def test_every_newick_infer_tree_writes_reads_back_to_its_own_taxa(fasta_hard):
    """Real engine, on names that are legal FASTA and look like numbers or
    float spellings to a Newick reader (`0`, `1.5`, `nan`, `inf`). Each of the
    four strings must parse to exactly the alignment's names; the support
    labels must read back as the clade list's values to two places; and the
    whole result must survive strict JSON (no NaN, no infinity) unchanged."""
    names = ["x-1", "1.5", "a_b", "A.B", "0", "nan", "inf"]
    rows = list(parse_fasta(fasta_hard).values())
    fasta = "".join(f">{n}\n{s}\n" for n, s in zip(names, rows, strict=True))
    out = infer_tree(fasta, model="JC", replicates=25, seed=1)
    # The short fixture at 25 replicates: supports in hundredths (0.88, 0.76,
    # 0.52 measured), so a label written to fewer places reads back different.
    assert any(round(c["support"], 1) != c["support"] for c in out["support"]["clades"])

    for key in ("newick", "newick_with_support", "newick_supported", "newick_topology"):
        assert sorted(parse_newick(out[key]).get_tip_names()) == sorted(names), key

    ml = parse_newick(out["newick"])
    for key in ("newick_with_support", "newick_topology"):
        back = compare_trees(out["newick"], out[key])
        assert back["identical_topology"] is True, key
    supported = {
        frozenset(c["taxa"])
        for c in out["support"]["clades"]
        if c["support"] >= SUPPORTED_LINE
    }
    assert canonical_splits(parse_newick(out["newick_supported"]), names) == supported
    assert canonical_splits(ml, names) == {
        frozenset(c["taxa"]) for c in out["support"]["clades"]
    }

    labelled = parse_newick(out["newick_with_support"])
    ref = min(names)
    read_back = {}
    for edge in labelled.get_edge_vector(include_root=False):
        if edge.is_tip():
            continue
        below = frozenset(edge.get_tip_names())
        side = below if ref not in below else frozenset(names) - below
        read_back[side] = edge.support
    assert read_back == {
        frozenset(c["taxa"]): round(c["support"], 2) for c in out["support"]["clades"]
    }

    wire = json.loads(json.dumps(out, allow_nan=False))
    assert wire == out
    with pytest.raises(ValueError, match="Out of range float values"):
        json.dumps({**out, "log_likelihood": math.nan}, allow_nan=False)


def test_tool_results_cross_the_json_rpc_wire_unchanged():
    """Over a real server process: non-ASCII names, a None (`null`) in a
    nested list and at top level, and a refusal, answered by one process in
    order. `structuredContent` must equal the in-process result and the text
    content must be the same JSON, so a client reading either sees one value."""
    star = {"newick_a": "(a,b,c,d);", "newick_b": "(b,a,d,c);"}
    uni = {
        "newick_a": "(('é','日本'),(c,'a_b'),e);",
        "newick_b": "(('é',c),('日本','a_b'),e);",
    }
    gap = {"aligned": True, "fasta": ">sé\n-ACT\n>b\nACGT\n", "column": 1}
    refused = {"newick_a": "(a,b,c);", "newick_b": "(a,b,c);"}
    calls = [
        ("compare_trees", star),
        ("compare_trees", uni),
        ("map_positions", gap),
        ("compare_trees", refused),
    ]
    star_r, uni_r, gap_r, refused_r = (r["result"] for r in _over_stdio(calls))

    assert star_r["structuredContent"] == {
        "robinson_foulds": 0,
        "normalised_robinson_foulds": None,
        "identical_topology": True,
        "n_shared_clades": 0,
        "only_in_a": [],
        "only_in_b": [],
        "shared_taxa": 4,
        "warnings": [],
    }
    assert uni_r["structuredContent"] == compare_trees(**uni)
    assert uni_r["structuredContent"]["only_in_a"] == ["e|é|日本", "é|日本"]
    assert uni_r["structuredContent"]["only_in_b"] == ["c|e|é", "c|é"]
    assert gap_r["structuredContent"] == map_positions(**gap)
    assert gap_r["structuredContent"]["rows"]["sé"] == {
        "position": None,
        "residue": "-",
        "between": [None, 1],
    }
    for r in (star_r, uni_r, gap_r):
        assert r["isError"] is False
        assert json.loads(r["content"][0]["text"]) == r["structuredContent"]

    assert refused_r["isError"] is True
    assert refused_r["content"][0]["text"] == (
        "Error executing tool compare_trees: Only 3 shared taxa; at least 4 "
        "are needed for an unrooted tree to have any internal edge to compare."
    )


def test_an_alignment_written_to_out_path_reads_back_as_the_one_returned(tmp_path):
    """`align_sequences(out_path=...)` writes the FASTA it would otherwise
    return; `fasta_path` reads it back. The file must hold exactly the
    returned text, and a tool given the path must answer as it does given the
    text. The path is never overwritten."""
    unaligned = (
        ">s1\nATGCGTACGTTAGC\n>s2\nATGCGTACGTAGC\n"
        ">s3\nATGCTACGTTAGC\n>s4\nATGCGTACGTTAGGC\n"
    )
    inline = align_sequences(unaligned)
    path = tmp_path / "aln.fasta"
    by_file = align_sequences(unaligned, out_path=str(path))

    assert by_file["fasta"] is None
    assert by_file["written_to"] == str(path.resolve())
    assert path.read_text(encoding="utf-8") == inline["fasta"]
    assert parse_fasta(path.read_text(encoding="utf-8")) == parse_fasta(inline["fasta"])
    assert map_positions(
        aligned=True, fasta_path=str(path), sequence="s2", position=10
    ) == map_positions(aligned=True, fasta=inline["fasta"], sequence="s2", position=10)

    with pytest.raises(ValueError, match="already exists; give a new path"):
        align_sequences(unaligned, out_path=str(path))
    assert path.read_text(encoding="utf-8") == inline["fasta"]


def test_write_new_file_then_read_path_returns_the_text_byte_for_byte(tmp_path):
    """Non-ASCII, CRLF, a lone CR and no trailing newline: the file write and
    the path read are inverse, with no newline translation either way."""
    text = ">sé\r\nAC\rGT\n>日本\nACGT"
    path = tmp_path / "out.txt"
    assert write_new_file(str(path), text, "out_path") == str(path.resolve())
    assert path.read_bytes() == text.encode("utf-8")
    assert read_path(str(path), "fasta_path") == text
    with pytest.raises(ValueError, match="already exists"):
        write_new_file(str(path), "other", "out_path")
    assert read_path(str(path), "fasta_path") == text


# --------------------------------------------------------------------------
# Defects found by this audit (strict xfail: each passes once fixed)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tree_a", "tree_b"),
    [
        pytest.param("((a,b),(d,e),f);", "((a,b),(d,f),e);", id="plain-control"),
        pytest.param(
            "((a,'b;c'),(d,e),f);",
            "((a,'b;c'),(d,f),e);",
            id="quoted-label",
            marks=pytest.mark.xfail(
                strict=True,
                raises=ValueError,
                reason="trees_path splits the file on every ';', including one "
                "inside a quoted Newick label, and refuses two valid trees",
            ),
        ),
        pytest.param(
            "((a,[note; x]b),(d,e),f);",
            "((a,b),(d,f),e);",
            id="comment",
            marks=pytest.mark.xfail(
                strict=True,
                raises=ValueError,
                reason="trees_path splits the file on every ';', including one "
                "inside a Newick [comment], and refuses two valid trees",
            ),
        ),
    ],
)
def test_trees_in_a_file_compare_as_the_same_trees_given_inline(
    tmp_path, tree_a, tree_b
):
    """`compare_trees` reads the same two trees inline and from `trees_path`.
    Inline, a quoted label or a comment holding ';' is valid Newick and
    compares; from a file, the split on ';' cuts the text into four pieces."""
    inline = compare_trees(newick_a=tree_a, newick_b=tree_b)
    assert (inline["robinson_foulds"], inline["shared_taxa"]) == (2, 5)
    path = tmp_path / "trees.nwk"
    path.write_text(f"{tree_a}\n{tree_b}\n", encoding="utf-8")
    assert compare_trees(trees_path=str(path)) == inline


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="read_path decodes as strict 'utf-8', so a file saved with a UTF-8 "
    "byte-order mark is refused as not FASTA / not valid Newick",
)
def test_a_file_with_a_utf8_byte_order_mark_reads_as_the_same_file_without(tmp_path):
    """Editors on Windows save UTF-8 with a byte-order mark. The decoded text
    then starts with U+FEFF, so the first line is not '>' and the first tree
    does not start with '('. The same bytes without the mark must read the
    same; they are read first, as the control."""
    fasta = ">a\nAC-T\n>b\nACGT\n"
    trees = "((a,b),(c,d),e);\n((a,c),(b,d),e);\n"
    plain_f, bom_f = tmp_path / "plain.fasta", tmp_path / "bom.fasta"
    plain_t, bom_t = tmp_path / "plain.nwk", tmp_path / "bom.nwk"
    plain_f.write_bytes(fasta.encode("utf-8"))
    bom_f.write_bytes(b"\xef\xbb\xbf" + fasta.encode("utf-8"))
    plain_t.write_bytes(trees.encode("utf-8"))
    bom_t.write_bytes(b"\xef\xbb\xbf" + trees.encode("utf-8"))

    expected_map = map_positions(aligned=True, fasta_path=str(plain_f), column=3)
    assert expected_map["rows"]["a"]["between"] == [2, 3]
    expected_cmp = compare_trees(trees_path=str(plain_t))
    assert expected_cmp["robinson_foulds"] == 4

    assert compare_trees(trees_path=str(bom_t)) == expected_cmp
    assert map_positions(aligned=True, fasta_path=str(bom_f), column=3) == expected_map


@pytest.mark.parametrize(
    "sep",
    [
        pytest.param("\n", id="newline-control"),
        pytest.param("\r\n", id="crlf-control"),
        *(
            pytest.param(
                sep,
                id=name,
                marks=pytest.mark.xfail(
                    strict=True,
                    raises=AssertionError,
                    reason=f"parse_fasta splits lines with str.splitlines, which "
                    f"also breaks at {name}, so header text after it is read as "
                    "residues and silently prepended to the sequence",
                ),
            )
            for sep, name in [(" ", "U+2028"), ("\x85", "U+0085"), ("\x0c", "U+000C")]
        ),
    ],
)
def test_a_fasta_header_ends_only_at_a_line_break(sep):
    """FASTA lines end at LF (or CRLF). A header's free-text description can
    hold other characters Python's `splitlines` also treats as line breaks;
    those must stay in the header, not become residues of the sequence."""
    control = parse_fasta(">s1 note\nGGGG\n>s2\nCCCC\n")
    assert control == {"s1": "GGGG", "s2": "CCCC"}
    text = f">s1 note{sep}ACGT\nGGGG\n>s2\nCCCC\n"
    if sep in ("\n", "\r\n"):
        # A real line break: ACGT is the first line of s1's sequence.
        assert parse_fasta(text) == {"s1": "ACGTGGGG", "s2": "CCCC"}
    else:
        assert parse_fasta(text) == {"s1": "GGGG", "s2": "CCCC"}


def _label_case(label: str, raises: type[BaseException], why: str):
    return pytest.param(
        label,
        id=label,
        marks=pytest.mark.xfail(strict=True, raises=raises, reason=why),
    )


_SILENT = (
    "simulate_alignment accepts a tip label outside the FASTA-safe set and "
    "piqtree hands it to IQ-TREE unquoted, so the alignment is simulated on "
    "different tips than true_newick reports"
)
_CRASH = (
    "simulate_alignment accepts a tip label outside the FASTA-safe set, "
    "piqtree hands it to IQ-TREE unquoted, and IQ-TREE's parse error escapes "
    "as an IqTreeError (a masked crash, not a refusal)"
)


@pytest.mark.parametrize(
    "label",
    [
        pytest.param("a_b", id="underscore-control"),
        pytest.param("a-b", id="hyphen-control"),
        pytest.param("'a_b'", id="quoted-underscore-control"),
        _label_case("'a,b'", AssertionError, _SILENT),
        _label_case("'a''b'", AssertionError, _SILENT),
        _label_case("'a[b]'", AssertionError, _SILENT),
        _label_case("'a b'", IqTreeError, _CRASH),
        _label_case("'a:b'", IqTreeError, _CRASH),
        _label_case("'a;b'", IqTreeError, _CRASH),
        _label_case("é", IqTreeError, _CRASH),
    ],
)
def test_simulated_rows_are_named_as_the_tips_of_true_newick(label):
    """The simulated FASTA and `true_newick` describe one tree: the rows must
    be named exactly as its tips, or the label refused (a ValueError naming
    it). Seen on the unfixed code: `'a,b'` came back as SIX rows, `a` and `b`,
    from a five-tip tree; `'a''b'` as a row `a_b` beside a tip `a'b`;
    `'a[b]'` as `a`; the rest as IQ-TREE's parse error."""
    given = f"(({label}:0.1,c:0.1):0.1,(d:0.1,e:0.1):0.1,f:0.1);"
    tips = parse_newick(given).get_tip_names()
    try:
        out = simulate_alignment(given, model="JC", length=30, seed=1)
    except ValueError as exc:
        assert repr(tips[0]) in str(exc), str(exc)
        return
    assert sorted(parse_fasta(out["fasta"])) == sorted(tips)
    assert sorted(parse_newick(out["true_newick"]).get_tip_names()) == sorted(tips)
    assert out["alignment"]["n_taxa"] == len(tips) == 5


@pytest.mark.parametrize(
    ("value", "line"),
    [
        pytest.param(0.914, SUPPORTED_LINE, id="0.914-control"),
        pytest.param(0.70, SUPPORTED_LINE, id="0.70-control"),
        pytest.param(0.96, STRONG_LINE, id="0.96-control"),
        pytest.param(
            0.699,
            SUPPORTED_LINE,
            id="0.699",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="newick_with_support writes support to two places, so "
                "0.699 (699 of 1000) is labelled 0.70: on the supported line, "
                "for a clade n_supported excludes and newick_supported collapses",
            ),
        ),
        pytest.param(
            0.949,
            STRONG_LINE,
            id="0.949",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="newick_with_support writes support to two places, so "
                "0.949 (949 of 1000) is labelled 0.95: strong, for a clade "
                "n_strongly_supported excludes",
            ),
        ),
    ],
)
def test_a_support_label_reads_back_on_the_same_side_of_its_line(value, line):
    """`_annotate` writes each clade's support into `newick_with_support`.
    Read back, a label must fall on the same side of the method's line as the
    value the result counts with, and within 0.01 of it. A nonparametric run
    of 1000 replicates gives supports to three places."""
    assert (WEAK_SUPPORT, STRONG_SUPPORT) == (SUPPORTED_LINE, STRONG_LINE)
    tips = {"A", "B", "C", "D", "E"}
    out = _annotate(make_tree("((A,B),(C,D),E);"), {"C|D": value}, tips)
    label = next(
        e.support
        for e in parse_newick(out).get_edge_vector(include_root=False)
        if set(e.get_tip_names()) == {"C", "D"}
    )
    # Two places today; three would be exact for 1000 replicates. Either is a
    # faithful write of a value that is not on a line.
    assert label in (round(value, 2), round(value, 3))
    assert abs(label - value) <= 0.01
    assert (label >= line) == (value >= line)


@pytest.mark.parametrize(
    "tip",
    [
        pytest.param("ab", id="plain-control"),
        pytest.param(
            "a_b",
            id="underscore",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="splits_to_newick (newick_supported) writes a_b "
                "unquoted while newick and newick_topology quote it, so a "
                "reader that follows Newick's underscore-is-blank rule reads "
                "a taxon 'a b' only in newick_supported",
            ),
        ),
    ],
)
def test_newick_supported_names_its_tips_as_cogent3s_writer_does(tip):
    """The same result's `newick` is cogent3's writer, which quotes a label
    holding '_' because unquoted, Newick reads '_' as a blank (cogent3's own
    `parse_string` default, `underscore_unmunge=True`, does). `splits_to_newick`
    writes the label bare. Read under that rule, both must name the same tips;
    read the server's way (`parse_newick`), they already do."""
    names = {tip, "c", "d", "e", "f"}
    supported = splits_to_newick(names, {frozenset({"c", "d"})})
    reference = make_tree(supported).get_newick()

    assert sorted(parse_newick(supported).get_tip_names()) == sorted(names)
    assert sorted(parse_newick(reference).get_tip_names()) == sorted(names)
    as_newick_reads = sorted(
        make_tree(supported, underscore_unmunge=True).get_tip_names()
    )
    reference_reads = sorted(
        make_tree(reference, underscore_unmunge=True).get_tip_names()
    )
    assert reference_reads == sorted(names)
    assert as_newick_reads == reference_reads
