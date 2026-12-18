"""Seeded fuzz tests for every parser and decoder of external input.

What a caller hands the tools is text: FASTA, Newick, a two-tree file, a model
string. Each decoder here is driven with seeded random input and must do one of
two things: return exactly what an independent reference computes from the same
input, or refuse with its deliberate refusal type (a ValueError subclass, which
the server surfaces as text). A bare TypeError, KeyError or an engine's own
error reaches an MCP client as the masked "Error executing tool".

Seeded `random.Random`, not hypothesis, so that this file runs in the main
`pytest` job: `tests/test_fuzz_properties.py` skips itself there, because
hypothesis is installed for that file alone. Each loop has a fixed seed and a
fixed count, so a failure reproduces exactly and the run time is bounded.

Each refusal property counts the inputs it accepted and pins one accepted value
exactly, so a decoder that refused everything would fail it.

The strict xfails are bugs these loops found that main still has. Each reason
names the bug, and the PR body gives file:line and what the caller sees. Each
marker matches only `_BugReproduced`, which the test raises at the one line that
reproduces the bug: a failing positive control, or any other regression in the
same test, raises something else and is reported as a failure, not as the
expected xfail. Tests whose bug main has since fixed (tip renaming, #167; the
trees_path split) run as plain tests.
"""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter

import pytest
from cogent3 import make_tree

from phylokit_mcp import engine, inference, positions, server
from phylokit_mcp.alignment import (
    AlignmentError,
    parse_fasta,
    to_cogent3,
    validate,
)
from phylokit_mcp.diagnostics import _SATURATED_AT, saturated_branch_lengths
from phylokit_mcp.newick import TreeInputError, _raw_tip_labels, parse_newick


def _iqtree_error() -> type[BaseException]:
    """piqtree's IqTreeError, imported after `engine` has pinned the threads.

    A module-level `from piqtree.exceptions import ...` would be sorted above
    the first-party imports by the formatter and load piqtree first.
    """
    engine.piqtree()
    from piqtree.exceptions import IqTreeError

    return IqTreeError


IQTREE_ERROR = _iqtree_error()


class _BugReproduced(Exception):
    """The pinned bug, seen. The only exception a strict xfail here accepts."""


class _PositiveControlFailed(Exception):
    """A legitimate input went wrong inside a strict-xfail test. Deliberately
    not an AssertionError and not `_BugReproduced`, so the marker cannot
    absorb it as the expected failure."""


def _control(ok: bool, detail: object) -> None:
    if not ok:
        raise _PositiveControlFailed(detail)


def _is_refusal(exc: BaseException) -> bool:
    return isinstance(exc, ValueError) and not isinstance(exc, UnicodeError)


def _fasta(rows: dict[str, str]) -> str:
    return "".join(f">{k}\n{v}\n" for k, v in rows.items())


# ----------------------------------------------------------------- FASTA

# The four refusals parse_fasta makes, by the start of their text.
_FASTA_REFUSALS = (
    "A FASTA record has an empty name",
    "Duplicate sequence name",
    "The alignment does not start with a '>' header line",
    "No sequences found in the input.",
)


def _reference_fasta(text: str) -> dict[str, str] | str:
    """An independent FASTA reader over ASCII line breaks only.

    Returns the records, or the start of the refusal parse_fasta should give.
    Written from the format, not from parse_fasta: records are cut at header
    lines found by a regex over the whole text, then each one is checked.
    """
    lines = [ln.strip(" \t") for ln in re.split(r"\r\n|\r|\n", text)]
    lines = [ln for ln in lines if ln]
    if not lines:
        return _FASTA_REFUSALS[3]
    if not lines[0].startswith(">"):
        return _FASTA_REFUSALS[2]
    out: dict[str, str] = {}
    for record in "\n".join(lines)[1:].split("\n>"):
        header, _, body = record.partition("\n")
        words = header.split()
        if not words:
            return _FASTA_REFUSALS[0]
        if words[0] in out:
            return _FASTA_REFUSALS[1]
        out[words[0]] = body.replace("\n", "")
    return out


FASTA_ALPHABET = list(">>\n\n\r \tACGTN-acgxy_1") + ["\r\n", ">a", ">b", ">a b"]


def test_parse_fasta_agrees_with_a_reference_reader_on_seeded_text():
    rng = random.Random(20261215)
    accepted = Counter()
    for _ in range(4000):
        text = "".join(rng.choice(FASTA_ALPHABET) for _ in range(rng.randint(0, 30)))
        expected = _reference_fasta(text)
        try:
            got = parse_fasta(text)
        except AlignmentError as exc:
            assert isinstance(expected, str), (text, str(exc), expected)
            assert str(exc).startswith(expected), (text, str(exc), expected)
            accepted["refused"] += 1
            continue
        assert got == expected, text
        # Stable: written back as FASTA, the records read back unchanged.
        assert parse_fasta(_fasta(got)) == got, text
        accepted["read"] += 1
    # Positive control: both outcomes were reached, and one value is exact.
    assert accepted["read"] > 300 and accepted["refused"] > 300, accepted
    assert parse_fasta(">a one\r\nAC\r\n GT \n\n>b\tx\rNN-\n") == {
        "a": "ACGT",
        "b": "NN-",
    }


# Line boundaries str.splitlines() honours and a FASTA file does not have:
# vertical tab, form feed, file/group/record separators, NEL, LS, PS.
_UNICODE_BREAKS = ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]


@pytest.mark.xfail(
    strict=True,
    raises=_BugReproduced,
    reason=(
        "parse_fasta splits lines with str.splitlines (alignment.py:91), so a "
        "Unicode line boundary in a header's description turns the rest of it "
        "into residues prepended to the sequence (also pinned by #173, #184, #190)"
    ),
)
def test_a_header_description_never_becomes_residues():
    rng = random.Random(7)
    # Positive control: a plain space ends the name, the description is dropped.
    plain = parse_fasta(">a desc MRKY\nACGT\n>b\nACGT\n")
    _control(plain == {"a": "ACGT", "b": "ACGT"}, plain)
    leaked = {}
    for sep in _UNICODE_BREAKS:
        tail = "".join(rng.choice("MRKYSWBDHVN") for _ in range(4))
        text = f">a desc{sep}{tail}\nACGT\n>b\nACGT\n"
        got = parse_fasta(text)
        if got != {"a": "ACGT", "b": "ACGT"}:
            leaked[repr(sep)] = got["a"]
    # The leaked letters are IUPAC codes, so validate() lets the row through:
    # the caller's sequence silently gains four residues.
    if leaked:
        raise _BugReproduced(leaked)


def test_validate_accepting_an_alignment_means_cogent3_accepts_it_too():
    """validate() is the refusal boundary; to_cogent3 is where the engine's
    alphabet is applied. Whatever the first lets through, the second must hold,
    or the engine call raises cogent3's AlphabetError as a masked crash."""
    rng = random.Random(11)
    chars = string.ascii_letters + "-?.*~!#_0123456789 é\u00ad"
    passed = Counter()
    for _ in range(3000):
        moltype = rng.choice(["dna", "protein"])
        width = rng.randint(1, 6)
        palette = rng.sample(chars, rng.randint(1, 8))
        rows = {
            f"s{j}": "".join(rng.choice(palette) for _ in range(width))
            for j in range(4)
        }
        try:
            validate(rows, moltype)
        except AlignmentError:
            passed["refused"] += 1
            continue
        aln = to_cogent3(rows, moltype)
        assert list(aln.names) == list(rows) and len(aln) == width, rows
        passed[moltype] += 1
    assert passed["dna"] > 20 and passed["protein"] > 20, passed
    assert passed["refused"] > 1000, passed
    assert len(to_cogent3({"a": "AC-G", "b": "acug", "c": "NN?A", "d": "AAAA"})) == 4


# ---------------------------------------------------------------- Newick

NEWICK_TOKENS = list("(),:;'\"[]_ \t\n.-+eE0123456789abcd&%{}=|\\/!#é") + [
    "''",
    "[&&NHX:x=1]",
    "1e-3",
    "nan",
    "inf",
    "'a b'",
    "'a,b'",
    "'a;b'",
    "[c]",
    ":0.1",
    ":",
    "\x00",
    "\udcff",
    "\u2028",
    "\x0b",
    "1_0",
    "\u0661",  # ARABIC-INDIC DIGIT ONE, which float() reads as 1
]


def test_parse_newick_returns_a_tree_or_its_own_refusal_on_a_wide_alphabet():
    """test_fuzz_properties draws from 26 characters; this adds quotes,
    comments, NHX, control and non-ASCII characters, a lone surrogate and
    digits float() reads but Newick does not have."""
    rng = random.Random(1)
    seen = Counter()
    label_tokens = [t for t in NEWICK_TOKENS if not set(t) & set("(),;:")]

    def soup(tokens, n):
        return "".join(rng.choice(tokens) for _ in range(rng.randint(1, n)))

    for _ in range(3000):
        if rng.random() < 0.5:
            text = soup(NEWICK_TOKENS, 25)
        else:
            # Tree-shaped, with the soup in its labels and lengths.
            text = (
                f"(({soup(label_tokens, 4)},{soup(label_tokens, 4)})"
                f"{soup(label_tokens, 3)}:{soup(label_tokens, 3)},c,d);"
            )
        try:
            parse_newick(text)
        except TreeInputError:
            seen["refused"] += 1
            continue
        except Exception as exc:  # noqa: BLE001 - the type is the assertion
            pytest.fail(f"{type(exc).__name__} for {text!r}: {exc}")
        seen["parsed"] += 1
    assert seen["parsed"] > 100 and seen["refused"] > 1000, seen
    assert parse_newick("('a b',[c]b:1e-3,c[&&NHX:x=1],d);").get_tip_names() == [
        "a b",
        "b",
        "c",
        "d",
    ]


TIPS = list("abcdefghijk")


def _random_tree(rng: random.Random, taxa, internal_labels, lengths=True) -> str:
    """Newick of a random unrooted tree on `taxa`, polytomies allowed."""
    nodes = [
        t + (f":{rng.random():.3f}" if lengths and rng.random() < 0.5 else "")
        for t in taxa
    ]
    while len(nodes) > 3:
        k = rng.randint(2, min(3, len(nodes) - 1))
        group = [nodes.pop(rng.randrange(len(nodes))) for _ in range(k)]
        label = rng.choice(internal_labels) if rng.random() < 0.5 else ""
        nodes.append("(" + ",".join(group) + ")" + label)
    return "(" + ",".join(nodes) + ");"


def test_every_tip_keeps_the_label_it_was_written_with():
    """Found by this loop as a bug (tip c read back as c.2, a tip edge.0 as
    edge.0.2 when an internal node took the label first); fixed by #167."""
    rng = random.Random(3)
    # Positive control: internal labels that are no tip's name rename nothing.
    for _ in range(300):
        text = _random_tree(rng, rng.sample(TIPS, rng.randint(4, 9)), ["x", "y", "95"])
        assert sorted(parse_newick(text).get_tip_names()) == sorted(
            _raw_tip_labels(text)
        ), text
    renamed = {}
    for _ in range(300):
        taxa = rng.sample(TIPS + ["edge.0", "edge.1"], rng.randint(4, 9))
        text = _random_tree(rng, taxa, TIPS)
        tips = sorted(parse_newick(text).get_tip_names())
        if tips != sorted(_raw_tip_labels(text)):
            renamed[text] = tips
    assert renamed == {}


def test_compare_trees_compares_the_taxa_written_whatever_the_internal_labels():
    plain = "((a,b),(c,d),e);"
    identical = {
        "robinson_foulds": 0,
        "normalised_robinson_foulds": 0.0,
        "identical_topology": True,
        "n_shared_clades": 2,
        "only_in_a": [],
        "only_in_b": [],
        "shared_taxa": 5,
        "warnings": [],
    }
    # Positive control: an internal label that names no tip changes nothing.
    assert server.compare_trees("((a,b)x,(c,d),e);", plain) == identical
    assert server.compare_trees("((a,b)c,(c,d),e);", plain) == identical


def test_simulate_alignment_names_its_rows_by_the_tips_written():
    """Runs the real engine: the FASTA names are what IQ-TREE was given."""
    taxa = {"a", "b", "c", "d", "e"}
    ok = server.simulate_alignment(
        "((a:0.1,b:0.1)x:0.1,(c:0.1,d:0.1):0.1,e:0.1);", length=20
    )
    assert set(parse_fasta(ok["fasta"])) == taxa
    out = server.simulate_alignment(
        "((a:0.1,b:0.1)c:0.1,(c:0.1,d:0.1):0.1,e:0.1);", length=20
    )
    assert set(make_tree(out["true_newick"]).get_tip_names()) == taxa
    assert set(parse_fasta(out["fasta"])) == taxa


# ----------------------------------------------------------- compare_trees


def _clusters(text: str) -> tuple[set[str], list[frozenset[str]]]:
    """Tips and the tip set under every parenthesis of `text`.

    An independent reader for the trees `_random_tree` writes (bare tip
    names, optional ':length', optional label after ')'), so the reference
    below shares no code with cogent3 or `splits.py`.
    """
    stack: list[set[str]] = [set()]
    clusters: list[frozenset[str]] = []
    i, after_close = 0, False
    while i < len(text):
        ch = text[i]
        if ch == "(":
            stack.append(set())
            after_close, i = False, i + 1
        elif ch == ")":
            below = stack.pop()
            clusters.append(frozenset(below))
            stack[-1] |= below
            after_close, i = True, i + 1
        elif ch in ",;":
            after_close, i = False, i + 1
        else:
            j = i
            while j < len(text) and text[j] not in "(),;":
                j += 1
            if not after_close:
                stack[-1].add(text[i:j].split(":")[0])
            i = j
    return stack[0], clusters


def _reference_splits(text: str, shared: set[str]) -> set[frozenset[str]]:
    """The splits of the tree pruned to `shared`: each cluster cut down to the
    shared taxa, on the side without the smallest name, kept if both sides
    hold at least two."""
    _, clusters = _clusters(text)
    ref = min(shared)
    out = set()
    for cluster in clusters:
        side = cluster & shared
        if ref in side:
            side = frozenset(shared) - side
        if 2 <= len(side) <= len(shared) - 2:
            out.add(frozenset(side))
    return out


def test_compare_trees_agrees_with_a_reference_on_random_trees_and_taxon_sets():
    """Trees on overlapping taxon sets, so pruning to the shared taxa is
    exercised, with internal labels (support values and names) that are no
    tip's name."""
    rng = random.Random(2)
    seen = Counter()
    for _ in range(600):
        taxa_a = rng.sample(TIPS, rng.randint(4, 10))
        taxa_b = rng.sample(TIPS, rng.randint(4, 10))
        a = _random_tree(rng, taxa_a, ["x", "95", "0.5", "1"])
        b = _random_tree(rng, taxa_b, ["y", "100", ""])
        shared = set(taxa_a) & set(taxa_b)
        if len(shared) < 4:
            with pytest.raises(ValueError, match=f"^Only {len(shared)} shared taxa"):
                server.compare_trees(a, b)
            seen["refused"] += 1
            continue
        sa, sb = _reference_splits(a, shared), _reference_splits(b, shared)
        warnings = (
            []
            if set(taxa_a) == set(taxa_b)
            else [
                {
                    "code": "taxon_sets_differ",
                    "message": (
                        "The two trees do not have the same taxa, so the distance "
                        "is computed on the shared subset only and is not "
                        "comparable to an RF distance between trees on the full "
                        "taxon set."
                    ),
                    "only_in_a": sorted(set(taxa_a) - set(taxa_b)),
                    "only_in_b": sorted(set(taxa_b) - set(taxa_a)),
                }
            ]
        )
        assert server.compare_trees(a, b) == {
            "robinson_foulds": len(sa ^ sb),
            "normalised_robinson_foulds": (
                len(sa ^ sb) / (len(sa) + len(sb)) if sa or sb else None
            ),
            "identical_topology": sa == sb,
            "n_shared_clades": len(sa & sb),
            "only_in_a": sorted("|".join(sorted(s)) for s in sa - sb),
            "only_in_b": sorted("|".join(sorted(s)) for s in sb - sa),
            "shared_taxa": len(shared),
            "warnings": warnings,
        }, (a, b)
        seen["different" if sa != sb else "same"] += 1
    assert seen["refused"] > 20 and seen["different"] > 200 and seen["same"] > 5, seen


def test_compare_trees_is_unchanged_by_rotation_and_rerooting():
    rng = random.Random(5)
    taxa_pool = list("abcdefghijklmnop")
    n = 0
    for _ in range(400):
        taxa = rng.sample(taxa_pool, rng.randint(4, 14))
        text = _random_tree(rng, taxa, ["", "x"], lengths=False)
        tree = make_tree(text)
        rotated = make_tree(text)
        for node in rotated.preorder():
            if node.children:
                rng.shuffle(node.children)
        for variant in (
            rotated.get_newick(),
            tree.rooted_with_tip(rng.choice(taxa)).get_newick(),
            tree.unrooted().get_newick(),
        ):
            out = server.compare_trees(text, variant)
            assert (out["robinson_foulds"], out["identical_topology"]) == (0, True), (
                text,
                variant,
            )
            n += 1
    assert n == 1200
    # Positive control: one nearest-neighbour interchange is two splits apart
    # (each named by its side without `a`, the smallest taxon).
    nni = server.compare_trees("((a,b),c,(d,e));", "((a,c),b,(d,e));")
    assert (nni["robinson_foulds"], nni["only_in_a"], nni["only_in_b"]) == (
        2,
        ["c|d|e"],
        ["b|d|e"],
    )


# ------------------------------------------------------------- trees_path


def test_trees_path_reads_the_same_two_trees_as_the_inline_arguments(tmp_path):
    rng = random.Random(8)
    for i in range(150):
        a = _random_tree(rng, rng.sample(TIPS, rng.randint(4, 8)), ["x", "95"])
        b = _random_tree(rng, rng.sample(TIPS, rng.randint(4, 8)), ["y", ""])
        gap = rng.choice(["\n", "\r\n", " ", "\n\n", "\t"])
        path = tmp_path / f"t{i}.nwk"
        path.write_text(rng.choice(["", "\n", " "]) + a + gap + b + gap)
        try:
            inline = server.compare_trees(a, b)
        except ValueError as exc:
            with pytest.raises(ValueError, match=re.escape(str(exc))):
                server.compare_trees(trees_path=str(path))
            continue
        assert server.compare_trees(trees_path=str(path)) == inline, (a, b)
    # Positive control for the count check the split serves.
    three = tmp_path / "three.nwk"
    three.write_text("((a,b),c,d);((a,c),b,d);((a,d),b,c);")
    with pytest.raises(ValueError, match="found 3"):
        server.compare_trees(trees_path=str(three))


def test_trees_path_reads_a_semicolon_inside_a_label_or_comment(tmp_path):
    """Found as a bug (the file was split on every ';' and refused as 'found
    5'); main now reads the file with the Newick tokeniser."""
    a = "(('x;y',b),c,d);"
    b = "(('x;y',c),b,d)[a; comment];"
    inline = server.compare_trees(a, b)
    assert inline["robinson_foulds"] == 2  # positive control, inline
    path = tmp_path / "trees.nwk"
    path.write_text(f"{a}\n{b}\n")
    assert server.compare_trees(trees_path=str(path)) == inline


# ----------------------------------------------------------- model strings

MODEL_TOKENS = list("GTRJCHKYLWAG+FIRDE{}0123456789.,-eEnaifRu*: ") + [
    "LG",
    "GTR",
    "+G",
    "+I",
    "+R",
    "+F",
    "+FO",
    "+G4",
    "+R3",
    "nan",
    "inf",
    "GTR{",
    "+H",
    "+ASC",
    "+FMIX",
    # Whole parameter groups, so the finite-value check is reached.
    "{0.5}",
    "{nan}",
    "{inf}",
    "{-1}",
    "{1,2}",
    "{x}",
]


def test_a_model_string_is_classified_or_refused():
    rng = random.Random(4)
    kinds = Counter()
    for _ in range(6000):
        model = "".join(rng.choice(MODEL_TOKENS) for _ in range(rng.randint(0, 8)))
        try:
            kinds[inference.model_moltype(model)] += 1
        except Exception as exc:  # noqa: BLE001 - classified on the next line
            assert _is_refusal(exc), f"{model!r}: {type(exc).__name__}: {exc}"
            kinds["refused"] += 1
    assert kinds["dna"] > 10 and kinds["protein"] > 5 and kinds["refused"] > 5000, kinds
    assert [inference.model_moltype(m) for m in ("GTR+G", "LG+G", "HKY+F+R3")] == [
        "dna",
        "protein",
        "dna",
    ]


_PARAMETER_TEMPLATES = {
    "GTR{%s,%s,%s,%s,%s}+G": "dna",
    "JC+G{%s}": "dna",
    "LG+G{%s}": "protein",
    "HKY{%s}+G4{%s}": "dna",
    "JC+F{%s,%s,%s,%s}": "dna",
    "GTR+I{0.1}+G{%s}": "dna",
    "WAG+G4{%s}": "protein",
    "TN{%s,%s}+R2{0.5,%s,0.5,%s}": "dna",
}
# Each one valid in every template: a fixed gamma shape must lie in
# [inference.MIN_GAMMA_SHAPE, inference.MAX_FIXED_GAMMA_SHAPE].
_FINITE = ["0.5", "0.25", "1", "2", "0.05", "3.5"]
# No "+inf": piqtree splits a model at "+", so that is refused as a component.
_NON_FINITE = ["nan", "inf", "-inf", "1e400", "NaN", "Infinity", "-nan", "INF"]


def test_a_fixed_parameter_is_refused_exactly_when_it_is_not_finite():
    """IQ-TREE aborts the server process on a NaN parameter (LESSONS
    2026-12-14), so the refusal must cover every spelling float() reads."""
    rng = random.Random(6)
    seen = Counter()
    for _ in range(1500):
        template, moltype = rng.choice(list(_PARAMETER_TEMPLATES.items()))
        values = [
            rng.choice(_NON_FINITE if rng.random() < 0.3 else _FINITE)
            for _ in range(template.count("%s"))
        ]
        model = template % tuple(values)
        if any(v in _NON_FINITE for v in values):
            with pytest.raises(ValueError, match="that is not a finite number"):
                inference.model_moltype(model)
            seen["refused"] += 1
        else:
            assert inference.model_moltype(model) == moltype, model
            seen["accepted"] += 1
    assert seen["refused"] > 400 and seen["accepted"] > 200, seen


@pytest.mark.xfail(
    strict=True,
    raises=_BugReproduced,
    reason=(
        "a negative fixed rate passes model_moltype's parameter checks "
        "(inference.py:391, 459) and IQ-TREE's 'Negative rates found' "
        "IqTreeError reaches the caller as a masked crash (server.py:742; "
        "also pinned by #173, #178, #185, #189)"
    ),
)
def test_a_model_the_engine_cannot_use_is_refused_before_it():
    """Runs the real engine. Found by the parameter fuzz above, with the
    finite values drawn negative."""
    tree = "((a:0.1,b:0.1):0.1,(c:0.1,d:0.1):0.1);"
    # Positive control. An IqTreeError here is NOT the pinned bug: it is not
    # caught below, so the marker does not absorb it.
    ok = server.simulate_alignment(tree, model="HKY{3}", length=20)
    _control(sorted(parse_fasta(ok["fasta"])) == ["a", "b", "c", "d"], ok["fasta"])
    try:
        with pytest.raises(ValueError, match="HKY\\{-3\\}"):
            server.simulate_alignment(tree, model="HKY{-3}", length=20)
    except IQTREE_ERROR as exc:
        raise _BugReproduced(f"{type(exc).__name__}: {exc}") from exc


# --------------------------------------------------- branch-length decoder


def test_saturated_branch_lengths_reads_every_length_the_tree_was_written_with():
    """`saturated_branch_lengths` reads lengths out of Newick text with a
    regex. Checked against cogent3's own reading of the same text, on tip
    names drawn from every character `validate` lets into a name (digits and
    'e' included, which a number pattern could take for part of a length) and
    lengths in every notation Python writes a float in."""
    rng = random.Random(9)
    name_chars = string.ascii_letters + string.digits + "_.-"
    magnitudes = [
        lambda: rng.uniform(0, 1),
        lambda: rng.uniform(9.8, 10.1),
        lambda: 10 ** rng.uniform(-9, -4),
        lambda: 10 ** rng.uniform(16, 25),
        lambda: float(rng.randint(0, 20)),
        lambda: _SATURATED_AT,
        lambda: math.nextafter(_SATURATED_AT, 0),
    ]
    fired = 0
    for _ in range(800):
        names = set()
        while len(names) < rng.randint(4, 9):
            names.add("".join(rng.choice(name_chars) for _ in range(rng.randint(1, 4))))
        text = _random_tree(rng, sorted(names), [""], lengths=False)
        tree = make_tree(text, underscore_unmunge=False)
        for edge in tree.get_edge_vector(include_root=False):
            edge.length = rng.choice(magnitudes)()
        newick = tree.get_newick(with_distances=True)
        lengths = [
            e.length
            for e in make_tree(newick, underscore_unmunge=False).get_edge_vector(
                include_root=False
            )
        ]
        hit = [x for x in lengths if x >= _SATURATED_AT]
        out = saturated_branch_lengths(newick)
        if not hit:
            assert out is None, newick
            continue
        fired += 1
        assert (out["n_saturated"], out["max_branch_length"]) == (len(hit), max(hit)), (
            newick
        )
    assert 100 < fired < 800, fired
    exact = saturated_branch_lengths("((a:9.9,b:1e+20),c:9.899,d:1E1);")
    assert (exact["n_saturated"], exact["max_branch_length"]) == (3, 1e20)


# ------------------------------------------------------------- positions


def _reference_column(rows: dict[str, str], col: int) -> dict[str, dict]:
    """What each row holds at 0-based `col`, counted from scratch."""
    out = {}
    for name, row in rows.items():
        before = sum(c != "-" for c in row[:col])
        if row[col] != "-":
            out[name] = {"position": before + 1, "residue": row[col]}
            continue
        after = sum(c != "-" for c in row[col + 1 :])
        out[name] = {
            "position": None,
            "residue": "-",
            "between": [before or None, before + 1 if after else None],
        }
    return out


def test_map_column_agrees_with_a_reference_count_at_every_column_and_residue():
    rng = random.Random(10)
    checked = 0
    for _ in range(300):
        width = rng.randint(1, 14)
        rows = {
            f"s{i}": "".join(rng.choice("ACGTN--") for _ in range(width))
            for i in range(rng.randint(1, 5))
        }
        for col in range(width):
            out = positions.map_column(rows, None, None, col + 1)
            assert out["rows"] == _reference_column(rows, col), (rows, col)
            assert out["window"]["rows"] == {
                k: v[max(0, col - 5) : col + 6] for k, v in rows.items()
            }
            checked += 1
        name = rng.choice(sorted(rows))
        residues = [i for i, c in enumerate(rows[name]) if c != "-"]
        for pos, col in enumerate(residues, start=1):
            out = positions.map_column(rows, name, pos, None)
            assert out["column"] == col + 1, (rows, name, pos)
            assert out["rows"] == _reference_column(rows, col)
        refusal = (
            f"^position must be 1-{len(residues)}"
            if residues
            else re.escape(f"{name!r} has no residues (every column is a gap)")
        )
        with pytest.raises(AlignmentError, match=refusal):
            positions.map_column(rows, name, len(residues) + 1, None)
    assert checked > 1500
    assert positions.map_column({"a": "A-C", "b": "-GC"}, "a", 2, None)["rows"] == {
        "a": {"position": 2, "residue": "C"},
        "b": {"position": 2, "residue": "C"},
    }


def test_map_positions_reads_the_fasta_it_is_given_or_refuses():
    """The server's FASTA path into map_column, on seeded rows that include
    the characters it refuses in a mapped row ('?', '.') and outside any
    alphabet."""
    rng = random.Random(12)
    seen = Counter()
    for _ in range(800):
        width = rng.randint(1, 8)
        rows = {
            f"s{i}": "".join(rng.choice("ACGTACGT--NN?.*Z") for _ in range(width))
            for i in range(rng.randint(1, 4))
        }
        col = rng.randint(1, width)
        try:
            out = server.map_positions(aligned=True, column=col, fasta=_fasta(rows))
        except Exception as exc:  # noqa: BLE001 - classified on the next line
            assert _is_refusal(exc), f"{rows}: {type(exc).__name__}: {exc}"
            seen["refused"] += 1
            continue
        assert out["rows"] == _reference_column(rows, col - 1), rows
        seen["mapped"] += 1
    assert seen["mapped"] > 100 and seen["refused"] > 300, seen
