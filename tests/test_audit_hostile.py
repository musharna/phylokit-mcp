"""Hostile and malformed input at every public entry point (audit, 2026-12-15).

Truncated, oversized, wrong-type, unicode, path-traversal and injection-shaped
arguments, sent to the seven tools directly and, where the MCP layer is what
decides, through a real `Client` session. Every test holds a positive control:
the same call with the hostile part put right must still succeed.

Tests marked `xfail(strict=True, raises=_StillBroken)` reproduce a bug that is
NOT fixed here (this audit edits no source module). `_StillBroken` is raised
only by `_still_broken`, at the one check that encodes the named bug, and by
`_bug_outcome`, which turns the engine's crash on the hostile call (and only
that call) into it. A positive control in the same test raises a plain
AssertionError or the engine's own error, which `raises=` does not match, so a
regression on the legitimate path is reported as a failure, never swallowed as
the xfail. When a bug is fixed the test XPASSes, `strict` fails it, and the
marker comes off with the fix.

Eight of the fourteen bugs this audit first recorded were fixed on main while
it was open (tip labels IQ-TREE cannot read, the gamma-shape range, text after a
tree, `trees_path` splitting, the byte-order mark, MAFFT's name length); their
tests stay as plain guards, asserting main's refusal text exactly.

Real engines throughout (IQ-TREE through piqtree, MAFFT on PATH), except the
gamma-shape hang: before main's fix the real call did not return (still running
after 600 s on a 4-tip, 20-site tree), so that test stands a sentinel in for
AliSim and asserts the refusal comes before the engine is asked, beside a real
simulation with a modest shape as its positive control.
"""

from __future__ import annotations

import os
from typing import Any

import anyio
import pytest
from mcp.client.client import Client
from piqtree.exceptions import IqTreeError

from phylokit_mcp import engine, roots, server
from phylokit_mcp.alignment import parse_fasta
from phylokit_mcp.inputs import InputFileError, read_path, write_new_file
from phylokit_mcp.server import (
    align_sequences,
    compare_trees,
    infer_tree,
    map_positions,
    simulate_alignment,
)


def _outcome(fn, *args: Any, **kwargs: Any) -> tuple[str, Any]:
    """("returned", result) or ("refused", message). Anything other than a
    refusal (a ValueError) propagates, so a crash is never read as either."""
    try:
        return "returned", fn(*args, **kwargs)
    except ValueError as exc:
        return "refused", str(exc)


def _fasta_names(fasta: str) -> list[str]:
    return [ln[1:] for ln in fasta.splitlines() if ln.startswith(">")]


def _tips(newick: str) -> list[str]:
    from cogent3 import make_tree

    return list(make_tree(newick).get_tip_names())


def _simulate_tip(label: str) -> tuple[str, Any]:
    """Simulate along a 4-tip star whose first tip is the quoted `label`."""
    quoted = "'" + label.replace("'", "''") + "'"
    return _outcome(
        simulate_alignment, f"({quoted}:0.1,b:0.1,c:0.1,d:0.1);", length=10, seed=1
    )


def _names_agree(outcome: tuple[str, Any]) -> bool:
    """A simulation's FASTA names are the true tree's tips, in tree order."""
    _, result = outcome
    return _fasta_names(result["fasta"]) == _tips(result["true_newick"])


class _StillBroken(Exception):
    """The bug a strict xfail names is still there. Deliberately not an
    AssertionError, so a failing positive control cannot be mistaken for it."""


def _still_broken(fixed: bool, detail: Any) -> None:
    """The one check in an xfail test that encodes its bug."""
    if not fixed:
        raise _StillBroken(detail)


def _bug_outcome(fn, *args: Any, **kwargs: Any) -> tuple[str, Any]:
    """`_outcome` for the hostile call of a crash bug: the engine's IqTreeError
    there is the bug, so it becomes `_StillBroken`. Positive controls use
    `_outcome`, where the same error stays a failure."""
    try:
        return _outcome(fn, *args, **kwargs)
    except IqTreeError as exc:
        raise _StillBroken(f"IqTreeError: {exc}") from exc


def _tip_refusal(label: str) -> str:
    return (
        f"Tip label(s) {[label]!r} cannot be passed to IQ-TREE: its tree reader "
        "stops at, or splits a label on, whitespace, control characters, "
        "non-ASCII characters and any of ( ) , : ; [ ]. Rename those tips; "
        "letters, digits and _ - . / | are kept as written."
    )


def _gamma_refusal(model: str, shape: str) -> str:
    return (
        f"Model {model!r} fixes the gamma shape at {shape}, outside the 0.02 to "
        "1e+10 that IQ-TREE fits as given: it estimates a shape of 0 or less "
        "instead of fixing it, fits a smaller one as 0.02, and can run for many "
        "minutes on a larger one. Write '+G' with no value to estimate the shape."
    )


# --------------------------------------------------------------------------
# simulate_alignment: tip labels and tree shapes the engine cannot read
# --------------------------------------------------------------------------


def test_a_comma_in_a_tip_label_does_not_add_taxa_to_the_simulation():
    safe = _simulate_tip("x_y")
    assert safe[0] == "returned"
    assert _fasta_names(safe[1]["fasta"]) == ["x_y", "b", "c", "d"]
    assert safe[1]["alignment"]["n_taxa"] == 4

    # Before main's fix: five rows, x, y, b, c, d, for a tree of four tips.
    assert _simulate_tip("x,y") == ("refused", _tip_refusal("x,y"))


@pytest.mark.xfail(
    strict=True,
    raises=_StillBroken,
    reason=(
        "simulate_alignment returns FASTA whose names differ from true_newick's "
        "tips when IQ-TREE renames a label without a collision: 'x>y' comes back "
        "as 'x_y' while true_newick says 'x>y' (main pins this pending an owner "
        "decision, tests/test_simulate_tip_labels.py)"
    ),
)
def test_a_simulations_fasta_names_are_the_true_trees_tips():
    safe = _simulate_tip("x.y")
    assert safe[0] == "returned" and _names_agree(safe)
    assert _fasta_names(safe[1]["fasta"]) == ["x.y", "b", "c", "d"]

    out = _simulate_tip("x>y")
    # Today: FASTA ['x_y', 'b', 'c', 'd'], true_newick tips ['x>y', 'b', 'c', 'd'].
    _still_broken(out[0] == "refused" or _names_agree(out), out)


@pytest.mark.parametrize("label", ["x y", "x:y", "\u03b1"])
def test_a_tip_label_iqtree_cannot_read_is_a_refusal_not_a_crash(label):
    safe = _simulate_tip("xy")
    assert safe[0] == "returned" and _names_agree(safe)

    # Before main's fix: IqTreeError, which an MCP client saw as a bare crash.
    assert _simulate_tip(label) == ("refused", _tip_refusal(label))


@pytest.mark.xfail(
    strict=True,
    raises=_StillBroken,
    reason=(
        "simulate_alignment passes a tree with a unary node, '((a:0.1):0.1,...)', "
        "to IQ-TREE, whose 'Redundant double-bracket' IqTreeError reaches the "
        "caller as a masked crash"
    ),
)
def test_a_tree_with_a_unary_node_is_refused_or_simulated():
    plain = _outcome(
        simulate_alignment, "((a:0.1,b:0.1):0.1,c:0.1,d:0.1);", length=10, seed=1
    )
    assert plain[0] == "returned"
    assert plain[1]["alignment"]["n_taxa"] == 4

    out = _bug_outcome(
        simulate_alignment,
        "(((a:0.1):0.1):0.1,b:0.1,c:0.1,d:0.1);",
        length=10,
        seed=1,
    )
    _still_broken(out[0] == "refused" or out[1]["alignment"]["n_taxa"] == 4, out)


def test_a_unary_node_and_deep_nesting_are_parsed_not_a_recursion_error():
    """5,000 redundant brackets around one tip, five times Python's default
    recursion limit: cogent3's parser is not recursive, so `compare_trees`
    answers. Guards against a recursive parser or split builder, which would
    raise RecursionError, a masked crash. (Not deeper: the cost grows with the
    square of the depth, about 23 s a call at 20,000.)"""
    deep = "(" + "(" * 5000 + "a" + ")" * 5000 + ",b,(c,d));"
    r = compare_trees(deep, "((a,b),(c,d));")
    assert r["robinson_foulds"] == 0
    assert r["identical_topology"] is True
    assert r["shared_taxa"] == 4
    # Positive control on the same tips, a different topology.
    r = compare_trees(deep, "((a,c),(b,d));")
    assert r["robinson_foulds"] == 2
    assert r["only_in_a"] == ["c|d"] and r["only_in_b"] == ["b|d"]
    # An extra taxon sends the deep tree through get_sub_tree, the pruning path.
    r = compare_trees(deep.replace(",b,", ",b,e,"), "((a,b),(c,d));")
    assert r["robinson_foulds"] == 0 and r["shared_taxa"] == 4
    assert [w["only_in_a"] for w in r["warnings"]] == [["e"]]


# --------------------------------------------------------------------------
# Substitution-model strings
# --------------------------------------------------------------------------

STAR = "(a:0.1,b:0.1,c:0.1,d:0.1);"


@pytest.mark.parametrize(
    "model", ["JC -bb 1000", "JC;rm -rf x", "$(id)", "JC\n-redo", "", " JC"]
)
def test_option_and_shell_shaped_model_strings_are_refused_before_the_engine(
    model, monkeypatch
):
    """The model never reaches an IQ-TREE command line: piqtree's parser
    refuses anything that is not a model name, by name, before AliSim runs."""
    pt = engine.piqtree()
    real = pt.simulate_alignment
    calls: list[str] = []

    def recording(**kwargs):
        calls.append(kwargs["model"])
        return real(**kwargs)

    monkeypatch.setattr(pt, "simulate_alignment", recording)
    assert _outcome(simulate_alignment, STAR, model=model, length=10) == (
        "refused",
        f"Unknown substitution model: {model!r}",
    )
    assert calls == []
    # Positive control: the name alone simulates, on the real engine.
    status, result = _outcome(simulate_alignment, STAR, model="JC", length=10)
    assert status == "returned" and result["alignment"]["n_sites"] == 10
    assert calls == ["JC"]


@pytest.mark.xfail(
    strict=True,
    raises=_StillBroken,
    reason=(
        "a negative fixed rate or state frequency passes the finite-parameter "
        "check and IQ-TREE's IqTreeError ('Negative rates found', 'State "
        "frequency must be in [0,1]') reaches the caller as a masked crash"
    ),
)
@pytest.mark.parametrize("model", ["GTR{-1,1,1,1,1}", "JC+F{-1,1,1,0}"])
def test_a_negative_rate_or_frequency_is_refused_not_a_crash(model):
    ok = _outcome(simulate_alignment, STAR, model="GTR{1,1,1,1,1}", length=10)
    assert ok[0] == "returned" and ok[1]["alignment"]["n_taxa"] == 4

    out = _bug_outcome(simulate_alignment, STAR, model=model, length=10)
    _still_broken(out[0] == "refused", out)


def test_a_negative_gamma_shape_is_refused():
    ok = _outcome(simulate_alignment, STAR, model="GTR+G{0.5}", length=20, seed=1)
    assert ok[0] == "returned" and ok[1]["model"] == "GTR+G{0.5}"

    # Before main's fix it returned, with model 'GTR+G{-0.5}' and the very rows
    # +G{0.5} gave; infer_tree fitted an estimated shape under that name.
    assert _outcome(
        simulate_alignment, STAR, model="GTR+G{-0.5}", length=20, seed=1
    ) == ("refused", _gamma_refusal("GTR+G{-0.5}", "-0.5"))


class _EngineReached(Exception):
    """AliSim was asked to run a model the tool should have refused."""


def test_a_gamma_shape_iqtree_cannot_finish_is_refused_before_the_engine(
    monkeypatch,
):
    """The real call never returned, so AliSim is replaced by a sentinel that
    raises if asked; the positive control runs the real engine first."""
    # Positive control, on the real engine: a modest shape simulates.
    ok = _outcome(simulate_alignment, STAR, model="JC+G{50}", length=20, seed=1)
    assert ok[0] == "returned" and ok[1]["alignment"]["n_sites"] == 20

    def reached(**kwargs):
        raise _EngineReached(kwargs["model"])

    monkeypatch.setattr(engine.piqtree(), "simulate_alignment", reached)
    # Before main's fix this reached IQ-TREE, which was still running after
    # 600 s; the sentinel stands in for it so a regression cannot hang the run.
    assert _outcome(
        simulate_alignment, STAR, model="JC+G{1e20}", length=20, seed=1
    ) == ("refused", _gamma_refusal("JC+G{1e20}", "1e+20"))


# --------------------------------------------------------------------------
# compare_trees: truncated and concatenated Newick, trees_path splitting
# --------------------------------------------------------------------------

AB_CD = "((a,b),(c,d));"
AC_BD = "((a,c),(b,d));"


@pytest.mark.parametrize("tail", [AC_BD, " trailing words"])
def test_text_after_the_tree_is_refused_not_dropped(tail):
    whole = compare_trees(AB_CD, AC_BD)
    assert (whole["robinson_foulds"], whole["normalised_robinson_foulds"]) == (2, 1.0)

    # Before main's fix: compared as AB_CD alone, a normal-looking result.
    assert _outcome(compare_trees, AB_CD + tail, AC_BD) == (
        "refused",
        (
            "newick_a holds text after the ';' that ends its tree. Give one "
            "tree; the parser stops at that ';' and would otherwise ignore the "
            "rest unread."
        ),
    )


@pytest.mark.parametrize(
    ("tree_a", "tree_b"),
    [
        ("(('a;x',b),(c,d));", "(('a;x',c),(b,d));"),
        ("((a,b),(c,d))[note; see];", AC_BD),
    ],
)
def test_trees_path_reads_what_the_inline_form_reads(tmp_path, tree_a, tree_b):
    inline = compare_trees(tree_a, tree_b)
    assert inline["robinson_foulds"] == 2

    path = tmp_path / "two.nwk"
    path.write_text(f"{tree_a}\n{tree_b}\n")
    out = _outcome(compare_trees, trees_path=str(path))
    assert out == ("returned", inline), out


# --------------------------------------------------------------------------
# FASTA text: unicode line boundaries, byte-order mark, injection-shaped names
# --------------------------------------------------------------------------

# Characters str.splitlines() ends a line at, besides \n and \r.
LINE_BOUNDARIES = ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]


@pytest.mark.xfail(
    strict=True,
    raises=_StillBroken,
    reason=(
        "parse_fasta splits lines with str.splitlines(), so a unicode line "
        "boundary (U+0085, U+2028, form feed, ...) in a header's description "
        "turns the rest of the description into sequence: map_positions "
        "(aligned=false) reports residue 1 of 'a' as the description's 'M'"
    ),
)
def test_a_unicode_line_boundary_in_a_description_is_not_sequence():
    def first_residue(header_tail: str) -> str:
        """Residue 1 of `a`, after MAFFT aligns it with an identical `b`."""
        r = map_positions(
            aligned=False,
            fasta=f">a note{header_tail}MKV\nACDEFGHIK\n>b\nACDEFGHIK\n",
            sequence="a",
            position=1,
            sequence_type="protein",
        )
        return r["rows"]["a"]["residue"]

    assert first_residue(" ") == "A"  # positive control: a space is a separator
    assert parse_fasta(">a note MKV\nACDE\n") == {"a": "ACDE"}
    got = {
        repr(sep): parse_fasta(f">a note{sep}MKV\nACDE\n") for sep in LINE_BOUNDARIES
    }
    residue = _outcome(first_residue, "\u2028")  # today ("returned", "M")
    _still_broken(
        got == {repr(sep): {"a": "ACDE"} for sep in LINE_BOUNDARIES}
        and residue == ("returned", "A"),
        (got, residue),
    )


def test_a_fasta_file_with_a_byte_order_mark_reads_like_one_without(tmp_path):
    text = ">a\nAC-GT\n>b\nACAGT\n"
    plain, bom = tmp_path / "plain.fa", tmp_path / "bom.fa"
    plain.write_text(text, encoding="utf-8")
    bom.write_text(text, encoding="utf-8-sig")
    assert bom.read_bytes()[:3] == b"\xef\xbb\xbf"

    def ask(path):
        return _outcome(
            map_positions, aligned=True, fasta_path=str(path), sequence="a", position=3
        )

    want = ask(plain)
    assert want[0] == "returned" and want[1]["rows"]["a"]["residue"] == "G"
    assert ask(bom) == want


@pytest.mark.parametrize(
    "name", ["a,b", "a);(c", "a'b", "a:0.1", "a[x]", "\u03b1", "a\u200bb"]
)
def test_newick_shaped_sequence_names_are_refused_by_both_tree_inputs(name):
    """A FASTA name becomes a Newick tip; one that carries Newick syntax is
    refused, naming it, by infer_tree and align_sequences alike, before any
    engine runs."""
    # Three parsimony-informative columns (1, 2 and 7), so nothing but the name
    # stands between this input and a tree.
    rows = ["AAAACCCCGG", "AAAACCCCGT", "TTAACCGGGG", "TTAACCGGGT"]
    good = ["n1", "n2", "n3", "n4"]
    message = (
        f"Sequence name {name!r} contains characters that are unsafe in Newick "
        "(the tree format uses ,:;() as syntax). Use letters, digits, "
        "underscore, dot or hyphen."
    )
    hostile = "".join(f">{n}\n{r}\n" for n, r in zip([name, *good[1:]], rows))
    assert _outcome(infer_tree, fasta=hostile, replicates=20) == ("refused", message)
    assert _outcome(align_sequences, fasta=hostile) == ("refused", message)

    # Positive control: the same rows under plain names align, names kept.
    clean = "".join(f">{n}\n{r}\n" for n, r in zip(good, rows))
    status, aligned = _outcome(align_sequences, fasta=clean)
    assert status == "returned"
    assert _fasta_names(aligned["fasta"]) == good


def test_a_long_name_is_refused_or_aligned_not_a_crash():
    def fasta(name: str) -> str:
        return f">{name}\nACGTACGTAAGT\n>b\nACGTACGTGT\n>c\nACGAACGTAAGT\n"

    short = _outcome(align_sequences, fasta=fasta("x" * 100))
    assert short[0] == "returned"
    assert _fasta_names(short[1]["fasta"]) == ["x" * 100, "b", "c"]

    # Before main's fix: MAFFT 7.505 cut the name at 245 characters and the
    # name check after it raised MafftFailedError, a masked crash.
    long = _outcome(align_sequences, fasta=fasta("x" * 300))
    assert long[0] == "returned"
    assert _fasta_names(long[1]["fasta"]) == ["x" * 300, "b", "c"]


# --------------------------------------------------------------------------
# File paths
# --------------------------------------------------------------------------


def test_a_symlink_loop_and_an_overlong_name_are_refusals_naming_the_errno(
    tmp_path,
):
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    long = tmp_path / ("n" * 300)
    good = tmp_path / "ok.fa"
    good.write_text(">a\nACGT\n")
    for path, errno_text in (
        (loop, f"[Errno 40] Too many levels of symbolic links: '{loop}'"),
        (long, f"[Errno 36] File name too long: '{long}'"),
    ):
        with pytest.raises(InputFileError) as refused:
            read_path(str(path), "fasta_path")
        assert str(refused.value) == f"fasta_path: cannot stat {path}: {errno_text}."
    assert read_path(str(good), "fasta_path") == ">a\nACGT\n"


@pytest.mark.xfail(
    strict=True,
    raises=_StillBroken,
    reason=(
        "with roots configured, an out_path that names the root directory itself "
        "is refused with a false report of a race ('the path changed between "
        "the check and the open'); nothing changed"
    ),
)
def test_an_out_path_naming_the_root_is_not_reported_as_a_race(tmp_path, monkeypatch):
    monkeypatch.delenv(roots.ENV, raising=False)
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setattr(roots, "_roots", None)
    roots.set_roots([str(root)])

    written = write_new_file(str(root / "new.fa"), ">a\nAC\n", "out_path")
    assert written == os.path.join(os.path.realpath(root), "new.fa")

    messages = []
    for path in (str(root), f"{root}/."):
        with pytest.raises(InputFileError) as refused:
            write_new_file(path, ">a\nAC\n", "out_path")
        messages.append(str(refused.value))
    # The refusal itself is right (fail closed): nothing was written anywhere.
    assert sorted(os.listdir(tmp_path)) == ["root"]
    assert os.listdir(root) == ["new.fa"]
    _still_broken(
        not any("changed between the check and the open" in m for m in messages),
        messages,
    )


# --------------------------------------------------------------------------
# The MCP boundary: wrong JSON types
# --------------------------------------------------------------------------


def _call(name: str, args: dict[str, Any]):
    async def go():
        async with Client(server.build_server()) as c:
            return await c.call_tool(name, args)

    return anyio.run(go)


def test_wrong_json_types_are_refused_by_the_schema_naming_the_argument():
    for name, args, field, complaint in (
        ("compare_trees", {"newick_a": 123, "newick_b": AB_CD}, "newick_a", "a valid string"),
        ("compare_trees", {"newick_a": [AB_CD], "newick_b": AB_CD}, "newick_a", "a valid string"),
        ("simulate_alignment", {"newick": STAR, "length": "ten"}, "length", "a valid integer"),
        ("simulate_alignment", {"newick": STAR, "length": 2.5}, "length", "a valid integer"),
        ("capabilities", {"include_models": {"x": 1}}, "include_models", "a valid boolean"),
    ):  # fmt: skip
        r = _call(name, args)
        assert r.is_error, (name, args)
        text = r.content[0].text
        assert text.startswith(f"Error executing tool {name}: 1 validation error")
        assert f"\n{field}\n  Input should be {complaint}" in text, text
    # Positive controls through the same layer.
    ok = _call("compare_trees", {"newick_a": AB_CD, "newick_b": AC_BD})
    assert not ok.is_error and ok.structured_content["robinson_foulds"] == 2
    ok = _call("simulate_alignment", {"newick": STAR, "length": 10, "seed": 3})
    assert not ok.is_error and ok.structured_content["alignment"]["n_sites"] == 10


@pytest.mark.xfail(
    strict=True,
    raises=_StillBroken,
    reason=(
        "over MCP a JSON boolean is coerced to an integer argument (length=true "
        "simulates 1 site, seed=true runs seed 1), though each tool's schema "
        "says 'integer' and engine.is_integer refuses bool on a direct call"
    ),
)
def test_a_json_boolean_is_not_taken_as_an_integer_argument():
    ok = _call("simulate_alignment", {"newick": STAR, "length": 10, "seed": 1})
    assert not ok.is_error and ok.structured_content["alignment"]["n_sites"] == 10
    # The direct call already refuses a bool, which is the contract.
    assert _outcome(simulate_alignment, STAR, length=10, seed=True)[0] == "refused"

    taken = []
    for args in ({"length": True, "seed": 1}, {"length": 10, "seed": True}):
        r = _call("simulate_alignment", {"newick": STAR, **args})
        if not r.is_error:  # Today neither is an error: n_sites 1, and seed 1.
            taken.append((args, r.structured_content["alignment"]["n_sites"]))
    _still_broken(taken == [], taken)
