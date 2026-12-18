"""API misuse: arguments in the wrong form, calls in the wrong order or
repeated, and whether the answer is a refusal that names the problem or a
result that quietly describes something else.

Each `xfail(strict=True)` below reproduces a bug found by this audit. The
declared exception is `KnownBug`, which nothing but this file raises, and each
test raises it in one place only: at the misuse call, and only when that call
shows the recorded symptom. A positive control that breaks raises its own
AssertionError or refusal, which is not `KnownBug`, so the run turns red
instead of reading as the old bug. A fix that lands makes the test pass, which
a strict xfail also reports as a failure, so the marker goes with the fix.
Every test puts the legitimate path first, as its positive control.

Source modules were not edited (other open PRs touch every one of them); each
bug is recorded here for the fix to flip. Bugs fixed on main while this file
was open keep their tests, unmarked, as regression tests; their docstrings
name the fix.
"""

from __future__ import annotations

import os
from typing import Any

import anyio
import numpy as np
import pytest
from mcp.client.client import Client

from phylokit_mcp import server
from phylokit_mcp.alignment import AlignmentError
from phylokit_mcp.engine import SEED_MAX
from phylokit_mcp.inputs import (
    InputFileError,
    PathOutsideRootsError,
    read_path,
    text_or_path,
    write_new_file,
)
from phylokit_mcp.newick import TreeInputError, parse_newick
from phylokit_mcp.positions import map_column
from phylokit_mcp.roots import ENV, configured_roots, set_roots
from phylokit_mcp.server import compare_trees, simulate_alignment

from .conftest import TRUE_NEWICK


class KnownBug(Exception):
    """The recorded symptom, seen at the misuse call. Raised only there."""


def known_bug(reason: str):
    return pytest.mark.xfail(strict=True, raises=KnownBug, reason=reason)


# Two four-taxon trees that disagree on their one clade. Splits are anchored on
# "a", so ((a,b),(c,d)) holds c|d and ((a,c),(b,d)) holds b|d.
AB_CD = "((a,b),(c,d));"
AC_BD = "((a,c),(b,d));"
AB_CD_VS_AC_BD = {
    "robinson_foulds": 2,
    "normalised_robinson_foulds": 1.0,
    "identical_topology": False,
    "n_shared_clades": 0,
    "only_in_a": ["c|d"],
    "only_in_b": ["b|d"],
    "shared_taxa": 4,
    "warnings": [],
}


def _call(tool: str, args: dict[str, Any]):
    """One tool call through an in-process MCP client: the SDK's argument
    validation runs exactly as it does for a client on stdio."""

    async def go():
        async with Client(server.build_server()) as c:
            return await c.call_tool(tool, args)

    return anyio.run(go)


@pytest.fixture
def no_roots(monkeypatch):
    """Paths unrestricted at the start, and again after the test."""
    monkeypatch.delenv(ENV, raising=False)
    set_roots(None)
    yield
    set_roots(None)


# --- Newick text: one tree per argument ------------------------------------


def test_a_second_tree_in_one_newick_argument_is_refused_not_dropped():
    """Found by this audit and fixed on main (c1e0adb) while it was open: the
    parser read up to the first ';' and the rest was never looked at, so both
    trees of a trees_path file pasted into newick_a gave AB_CD_VS_AC_BD, a
    distance from the first tree alone."""
    # Positive control: one tree, with the trailing newline a file gives it.
    assert compare_trees(newick_a=AB_CD + "\n", newick_b=AC_BD) == AB_CD_VS_AC_BD
    assert sorted(parse_newick(AB_CD + "  \n").get_tip_names()) == list("abcd")

    with pytest.raises(TreeInputError, match="newick_a"):
        compare_trees(newick_a=AB_CD + AC_BD, newick_b=AC_BD)
    # A cut-off second tree is refused too, not skipped.
    with pytest.raises(TreeInputError, match="newick"):
        parse_newick(AB_CD + "(a,b")


def test_trees_path_compares_exactly_as_the_same_two_trees_given_inline(tmp_path):
    """Found by this audit and fixed on main (#204, 74c3af3): the file was
    split on every ';', one inside a quoted label included, so a valid
    two-tree file was refused as holding 4 trees."""
    a, b = "((a,b),('c;x',d));", "((a,'c;x'),(b,d));"
    inline = compare_trees(newick_a=a, newick_b=b)
    assert inline == {
        **AB_CD_VS_AC_BD,
        "only_in_a": ["c;x|d"],
    }
    # Positive control: the same shape of file, labels unquoted, reads fine.
    plain = tmp_path / "plain.nwk"
    plain.write_text(f"{AB_CD}\n{AC_BD}\n")
    assert compare_trees(trees_path=str(plain)) == AB_CD_VS_AC_BD

    quoted = tmp_path / "quoted.nwk"
    quoted.write_text(f"{a}\n{b}\n")
    assert compare_trees(trees_path=str(quoted)) == inline


# --- simulate_alignment: the tips it simulates are the tips it reports -----


def _simulated_rows(newick: str) -> list[str]:
    fasta = simulate_alignment(newick, length=20, seed=3)["fasta"]
    return [line[1:] for line in fasta.splitlines() if line.startswith(">")]


PLAIN_TIPS = "((a:0.1,c_x:0.1):0.1,d:0.1,(e:0.1,f:0.1):0.1);"


def _tree_with(label: str) -> str:
    return f"((a:0.1,{label}:0.1):0.1,d:0.1,(e:0.1,f:0.1):0.1);"


@pytest.mark.parametrize(
    ("label", "name"),
    [
        # Was silent: IQ-TREE read the label as two tips, c and x, and returned
        # a 6-row alignment for this 5-tip tree; `true_newick` kept 'c,x'.
        pytest.param("'c,x'", "c,x", id="comma-split-the-tip"),
        # Was IQ-TREE's parser error, which the server reported as a crash.
        pytest.param("'c x'", "c x", id="space-crashed"),
        pytest.param("'c:x'", "c:x", id="colon-crashed"),
    ],
)
def test_a_tip_label_iqtree_cannot_carry_is_refused_by_simulate_alignment(label, name):
    """Found by this audit and fixed on main (#204, 74c3af3), which now refuses
    these labels by name before the engine runs."""
    # Positive control: a label infer_tree accepts gives one row per tip, by
    # the tip's own name, in the tree's order.
    assert _simulated_rows(PLAIN_TIPS) == ["a", "c_x", "d", "e", "f"]

    tree = _tree_with(label)
    assert sorted(parse_newick(tree).get_tip_names()) == sorted(
        ["a", name, "d", "e", "f"]
    )
    with pytest.raises(ValueError) as exc:
        simulate_alignment(tree, length=20, seed=3)
    assert name in str(exc.value)


@known_bug(
    "simulate_alignment renames the quoted tip c'x to c_x without a word, so "
    "true_newick names a tip the alignment has no row for (main's #204 left a "
    "rename that does not collide as an owner decision)"
)
def test_a_renamed_tip_label_is_not_reported_under_its_old_name():
    assert _simulated_rows(PLAIN_TIPS) == ["a", "c_x", "d", "e", "f"]

    tree = _tree_with("'c''x'")
    assert sorted(parse_newick(tree).get_tip_names()) == ["a", "c'x", "d", "e", "f"]
    # Either answer is consistent: a refusal naming the label, or rows named
    # exactly as the tips `true_newick` reports.
    try:
        result = simulate_alignment(tree, length=20, seed=3)
    except ValueError as exc:
        assert "c'x" in str(exc)
        return
    rows = [ln[1:] for ln in result["fasta"].splitlines() if ln.startswith(">")]
    tips = parse_newick(result["true_newick"]).get_tip_names()
    if "c_x" in rows and "c'x" in tips:
        raise KnownBug(f"rows {rows} for true_newick tips {tips}")
    assert sorted(rows) == sorted(tips)


def _three_repeats(seed: int) -> list[dict]:
    return [simulate_alignment(TRUE_NEWICK, length=50, seed=seed) for _ in range(3)]


def test_simulate_alignment_called_again_with_one_seed_returns_the_same_result():
    """A repeat is exact: 0 is a fixed seed, not "seed from the clock" as some
    IQ-TREE entry points read it, and so is the seed one below the top of the
    range. Positive control: a different seed gives different rows."""
    results = {}
    for seed in (0, SEED_MAX - 1):
        first, *again = _three_repeats(seed)
        assert again == [first, first]
        assert first["seed"] == seed
        results[seed] = first["fasta"]
    assert results[0] != results[SEED_MAX - 1]
    assert simulate_alignment(TRUE_NEWICK, length=50, seed=1)["fasta"] != results[0]


@known_bug(
    "validate_seed admits 2**31-1, but IQ-TREE's simulator seeds that value "
    "from the clock, so each call returns different rows under one seed"
)
def test_the_largest_seed_validate_seed_admits_is_a_fixed_seed_too():
    # Positive control: one below it reproduces (as in the test above).
    first, *again = _three_repeats(SEED_MAX - 1)
    assert again == [first, first]
    first, *again = _three_repeats(SEED_MAX)
    assert first["seed"] == SEED_MAX
    fastas = [first["fasta"], *(r["fasta"] for r in again)]
    if len(set(fastas)) > 1:
        raise KnownBug(f"{len(set(fastas))} different alignments under one seed")
    assert again == [first, first]


# --- count arguments: a boolean is not a count -----------------------------


@pytest.mark.parametrize(
    ("argument", "coerced"),
    [("length", ("alignment", "n_sites")), ("seed", ("seed",))],
    ids=["length", "seed"],
)
@known_bug(
    "through MCP the SDK coerces JSON true to 1 before engine.is_integer sees "
    "it, so length=true simulates one site and seed=true runs seed 1"
)
def test_a_boolean_for_a_count_is_refused_through_mcp(argument, coerced):
    base = {"newick": TRUE_NEWICK, "length": 20, "seed": 2}
    ok = _call("simulate_alignment", base)
    assert ok.is_error is False
    assert ok.structured_content["seed"] == 2
    assert ok.structured_content["alignment"]["n_sites"] == 20
    # The direct call already refuses it: is_integer excludes bool.
    with pytest.raises(ValueError, match=f"{argument} must be an integer"):
        simulate_alignment(**{**base, argument: True})

    r = _call("simulate_alignment", {**base, argument: True})
    if not r.is_error:
        value = r.structured_content
        for key in coerced:
            value = value[key]
        if value == 1:
            raise KnownBug(f"{argument}=true ran as {argument} 1")
    assert r.is_error is True, r.structured_content
    assert r.content[0].text.startswith(
        f"Error executing tool simulate_alignment: {argument}"
    )


A = {"a": "AC-GT", "b": "ACTGT"}
COLUMN_2 = {
    "column": 2,
    "n_columns": 5,
    "query": {"sequence": "a", "position": 2, "column": None},
    "rows": {
        "a": {"position": 2, "residue": "C"},
        "b": {"position": 2, "residue": "C"},
    },
    "window": {"columns": [1, 5], "rows": A},
}


def test_map_column_refuses_a_boolean_position_or_column():
    """Found by this audit and fixed on main (#204, e9a8bcb): an
    isinstance(int) check read True as residue or column 1."""
    assert map_column(A, "a", 2, None) == COLUMN_2
    with pytest.raises(AlignmentError, match="got True"):
        map_column(A, "a", True, None)
    with pytest.raises(AlignmentError, match="got True"):
        map_column(A, None, None, True)


def test_map_column_takes_a_numpy_integer_as_the_count_it_is():
    """Found by this audit and fixed on main (#204, e9a8bcb): np.int64(2) was
    refused with "position must be 1-4 ... got np.int64(2)"."""
    assert map_column(A, "a", 2, None) == COLUMN_2
    assert map_column(A, "a", np.int64(2), None) == COLUMN_2


# --- roots: a policy set with the wrong type -------------------------------


@known_bug(
    "set_roots iterates a bare string by character, so set_roots('/srv') makes "
    "'/' a root and every path on the host readable"
)
def test_set_roots_given_one_path_as_a_string_does_not_open_every_path(
    tmp_path, no_roots
):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "in.fa").write_text(">a\nACGT\n")
    (outside / "secret.fa").write_text(">s\nTTTT\n")

    set_roots([str(root)])
    assert configured_roots() == [os.path.realpath(root)]
    assert read_path(str(root / "in.fa"), "fasta_path") == ">a\nACGT\n"
    with pytest.raises(PathOutsideRootsError, match="outside the configured roots"):
        read_path(str(outside / "secret.fa"), "fasta_path")

    # The misuse: one directory, not a list of them. Refusing it, or reading
    # it as one root, both keep the outside file closed.
    try:
        set_roots(str(root))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        pass
    try:
        leaked = read_path(str(outside / "secret.fa"), "fasta_path")
    except PathOutsideRootsError as exc:
        assert "outside the configured roots" in str(exc)
    else:
        raise KnownBug(f"read {leaked!r} under roots {configured_roots()}")


# --- out_path: a write that fails must not leave its file behind -----------


@pytest.mark.parametrize("with_roots", [False, True], ids=["no-roots", "roots"])
@pytest.mark.parametrize(
    ("bad_text", "refusal"),
    [
        # A str with no UTF-8 form: the caller's data, refused by name.
        pytest.param(
            ">a\nAC\udc80GT\n",
            (InputFileError,),
            id="unencodable",
        ),
        # bytes where str is declared: the calling code's bug, not a tool
        # input, so Python's own type error is the right answer. It must
        # still come before any file is made.
        pytest.param(b">a\nACGT\n", (AttributeError, TypeError), id="bytes"),
    ],
)
def test_a_failed_write_leaves_no_file_and_the_retry_succeeds(
    tmp_path, no_roots, bad_text, refusal, with_roots
):
    """Found by this audit and fixed on main (#204, ea1a60e): the file was
    created, then the write raised, leaving it empty, and the corrected retry
    was refused as "already exists". The text is now encoded first."""
    if with_roots:
        set_roots([str(tmp_path)])
    good = tmp_path / "good.fa"
    assert write_new_file(str(good), ">a\nACGT\n", "out_path") == os.path.realpath(good)
    assert good.read_text() == ">a\nACGT\n"

    target = tmp_path / "out.fa"
    with pytest.raises(refusal) as exc:
        write_new_file(str(target), bad_text, "out_path")
    if exc.type is InputFileError:
        assert str(exc.value) == (
            "out_path: the text to write has no UTF-8 form (surrogates not "
            "allowed at character 5); nothing was written."
        )
    assert not target.exists()
    assert write_new_file(str(target), ">a\nACGT\n", "out_path") == os.path.realpath(
        target
    )
    assert target.read_text() == ">a\nACGT\n"


# --- order: an ambiguous call is refused before any path is opened ---------


def test_inline_text_and_a_path_together_are_refused_before_the_path_is_looked_at(
    tmp_path, no_roots
):
    """The ambiguity is the refusal, whatever the path holds: a path that does
    not exist must not turn it into "no such file". Positive control: the same
    path alone, once it exists, is read."""
    missing = tmp_path / "missing.fa"
    with pytest.raises(InputFileError) as exc:
        text_or_path(">a\nACGT\n", str(missing), "fasta", "fasta_path")
    assert str(exc.value) == (
        "Give fasta or fasta_path, not both: with both there is no way to know "
        "which one you meant."
    )
    with pytest.raises(ValueError) as exc2:
        compare_trees(newick_a=AB_CD, trees_path=str(missing))
    assert str(exc2.value) == "Give newick_a and newick_b, or trees_path, not both."

    missing.write_text(">a\nACGT\n")
    assert text_or_path(None, str(missing), "fasta", "fasta_path") == ">a\nACGT\n"
