"""End-to-end flows through the MCP tools, checked across module boundaries.

Each test drives the public surface, the tools as a client calls them through
the SDK's in-process `Client` (or the real `phylokit-mcp` process over stdio),
and feeds one tool's real output to the next: simulate, then infer, then
compare against the tree simulated from; align to a file, then map and infer
from that file. Nothing is stubbed: IQ-TREE and MAFFT run for real, as in the
rest of the suite (`test_align.py` explains why a missing MAFFT fails rather
than skips).

The tests marked `xfail(strict=True)` reproduce bugs found by this audit. Each
one asserts the correct behaviour, so it fails today for the stated reason, and
an XPASS (the bug fixed) fails the run until the mark is removed.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import anyio
import pytest
from mcp.client.client import Client
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from phylokit_mcp import bootstrap, msa, server
from phylokit_mcp.newick import parse_newick

from .conftest import TRUE_CLADES, TRUE_NEWICK

# The few replicates the bootstrap accepts keep a 7-taxon run to seconds. The
# assertions below are relations between outputs (which clade is collapsed,
# which split differs), so they do not depend on the replicate count.
REPLICATES = 20


def _call(name: str, args: dict[str, Any]) -> tuple[bool, Any]:
    """One tool call through the SDK client: (is_error, structured or text)."""

    async def go():
        async with Client(server.build_server()) as client:
            return await client.call_tool(name, args)

    result = anyio.run(go)
    if result.is_error:
        return True, result.content[0].text
    return False, result.structured_content


def _ok(name: str, args: dict[str, Any]) -> dict[str, Any]:
    is_error, payload = _call(name, args)
    assert not is_error, payload
    return payload


def _refused(name: str, args: dict[str, Any]) -> str:
    is_error, payload = _call(name, args)
    assert is_error, payload
    return payload


def _rows(fasta: str) -> dict[str, str]:
    from phylokit_mcp.alignment import parse_fasta

    return parse_fasta(fasta)


def _tips(newick: str) -> set[str]:
    return set(parse_newick(newick).get_tip_names())


# ---------------------------------------------------------------- happy paths


def test_simulate_then_infer_then_compare_recovers_the_tree_simulated_from():
    """simulate_alignment -> infer_tree -> compare_trees, all over MCP.

    The positive control the server's own docs describe. Over MCP the
    simulation must equal the direct call with the same seed, the inferred
    tree must hold exactly the true tree's clades, and every Newick the
    result offers must compare identical to the true tree. The negative half:
    the 60-site alignment from the same tree gets the topology WRONG, and
    compare_trees says which clades.
    """
    sim = _ok("simulate_alignment", {"newick": TRUE_NEWICK, "length": 300, "seed": 42})
    direct = server.simulate_alignment(TRUE_NEWICK, length=300, seed=42)
    assert sim["fasta"] == direct["fasta"]
    assert sim["alignment"] == {
        "n_taxa": 7,
        "n_sites": 300,
        "moltype": "dna",
        "n_parsimony_informative": 51,
        "fraction_gaps": 0.0,
        "duplicate_sequences": [],
    }
    assert set(_rows(sim["fasta"])) == _tips(sim["true_newick"]) == set("ABCDEFG")

    tree = _ok(
        "infer_tree",
        {"fasta": sim["fasta"], "model": "JC", "replicates": REPLICATES, "seed": 1},
    )
    assert tree["alignment"] == sim["alignment"]
    assert {c["clade"] for c in tree["support"]["clades"]} == TRUE_CLADES
    assert tree["support"]["fraction_resolved"] == 1.0
    assert tree["support"]["replicates"] == REPLICATES
    assert tree["support"]["method"] == bootstrap.NONPARAMETRIC
    for key in ("newick", "newick_with_support", "newick_supported", "newick_topology"):
        cmp = _ok(
            "compare_trees", {"newick_a": sim["true_newick"], "newick_b": tree[key]}
        )
        assert (cmp["robinson_foulds"], cmp["only_in_a"], cmp["only_in_b"]) == (
            0,
            [],
            [],
        ), key
        assert cmp["identical_topology"] is True, key
        assert cmp["shared_taxa"] == 7, key

    # Negative control: too few sites, and the ML tree is wrong.
    short = _ok("simulate_alignment", {"newick": TRUE_NEWICK, "length": 60, "seed": 42})
    wrong = _ok(
        "infer_tree", {"fasta": short["fasta"], "model": "JC", "replicates": REPLICATES}
    )
    cmp = _ok("compare_trees", {"newick_a": TRUE_NEWICK, "newick_b": wrong["newick"]})
    assert cmp["robinson_foulds"] > 0
    assert cmp["identical_topology"] is False
    assert set(cmp["only_in_b"]) == (
        {c["clade"] for c in wrong["support"]["clades"]} - TRUE_CLADES
    )


def test_newick_supported_collapses_exactly_the_clades_below_the_line(hard_alignment):
    """`newick_supported` against `newick`, measured by compare_trees.

    The collapsed tree must lose exactly the clades whose reported support is
    below the method's own line and gain none; `newick_with_support` must be
    the ML topology itself. The positive control is the run where nothing is
    collapsed: on 300 sites the two trees are identical.
    """
    tree = _ok(
        "infer_tree",
        {"fasta": hard_alignment["fasta"], "model": "JC", "replicates": 50},
    )
    line = tree["support"]["support_thresholds"]["supported"]
    assert line == bootstrap.WEAK_SUPPORT
    weak = sorted(c["clade"] for c in tree["support"]["clades"] if c["support"] < line)
    assert weak, "the 60-site fixture is meant to have an unsupported clade"

    cmp = _ok(
        "compare_trees",
        {"newick_a": tree["newick_supported"], "newick_b": tree["newick"]},
    )
    assert cmp["only_in_a"] == []
    assert cmp["only_in_b"] == weak
    assert cmp["robinson_foulds"] == len(weak)
    assert tree["support"]["n_supported"] == len(tree["support"]["clades"]) - len(weak)

    same = _ok(
        "compare_trees",
        {"newick_a": tree["newick_with_support"], "newick_b": tree["newick"]},
    )
    assert same["identical_topology"] is True

    # Positive control: nothing below the line, nothing collapsed.
    easy = _ok(
        "infer_tree",
        {
            "fasta": server.simulate_alignment(TRUE_NEWICK, length=300, seed=42)[
                "fasta"
            ],
            "model": "JC",
            "replicates": REPLICATES,
        },
    )
    cmp = _ok(
        "compare_trees",
        {"newick_a": easy["newick_supported"], "newick_b": easy["newick"]},
    )
    assert (cmp["robinson_foulds"], cmp["identical_topology"]) == (0, True)


def test_ufboot_end_to_end_reports_its_own_scale_and_recovers_the_tree(easy_alignment):
    """infer_tree(support_method="ufboot") over MCP, then compare_trees.

    The method, its one 0.95 line, the empty conflicting list and the claim
    of no drift bound all travel with the result; the topology matches the
    tree simulated from; `newick_supported` drops exactly the clades below
    0.95. Negative control: 999 replicates are refused with the floor named.
    """
    tree = _ok(
        "infer_tree",
        {"fasta": easy_alignment["fasta"], "model": "JC", "support_method": "ufboot"},
    )
    support = tree["support"]
    assert support["method"] == bootstrap.UFBOOT
    assert support["replicates"] == 1000
    assert support["support_thresholds"] == {"supported": 0.95, "strong": 0.95}
    assert support["conflicting_clades"] == []
    assert {c["clade"] for c in support["clades"]} == TRUE_CLADES
    assert tree["reproducibility"]["max_support_drift_within_process"] is None
    assert tree["reproducibility"]["bootstrap_resampling_exact"] is False

    cmp = _ok("compare_trees", {"newick_a": TRUE_NEWICK, "newick_b": tree["newick"]})
    assert (cmp["robinson_foulds"], cmp["shared_taxa"]) == (0, 7)
    below = sorted(c["clade"] for c in support["clades"] if c["support"] < 0.95)
    cmp = _ok(
        "compare_trees",
        {"newick_a": tree["newick_supported"], "newick_b": tree["newick"]},
    )
    assert (cmp["only_in_a"], cmp["only_in_b"]) == ([], below)

    msg = _refused(
        "infer_tree",
        {
            "fasta": easy_alignment["fasta"],
            "support_method": "ufboot",
            "replicates": 999,
        },
    )
    assert "ufboot replicates must be between 1000 and 10000, got 999." in msg


def test_align_to_a_file_then_map_and_infer_from_that_file(easy_alignment, tmp_path):
    """align_sequences(out_path) -> map_positions(fasta_path) -> infer_tree.

    Rows are cut from the simulated alignment so MAFFT has gaps to place. The
    file must hold the alignment that was summarised, each row degapped must be
    the input, map_positions must read the same rows back, and infer_tree must
    summarise the file exactly as align_sequences did. Negative control: a
    second write to the same path is refused and the file is not touched.
    """
    rows = _rows(easy_alignment["fasta"])
    rows["A"] = rows["A"][:40] + rows["A"][43:]
    rows["D"] = rows["D"][:200] + rows["D"][202:]
    unaligned = tmp_path / "unaligned.fasta"
    unaligned.write_text("".join(f">{n}\n{s}\n" for n, s in rows.items()))
    out = tmp_path / "aligned.fasta"

    aligned = _ok(
        "align_sequences", {"fasta_path": str(unaligned), "out_path": str(out)}
    )
    assert aligned["fasta"] is None
    assert aligned["written_to"] == os.path.realpath(out)
    assert aligned["ready_for_infer_tree"] is True
    assert aligned["input_lengths"] == {"min": 297, "max": 300}
    assert aligned["engine"]["options"] == msa.mafft_args("dna")
    written = _rows(out.read_text())
    assert list(written) == list(rows)
    assert {n: r.replace("-", "") for n, r in written.items()} == rows
    assert aligned["alignment"]["n_sites"] == len(written["B"])
    assert aligned["alignment"]["n_taxa"] == 7
    gaps = sum(r.count("-") for r in written.values())
    assert gaps > 0
    assert aligned["alignment"]["fraction_gaps"] == round(
        gaps / (7 * len(written["B"])), 4
    )

    mapped = _ok(
        "map_positions",
        {"aligned": True, "fasta_path": str(out), "sequence": "D", "position": 250},
    )
    col = mapped["column"]
    assert written["D"][col - 1] == rows["D"][249]
    for name, row in written.items():
        held = mapped["rows"][name]
        if row[col - 1] == "-":
            assert held["position"] is None, name
        else:
            assert held == {
                "position": len(row[:col].replace("-", "")),
                "residue": row[col - 1],
            }, name
    assert mapped["aligned_by"] is None

    tree = _ok(
        "infer_tree",
        {"fasta_path": str(out), "model": "JC", "replicates": REPLICATES},
    )
    assert tree["alignment"] == aligned["alignment"]
    cmp = _ok("compare_trees", {"newick_a": TRUE_NEWICK, "newick_b": tree["newick"]})
    assert cmp["shared_taxa"] == 7

    before = out.read_bytes()
    msg = _refused(
        "align_sequences", {"fasta_path": str(unaligned), "out_path": str(out)}
    )
    assert "already exists; give a new path (it is never overwritten)." in msg
    assert out.read_bytes() == before


def test_protein_from_simulation_to_model_choice_to_tree():
    """A protein simulation through select_substitution_model and infer_tree.

    The molecule type comes from the model in simulate_alignment and must be
    declared to the other two; all three summarise the same rows identically,
    the restricted ranking returns every named model, and the tree is the one
    simulated from. Negative controls: the same rows declared as DNA, and a
    DNA model on protein, are each refused with the fix named.
    """
    sim = _ok(
        "simulate_alignment",
        {"newick": TRUE_NEWICK, "model": "LG", "length": 300, "seed": 42},
    )
    assert sim["alignment"]["moltype"] == "protein"
    assert sim["alignment"]["n_parsimony_informative"] == 51

    sel = _ok(
        "select_substitution_model",
        {
            "fasta": sim["fasta"],
            "sequence_type": "protein",
            "models": ["LG", "WAG", "JTT"],
        },
    )
    assert sel["restricted_to"] == ["LG", "WAG", "JTT"]
    assert sel["n_models_compared"] == 3
    assert sorted(m["model"] for m in sel["ranking"]) == ["JTT", "LG", "WAG"]
    assert sel["ranking"][0]["model"] == sel["best_model"]
    assert sel["ranking"][0]["delta"] == 0.0
    assert sel["alignment"] == sim["alignment"]

    tree = _ok(
        "infer_tree",
        {
            "fasta": sim["fasta"],
            "model": sel["best_model"],
            "sequence_type": "protein",
            "replicates": REPLICATES,
        },
    )
    assert tree["alignment"] == sim["alignment"]
    assert tree["model"] == sel["best_model"]
    cmp = _ok("compare_trees", {"newick_a": TRUE_NEWICK, "newick_b": tree["newick"]})
    assert (cmp["robinson_foulds"], cmp["shared_taxa"]) == (0, 7)

    msg = _refused("infer_tree", {"fasta": sim["fasta"], "model": "JC"})
    assert msg.startswith(
        "Error executing tool infer_tree: Unrecognised characters for dna:"
    )
    assert "pass sequence_type='protein'" in msg
    msg = _refused(
        "infer_tree",
        {"fasta": sim["fasta"], "model": "GTR+G", "sequence_type": "protein"},
    )
    assert "Model 'GTR+G' is a dna model but sequence_type is 'protein'." in msg


def test_compare_trees_from_a_file_equals_the_inline_call(tmp_path):
    """trees_path and the two inline strings give the same result, through MCP,
    including the taxon-set warning. Negative control: a file with three
    trees is refused with the count."""
    a = "((A:1,B:1):1,(C:1,D:1):1,(E:1,X:1):1);"
    b = "((A,C),(B,D),(E,Y));"
    path = tmp_path / "two.nwk"
    path.write_text(f"{a}\n{b}\n")

    inline = _ok("compare_trees", {"newick_a": a, "newick_b": b})
    from_file = _ok("compare_trees", {"trees_path": str(path)})
    assert from_file == inline
    assert inline == {
        "robinson_foulds": 4,
        "normalised_robinson_foulds": 1.0,
        "identical_topology": False,
        "n_shared_clades": 0,
        "only_in_a": ["C|D", "C|D|E"],
        "only_in_b": ["B|D", "B|D|E"],
        "shared_taxa": 5,
        "warnings": [
            {
                "code": "taxon_sets_differ",
                "message": (
                    "The two trees do not have the same taxa, so the distance is "
                    "computed on the shared subset only and is not comparable to "
                    "an RF distance between trees on the full taxon set."
                ),
                "only_in_a": ["X"],
                "only_in_b": ["Y"],
            }
        ],
    }

    three = tmp_path / "three.nwk"
    three.write_text(f"{a}\n{b}\n{a}\n")
    msg = _refused("compare_trees", {"trees_path": str(three)})
    assert "found 3." in msg


def test_map_positions_unaligned_names_the_same_mafft_that_capabilities_reports():
    """map_positions(aligned=False) aligns with MAFFT, and the provenance it
    returns is the MAFFT `capabilities` reports and `align_sequences` uses.
    Negative control: the same ragged rows with aligned=True are refused."""
    fasta = ">a\nACGTTGCAAGGCT\n>b\nACGTGCAAGGCT\n"
    caps = _ok("capabilities", {})
    out = _ok(
        "map_positions",
        {"aligned": False, "fasta": fasta, "sequence": "b", "position": 4},
    )
    assert out["aligned_by"] == {
        "name": "MAFFT",
        "version": caps["aligner_version"],
        "options": msa.mafft_args("dna"),
    }
    assert [w["code"] for w in out["warnings"]] == ["column_is_an_inference"]
    aligned = _ok(
        "align_sequences", {"fasta": fasta + ">c\nACGTTGCAGGCT\n>d\nACTTGCAAGGCA\n"}
    )
    assert aligned["engine"]["version"] == caps["aligner_version"]
    # Residue 4 of b ("ACGTGCAAGGCT") is its first T; the column holds a's
    # residue there too, read off the window MAFFT's rows give.
    assert out["rows"]["b"] == {"position": 4, "residue": "T"}
    lo = out["window"]["columns"][0]
    a_row = out["window"]["rows"]["a"]
    assert out["rows"]["a"]["residue"] == a_row[out["column"] - lo]

    msg = _refused("map_positions", {"aligned": True, "fasta": fasta, "column": 1})
    assert "Rows are not all the same length, so this is not an alignment." in msg


def test_the_installed_entry_point_confines_paths_to_its_roots(tmp_path):
    """`phylokit-mcp --root DIR` as a client launches it, over stdio.

    A trees file inside the root is read and compared; the same file outside
    is refused with the root named; an out_path outside is refused and no file
    appears there. The env variable is cleared so only --root is in force.
    """
    inside = tmp_path / "inside"
    inside.mkdir()
    trees = "((A,B),(C,D));((A,C),(B,D));"
    (inside / "t.nwk").write_text(trees)
    (tmp_path / "t.nwk").write_text(trees)
    escaped = tmp_path / "escaped.fasta"
    env = {k: v for k, v in os.environ.items() if k != "PHYLOKIT_ROOTS"}

    async def go():
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-c",
                "from phylokit_mcp.server import main; main()",
                "--root",
                str(inside),
            ],
            env=env,
        )
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            ok = await session.call_tool(
                "compare_trees", {"trees_path": str(inside / "t.nwk")}
            )
            out = await session.call_tool(
                "compare_trees", {"trees_path": str(tmp_path / "t.nwk")}
            )
            wrote = await session.call_tool(
                "align_sequences",
                {"fasta": ">a\nACGTTGCA\n>b\nACGTGCA\n", "out_path": str(escaped)},
            )
            return ok, out, wrote

    ok, out, wrote = anyio.run(go)
    assert not ok.is_error, ok.content
    assert ok.structured_content["only_in_a"] == ["C|D"]
    assert ok.structured_content["only_in_b"] == ["B|D"]
    assert ok.structured_content["robinson_foulds"] == 2
    real_inside = os.path.realpath(inside)
    assert out.is_error
    assert (
        f"which is outside the configured roots ['{real_inside}']"
        in out.content[0].text
    )
    assert wrote.is_error
    assert (
        f"which is outside the configured roots ['{real_inside}']"
        in wrote.content[0].text
    )
    assert not escaped.exists()


# --------------------------------------------------------------- found bugs


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="simulate_alignment passes a quoted tip label with a space to IQ-TREE, which crashes; the caller sees only 'Error executing tool'",
)
def test_a_tip_label_with_a_space_is_refused_with_its_name_not_a_masked_crash():
    """`'Homo sapiens'` is valid Newick and parse_newick accepts it, but IQ-TREE
    does not read quotes: its IqTreeError ("Expecting ')'") is not the long-
    branch refusal, so server.py re-raises it and the SDK masks it. The caller
    learns nothing about which label to change. Positive control: the same
    tree with underscores simulates, with the labels kept."""
    good = _ok(
        "simulate_alignment",
        {
            "newick": "((Homo_sapiens:0.1,Pan:0.1):0.1,(Mus:0.1,Rattus:0.1):0.1,Gallus:0.2);",
            "length": 50,
        },
    )
    assert set(_rows(good["fasta"])) == {
        "Homo_sapiens",
        "Pan",
        "Mus",
        "Rattus",
        "Gallus",
    }

    msg = _refused(
        "simulate_alignment",
        {
            "newick": "(('Homo sapiens':0.1,Pan:0.1):0.1,(Mus:0.1,Rattus:0.1):0.1,Gallus:0.2);",
            "length": 50,
        },
    )
    assert "Homo sapiens" in msg, msg


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="simulate_alignment with quoted label 'a,b' simulates a 6-taxon tree but returns the 5-taxon tree as true_newick",
)
def test_simulated_rows_are_the_tips_of_the_tree_returned_as_true():
    """IQ-TREE reads the quoted label `'a,b'` as two tips, a and b, so the
    simulation runs on a different tree from the one returned as `true_newick`
    with no warning, and every comparison against it is on the wrong taxa.
    Either a refusal naming the label or rows matching the tips is correct.
    Positive control: plain labels give one row per tip."""
    plain = _ok(
        "simulate_alignment",
        {"newick": "((ab:0.1,c:0.1):0.1,(d:0.1,e:0.1):0.1,f:0.2);", "length": 50},
    )
    assert set(_rows(plain["fasta"])) == _tips(plain["true_newick"])

    is_error, out = _call(
        "simulate_alignment",
        {"newick": "(('a,b':0.1,c:0.1):0.1,(d:0.1,e:0.1):0.1,f:0.2);", "length": 50},
    )
    if is_error:
        assert "a,b" in out, out
    else:
        assert set(_rows(out["fasta"])) == _tips(out["true_newick"]), (
            sorted(_rows(out["fasta"])),
            out["true_newick"],
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="parsimony_informative counts U and T as different states, so infer_tree builds a tree on data the engine sees as identical",
)
def test_u_and_t_are_one_state_for_the_no_signal_refusal():
    """cogent3 reads U as T, so to IQ-TREE an alignment whose rows differ only
    by U against T is four identical sequences. The signal check counts U and
    T as two states, finds 5 'informative' sites, and infer_tree returns a
    tree with support (every branch 1e-06) where it refuses the same data
    spelled with T. Positive control: the T spelling is refused."""
    base = "ACGTACGTACGTACGTACGT"
    rna = base.replace("T", "U")
    all_t = "".join(f">{n}\n{base}\n" for n in "ABCD")
    msg = _refused(
        "infer_tree", {"fasta": all_t, "model": "JC", "replicates": REPLICATES}
    )
    assert (
        "This alignment carries no phylogenetic signal. All 4 sequences are identical."
        in msg
    )

    mixed = f">A\n{rna}\n>B\n{rna}\n>C\n{base}\n>D\n{base}\n"
    is_error, out = _call(
        "infer_tree", {"fasta": mixed, "model": "JC", "replicates": REPLICATES}
    )
    assert is_error, (out["alignment"], out["newick"])
    assert "carries no phylogenetic signal" in out


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="a UTF-8 file with a byte-order mark is refused as 'not FASTA' / 'not valid Newick' because read_path decodes it as plain utf-8",
)
def test_a_file_saved_with_a_byte_order_mark_reads_like_one_without(tmp_path):
    """Windows editors write a UTF-8 BOM. `read_path` decodes with "utf-8",
    which keeps U+FEFF as the first character, so the first line of a FASTA
    file no longer starts with '>' and the first token of a Newick file is
    not '('. Positive control: the same bytes without the BOM are read."""
    fasta = ">A\nACGTACGTAA\n>B\nACGTACGTTT\n>C\nACGAACGTAA\n>D\nACGAACGTTT\n"
    trees = "((A,B),(C,D));\n((A,C),(B,D));\n"
    plain_fa, bom_fa = tmp_path / "plain.fasta", tmp_path / "bom.fasta"
    plain_nwk, bom_nwk = tmp_path / "plain.nwk", tmp_path / "bom.nwk"
    plain_fa.write_text(fasta, encoding="utf-8")
    bom_fa.write_text(fasta, encoding="utf-8-sig")
    plain_nwk.write_text(trees, encoding="utf-8")
    bom_nwk.write_text(trees, encoding="utf-8-sig")
    assert bom_fa.read_bytes()[:3] == b"\xef\xbb\xbf"

    args = {"aligned": True, "sequence": "C", "position": 4}
    expected = _ok("map_positions", {**args, "fasta_path": str(plain_fa)})
    assert expected["rows"]["C"] == {"position": 4, "residue": "A"}
    expected_trees = _ok("compare_trees", {"trees_path": str(plain_nwk)})
    assert expected_trees["robinson_foulds"] == 2

    is_error, got = _call("map_positions", {**args, "fasta_path": str(bom_fa)})
    assert not is_error, got
    assert got == expected
    is_error, got = _call("compare_trees", {"trees_path": str(bom_nwk)})
    assert not is_error, got
    assert got == expected_trees


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="trees_path splits on every ';', so a quoted label containing ';' is counted as extra trees and refused",
)
def test_trees_path_reads_a_quoted_semicolon_like_the_inline_call(tmp_path):
    """`_two_trees` splits the file on ';' before any Newick parsing, so two
    trees that compare inline are refused from a file as "found 4". Positive
    control: the inline call with the same two trees succeeds."""
    a, b = "(('a;b',c),(d,e));", "(('a;b',d),(c,e));"
    inline = _ok("compare_trees", {"newick_a": a, "newick_b": b})
    assert (inline["robinson_foulds"], inline["shared_taxa"]) == (2, 4)

    path = tmp_path / "quoted.nwk"
    path.write_text(f"{a}\n{b}\n")
    is_error, got = _call("compare_trees", {"trees_path": str(path)})
    assert not is_error, got
    assert got == inline


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="over MCP a JSON true for simulate_alignment's length is coerced to 1 before is_integer can refuse it",
)
def test_a_boolean_length_is_refused_over_mcp_as_it_is_directly():
    """`engine.is_integer` refuses True (LESSONS 2026-12-08: "`True` was a
    length of 1"), and that lesson says the MCP schema already types these
    arguments. It does not refuse them: pydantic's lax mode turns JSON `true`
    into 1 before the tool runs, so `{"length": true, "seed": true}` simulates
    a 1-site alignment with seed 1. Positive control: the direct call refuses,
    and an integer length of 1 over MCP is answered."""
    with pytest.raises(ValueError, match=r"length must be an integer .* got True\."):
        server.simulate_alignment(TRUE_NEWICK, length=True)
    one = _ok("simulate_alignment", {"newick": TRUE_NEWICK, "length": 1, "seed": 1})
    assert one["alignment"]["n_sites"] == 1

    is_error, got = _call(
        "simulate_alignment", {"newick": TRUE_NEWICK, "length": True, "seed": True}
    )
    assert is_error, (got["alignment"]["n_sites"], got["seed"])
    assert "got True" in got


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="map_positions takes position=True as residue 1: positions.map_column checks isinstance(int), and MCP coerces true to 1",
)
def test_a_boolean_position_is_refused_not_read_as_residue_one():
    """`positions.map_column` checks `isinstance(position, int)`, which True
    passes, where every count check in engine.py uses `is_integer` to refuse
    it. So a direct call, and a JSON `true` over MCP, answer for residue 1.
    Positive control: the integer 1 is answered, with the same mapping."""
    fasta = ">a\n--ACG\n>b\nAAACG\n"
    one = _ok(
        "map_positions",
        {"aligned": True, "fasta": fasta, "sequence": "a", "position": 1},
    )
    assert one["column"] == 3
    assert one["rows"] == {
        "a": {"position": 1, "residue": "A"},
        "b": {"position": 3, "residue": "A"},
    }

    from phylokit_mcp.alignment import AlignmentError

    try:
        out = server.map_positions(
            aligned=True, fasta=fasta, sequence="a", position=True
        )
    except AlignmentError as exc:
        refused: str | None = str(exc)
    else:
        refused = None
    assert refused is not None and "got True" in refused, out["column"]

    is_error, got = _call(
        "map_positions",
        {"aligned": True, "fasta": fasta, "sequence": "a", "position": True},
    )
    assert is_error, got["column"]
