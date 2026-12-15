"""Error-path audit of the public tools: exception type, a message that names
the bad input, and nothing swallowed.

Every test drives the real engine (piqtree 0.8.3 / IQ-TREE 3) or an MCP client,
and every refusal sits beside a call that must still succeed. Bugs found are
kept as `xfail(strict=True)` with `raises=` set to the exception the bug
produces, so a test that fails for any other reason is reported as a failure,
and a fix turns the test into an XPASS that must be acknowledged.

What an MCP caller sees for a non-ValueError ("a masked crash") is the single
line `Error executing tool <name>`; `_surfaces_refusals` converts ValueError
only. Several bugs below are a caller's own input reaching the engine and
coming back as one of piqtree's exceptions, which are not ValueErrors.
"""

from __future__ import annotations

from typing import Any

import anyio
import numpy as np
import pytest
from mcp.client.client import Client
from piqtree.exceptions import IqTreeError, ParseIqTreeError

from phylokit_mcp import server
from phylokit_mcp.alignment import (
    AlignmentError,
    parse_fasta,
    parsimony_informative,
    require_phylogenetic_signal,
)
from phylokit_mcp.bootstrap import resample_columns
from phylokit_mcp.inference import build_ml_tree
from phylokit_mcp.newick import TreeInputError

from .conftest import TRUE_NEWICK

# Written out rather than imported: a test that read the message from the
# module would agree with any text it held.
NO_SIGNAL_IDENTICAL = (
    "This alignment carries no phylogenetic signal. All 4 sequences are "
    "identical. Every topology fits it equally well, so there is no tree to "
    "infer — this is a property of the data, not a transient failure, and "
    "retrying will not change it. Supply an alignment with variation shared "
    "across taxa."
)

# Constant columns: the same residues in every row.
CONSTANT = "ACGTTGCA" * 3


def _fasta(rows: dict[str, str]) -> str:
    return "".join(f">{name}\n{seq}\n" for name, seq in rows.items())


def _mcp(*calls: tuple[str, dict[str, Any]]):
    """Each call's result, from one in-process MCP client session, in order."""

    async def go():
        async with Client(server.build_server()) as c:
            return [await c.call_tool(name, args) for name, args in calls]

    return anyio.run(go)


def _text(result) -> str:
    return result.content[0].text if result.content else ""


# ---------------------------------------------------------------------------
# Error paths that hold: pinned whole, each beside its valid call.
# ---------------------------------------------------------------------------


def test_piqtree_model_refusals_reach_an_mcp_caller_naming_the_component():
    """`model_moltype` passes piqtree's own ValueError through, which the
    boundary surfaces. These three name the part of the string at fault, so the
    caller can act on them; pinned whole so a reworded or masked one shows."""
    good = {"newick": TRUE_NEWICK, "model": "GTR+G{0.5}", "length": 30}
    bad_gamma, bad_pinv, bad_plus, ok = _mcp(
        ("simulate_alignment", {**good, "model": "GTR+G{abc}"}),
        ("simulate_alignment", {**good, "model": "GTR+I{1}"}),
        ("simulate_alignment", {**good, "model": "GTR+"}),
        ("simulate_alignment", good),
    )
    assert bad_gamma.is_error
    assert _text(bad_gamma) == (
        "Error executing tool simulate_alignment: Parameterisation of Discrete "
        "Gamma Model is not a number 'G{abc}'"
    )
    assert bad_pinv.is_error
    assert _text(bad_pinv) == (
        "Error executing tool simulate_alignment: The proportion of invariant "
        "sites must be in the range [0,1)"
    )
    assert bad_plus.is_error
    assert _text(bad_plus) == (
        "Error executing tool simulate_alignment: Model 'GTR+' contains "
        "unexpected component."
    )
    # Positive control: the same call with a well-formed gamma shape.
    assert not ok.is_error
    assert ok.structured_content["model"] == "GTR+G{0.5}"
    assert ok.structured_content["alignment"]["n_sites"] == 30


def test_a_signal_free_alignment_is_ranked_by_select_but_refused_by_infer_tree():
    """The no-signal refusal lives in `infer_tree` only, by design: model
    selection on identical rows is legitimate. Checked on the real engine both
    ways, so the guard is neither missing from the one nor spread to the other."""
    rows = {name: CONSTANT for name in "abcd"}
    with pytest.raises(AlignmentError) as exc:
        server.infer_tree(_fasta(rows), model="JC", replicates=20)
    assert type(exc.value) is AlignmentError
    assert str(exc.value) == NO_SIGNAL_IDENTICAL
    selection = server.select_substitution_model(_fasta(rows), top_n=1)
    assert selection["alignment"]["n_parsimony_informative"] == 0
    assert selection["alignment"]["duplicate_sequences"] == [["a", "b", "c", "d"]]
    assert selection["n_models_compared"] > 0
    assert [m["model"] for m in selection["ranking"]] == [selection["best_model"]]


# ---------------------------------------------------------------------------
# Bugs. Each is a strict xfail that fails on the exception the bug produces.
# ---------------------------------------------------------------------------

# One informative column (site 0: A A C C), then constant columns. It passes
# require_phylogenetic_signal, so infer_tree builds the ML tree and bootstraps.
THIN = {
    "a": "A" + CONSTANT,
    "b": "A" + CONSTANT,
    "c": "C" + CONSTANT,
    "d": "C" + CONSTANT,
}


@pytest.mark.xfail(
    strict=True,
    raises=ParseIqTreeError,
    reason=(
        "bootstrap.py:206: a replicate that resamples to identical rows makes "
        "IQ-TREE fail ('likelihood not found'), crashing infer_tree after the ML "
        "search"
    ),
)
def test_a_bootstrap_replicate_with_identical_rows_does_not_crash_infer_tree():
    # The input is valid for infer_tree: one informative site.
    assert parsimony_informative(THIN, "dna") == 1
    require_phylogenetic_signal(THIN, "dna")
    # The mechanism: with seed 1, some of the 100 replicates miss column 0, and
    # every row of such a replicate is the same string.
    rng = np.random.default_rng(1)
    replicates = [resample_columns(THIN, rng) for _ in range(100)]
    identical = [r for r in replicates if len(set(r.values())) == 1]
    assert len(identical) > 0
    # Positive control: UFBoot2 resamples inside IQ-TREE and answers.
    ufboot = server.infer_tree(_fasta(THIN), model="JC", support_method="ufboot")
    assert [c["clade"] for c in ufboot["support"]["clades"]] == ["c|d"]
    # The bug: the nonparametric bootstrap raises piqtree's ParseIqTreeError,
    # which an MCP caller receives as `Error executing tool infer_tree`.
    result = server.infer_tree(_fasta(THIN), model="JC", replicates=100, seed=1)
    assert [c["clade"] for c in result["support"]["clades"]] == ["c|d"]
    assert 0.0 < result["support"]["clades"][0]["support"] <= 1.0


@pytest.mark.xfail(
    strict=True,
    raises=IqTreeError,
    reason=(
        "bootstrap.py:206 omits -st: a 2-site alignment (AA/AA/CC/CC) builds its "
        "ML tree, then every replicate fails 'Caught an unknown exception!'"
    ),
)
def test_a_two_site_alignment_is_bootstrapped_or_refused_by_name():
    rows = {"a": "AA", "b": "AA", "c": "CC", "d": "CC"}
    # Positive control: the same rows with a third column infer.
    three = server.infer_tree(
        _fasta({k: v + v[0] for k, v in rows.items()}), model="JC", replicates=20
    )
    assert [c["clade"] for c in three["support"]["clades"]] == ["c|d"]
    # The mechanism: the ML step, which passes `-st DNA`, builds this tree; only
    # the bootstrap's replicates, which pass no sequence type, fail.
    ml = build_ml_tree(rows, "JC", seed=1)
    assert sorted(ml.get_tip_names()) == ["a", "b", "c", "d"]
    # The bug: neither a tree nor a refusal naming the cause; IQ-TREE's
    # "Caught an unknown exception!" escapes as a masked crash.
    try:
        result = server.infer_tree(_fasta(rows), model="JC", replicates=20)
    except AlignmentError as exc:
        assert "site" in str(exc)
    else:
        assert [c["clade"] for c in result["support"]["clades"]] == ["c|d"]


# A row of nothing but missing data. validate() accepts it (every character is
# in the alphabet and the rows are equal length); IQ-TREE refuses the alignment
# with "Some sequences (see above) are problematic", pointing at log output the
# server sends to /dev/null.
FIVE = {
    "a": "ACGTACGTAAGG",
    "b": "ACGTACGTTAGG",
    "c": "ACCTACGTAACC",
    "e": "ACCTACGTTACC",
}


@pytest.mark.xfail(
    strict=True,
    raises=IqTreeError,
    reason=(
        "alignment.py:121 validate() accepts a row of only gaps/missing data; "
        "IQ-TREE rejects it as IqTreeError, a masked crash that names no row"
    ),
)
@pytest.mark.parametrize("missing", ["-", "N", "?"])
def test_a_row_of_only_missing_data_is_refused_naming_the_row(missing):
    # Positive control: with residues in row d, the alignment infers.
    good = {**FIVE, "d": "ACCTACGTAAGC"}
    ok = server.infer_tree(_fasta(good), model="JC", replicates=20)
    assert ok["alignment"]["n_taxa"] == 5
    empty = {**FIVE, "d": missing * 12}
    with pytest.raises(AlignmentError) as exc:
        server.infer_tree(_fasta(empty), model="JC", replicates=20)
    assert "'d'" in str(exc.value)


@pytest.mark.xfail(
    strict=True,
    raises=IqTreeError,
    reason=(
        "select_substitution_model, too: a row of only gaps reaches ModelFinder "
        "and comes back as IqTreeError, naming no row"
    ),
)
def test_select_refuses_a_row_of_only_gaps_naming_the_row():
    good = {**FIVE, "d": "ACCTACGTAAGC"}
    ok = server.select_substitution_model(_fasta(good), top_n=1)
    assert ok["alignment"]["n_taxa"] == 5
    with pytest.raises(AlignmentError) as exc:
        server.select_substitution_model(_fasta({**FIVE, "d": "-" * 12}))
    assert "'d'" in str(exc.value)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "the all-gap row above, as an MCP caller sees it: the bare line "
        "'Error executing tool infer_tree', with the reason dropped"
    ),
)
def test_a_row_of_only_gaps_reaches_an_mcp_caller_with_its_reason():
    good = {**FIVE, "d": "ACCTACGTAAGC"}
    ok, refused = _mcp(
        ("infer_tree", {"fasta": _fasta(good), "model": "JC", "replicates": 20}),
        (
            "infer_tree",
            {"fasta": _fasta({**FIVE, "d": "-" * 12}), "model": "JC", "replicates": 20},
        ),
    )
    assert not ok.is_error
    assert ok.structured_content["alignment"]["n_taxa"] == 5
    assert refused.is_error
    assert _text(refused) != "Error executing tool infer_tree"
    assert "'d'" in _text(refused)


def _snp_alignment() -> str:
    """Variable sites only (a SNP alignment), cut from a real simulation."""
    tree = "(((A:0.2,B:0.2):0.1,(C:0.2,D:0.2):0.1):0.1,(E:0.2,F:0.2):0.1,G:0.3);"
    sim = parse_fasta(
        server.simulate_alignment(tree, model="JC", length=400, seed=5)["fasta"]
    )
    names = list(sim)
    keep = [i for i in range(len(sim["A"])) if len({sim[n][i] for n in names}) > 1]
    return _fasta({n: "".join(sim[n][i] for i in keep) for n in names})


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "inference.py:332/390: on a variable-sites-only alignment "
        "select_substitution_model names an '+ASC' model best, and infer_tree "
        "refuses that model with piqtree's 'contains unexpected component'"
    ),
)
def test_infer_tree_accepts_the_model_select_substitution_model_names_best():
    fasta = _snp_alignment()
    rows = parse_fasta(fasta)
    n_sites = len(rows["A"])
    # The input: hundreds of columns, every one of them variable.
    assert n_sites > 300
    assert all(len({s[i] for s in rows.values()}) > 1 for i in range(n_sites))
    # The server's instructions: run select_substitution_model first, then pass
    # its winner to infer_tree. On these rows ModelFinder adds +ASC (measured:
    # 'HKY+ASC' under AIC, 'JC+ASC' under BIC), which piqtree's model parser,
    # and so infer_tree, does not accept.
    selection = server.select_substitution_model(fasta)
    assert selection["alignment"]["n_sites"] == n_sites
    result = server.infer_tree(fasta, model=selection["best_model"], replicates=20)
    assert result["model"] == selection["best_model"]


@pytest.mark.xfail(
    strict=True,
    raises=IqTreeError,
    reason=(
        "inference.py:356 checks only finiteness: a wrong number of rates "
        "('GTR{1,2}') or a negative rate ('HKY{-2}') reaches IQ-TREE and comes "
        "back as IqTreeError, a masked crash"
    ),
)
@pytest.mark.parametrize("model", ["GTR{1,2}", "HKY{-2}"])
def test_an_unusable_fixed_rate_is_refused_before_the_engine(model):
    # Positive controls: the same models with a usable rate list.
    for usable in ("GTR{1,2,3,4,5}", "HKY{2}"):
        ok = server.simulate_alignment(TRUE_NEWICK, model=usable, length=30)
        assert ok["model"] == usable
    with pytest.raises(ValueError) as exc:
        server.simulate_alignment(TRUE_NEWICK, model=model, length=30)
    assert model in str(exc.value)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "inference.py:390 passes piqtree's float() error through: 'HKY{1,x}' and "
        "'GTR{}' are refused as \"could not convert string to float\", naming "
        "neither the argument nor the model"
    ),
)
@pytest.mark.parametrize(("model", "value"), [("HKY{1,x}", "'x'"), ("GTR{}", "''")])
def test_a_non_numeric_rate_is_refused_naming_the_model(model, value):
    good = {"newick": TRUE_NEWICK, "length": 30}
    refused, contrast, ok = _mcp(
        ("simulate_alignment", {**good, "model": model}),
        ("simulate_alignment", {**good, "model": "GTR+G{abc}"}),
        ("simulate_alignment", {**good, "model": "HKY{2}"}),
    )
    assert not ok.is_error
    # Contrast: piqtree's gamma parser names the component it could not read.
    assert "'G{abc}'" in _text(contrast)
    # It is a refusal, not a masked crash: the reason reaches the caller. Today
    # that reason is piqtree's float() message, which names only the token
    # (`value`), so a caller of a five-argument tool cannot tell which
    # argument, or which part of the model, it is about.
    assert refused.is_error
    assert _text(refused) != "Error executing tool simulate_alignment"
    assert value in _text(refused)
    assert model in _text(refused)


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason=(
        "newick.py:59: cogent3 stops at the first ';', so a second tree pasted "
        "into newick_a is silently dropped and the first is compared alone"
    ),
)
def test_text_after_the_tree_is_refused_not_dropped():
    first, second = "((a,b),(c,d),e);", "((a,c),(b,d),e);"
    # Positive control: each tree alone compares.
    alone = server.compare_trees(first, second)
    assert alone["robinson_foulds"] == 4
    with pytest.raises(TreeInputError) as exc:
        server.compare_trees(first + second, second)
    assert str(exc.value).startswith("newick_a ")


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "server.py:488 _two_trees splits on every ';', including one inside a "
        "quoted label, so a file of two valid trees is refused as 'found 4'"
    ),
)
def test_a_trees_path_file_with_a_quoted_semicolon_compares_like_the_inline_trees(
    tmp_path,
):
    a, b = "(('a;b',c),(d,e),f);", "((c,d),('a;b',e),f);"
    # Positive control: the same two trees passed inline.
    inline = server.compare_trees(a, b)
    assert inline["shared_taxa"] == 5
    path = tmp_path / "trees.nwk"
    path.write_text(f"{a}\n{b}\n", encoding="utf-8")
    assert server.compare_trees(trees_path=str(path)) == inline


class _EngineReached(Exception):
    """Raised by the stand-in engine: the model was not refused first."""


@pytest.mark.xfail(
    strict=True,
    raises=_EngineReached,
    reason=(
        "inference.py:356 accepts a finite but absurd gamma shape: "
        "'JC+G{1e300}' is passed to IQ-TREE, which had not answered a 7-taxon, "
        "200-site simulation after 15 min"
    ),
)
def test_an_absurd_gamma_shape_is_refused_before_the_engine(monkeypatch):
    # Positive control, on the real engine: a large but sane shape simulates.
    ok = server.simulate_alignment(TRUE_NEWICK, model="JC+G{1000}", length=30)
    assert ok["model"] == "JC+G{1000}"

    def engine(**kwargs):
        raise _EngineReached(kwargs["model"])

    # The call itself does not return, so the engine is replaced for the bug.
    monkeypatch.setattr(server.engine.piqtree(), "simulate_alignment", engine)
    with pytest.raises(ValueError):
        server.simulate_alignment(TRUE_NEWICK, model="JC+G{1e300}", length=30)
