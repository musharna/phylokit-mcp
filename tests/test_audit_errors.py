"""Error-path audit of the public tools: exception type, a message that names
the bad input, and nothing swallowed.

Every test drives the real engine (piqtree 0.8.3 / IQ-TREE 3) or an MCP client,
and every refusal sits beside a call that must still succeed. Bugs found are
kept as `xfail(strict=True, raises=KnownBug)`. `KnownBug` is raised only at the
line that observes the bug, and only when what it sees is the bug's own
exception or text (`reproduces`). So a positive control that breaks, even with
the same exception type as the bug, is reported as a failure, not absorbed as
the expected one; and a fix turns the test into an XPASS that must be
acknowledged. Three bugs this audit found were fixed on main while it was in
review (#160, #162, #167), a fourth by #161, and a fifth (identical-row
replicates) by engine.build_tree's topology match; their tests now run
unmarked, as regression tests.

What an MCP caller sees for a non-ValueError ("a masked crash") is the single
line `Error executing tool <name>`; `_surfaces_refusals` converts ValueError
only. Several bugs below are a caller's own input reaching the engine and
coming back as one of piqtree's exceptions, which are not ValueErrors.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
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
    validate,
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


class KnownBug(Exception):
    """The bug a strict xfail names, observed. Raised nowhere else, so the xfail
    cannot absorb an unrelated failure of the same type (see the docstring)."""


@contextlib.contextmanager
def reproduces(exc_type: type[BaseException], text: str) -> Iterator[None]:
    """Turn `exc_type` carrying `text` into KnownBug; anything else propagates."""
    try:
        yield
    except exc_type as exc:
        if text not in str(exc):
            raise
        raise KnownBug(f"{type(exc).__name__}: {exc}") from exc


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


def test_a_bootstrap_replicate_with_identical_rows_does_not_crash_infer_tree():
    """Regression test. Found by this audit as a strict xfail: a replicate
    that resamples to identical rows made piqtree's lnL lookup fail ('likelihood
    not found'), crashing infer_tree after the ML search. Fixed by
    engine.build_tree, which reads the lnL from the candidate with the final
    tree's topology (tests/test_lnl_lookup.py)."""
    # The input is valid for infer_tree: one informative site.
    assert parsimony_informative(THIN, "dna") == 1
    require_phylogenetic_signal(THIN, "dna")
    # The mechanism: with seed 1, some of the 100 replicates draw no copy of
    # column 0, and those, exactly, are the replicates whose rows are all the
    # same string. The column draws are replayed from the same generator,
    # one `integers` call per replicate as `resample_columns` makes them.
    n_sites = len(THIN["a"])
    rng = np.random.default_rng(1)
    replicates = [resample_columns(THIN, rng) for _ in range(100)]
    replay = np.random.default_rng(1)
    draws = [replay.integers(0, n_sites, size=n_sites) for _ in range(100)]
    assert all(
        r == {nm: "".join(THIN[nm][i] for i in d) for nm in THIN}
        for r, d in zip(replicates, draws, strict=True)
    )
    without_column_0 = [i for i, d in enumerate(draws) if 0 not in d]
    identical = [i for i, r in enumerate(replicates) if len(set(r.values())) == 1]
    assert without_column_0 == identical
    assert len(identical) > 0
    # Positive control: UFBoot2 resamples inside IQ-TREE and answers.
    ufboot = server.infer_tree(_fasta(THIN), model="JC", support_method="ufboot")
    assert [c["clade"] for c in ufboot["support"]["clades"]] == ["c|d"]
    # The bug: the nonparametric bootstrap raises piqtree's ParseIqTreeError,
    # which an MCP caller receives as `Error executing tool infer_tree`.
    with reproduces(ParseIqTreeError, "likelihood not found"):
        result = server.infer_tree(_fasta(THIN), model="JC", replicates=100, seed=1)
    assert [c["clade"] for c in result["support"]["clades"]] == ["c|d"]
    assert 0.0 < result["support"]["clades"][0]["support"] <= 1.0


def test_a_two_site_alignment_is_bootstrapped():
    """Regression test. Found by this audit as a strict xfail: the bootstrap's
    replicates passed IQ-TREE no sequence type, so on AA/AA/CC/CC every one
    failed with "Caught an unknown exception!" (a masked crash) after the ML
    tree had been built. Fixed on main by #160, which passes `-st`."""
    rows = {"a": "AA", "b": "AA", "c": "CC", "d": "CC"}
    # Positive control: the same rows with a third column infer.
    three = server.infer_tree(
        _fasta({k: v + v[0] for k, v in rows.items()}), model="JC", replicates=20
    )
    assert [c["clade"] for c in three["support"]["clades"]] == ["c|d"]
    # The ML step builds a tree on the two columns.
    ml = build_ml_tree(rows, "JC", seed=1)
    assert sorted(ml.get_tip_names()) == ["a", "b", "c", "d"]
    # And so does every replicate: each resample of two identical-pattern
    # columns is the alignment itself, so the one clade is in all 20.
    result = server.infer_tree(_fasta(rows), model="JC", replicates=20)
    assert result["support"]["clades"] == [
        {"taxa": ["c", "d"], "clade": "c|d", "support": 1.0, "in_ml_tree": True}
    ]


# A row of nothing but missing data. validate() accepted it (every character is
# in the alphabet and the rows are equal length); IQ-TREE refuses the alignment
# with "Some sequences (see above) are problematic", pointing at log output the
# server sends to /dev/null.
PROBLEMATIC = "Some sequences (see above) are problematic"
FIVE = {
    "a": "ACGTACGTAAGG",
    "b": "ACGTACGTTAGG",
    "c": "ACCTACGTAACC",
    "e": "ACCTACGTTACC",
}


@pytest.mark.parametrize("missing", ["-", "N", "?"])
def test_a_row_of_only_missing_data_is_refused_naming_the_row(missing):
    # Positive control: with residues in row d, the alignment infers.
    good = {**FIVE, "d": "ACCTACGTAAGC"}
    ok = server.infer_tree(_fasta(good), model="JC", replicates=20)
    assert ok["alignment"]["n_taxa"] == 5
    empty = {**FIVE, "d": missing * 12}
    with reproduces(IqTreeError, PROBLEMATIC), pytest.raises(AlignmentError) as exc:
        server.infer_tree(_fasta(empty), model="JC", replicates=20)
    assert "'d'" in str(exc.value)


def test_select_refuses_a_row_of_only_gaps_naming_the_row():
    good = {**FIVE, "d": "ACCTACGTAAGC"}
    ok = server.select_substitution_model(_fasta(good), top_n=1)
    assert ok["alignment"]["n_taxa"] == 5
    with reproduces(IqTreeError, PROBLEMATIC), pytest.raises(AlignmentError) as exc:
        server.select_substitution_model(_fasta({**FIVE, "d": "-" * 12}))
    assert "'d'" in str(exc.value)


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
    # The bug, observed: the reason is dropped and only the bare line arrives.
    if _text(refused) == "Error executing tool infer_tree":
        raise KnownBug(_text(refused))
    assert "'d'" in _text(refused)


FIVE_PROTEIN = {
    "a": "MKVLAAGDEFHK",
    "b": "MKVLSAGDEFHR",
    "c": "MRILAAGNEWHK",
    "e": "MRILSAGNEWHR",
}


@pytest.mark.parametrize(
    ("moltype", "base", "model"),
    [("dna", FIVE, "JC"), ("protein", FIVE_PROTEIN, "LG")],
    ids=["dna", "protein"],
)
def test_validate_refuses_a_one_character_row_exactly_when_iqtree_does(
    moltype, base, model
):
    """Which characters count as "no data" is IQ-TREE's call, not cogent3's:
    it reads protein `U` as unknown although cogent3 holds it as a state, and
    reads partial ambiguity codes (DNA R, protein B) as data. So the set
    validate() refuses is checked against the engine itself, one row of each
    character cogent3 accepts, rather than against a list written here."""
    from cogent3 import get_moltype

    # Positive control: the base rows plus a row of residues validate and build.
    ok = {**base, "d": base["a"]}
    validate(ok, moltype)
    assert sorted(build_ml_tree(ok, model, moltype=moltype).get_tip_names()) == [
        "a",
        "b",
        "c",
        "d",
        "e",
    ]
    engine_refuses, validate_refuses = set(), set()
    for ch in get_moltype(moltype).most_degen_alphabet():
        rows = {**base, "d": ch * 12}
        try:
            build_ml_tree(rows, model, moltype=moltype)
        except IqTreeError as exc:
            assert PROBLEMATIC in str(exc), (ch, str(exc))
            engine_refuses.add(ch)
        try:
            validate(rows, moltype)
        except AlignmentError as exc:
            assert str(exc).startswith("No residues in 'd': "), (ch, str(exc))
            validate_refuses.add(ch)
    assert validate_refuses == engine_refuses
    # Both outcomes were reached: gaps are refused, a canonical state is not.
    assert "-" in engine_refuses and "A" not in engine_refuses


def test_every_row_without_residues_is_named_up_to_eight():
    """The refusal names the rows, so the caller can find them; past eight it
    counts the rest rather than listing up to MAX_TAXA names."""
    rows = {f"r{i:02d}": "ACGTAC"[i % 6] + "CGTACG" for i in range(12)}
    validate(rows)  # positive control: twelve rows with residues pass
    for nm in ["r01", "r02", "r03", "r04", "r05", "r06", "r07", "r08", "r09", "r10"]:
        rows[nm] = "-N?n-N?"
    with pytest.raises(AlignmentError) as exc:
        validate(rows)
    assert str(exc.value) == (
        "No residues in 'r01', 'r02', 'r03', 'r04', 'r05', 'r06', 'r07', 'r08' "
        "and 2 more: every site of the row is a gap or a character the engine "
        "reads as unknown (-, ?, N for dna). The engine cannot place a taxon "
        "with no data and refuses the whole alignment; remove the row or supply "
        "its sequence."
    )
    # As protein the same rows have residues: N is asparagine there.
    del rows["r09"], rows["r10"]
    validate(rows, "protein")
    for nm in ["r01", "r02", "r03", "r04", "r05", "r06", "r07", "r08"]:
        rows[nm] = "-X?x-uU"
    with pytest.raises(AlignmentError) as exc:
        validate(rows, "protein")
    assert str(exc.value).startswith(
        "No residues in 'r01', 'r02', 'r03', 'r04', 'r05', 'r06', 'r07', 'r08': "
    )
    assert "(-, ?, U, X for protein)" in str(exc.value)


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
    raises=KnownBug,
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
    with reproduces(ValueError, "contains unexpected component"):
        result = server.infer_tree(fasta, model=selection["best_model"], replicates=20)
    assert result["model"] == selection["best_model"]


@pytest.mark.xfail(
    strict=True,
    raises=KnownBug,
    reason=(
        "inference.py:356 checks only finiteness: a wrong number of rates "
        "('GTR{1,2}') or a negative rate ('HKY{-2}') reaches IQ-TREE and comes "
        "back as IqTreeError, a masked crash"
    ),
)
@pytest.mark.parametrize(
    ("model", "engine_error"),
    [("GTR{1,2}", "Unexpected end of string"), ("HKY{-2}", "Negative rates found")],
)
def test_an_unusable_fixed_rate_is_refused_before_the_engine(model, engine_error):
    # Positive controls: the same models with a usable rate list.
    for usable in ("GTR{1,2,3,4,5}", "HKY{2}"):
        ok = server.simulate_alignment(TRUE_NEWICK, model=usable, length=30)
        assert ok["model"] == usable
    with reproduces(IqTreeError, engine_error), pytest.raises(ValueError) as exc:
        server.simulate_alignment(TRUE_NEWICK, model=model, length=30)
    assert model in str(exc.value)


@pytest.mark.xfail(
    strict=True,
    raises=KnownBug,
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
    # The bug, observed: the text names neither the model nor the argument.
    if model not in _text(refused):
        raise KnownBug(_text(refused))


def test_text_after_the_tree_is_refused_not_dropped():
    """Regression test. Found by this audit as a strict xfail: cogent3 stops at
    the first ';', so a second tree pasted into newick_a was silently dropped
    and the first compared alone. Fixed on main by #167."""
    first, second = "((a,b),(c,d),e);", "((a,c),(b,d),e);"
    # Positive control: each tree alone compares.
    alone = server.compare_trees(first, second)
    assert alone["robinson_foulds"] == 4
    with pytest.raises(TreeInputError) as exc:
        server.compare_trees(first + second, second)
    assert str(exc.value) == (
        "newick_a holds text after the ';' that ends its tree. Give one tree; the "
        "parser stops at that ';' and would otherwise ignore the rest unread."
    )


def test_a_trees_path_file_with_a_quoted_semicolon_compares_like_the_inline_trees(
    tmp_path,
):
    """Regression test. Found by this audit as a strict xfail: `_two_trees`
    split on every ';', including one inside a quoted label, so a file of two
    valid trees was refused as 'found 4'. Fixed by #161 (`_split_trees`)."""
    a, b = "(('a;b',c),(d,e),f);", "((c,d),('a;b',e),f);"
    # Positive control: the same two trees passed inline.
    inline = server.compare_trees(a, b)
    assert inline["shared_taxa"] == 5
    path = tmp_path / "trees.nwk"
    path.write_text(f"{a}\n{b}\n", encoding="utf-8")
    with reproduces(ValueError, "found 4."):
        from_file = server.compare_trees(trees_path=str(path))
    assert from_file == inline


class _EngineReached(Exception):
    """Raised by the stand-in engine: the model was not refused first."""


def test_an_absurd_gamma_shape_is_refused_before_the_engine(monkeypatch):
    """Regression test. Found by this audit as a strict xfail: 'JC+G{1e300}'
    passed the finiteness check and IQ-TREE had not answered a 7-taxon, 200-site
    simulation after 15 min, holding the engine lock. Fixed on main by #162."""
    # Positive control, on the real engine: a large but sane shape simulates.
    ok = server.simulate_alignment(TRUE_NEWICK, model="JC+G{1000}", length=30)
    assert ok["model"] == "JC+G{1000}"

    def engine(**kwargs):
        raise _EngineReached(kwargs["model"])

    # The call itself does not return, so the engine is replaced for the bug.
    monkeypatch.setattr(server.engine.piqtree(), "simulate_alignment", engine)
    with pytest.raises(ValueError) as exc:
        server.simulate_alignment(TRUE_NEWICK, model="JC+G{1e300}", length=30)
    assert type(exc.value) is ValueError
    assert str(exc.value).startswith(
        "Model 'JC+G{1e300}' fixes the gamma shape at 1e+300, outside the 0.02 "
        "to 1e+10 that IQ-TREE fits as given"
    )
