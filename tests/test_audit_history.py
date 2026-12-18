"""One regression test per past bug, read from LESSONS.md, CHANGELOG.md and git log.

Each test names the fix it guards (a LESSONS.md date or a commit) and asserts the
fixed behaviour with exact values, beside a positive control that the legitimate
path still works. Where a test drives the real engine or MAFFT, its docstring
says so; elsewhere the engine is replaced by a script, because the fix is in what
this package does with the engine's answer, and the answer has to be known.

The `xfail(strict=True)` tests at the end are siblings of those past bugs that
are still open: the same class of miss, at an input the original fix did not
reach. Each pins the exception it fails with today (`raises=`), so it fails for
the stated reason and not for another, and turns into a failure (XPASS) the day
the bug is fixed, which is when its marker should go.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import itertools
import os
import stat
import threading
import types

import numpy as np
import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from phylokit_mcp import __version__, engine, inference, roots, server
from phylokit_mcp import bootstrap as boot
from phylokit_mcp.alignment import (
    AlignmentError,
    parse_fasta,
    parsimony_informative,
    require_phylogenetic_signal,
    summarise,
    to_cogent3,
    validate,
)
from phylokit_mcp.bootstrap import CladeSupport, _summarise, support_by_split
from phylokit_mcp.diagnostics import saturated_branch_lengths, thin_information
from phylokit_mcp.inputs import (
    InputFileError,
    PathOutsideRootsError,
    read_path,
    write_new_file,
)
from phylokit_mcp.newick import TreeInputError, parse_newick
from phylokit_mcp.positions import map_column

# Six taxa in two groups, letters A, C, G and T only: protein or DNA as declared
# (the rows `tests/test_declared_sequence_type_reaches_iqtree.py` uses).
ACGT_ROWS = {
    "a": "ACGTACGTACGTAAGTACGTACCTACGTACGGTACCA",
    "b": "ACGTACGTACGTAAGTACGTACCTACGTAAGGTACCA",
    "c": "ACGTTCGTACGAACGTACGAACGTACGTTCGGTTCCA",
    "d": "ACGTTCGTACGAACGTACGAACGTACGTTAGGTTCCT",
    "e": "TCGTTCGAACGAACGTTCGAACGTAGGTTCGCTTGCT",
    "f": "TCGTTCGAACGAACGTTCGAACGTAGGTTAGCTTGCA",
}
SMALL_TREE = "((a:0.1,b:0.1):0.1,c:0.1,d:0.1);"


def _fasta(seqs: dict[str, str]) -> str:
    return "".join(f">{k}\n{v}\n" for k, v in seqs.items())


def _four(row_a: str) -> dict[str, str]:
    """Four rows of `row_a`'s length, the first being `row_a`."""
    n = len(row_a)
    return {"a": row_a, "b": "A" * n, "c": "C" * n, "d": "G" * n}


def _refusal(fn, kind=AlignmentError):
    """The `kind` refusal `fn` raises, or None when it returns."""
    try:
        fn()
    except kind as exc:
        return exc
    return None


class Stat(types.SimpleNamespace):
    """A ModelFinder entry: `lnL` and `nfp`, either of which may be left out."""


class Spy:
    """An engine stand-in that records each call and stops it there."""

    class Stop(Exception):
        pass

    def __init__(self) -> None:
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise Spy.Stop


# ---------------------------------------------------------------------------
# Input boundary: library errors, alphabets, FASTA and Newick.


def test_library_input_errors_reach_the_caller_as_refusals():
    """LESSONS 2026-09-22: cogent3's AlphabetError and TreeParseError are not
    ValueErrors, so bad input surfaced as an opaque crash. Both are translated
    at the parsing boundary into the refusal types."""
    good = _four("ACGT")
    assert to_cogent3(good, "dna").num_seqs == 4
    assert parse_newick("(a,b,c,d);").get_tip_names() == ["a", "b", "c", "d"]

    exc = _refusal(lambda: to_cogent3(_four("AC*T"), "dna"))
    assert type(exc) is AlignmentError
    assert str(exc).startswith("Unrecognised characters for dna: ['*'] (")
    bad = _refusal(lambda: parse_newick("((a,b);"), TreeInputError)
    assert type(bad) is TreeInputError
    assert str(bad).startswith("newick is not valid Newick: ")


def test_validate_refuses_a_stop_codon_cogent3_refuses_and_names_the_remedy():
    """LESSONS 2026-09-22: validate()'s own alphabet drifted from cogent3's, so
    `*` passed it and failed as a crash inside the engine call."""
    validate(_four("MKXZ"), "protein")  # X and Z are protein codes cogent3 takes
    exc = _refusal(lambda: validate(_four("MK*L"), "protein"))
    assert str(exc) == (
        "Unrecognised characters for protein: ['*']. '*' is a stop codon, and "
        "the engine has no state for it: trim stops (or replace them with X) "
        "before aligning or inferring."
    )


def test_a_non_ascii_character_is_refused_by_name():
    """01520f3: under a latin-1 encoding in `_accepts`, a character above U+00FF
    (an en dash pasted from a word processor) was a UnicodeEncodeError crash."""
    validate(_four("ACGT"), "dna")
    exc = _refusal(lambda: validate(_four("AC\u2013T"), "dna"))
    assert str(exc) == (
        "Unrecognised characters for dna: ['\u2013']. If this is a protein alignment, "
        "pass sequence_type='protein': the molecule type is declared, never "
        "guessed, because an alignment of only A/C/G/T is a valid protein "
        "alignment too and guessing wrong silently fits the wrong substitution "
        "model."
    )


def test_a_lone_surrogate_is_an_unrecognised_character_not_a_codec_error():
    """LESSONS 2026-12-14 (591eca9): `_accepts` encoded each character as UTF-8,
    so a lone surrogate raised UnicodeEncodeError out of every character check."""
    validate(_four("ACGT"), "dna")
    exc = _refusal(lambda: validate(_four("AC\udcffT"), "protein"))
    assert str(exc) == "Unrecognised characters for protein: ['\\udcff']."


def test_parse_fasta_refuses_a_bare_header_and_reads_across_a_blank_line():
    """LESSONS 2026-12-09: a bare '>' was accepted or raised IndexError, and no
    input had a blank line between records."""
    assert parse_fasta(">a\nAC\n\nGT\n>b\nAC\n") == {"a": "ACGT", "b": "AC"}
    exc = _refusal(lambda: parse_fasta(">\nACGT\n"))
    assert str(exc) == "A FASTA record has an empty name (a bare '>')."
    exc = _refusal(lambda: parse_fasta("ACGT\n>a\nAC\n"))
    assert str(exc) == (
        "The alignment does not start with a '>' header line; this does not look "
        "like FASTA."
    )


def test_a_newick_that_names_a_tip_twice_is_refused_not_renamed():
    """CHANGELOG 0.5.1: cogent3 renamed a repeated tip `a.2`, and the distance
    described a taxon not in the data."""
    assert set(parse_newick("(a,b,c,d);").get_tip_names()) == {"a", "b", "c", "d"}
    exc = _refusal(lambda: parse_newick("(a,a,b,c);"), TreeInputError)
    assert str(exc) == (
        "newick names the same tip more than once: ['a']. A tree cannot hold one "
        "taxon at two places; the parser would otherwise rename the repeat (e.g. "
        "'a' -> 'a.2') and the result would describe a taxon that is not in your "
        "data."
    )


def test_underscore_and_space_labels_are_two_tips_in_the_repeat_check():
    """LESSONS 2026-12-13 (cfe4228): the repeat check parsed with cogent3's
    default `underscore_unmunge=True`, so `a_b` and `'a b'` read as one tip."""
    tree = parse_newick("(a_b,'a b',c,d);")
    assert sorted(tree.get_tip_names()) == ["a b", "a_b", "c", "d"]
    exc = _refusal(lambda: parse_newick("(a_b,a_b,c,d);"), TreeInputError)
    assert str(exc).startswith("newick names the same tip more than once: ['a_b'].")


def test_a_newick_that_ends_in_a_colon_is_a_refusal_not_a_type_error():
    """LESSONS 2026-12-14 (66bd2fb): cogent3 raises a bare TypeError for text
    ending in ':', which reached the caller as a masked crash."""
    assert parse_newick("(a,b,c,d:0.1);").get_tip_names() == ["a", "b", "c", "d"]
    exc = _refusal(lambda: parse_newick("(a,b,c,d):", "newick_a"), TreeInputError)
    assert str(exc) == (
        "newick_a is not valid Newick: it ends with ':', which must be followed "
        "by a branch length (e.g. 'a:0.1')."
    )


# ---------------------------------------------------------------------------
# Counts, seeds and arguments checked before the engine.


@pytest.mark.parametrize("bad", ["7", None, 7.0, True, [7]])
def test_count_arguments_are_type_checked_before_their_range(bad):
    """LESSONS 2026-12-08 (#55): the range check ran first, so a string or None
    leaked TypeError, a float reached piqtree and True was a length of 1."""
    engine.validate_seed(np.int64(7))
    boot.validate_replicates(np.int32(20))
    with pytest.raises(ValueError) as seed:
        engine.validate_seed(bad)
    assert str(seed.value) == (
        "seed must be an integer between 0 and 2147483647 (IQ-TREE takes a "
        f"32-bit signed seed), got {bad!r}."
    )
    with pytest.raises(ValueError) as reps:
        boot.validate_replicates(bad)
    assert str(reps.value).startswith(
        f"replicates must be between 20 and 1000, got {bad!r}."
    )
    with pytest.raises(ValueError) as length:
        server.simulate_alignment(SMALL_TREE, length=bad)
    assert (
        str(length.value)
        == f"length must be an integer between 1 and 100000, got {bad!r}."
    )


def test_infer_tree_refuses_a_bad_seed_before_the_ml_search(monkeypatch):
    """CHANGELOG 0.5.1: the bootstrap was the first to read `seed` and
    `replicates`, so a bad one was refused after the costliest step had run."""
    spy = Spy()
    monkeypatch.setattr(server, "build_ml_tree", spy)
    fasta = _fasta(ACGT_ROWS)
    with pytest.raises(ValueError) as seed:
        server.infer_tree(fasta=fasta, model="JC", seed=-1)
    assert str(seed.value) == (
        "seed must be an integer between 0 and 2147483647 (IQ-TREE takes a "
        "32-bit signed seed), got -1."
    )
    with pytest.raises(ValueError) as reps:
        server.infer_tree(fasta=fasta, model="JC", replicates=19)
    assert str(reps.value).startswith("replicates must be between 20 and 1000, got 19.")
    assert spy.calls == []
    with pytest.raises(Spy.Stop):
        server.infer_tree(fasta=fasta, model="JC", seed=5, replicates=20)
    assert spy.calls[0][1] == {"seed": 5, "moltype": "dna"}


def test_top_n_is_checked_before_model_finder_runs(monkeypatch):
    """LESSONS 2026-12-14 (a7487a0): top_n was first read after ModelFinder had
    fitted every model, where a string was a bare TypeError."""
    spy = Spy()
    monkeypatch.setattr(server, "select_model", spy)
    fasta = _fasta(ACGT_ROWS)
    with pytest.raises(ValueError) as exc:
        server.select_substitution_model(fasta=fasta, top_n="5")
    assert str(exc.value) == (
        "top_n must be an integer (how many ranked models to return), got '5'."
    )
    assert spy.calls == []
    with pytest.raises(Spy.Stop):
        server.select_substitution_model(fasta=fasta, top_n=3)
    assert spy.calls[0][1]["top_n"] == 3


def test_a_nan_model_parameter_is_refused_before_the_engine():
    """LESSONS 2026-12-14 (6ddd512): piqtree's parser reads `{nan}` with float
    and IQ-TREE aborted the whole server process on it."""
    assert inference.model_moltype("GTR+G{0.5}") == "dna"
    with pytest.raises(ValueError) as exc:
        inference.model_moltype("GTR+G{nan}")
    assert str(exc.value) == (
        "Model 'GTR+G{nan}' has a parameter 'nan' that is not a finite number. "
        "Fixed rates, frequencies and shape parameters must be finite, e.g. "
        "'GTR+G{0.5}'."
    )
    with pytest.raises(ValueError):
        inference.require_model_for("HKY{inf}", "dna")


def test_compare_trees_caps_shared_taxa_at_its_published_limit():
    """LESSONS 2026-12-14 (6ddd512): compare_trees had no cap on input whose
    cost grows with the square of the shared taxa."""

    def star(n: int) -> str:
        return "(" + ",".join(f"t{i}" for i in range(n)) + ");"

    assert server.compare_trees(star(1000), star(1000))["shared_taxa"] == 1000
    with pytest.raises(ValueError) as exc:
        server.compare_trees(star(1001), star(1001))
    assert str(exc.value) == (
        "The trees share 1001 taxa; compare_trees caps at 1000, because the "
        "clades it builds and lists grow with the square of that number. Prune "
        "both trees to the taxa that matter first."
    )


# ---------------------------------------------------------------------------
# simulate_alignment.


@pytest.mark.parametrize(
    ("bad", "shown"), [("-1", "[-1.0]"), ("nan", "[nan]"), ("inf", "[inf]")]
)
def test_simulate_refuses_branch_lengths_iqtree_cannot_simulate(bad, shown):
    """LESSONS 2026-12-14 (5feccd5): a negative or NaN length was simulated as
    0 while `true_newick` reported it, and `inf` was a masked IqTreeError. The
    positive control runs the real engine."""
    ok = server.simulate_alignment(SMALL_TREE, length=20, seed=3)
    assert ok["alignment"]["n_taxa"] == 4 and ok["alignment"]["n_sites"] == 20
    with pytest.raises(ValueError) as exc:
        server.simulate_alignment(f"((a:0.1,b:{bad}):0.1,c:0.1,d:0.1);", length=20)
    assert str(exc.value) == (
        f"1 branch length(s) are not finite and non-negative ({shown}). IQ-TREE "
        "simulates a negative or NaN length as 0 and cannot read an infinite one, "
        "so the tree returned as the true tree would not be the tree simulated."
    )


def test_long_branches_are_refused_without_piqtree_exposing_its_exceptions(
    monkeypatch,
):
    """LESSONS 2026-12-14 (7163dea): the catch named `pt.exceptions.IqTreeError`,
    an attribute present only if some submodule imported it. Real engine."""
    import piqtree

    monkeypatch.delattr(piqtree, "exceptions", raising=False)
    ok = server.simulate_alignment("((a:9,b:9):9,c:9,d:9);", length=10)
    assert ok["alignment"]["n_taxa"] == 4
    with pytest.raises(ValueError) as exc:
        server.simulate_alignment("((a:20,b:20):20,c:20,d:20);", length=10)
    text = str(exc.value)
    assert text.startswith(
        "IQ-TREE will not simulate along this tree: Extremely long mean branch length"
    )
    assert text.endswith(
        ". It refuses a mean branch length of 10 substitutions per site or more; "
        "lengths in generations or years must be rescaled first."
    )


def test_simulate_summarises_a_protein_model_as_protein():
    """CHANGELOG 0.5.1: the molecule type was hard-wired to DNA, so an LG
    simulation was summarised in the DNA alphabet. Real engine."""
    dna = server.simulate_alignment(SMALL_TREE, model="JC", length=30)
    protein = server.simulate_alignment(SMALL_TREE, model="LG", length=30)
    assert dna["alignment"]["moltype"] == "dna"
    assert protein["alignment"]["moltype"] == "protein"
    seqs = parse_fasta(protein["fasta"])
    assert protein["alignment"]["n_parsimony_informative"] == parsimony_informative(
        seqs, "protein"
    )


def test_simulate_enforces_the_taxon_range_infer_tree_accepts():
    """CHANGELOG 0.5.1: simulate_alignment took trees infer_tree then refused."""
    assert server.simulate_alignment(SMALL_TREE, length=5)["alignment"]["n_taxa"] == 4
    with pytest.raises(ValueError) as exc:
        server.simulate_alignment("(a:0.1,b:0.1,c:0.1);", length=5)
    assert str(exc.value) == (
        "The tree has 3 tips; simulate_alignment takes 4-200, the same range "
        "infer_tree accepts, so that its output can be fed straight back in."
    )


# ---------------------------------------------------------------------------
# Model selection.


def test_each_model_is_ranked_once_and_disagreeing_twins_are_refused():
    """LESSONS 2026-09-25: piqtree re-adds the best models under Model-object
    keys, and the winner was ranked as its own runner-up."""

    class ModelKey:
        def __str__(self) -> str:
            return "TPM2u"

    tpm2u = Stat(lnL=-100.0, nfp=7)
    stats = {"TPM2u": tpm2u, "JC": Stat(lnL=-105.0, nfp=5), ModelKey(): tpm2u}
    ranked = inference.rank_models(stats, 100)
    assert [m.name for m in ranked] == ["TPM2u", "JC"]
    assert [m.delta for m in ranked] == [0.0, 6.0]

    clash = Stat(lnL=-99.0, nfp=7)
    with pytest.raises(RuntimeError) as exc:
        inference.rank_models({"TPM2u": tpm2u, ModelKey(): clash}, 100)
    assert str(exc.value) == (
        f"model_finder reported 'TPM2u' twice with different statistics: "
        f"{tpm2u!r} and {clash!r}."
    )


def test_model_statistics_are_read_where_piqtrees_name_parser_fails():
    """LESSONS 2026-10-18: model_finder failed outright when a winner was bare
    `K3Pu`, a name piqtree's parser does not know. Real engine, on the agent
    benchmark's q23 alignment, where K3Pu+F wins."""
    import json
    from pathlib import Path

    import piqtree
    from piqtree.model import make_model

    key = Path(__file__).parent.parent / "benchmarks" / "agent_qa" / "questions.json"
    questions = json.loads(key.read_text(encoding="utf-8"))["questions"]
    (q23,) = [q for q in questions if q["id"] == "q23"]
    aln = to_cogent3(parse_fasta(q23["files"]["alignment.fasta"]), "dna")
    with pytest.raises(ValueError, match=r"^Unknown substitution model: 'K3Pu'\Z"):
        piqtree.model_finder(aln, rand_seed=1)
    stats = inference.model_finder_stats(aln, 1)
    winners = {
        c: inference.rank_models(stats, len(aln), c)[0].name for c in inference.CRITERIA
    }
    # The name piqtree's own call failed on is among the winners we rank.
    assert "K3Pu+F" in winners.values(), winners
    assert len(inference.rank_models(stats, len(aln))) == len(stats) > 1
    with pytest.raises(ValueError, match=r"^Unknown substitution model: 'K3Pu'\Z"):
        make_model("K3Pu+F")


def test_bare_f81_beating_jc_is_flagged_in_the_default_ranking(monkeypatch):
    """19b850e: without `models=`, bare F81 (scored as JC) was named the winner
    over JC at delta 0 with no advisory."""
    stats = {
        "JC": Stat(lnL=-100.000001, nfp=5),
        "F81": Stat(lnL=-100.0, nfp=5),
        "GTR+G4": Stat(lnL=-99.5, nfp=14),
    }
    monkeypatch.setattr(inference, "model_finder_stats", lambda aln, seed: stats)
    out = inference.select_model(_four("ACGTACGT"), top_n=5)
    assert out["best_model"] == "F81"
    assert out["indistinguishable_from_best"] == ["JC"]
    assert out["model_warnings"] == [
        {
            "code": "same_model_two_names",
            "message": (
                "'JC' and 'F81' have the same log-likelihood and parameter count: "
                "they are one model here. ModelFinder scores a bare 'F81', 'HKY', "
                "'TN' or 'GTR' with equal base frequencies (F81 = JC, HKY = K2P, "
                "TN = TNe, GTR = SYM); the textbook F81 and HKY85 are 'F81+F' and "
                "'HKY+F'."
            ),
            "models": ["JC", "F81"],
        }
    ]


def test_two_entries_without_statistics_are_refused_not_called_one_model():
    """LESSONS 2026-12-08 (#95) and 2026-12-14 (3fe9632): two stat-less
    entries were reported as one model; such an entry is now refused."""
    stats = {"A": Stat(), "B": Stat(), "JC": Stat(lnL=-1.0, nfp=5)}
    real = {"JC": Stat(lnL=-1.0, nfp=5), "F81": Stat(lnL=-1.0, nfp=5)}
    _, _, warns = inference.restrict_models(real, ["JC", "F81"])
    assert [w["models"] for w in warns] == [["JC", "F81"]]
    with pytest.raises(RuntimeError) as exc:
        inference.restrict_models(stats, ["A", "B"])
    assert str(exc.value) == (
        f"model_finder's statistics for 'A' have no lnL or nfp ({Stat()!r}), so "
        "the model cannot be scored. Leaving it out would rank the other models "
        "as if it had lost; the engine's output format has changed."
    )


def test_a_model_or_tree_without_its_statistic_is_refused_not_skipped():
    """LESSONS 2026-12-14 (3fe9632): an entry with no `nfp` vanished from the
    ranking, and a tree with no lnL was reported as `log_likelihood: null`."""
    assert (
        inference.tree_log_likelihood(types.SimpleNamespace(params={"lnL": -3})) == -3.0
    )
    no_nfp = Stat(lnL=-10.0)
    with pytest.raises(RuntimeError) as exc:
        inference.rank_models({"JC": no_nfp}, 100)
    assert str(exc.value) == (
        f"model_finder's statistics for 'JC' have no nfp ({no_nfp!r}), so the "
        "model cannot be scored. Leaving it out would rank the other models as "
        "if it had lost; the engine's output format has changed."
    )
    with pytest.raises(RuntimeError) as tree:
        inference.tree_log_likelihood(types.SimpleNamespace(params={}))
    assert str(tree.value) == (
        "IQ-TREE returned a tree with no log-likelihood (params: {}); the "
        "engine's output format has changed."
    )


class _Recorder:
    """piqtree as `build_ml_tree` sees it, recording the call."""

    def __init__(self) -> None:
        self.kwargs: list[dict] = []

    def build_tree(self, aln, model, **kwargs):
        self.kwargs.append({"moltype": aln.moltype.label, "model": model, **kwargs})
        return "tree"


def test_the_declared_sequence_type_reaches_iqtree_for_the_ml_tree(monkeypatch):
    """LESSONS 2026-12-12 (1e16317): piqtree hands IQ-TREE names and strings
    only, so a protein alignment of A/C/G/T was read as DNA."""
    rec = _Recorder()
    monkeypatch.setattr(inference, "piqtree", lambda: rec)
    assert inference.build_ml_tree(ACGT_ROWS, "JC", seed=4, moltype="dna") == "tree"
    inference.build_ml_tree(ACGT_ROWS, "LG", seed=4, moltype="protein")
    assert rec.kwargs == [
        {"moltype": "dna", "model": "JC", "rand_seed": 4, "other_options": "-st DNA"},
        {
            "moltype": "protein",
            "model": "LG",
            "rand_seed": 4,
            "other_options": "-st AA",
        },
    ]


# ---------------------------------------------------------------------------
# Support.


def test_ufboot_support_is_read_from_whichever_root_edge_is_labelled():
    """LESSONS 2026-10-25: UFBoot is cogent3's `.support`, and at a root
    bifurcation two edges share a split while the writer labels only one."""
    from cogent3 import make_tree

    tips = set("abcde")
    tree = make_tree("((a,b)95,(c,(d,e)80));")
    assert support_by_split(tree, tips, 1000) == {
        frozenset("cde"): 0.95,
        frozenset("de"): 0.80,
    }
    clash = make_tree("((a,b)95,(c,(d,e)80)70);")
    with pytest.raises(RuntimeError) as exc:
        support_by_split(clash, tips, 1000)
    assert str(exc.value) == (
        "two edges of clade c|d|e carry different UFBoot support ([70.0, 95.0]); "
        "the tree is not a consistent annotation."
    )


def test_tied_conflicting_clades_are_ordered_by_name_not_first_sighting(monkeypatch):
    """LESSONS 2026-11-08 (9119687): conflicting clades were sorted by support
    alone, so ties kept their hash-seed sighting order. Here d|e is met first
    and ties b|c; the engine is a script of replicate trees."""
    from cogent3 import make_tree

    first = make_tree("(((d,e),f),a,b,c);")  # d|e only
    both = make_tree("((a,f),(b,c),(d,e));")
    last = make_tree("(((b,c),a),d,e,f);")  # b|c only
    script = iter([first] + [both] * 18 + [last])

    class Engine:
        def build_tree(self, aln, model, rand_seed, **options):
            assert options in ({}, {"other_options": "-st DNA"})
            return next(script)

    monkeypatch.setattr(boot, "piqtree", lambda: Engine())
    seqs = {t: "ACGTACGTAC" for t in "abcdef"}
    ml = make_tree("((a,b),(c,d),(e,f));")
    result = boot.bootstrap_support(seqs, ml, "JC", replicates=20, seed=1)
    assert [(c.as_dict()["clade"], c.support) for c in result.conflicting_clades] == [
        ("b|c", 0.95),
        ("d|e", 0.95),
        ("b|c|d|e", 0.9),
    ]
    assert [c.as_dict()["clade"] for c in result.clades] == ["c|d", "c|d|e|f", "e|f"]


def test_the_drift_claim_is_keyed_by_support_method():
    """LESSONS 2026-11-04 and 2026-11-06: UFBoot2 was reported with the
    nonparametric bootstrap's 0.05 bound, then with a one-host 0.15."""
    np_claim = engine.reproducibility("bootstrap")
    uf_claim = engine.reproducibility("ufboot")
    assert np_claim["max_support_drift_across_processes"] == 0.05
    assert np_claim["bootstrap_resampling_exact"] is True
    assert uf_claim["max_support_drift_across_processes"] is None
    assert uf_claim["max_support_drift_within_process"] is None
    assert uf_claim["bootstrap_resampling_exact"] is False
    assert uf_claim["deterministic_across_processes"] is False
    with pytest.raises(ValueError) as exc:
        engine.reproducibility("jackknife")
    assert str(exc.value) == "no measured support drift for support_method 'jackknife'"


# ---------------------------------------------------------------------------
# Alignment statistics and advisories.


def test_a_signal_free_alignment_gets_a_diagnosis_not_an_engine_error():
    """CHANGELOG 0.5.0: a signal-free alignment failed inside piqtree with
    "likelihood not found"; it is refused first, with the reason."""
    require_phylogenetic_signal(
        {"a": "AACC", "b": "AACC", "c": "CCAA", "d": "CCAA"}, "dna"
    )
    same = {k: "ACGTACGT" for k in "abcd"}
    exc = _refusal(lambda: require_phylogenetic_signal(same, "dna"))
    assert str(exc) == (
        "This alignment carries no phylogenetic signal. All 4 sequences are "
        "identical. Every topology fits it equally well, so there is no tree to "
        "infer — this is a property of the data, not a transient failure, and "
        "retrying will not change it. Supply an alignment with variation shared "
        "across taxa."
    )


def test_protein_informative_sites_are_counted_in_the_protein_alphabet():
    """CHANGELOG 0.5.0: `parsimony_informative` counted from a hardcoded ACGTU,
    so every protein alignment had zero informative sites."""
    protein = {"a": "MKW", "b": "MKW", "c": "KMW", "d": "KMW"}
    assert parsimony_informative(protein, "protein") == 2
    assert parsimony_informative({"a": "AC", "b": "AC", "c": "CA", "d": "CA"}) == 2
    assert parsimony_informative(protein, "dna") == 0


def test_a_branch_at_the_optimisers_ceiling_is_flagged():
    """CHANGELOG 0.5.0: lengths of 9.9999989 came back with no warning."""
    assert saturated_branch_lengths("((a:9.89,b:0.1):0.2,c:0.1,d:0.1);") is None
    assert saturated_branch_lengths("((a:9.9999989,b:0.1):0.2,c:0.1,d:0.1);") == {
        "code": "saturated_branch_lengths",
        "message": (
            "1 branch length(s) reached the optimiser's ceiling of 10.0 "
            "substitutions per site (largest 10.0000). Those branches were not "
            "estimated, they were stopped there: the sequences are so divergent "
            "along them that the likelihood no longer distinguishes longer from "
            "longer still. Read them as 'at least 10.0', not as a measurement, "
            "and treat any distance computed from this tree as a lower bound."
        ),
        "n_saturated": 1,
        "max_branch_length": 9.9999989,
    }


def test_thin_information_is_quiet_when_every_clade_cleared_the_line():
    """diagnostics.thin_information: an early version fired on a tree whose
    every clade sat at 1.00, because the per-taxon proxy was below its line."""
    stats = summarise({"a": "AACC", "b": "AACC", "c": "CCAA", "d": "CCAA"})
    strong = _summarise(
        [CladeSupport(["c", "d"], 1.0, True)], [], 100, 1, "m", 0.7, 0.95
    )
    weak = _summarise([CladeSupport(["c", "d"], 0.5, True)], [], 100, 1, "m", 0.7, 0.95)
    assert thin_information(stats, strong) is None
    assert thin_information(stats, weak) == {
        "code": "thin_information",
        "message": (
            "4 parsimony-informative sites across 4 taxa (1.0 per taxon). "
            "Alignment LENGTH is 4, but length is not evidence — only variable "
            "sites shared by at least two taxa carry topological signal. At least "
            "one clade is unsupported, and this is the likely reason: too little "
            "signal, rather than biological conflict."
        ),
        "n_parsimony_informative": 4,
        "n_sites": 4,
    }


def test_ready_for_infer_tree_is_infer_trees_own_checks():
    """LESSONS 2026-09-22: `ready_for_infer_tree` was a taxon count, True for
    output infer_tree refused. Real MAFFT."""
    varied = {
        "a": "ACGTACGTACGTAAAACCCC",
        "b": "ACGTACGTACGTAAAACCCC",
        "c": "ACGTACGTACGTCCCCAAAA",
        "d": "ACGTACGTACGTCCCCAAAA",
    }
    ok = server.align_sequences(fasta=_fasta(varied))
    assert ok["ready_for_infer_tree"] is True
    assert [w["code"] for w in ok["warnings"]] == [
        "thin_information",
        "duplicate_sequences",
    ]
    same = {k: "ACGTACGTAC" for k in "abcd"}
    out = server.align_sequences(fasta=_fasta(same))
    assert out["ready_for_infer_tree"] is False
    refusal = _refusal(lambda: require_phylogenetic_signal(same))
    assert {"code": "infer_tree_would_refuse", "message": str(refusal)} in out[
        "warnings"
    ]


# ---------------------------------------------------------------------------
# compare_trees and map_positions.


def test_trees_on_different_taxa_are_compared_on_the_shared_subset():
    """LESSONS 2026-11-06: no test gave compare_trees two trees on different
    taxa; each tree's extra taxon here adds a wrong split if not pruned."""
    same = server.compare_trees("((a,b),(c,d),e);", "((a,b),(c,d),e);")
    assert same["robinson_foulds"] == 0 and same["warnings"] == []
    out = server.compare_trees("((a,b),(c,d),(e,x));", "((a,b),(c,e),(d,y));")
    assert out == {
        "robinson_foulds": 2,
        "normalised_robinson_foulds": 0.5,
        "identical_topology": False,
        "n_shared_clades": 1,
        "only_in_a": ["c|d"],
        "only_in_b": ["c|e"],
        "shared_taxa": 5,
        "warnings": [
            {
                "code": "taxon_sets_differ",
                "message": (
                    "The two trees do not have the same taxa, so the distance is "
                    "computed on the shared subset only and is not comparable to "
                    "an RF distance between trees on the full taxon set."
                ),
                "only_in_a": ["x"],
                "only_in_b": ["y"],
            }
        ],
    }


def test_an_unknown_name_is_refused_alike_on_both_query_paths():
    """LESSONS 2026-11-06: the column path's copy of the unknown-name refusal
    lost the ` ...` that says more than 20 names exist."""
    names = [f"n{i:02d}" for i in range(21)][::-1]
    aligned = dict.fromkeys(names, "AC")
    assert map_column(aligned, "n03", 2, None)["column"] == 2
    expected = f"No sequence named 'zz'. Names: {sorted(names)[:20]} ..."
    by_position = _refusal(lambda: map_column(aligned, "zz", 1, None))
    by_column = _refusal(lambda: map_column(aligned, "zz", None, 1))
    assert str(by_position) == str(by_column) == expected
    twenty = dict.fromkeys(names[1:], "AC")
    assert str(_refusal(lambda: map_column(twenty, "zz", None, 1))) == (
        f"No sequence named 'zz'. Names: {sorted(names[1:])}"
    )


# ---------------------------------------------------------------------------
# Paths.


def test_an_unknown_home_or_a_nul_byte_is_refused_by_name(tmp_path, monkeypatch):
    """95bccfe: `~nosuchuser` raised RuntimeError and a NUL byte CPython's
    ValueError, neither naming the argument."""
    monkeypatch.delenv(roots.ENV, raising=False)
    good = tmp_path / "a.fa"
    good.write_text(">a\nAC\n", encoding="utf-8")
    assert read_path(str(good), "fasta_path") == ">a\nAC\n"
    user = "~phylokit_no_such_user_x"
    exc = _refusal(lambda: read_path(f"{user}/a.fa", "fasta_path"), InputFileError)
    assert str(exc) == (
        f"fasta_path: cannot expand {user!r} in '{user}/a.fa': that home directory "
        "cannot be determined on the server's host. Give an absolute path, or one "
        f"relative to the server's working directory, {os.getcwd()}."
    )
    nul = _refusal(lambda: read_path(f"{good}\x00", "fasta_path"), InputFileError)
    assert str(nul) == (
        "fasta_path contains a NUL byte, which no file name can; give the path of a file."
    )


def test_configured_roots_refuse_every_route_outside(tmp_path, monkeypatch):
    """LESSONS 2026-11-13 (dc35eee): path arguments shipped with no bound; `..`
    and a symlinked name reached anywhere the server's user could."""
    monkeypatch.delenv(roots.ENV, raising=False)
    inside_dir, outside_dir = tmp_path / "in", tmp_path / "out"
    inside_dir.mkdir()
    outside_dir.mkdir()
    (inside_dir / "ok.fa").write_text(">a\nAC\n", encoding="utf-8")
    secret = outside_dir / "secret.fa"
    secret.write_text(">s\nGG\n", encoding="utf-8")
    (inside_dir / "link.fa").symlink_to(secret)
    roots.set_roots([str(inside_dir)])
    try:
        assert read_path(str(inside_dir / "ok.fa"), "fasta_path") == ">a\nAC\n"
        real_roots = [os.path.realpath(inside_dir)]
        for route in (inside_dir / ".." / "out" / "secret.fa", inside_dir / "link.fa"):
            exc = _refusal(
                lambda r=route: read_path(str(r), "fasta_path"), InputFileError
            )
            assert type(exc) is PathOutsideRootsError
            assert str(exc) == (
                f"fasta_path: {route} resolves to {os.path.realpath(secret)}, which "
                f"is outside the configured roots {real_roots}. This server only "
                f"opens files under those directories ({roots.ENV} / --root)."
            )
    finally:
        roots.set_roots(None)


def test_a_new_file_is_not_executable_and_is_never_overwritten(tmp_path, monkeypatch):
    """LESSONS 2026-12-09: no test read the new file's mode; dropping 0o666
    made the written alignment executable. The mode is set on the roots path,
    `_write_new_file_inside`, so the roots are configured here."""
    monkeypatch.delenv(roots.ENV, raising=False)
    target = tmp_path / "out.fa"
    old = os.umask(0o022)
    roots.set_roots([str(tmp_path)])
    try:
        assert write_new_file(str(target), ">a\nAC\n", "out_path") == str(
            target.resolve()
        )
    finally:
        os.umask(old)
        roots.set_roots(None)
    assert target.read_text(encoding="utf-8") == ">a\nAC\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    exc = _refusal(lambda: write_new_file(str(target), "x", "out_path"), InputFileError)
    assert str(exc) == (
        f"out_path: {target} already exists; give a new path (it is never overwritten)."
    )
    assert target.read_text(encoding="utf-8") == ">a\nAC\n"


def test_fd_path_refusal_carries_procs_own_error(tmp_path, monkeypatch):
    """LESSONS 2026-12-14 (5badfb9): /proc's OSError was swallowed, and the
    refusal blamed the platform on a Linux host with /proc unmounted."""
    import fcntl

    f = tmp_path / "x"
    f.write_text("", encoding="utf-8")
    fd = os.open(f, os.O_RDONLY)
    try:
        assert roots.fd_path(fd) == os.path.realpath(f)
        gone = FileNotFoundError(2, "No such file or directory")

        def no_proc(path):
            raise gone

        monkeypatch.setattr(os, "readlink", no_proc)
        monkeypatch.delattr(fcntl, "F_GETPATH", raising=False)
        with pytest.raises(roots.CannotLocateDescriptorError) as exc:
            roots.fd_path(fd)
    finally:
        os.close(fd)
    assert exc.value.__cause__ is gone
    assert str(exc.value) == (
        f"cannot tell where open file descriptor {fd} lives: reading "
        f"/proc/self/fd/{fd} failed ([Errno 2] No such file or directory) and this "
        "platform has no fcntl F_GETPATH, so the configured roots cannot be "
        "enforced on it. Run without PHYLOKIT_ROOTS / --root, or on Linux with "
        "/proc mounted, or on macOS."
    )


# ---------------------------------------------------------------------------
# The server around the tools.


def probe_lock(x: int = 1) -> dict:
    return {"locked": server._ENGINE_LOCK.locked(), "x": x}


def probe_refusal(kind: str = "value") -> dict:
    if kind == "value":
        raise ValueError("why, in full")
    raise RuntimeError("a bug")


def test_tool_calls_run_under_the_process_lock():
    """LESSONS 2026-10-18: sync tools ran concurrently in worker threads, and
    piqtree's chdir/fd swap interleaved into a deleted cwd."""
    assert probe_lock(2) == {"locked": False, "x": 2}
    assert server._surfaces_refusals(probe_lock)(x=2) == {"locked": True, "x": 2}
    assert server._ENGINE_LOCK.locked() is False


def test_a_refusal_reaches_the_client_whole_and_a_crash_stays_one():
    """CHANGELOG 0.5.0: under mcp >= 2.1 only a ToolError's text reaches the
    model, so every deliberate ValueError is re-raised as one at registration."""
    wrapped = server._surfaces_refusals(probe_refusal)
    with pytest.raises(ToolError) as exc:
        wrapped(kind="value")
    assert str(exc.value) == "why, in full"
    with pytest.raises(RuntimeError, match=r"^a bug\Z"):
        wrapped(kind="runtime")

    mcp = server.build_server()
    ok = asyncio.run(
        mcp.call_tool(
            "compare_trees", {"newick_a": "(a,b,c,d);", "newick_b": "(a,b,c,d);"}
        )
    )
    assert ok.structured_content["robinson_foulds"] == 0
    with pytest.raises(ToolError) as refused:
        asyncio.run(
            mcp.call_tool(
                "compare_trees", {"newick_a": "(a,b,c);", "newick_b": "(a,b,c);"}
            )
        )
    assert str(refused.value) == (
        "Error executing tool compare_trees: Only 3 shared taxa; at least 4 are needed for an unrooted tree to have "
        "any internal edge to compare."
    )


def test_server_info_and_capabilities_report_real_values():
    """CHANGELOG 0.5.1: serverInfo.version was "", and `capabilities` read the
    model table under a bare except that turned it into a silent 0."""
    assert __version__ == importlib.metadata.version("phylokit-mcp")
    assert server.build_server()._lowlevel_server.version == __version__
    caps = server.capabilities(include_models=True)
    assert caps["n_substitution_models"] == len(caps["substitution_models"]) > 0
    assert {"JC", "GTR", "LG"} <= set(caps["substitution_models"])


def test_a_call_without_a_request_runs_inline_and_beats_still_increase(monkeypatch):
    """LESSONS 2026-10-25 and 2026-12-10 (ae86331): a Context with no request
    raised out of the heartbeat; beats under 0.1 s apart repeated a value."""
    import anyio
    import anyio.to_thread

    here = threading.current_thread()
    assert server._with_heartbeat(threading.current_thread, Context(), "t") is here

    readings = [0.0, 1 / 16, 2 / 16, 3 / 16, 4 / 16]

    class Clock:
        def monotonic(self) -> float:
            return readings.pop(0)

    release, done = threading.Event(), threading.Event()

    def work() -> str:
        assert release.wait(30), "the fourth beat never came"
        done.set()
        return "tree"

    sent: list[float] = []

    class Session:
        async def report_progress(self, progress, total=None, message=None) -> None:
            sent.append(progress)
            if len(sent) == 4:
                release.set()
                assert done.wait(30)

    monkeypatch.setattr(server, "time", Clock())
    monkeypatch.setattr(server, "HEARTBEAT_S", 1e-4)
    ctx = Context(request_context=types.SimpleNamespace(session=Session()))
    out = anyio.run(
        anyio.to_thread.run_sync, lambda: server._with_heartbeat(work, ctx, "t")
    )
    assert out == "tree"
    assert sent[:4] == [1 / 16, 2 / 16, 3 / 16, 4 / 16]
    assert all(b > a for a, b in itertools.pairwise(sent))


# ===========================================================================
# Fixed on main while this audit was open. Each began here as a strict xfail
# and now guards the fix: exact refusals beside the legitimate path.


# A, C, G and T only, and no pair near-identical: `ACGT_ROWS` above has a and b
# one site apart, so a bootstrap replicate often fits them a branch of a few
# 1e-6, which IQ-TREE writes differently in its final tree and its candidate
# set; piqtree compares the two by exact float equality and intermittently
# raises "likelihood not found" (1 in 8 runs of this test, and #207's CI).
# Same rows as tests/test_bootstrap_sequence_type.py, which hit this first.
DIVERGENT_ACGT_ROWS = {
    "a": "GTTCCACGTGCAAGTCGAATCAATGTACCTAATGTAGGCGAAATAGTAGACCATTTTACA",
    "b": "ATTCTCCGTGCAAATCAAATCAATGTACGTAATGTAGTCGAAATAGTAGACCATTTTACA",
    "c": "TTTCCTCAAGCCGTTCAAAACCAGGTCCAGAACGTTGGCCAAACAGAAAACCATTTCACG",
    "d": "TTTCCTCATGCAGTTCAAAACCATCTCCATAACGTTGGCGTAACAGAAAACCATTACACG",
    "e": "AATCCTCATGAATATTAGACCCATGTCCGTAATGTAGTCGAAATAGGAAACTATTGTACG",
    "f": "AATCCTCATGCAAATCAGACCCATATCCGTCATGTAGTCGAAAGAGTAAACTATTGCACG",
}


def test_infer_tree_bootstraps_declared_protein_as_protein():
    """LESSONS 2026-12-12 (1e16317) fixed `build_ml_tree` and model selection
    and noted that `bootstrap.py`'s engine calls still omitted `-st`, so A/C/G/T
    rows declared protein failed in the bootstrap with "File not found LG"
    (fixed by #160). Real engine, both bootstraps."""
    rows = DIVERGENT_ACGT_ROWS
    tree = inference.build_ml_tree(rows, "LG", seed=1, moltype="protein")
    assert set(tree.get_tip_names()) == set(rows)
    for method, reps in [("bootstrap", 20), ("ufboot", 1000)]:
        out = server.infer_tree(
            fasta=_fasta(rows),
            model="LG",
            sequence_type="protein",
            support_method=method,
            replicates=reps,
        )
        assert out["alignment"]["moltype"] == "protein"
        assert out["support"]["replicates"] == reps
        assert set(parse_newick(out["newick"]).get_tip_names()) == set(rows)


@pytest.mark.parametrize(
    ("tree", "labels"),
    [
        ("(('a,b':0.1,e:0.1):0.1,c:0.1,d:0.1);", "['a,b']"),
        ("(('x 1':0.1,'x 2':0.1):0.1,c:0.1,d:0.1);", "['x 1', 'x 2']"),
    ],
    ids=["quoted-comma", "quoted-space"],
)
def test_simulate_refuses_a_tip_label_iqtree_would_split(tree, labels):
    """IQ-TREE read the quoted tip 'a,b' as two tips, so five sequences came
    back for a four-tip `true_newick`, and `'x 1'` was a masked IqTreeError
    (fixed on main). Real engine for the control."""
    control = server.simulate_alignment("((a_b:0.1,e:0.1):0.1,c:0.1,d:0.1);", length=20)
    seqs = parse_fasta(control["fasta"])
    assert sorted(seqs) == sorted(parse_newick(control["true_newick"]).get_tip_names())
    assert server._load(control["fasta"], "dna") == seqs
    with pytest.raises(ValueError) as exc:
        server.simulate_alignment(tree, length=20)
    assert str(exc.value) == (
        f"Tip label(s) {labels} cannot be passed to IQ-TREE: its tree reader stops "
        "at, or splits a label on, whitespace, control characters, non-ASCII "
        "characters and any of ( ) , : ; [ ]. Rename those tips; letters, digits "
        "and _ - . / | are kept as written."
    )


def test_map_positions_refuses_a_bool_and_takes_a_numpy_integer():
    """LESSONS 2026-12-08 (#55) class, "True was a length of 1": map_column
    checked isinstance(int), so True was position 1 and np.int64(2) was refused
    as out of 1-4 (fixed on main, #164)."""
    fasta = ">a\nAC-GT\n>b\nA-CGT\n"

    def call(**query):
        return server.map_positions(aligned=True, sequence="a", fasta=fasta, **query)

    for key in ("position", "column"):
        assert call(**{key: np.int64(2)}) == call(**{key: 2})
    assert call(position=2)["column"] == 2
    refused = _refusal(lambda: call(position=True))
    assert str(refused) == (
        "position must be 1-4: 'a' has 4 residues (gaps not counted); got True."
    )
    refused = _refusal(lambda: call(column=True))
    assert str(refused) == "column must be 1-5 (the alignment has 5 columns); got True."


def test_a_trees_path_file_reads_as_the_same_two_trees_given_inline(
    tmp_path, monkeypatch
):
    """LESSONS 2026-11-05 (`_two_trees`) class: the file was split on every ';',
    so a quoted label holding one was refused with a wrong tree count (fixed on
    main). The file form must equal the inline form."""
    monkeypatch.delenv(roots.ENV, raising=False)
    a, b = "('a;b',c,(d,e));", "(c,'a;b',(d,e));"
    inline = server.compare_trees(a, b)
    assert inline["shared_taxa"] == 4 and inline["robinson_foulds"] == 0
    path = tmp_path / "trees.nwk"
    path.write_text(f"{a}\n{b}\n", encoding="utf-8")
    assert server.compare_trees(trees_path=str(path)) == inline


@pytest.mark.parametrize(
    ("which", "what"), [("read_path", "a file"), ("write_new_file", "a new file")]
)
def test_a_lone_surrogate_path_is_refused_by_name(which, what, tmp_path, monkeypatch):
    """95bccfe class: inputs that fail inside the standard library before any
    errno (a NUL byte, an unknown ~user) are refused by name; a lone surrogate
    raised the codec's UnicodeEncodeError instead (fixed on main, #158)."""
    monkeypatch.delenv(roots.ENV, raising=False)
    fns = {
        "read_path": lambda p: read_path(p, "fasta_path"),
        "write_new_file": lambda p: write_new_file(p, "x", "fasta_path"),
    }
    good = tmp_path / "ok.fa"
    assert write_new_file(str(good), ">a\nAC\n", "out_path") == str(good.resolve())
    assert read_path(str(good), "fasta_path") == ">a\nAC\n"
    path = f"{tmp_path}/\ud800"
    exc = _refusal(lambda: fns[which](path), InputFileError)
    assert type(exc) is InputFileError
    assert str(exc) == (
        f"fasta_path contains '\\ud800' at character {path.index(chr(0xD800))}, "
        f"which cannot be a file name on the server's host; give the path of {what}."
    )
    assert sorted(x.name for x in tmp_path.iterdir()) == ["ok.fa"]


# ===========================================================================
# Open bugs: siblings of the fixes above, at inputs those fixes did not reach.
# Each is a strict xfail that pins today's failure with `raises=`.


def _iqtree_error():
    from piqtree.exceptions import IqTreeError

    return IqTreeError


class BugStillOpen(AssertionError):
    """Raised only by the assertion that states an open bug, so an xfail with
    `raises=BugStillOpen` cannot be satisfied by a positive control failing."""


def _still_open(condition: bool, why: str) -> None:
    if not condition:
        raise BugStillOpen(why)


@pytest.mark.xfail(
    strict=True,
    raises=_iqtree_error(),
    reason="a Newick node with one child reaches IQ-TREE, whose 'Redundant "
    "double-bracket' IqTreeError is re-raised as a masked crash",
)
def test_simulate_refuses_or_simulates_a_tree_with_a_one_child_node():
    """LESSONS 2026-12-14 (5feccd5) class: the tree is the caller's input, but
    IQ-TREE judges it first and only the long-branch refusal is translated.
    Real engine."""
    ok = server.simulate_alignment("(a:0.1,b:0.1,c:0.1,d:0.1);", length=10)
    assert sorted(parse_fasta(ok["fasta"])) == ["a", "b", "c", "d"]
    try:
        out = server.simulate_alignment("((a:0.1):0.05,b:0.1,c:0.1,d:0.1);", length=10)
    except ValueError:
        return  # a refusal is a correct answer
    assert sorted(parse_fasta(out["fasta"])) == ["a", "b", "c", "d"]


@pytest.mark.xfail(
    strict=True,
    raises=AlignmentError,
    reason="simulate_alignment keeps a '|' in a tip label, which infer_tree's "
    "name check refuses, so the output cannot be fed back in as documented",
)
def test_a_simulated_alignment_with_a_pipe_tip_can_be_fed_back_in():
    """CHANGELOG 0.5.1 and LESSONS 2026-09-22 (`ready_for_infer_tree`) class:
    simulate_alignment's output is to be "fed straight back in"; main now
    refuses labels IQ-TREE splits, but keeps `|`, which `validate` refuses.
    Real engine."""
    control = server.simulate_alignment("((a_b:0.1,e:0.1):0.1,c:0.1,d:0.1);", length=20)
    assert server._load(control["fasta"], "dna") == parse_fasta(control["fasta"])
    try:
        out = server.simulate_alignment("((a|b:0.1,e:0.1):0.1,c:0.1,d:0.1);", length=20)
    except ValueError:
        return  # refusing a tip name infer_tree cannot take is a correct answer
    seqs = parse_fasta(out["fasta"])
    assert sorted(seqs) == ["a|b", "c", "d", "e"]
    assert server._load(out["fasta"], "dna") == seqs


@pytest.mark.parametrize(
    "model", ["JC+G0", "JC+R0", "GTR{-1,1,1,1,1}", "GTR+F{-1,1,1,1}", "GTR+F{0,0,0,0}"]
)
@pytest.mark.xfail(
    strict=True,
    raises=_iqtree_error(),
    reason="a model piqtree parses but IQ-TREE rejects (zero rate categories, a "
    "negative rate or frequency) is an IqTreeError, a masked crash",
)
def test_a_model_iqtree_rejects_is_refused_as_the_callers_input(model):
    """LESSONS 2026-12-14 (6ddd512) class: piqtree's parser accepting a model is
    not IQ-TREE accepting it. NaN is now refused; these values are not. Real
    engine."""
    ok = server.simulate_alignment(
        SMALL_TREE, model="GTR+F{0.1,0.2,0.3,0.4}", length=10
    )
    assert ok["model"] == "GTR+F{0.1,0.2,0.3,0.4}"
    with pytest.raises(ValueError):
        server.simulate_alignment(SMALL_TREE, model=model, length=10)


@pytest.mark.xfail(
    strict=True,
    raises=BugStillOpen,
    reason="parsimony_informative counts T and U as two states, but cogent3 "
    "reads U as T, so a signal-free alignment passes the signal check and "
    "infer_tree crashes with 'likelihood not found'",
)
def test_t_and_u_are_one_state_in_the_signal_check():
    """CHANGELOG 0.5.0 and LESSONS 2026-09-22 class: the signal check keeps its
    own alphabet (`_INFORMATIVE_STATES`), and it drifted from cogent3's, which
    `_accepts` mirrors with `coerce_to` (U -> T). Only `parsimony_informative`
    gates `require_phylogenetic_signal`, so only it is asserted here."""
    base = "ACGTACGTAC"
    real = {"a": base + "TT", "b": base + "TT", "c": base + "CC", "d": base + "CC"}
    assert parsimony_informative(real, "dna") == 2
    assert require_phylogenetic_signal(real, "dna") is None
    mixed = {"a": base + "TT", "b": base + "TT", "c": base + "UU", "d": base + "UU"}
    cogent = to_cogent3(mixed, "dna")
    assert len({str(cogent.get_seq(n)) for n in mixed}) == 1  # one sequence to cogent3
    count = parsimony_informative(mixed, "dna")
    _still_open(count == 0, f"T/U rows counted {count} informative sites, not 0")
    exc = _refusal(lambda: require_phylogenetic_signal(mixed, "dna"))
    assert isinstance(exc, AlignmentError)
