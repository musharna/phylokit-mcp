"""Both bootstraps state the declared sequence type to IQ-TREE.

piqtree hands IQ-TREE the names and the sequence strings and nothing else, so
unless `-st` is passed IQ-TREE works the type out from the characters.
`build_ml_tree` has passed it since 2026-12-12; the two engine calls in
`bootstrap.py` did not. So on the same alignment the ML search ran on the
declared type and the bootstrap ran on IQ-TREE's guess:

- a protein alignment of A, C, G and T only (alanine, cysteine, glycine,
  threonine) was read as DNA by every replicate, and `infer_tree` with
  `model="LG"` failed with IQ-TREE's "File not found LG" -- after the full ML
  search for the nonparametric method;
- a DNA alignment dense in IUPAC ambiguity codes was read as protein, and a
  DNA model failed with "Caught an unknown exception!".

Both came back as piqtree's `IqTreeError`, which an MCP client receives as
`Error executing tool` with no reason. Real engine throughout: the guess is
IQ-TREE's, so only IQ-TREE can show it.
"""

from __future__ import annotations

import pytest
from cogent3 import make_tree

from phylokit_mcp import bootstrap
from phylokit_mcp.alignment import AlignmentError
from phylokit_mcp.bootstrap import bootstrap_support, ufboot_tree
from phylokit_mcp.inference import build_ml_tree, sequence_type_option
from phylokit_mcp.server import infer_tree
from phylokit_mcp.splits import canonical_splits

# Six taxa in three pairs, letters A, C, G and T only: protein or DNA as
# declared. Divergent enough that no pair is near-identical: on near-identical
# rows piqtree itself intermittently fails to parse IQ-TREE's output
# (`ParseIqTreeError`, about 1 search in 500-1000), which is not under test.
ACGT_ROWS = {
    "a": "GTTCCACGTGCAAGTCGAATCAATGTACCTAATGTAGGCGAAATAGTAGACCATTTTACA",
    "b": "ATTCTCCGTGCAAATCAAATCAATGTACGTAATGTAGTCGAAATAGTAGACCATTTTACA",
    "c": "TTTCCTCAAGCCGTTCAAAACCAGGTCCAGAACGTTGGCCAAACAGAAAACCATTTCACG",
    "d": "TTTCCTCATGCAGTTCAAAACCATCTCCATAACGTTGGCGTAACAGAAAACCATTACACG",
    "e": "AATCCTCATGAATATTAGACCCATGTCCGTAATGTAGTCGAAATAGGAAACTATTGTACG",
    "f": "AATCCTCATGCAAATCAGACCCATATCCGTCATGTAGTCGAAAGAGTAAACTATTGCACG",
}


def _ambiguous(rows: dict[str, str]) -> dict[str, str]:
    """Every other site of four rows replaced by an IUPAC ambiguity code.

    Valid DNA (the server's own validation accepts it), but dense enough in
    letters outside A/C/G/T that IQ-TREE's detection calls it protein.
    """
    codes = "RYKMSWBDHV"
    out = dict(rows)
    for name in ("c", "d", "e", "f"):
        row = list(out[name])
        for i in range(0, len(row), 2):
            row[i] = codes[i % len(codes)]
        out[name] = "".join(row)
    return out


IUPAC_ROWS = _ambiguous(ACGT_ROWS)

CASES = [
    pytest.param(ACGT_ROWS, "protein", "LG", id="acgt-declared-protein"),
    pytest.param(IUPAC_ROWS, "dna", "JC", id="iupac-declared-dna"),
]


def _fasta(rows: dict[str, str]) -> str:
    return "".join(f">{name}\n{row}\n" for name, row in rows.items())


@pytest.mark.parametrize(("rows", "moltype", "model"), CASES)
def test_the_nonparametric_bootstrap_runs_on_the_declared_type(rows, moltype, model):
    tree = build_ml_tree(rows, model, seed=1, moltype=moltype)
    result = bootstrap_support(rows, tree, model, replicates=20, moltype=moltype)
    assert result.replicates == 20
    assert {frozenset(c.taxa) for c in result.clades} == canonical_splits(
        tree, set(rows)
    )
    assert all(0.0 <= c.support <= 1.0 for c in result.clades)


@pytest.mark.parametrize(("rows", "moltype", "model"), CASES)
def test_ufboot_runs_on_the_declared_type(rows, moltype, model):
    tree, result = ufboot_tree(rows, model, moltype=moltype)
    assert set(tree.get_tip_names()) == set(rows)
    assert {frozenset(c.taxa) for c in result.clades} == canonical_splits(
        tree, set(rows)
    )
    assert result.n_ml_clades == 3


def test_the_unambiguous_rows_still_run_as_dna():
    """Positive control: rows IQ-TREE's guess and the declaration agree on."""
    tree = build_ml_tree(ACGT_ROWS, "JC", seed=1)
    assert bootstrap_support(ACGT_ROWS, tree, "JC", replicates=20).n_ml_clades == 3
    assert ufboot_tree(ACGT_ROWS, "JC")[1].n_ml_clades == 3


@pytest.mark.parametrize("method", ["bootstrap", "ufboot"])
def test_infer_tree_on_declared_protein_returns_support(method):
    """The tool a client calls: a refusal-free result, not a masked crash."""
    out = infer_tree(
        fasta=_fasta(ACGT_ROWS),
        model="LG",
        sequence_type="protein",
        support_method=method,
        replicates=20 if method == "bootstrap" else None,
    )
    assert out["alignment"]["moltype"] == "protein"
    assert out["support"]["n_clades"] == 3
    assert out["support"]["replicates"] == (20 if method == "bootstrap" else 1000)


class _Recorded:
    """Records every `build_tree` call and returns one scripted tree.

    Scripted, not the real engine: the tests above already drive IQ-TREE, and
    this one compares calls, which must not depend on piqtree's own
    intermittent `ParseIqTreeError` (see the note on `ACGT_ROWS`).
    """

    def __init__(self, newick: str) -> None:
        self.tree = make_tree(newick)
        self.calls: list[tuple[str, str, dict]] = []

    def build_tree(self, alignment, model, **kwargs):
        self.calls.append((alignment.moltype.label, model, kwargs))
        return self.tree


@pytest.mark.parametrize(
    ("moltype", "model", "st"),
    [("protein", "LG", "-st AA"), ("dna", "JC", "-st DNA")],
)
def test_every_engine_call_states_the_declared_type(monkeypatch, moltype, model, st):
    """Every replicate's search, and the UFBoot run, carry `-st`, whole.

    Compared as the whole call so a dropped option, a different seed or a
    stray extra argument all show. `sequence_type_option` is the same helper
    `build_ml_tree` uses, so the two searches cannot disagree on the type.
    """
    assert sequence_type_option(moltype) == st
    engine = _Recorded("((a,b)99,(c,d)98,(e,f)97);")
    monkeypatch.setattr(bootstrap, "piqtree", lambda: engine)

    bootstrap_support(
        ACGT_ROWS, engine.tree, model, replicates=20, seed=3, moltype=moltype
    )
    assert (
        engine.calls == [(moltype, model, {"rand_seed": 3, "other_options": st})] * 20
    )

    engine.calls.clear()
    ufboot_tree(ACGT_ROWS, model, replicates=1000, seed=3, moltype=moltype)
    assert engine.calls == [
        (
            moltype,
            model,
            {"rand_seed": 3, "bootstrap_replicates": 1000, "other_options": st},
        )
    ]


@pytest.mark.parametrize("call", ["bootstrap", "ufboot"])
def test_an_unknown_moltype_is_refused_by_name_before_the_engine(monkeypatch, call):
    """Stating the type must not turn the refusal into a bare KeyError.

    `sequence_type_option` has no refusal for an unknown type, so the
    alignment conversion, which has one, runs first. The positive control is
    the same call with the declared type spelled as the server spells it.
    """
    engine = _Recorded("((a,b)99,(c,d)98,(e,f)97);")
    monkeypatch.setattr(bootstrap, "piqtree", lambda: engine)

    def run(moltype):
        if call == "bootstrap":
            return bootstrap_support(
                ACGT_ROWS, engine.tree, "JC", replicates=20, moltype=moltype
            )
        return ufboot_tree(ACGT_ROWS, "JC", moltype=moltype)[1]

    with pytest.raises(AlignmentError) as exc:
        run("DNA")
    assert str(exc.value) == "Unknown sequence_type 'DNA'. Valid: ['dna', 'protein']."
    assert engine.calls == []
    assert run("dna").n_ml_clades == 3
