"""Cross-module properties: round trips, idempotence, ordering and conservation
laws that only hold if two or more modules agree with each other.

hypothesis is not a locked dev dependency (`tests/test_fuzz_properties.py`
skips without it), so these are table-driven: each table is chosen to sit on
the case the property is about, and every assertion is an exact value computed
by an oracle written here, not by the code under test. Each test also carries
a positive control, so a property cannot pass by refusing everything.

The modules each property spans are named in its docstring. Real IQ-TREE and
real MAFFT run where the property crosses into them (simulate -> infer ->
compare; align -> map); the engine is scripted only where a count has to be
known in advance (the bootstrap's replicate trees, ModelFinder's scores).

Tests marked `xfail(strict=True)` reproduce a bug found by this audit; each
reason names it in one line. Strict, so a fix turns them into failures that
say to drop the mark.
"""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
from cogent3 import make_tree

from phylokit_mcp import (
    alignment,
    bootstrap,
    diagnostics,
    inference,
    msa,
    positions,
    server,
    splits,
)
from phylokit_mcp.alignment import AlignmentError
from phylokit_mcp.newick import parse_newick

# --------------------------------------------------------------- helpers


def _fasta(seqs: dict[str, str]) -> str:
    """The FASTA text the server itself writes (simulate, align_sequences)."""
    return "".join(f">{nm}\n{s}\n" for nm, s in seqs.items())


def _splits(newick: str, tips) -> set[frozenset[str]]:
    return splits.canonical_splits(make_tree(newick), set(tips))


def _oracle_informative(seqs: dict[str, str], fold) -> int:
    """Parsimony-informative sites, written independently: a site counts when
    at least two states each occur in at least two rows, after `fold`."""
    names = list(seqs)
    n = 0
    for i in range(len(seqs[names[0]])):
        col = [fold(seqs[nm][i]) for nm in names]
        col = [c for c in col if c in "ACGT"]
        if sum(1 for s in set(col) if col.count(s) >= 2) >= 2:
            n += 1
    return n


# ----------------------------------------------- FASTA text <-> dict <-> stats

# (rows, the share of '-' and '?' among all characters)
ROUND_TRIP_ALIGNMENTS = [
    ({"a": "ACGT", "b": "ACGA", "c": "TCGA", "d": "TCGT"}, 0.0),
    ({"s1": "AC-GT?NN", "s2": "ACGGTTNA", "s3": "ac-gtt-a", "s4": "RYKMSWBD"}, 4 / 32),
    ({"x.1": "MKV-LA", "x-2": "MKVQLA", "x_3": "MRV-LS", "X4": "mrvqls"}, 2 / 24),
]


@pytest.mark.parametrize("seqs, gaps", ROUND_TRIP_ALIGNMENTS)
def test_server_fasta_text_parses_back_to_the_same_rows_and_the_same_stats(seqs, gaps):
    """server's FASTA writer -> alignment.parse_fasta is the identity, and the
    summary of the parsed rows is the summary of the originals (alignment,
    server). Idempotent: writing the parsed rows again gives the same text."""
    text = _fasta(seqs)
    parsed = alignment.parse_fasta(text)
    assert parsed == seqs
    assert list(parsed) == list(seqs)  # order is part of the round trip
    assert _fasta(parsed) == text
    assert alignment.summarise(parsed) == alignment.summarise(seqs)
    assert alignment.summarise(parsed).fraction_gaps == round(gaps, 4)
    # Positive control on the parser's refusals in the same breath: a repeated
    # name in the same text is refused, not merged.
    with pytest.raises(AlignmentError, match="Duplicate sequence name"):
        alignment.parse_fasta(text + text)


def test_summary_is_invariant_under_case_folding():
    """cogent3 folds case on the way in, so every count `summarise` reports
    must too (alignment.summarise / parsimony_informative / duplicate_groups
    against alignment.to_cogent3)."""
    upper = {
        "a": "ACGTAC-T",
        "b": "ACGTTC-T",
        "c": "TCGAACGT",
        "d": "TCGATCGA",
        "e": "ACGTAC-T",
    }
    lower = {k: v.lower() for k, v in upper.items()}
    # Every row in a different case pattern, so a and e are equal only once
    # case is folded.
    mixed = {
        "a": "ACGTAC-T",
        "b": "acgttc-t",
        "c": "TcGaAcGt",
        "d": "tCgAtCgA",
        "e": "acgtac-t",
    }
    expected = alignment.AlignmentStats(
        n_taxa=5,
        n_sites=8,
        moltype="dna",
        n_parsimony_informative=_oracle_informative(upper, str.upper),
        fraction_gaps=round(3 / 40, 4),
        duplicate_sequences=[["a", "e"]],
    )
    assert expected.n_parsimony_informative == 3  # columns 0, 3 and 4
    for seqs in (upper, lower, mixed):
        assert alignment.summarise(seqs) == expected
        cog = alignment.to_cogent3(seqs)
        assert cog.to_dict() == upper


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="parsimony_informative counts DNA 'U' and 'T' as two states; cogent3 "
    "and IQ-TREE read U as T",
)
def test_dna_signal_count_matches_the_alignment_the_engine_is_given():
    """alignment.parsimony_informative / require_phylogenetic_signal against
    alignment.to_cogent3: the count must be of the rows the engine receives.

    cogent3 coerces U to T for DNA, so `TTAC` and `UUAC` are one sequence to
    the engine. parsimony_informative upper-cases but does not fold U, and
    counts columns 0 and 1 as informative (T twice, U twice). Measured through
    infer_tree on the real engine (rows TTACGTTACG twice and UUACGUUACG
    twice, JC, 20 replicates): rows the engine holds as identical were
    reported with n_parsimony_informative 4, two duplicate groups and a
    `conflicting_support` warning, where `require_phylogenetic_signal`
    refuses the same rows written with T."""
    mixed = {"a": "TTAC", "b": "TTAC", "c": "UUAC", "d": "uuac"}
    engine_rows = alignment.to_cogent3(mixed)
    as_seen = engine_rows.to_dict()
    assert as_seen == dict.fromkeys(mixed, "TTAC")

    # Positive control: on rows written with T throughout the count is 0 and
    # the refusal fires; on rows with real shared variation it is counted.
    with pytest.raises(AlignmentError, match="All 4 sequences are identical"):
        alignment.require_phylogenetic_signal(as_seen)
    real = {"a": "TTAC", "b": "TTAC", "c": "TCAC", "d": "tcac"}
    assert alignment.parsimony_informative(real) == 1  # column 1 only
    assert _oracle_informative(real, str.upper) == 1

    assert alignment.parsimony_informative(mixed) == 0
    with pytest.raises(AlignmentError, match="All 4 sequences are identical"):
        alignment.require_phylogenetic_signal(mixed)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="duplicate_groups treats DNA rows that differ only by U/T as "
    "different sequences",
)
def test_duplicate_groups_are_the_engines_identical_rows():
    """alignment.duplicate_groups against alignment.to_cogent3: identical to
    the engine means identical here. `ACGU` and `ACGT` are one DNA sequence
    once cogent3 has coerced it, so all four rows form ONE group, and the
    `duplicate_sequences` advisory should name it as one."""
    seqs = {"a": "ACGT", "b": "acgt", "c": "ACGU", "d": "acgu"}
    # Positive control: case alone is already folded, as cogent3 folds it.
    assert alignment.duplicate_groups({"a": "ACGT", "b": "acgt", "c": "TTTT"}) == [
        ["a", "b"]
    ]
    assert alignment.duplicate_groups(seqs) == [["a", "b", "c", "d"]]


# ---------------------------------------- one alphabet across every entry point

ALPHABET_PROBE = "ACGTUNRYKMSWBDHVXEFILPQZJO*acgtun.?-~1 "
ACCEPTED = {
    "dna": set("ACGTUNRYKMSWBDHVacgtun?-"),
    "protein": set("ACGTUNRYKMSWBDHVXEFILPQZacgtun?-"),
}


@pytest.mark.parametrize("moltype", ["dna", "protein"])
@pytest.mark.parametrize("ch", list(ALPHABET_PROBE))
def test_every_entry_point_accepts_the_same_characters(moltype, ch):
    """alignment.validate (infer_tree, select_model), msa.validate_unaligned
    (align_sequences) and alignment.to_cogent3 (the engine's own parser) agree
    on each character; the gap symbols are the one deliberate difference, and
    align_sequences refuses those by name."""
    accepted = ch in ACCEPTED[moltype]
    rows = {f"t{i}": "AC" + ch for i in range(4)}

    def outcome(fn) -> bool:
        try:
            fn()
        except AlignmentError:
            return False
        return True

    assert outcome(lambda: alignment.validate(rows, moltype)) is accepted
    assert outcome(lambda: alignment.to_cogent3(rows, moltype)) is accepted
    if ch in msa._GAP_CHARS:
        with pytest.raises(AlignmentError, match="gap or missing-data characters"):
            msa.validate_unaligned(rows, moltype)
    else:
        assert outcome(lambda: msa.validate_unaligned(rows, moltype)) is accepted
    # Positive control: the plain rows pass every entry point.
    plain = {f"t{i}": "ACA" for i in range(4)}
    alignment.validate(plain, moltype)
    msa.validate_unaligned(plain, moltype)


# -------------------------------------------------- splits <-> Newick <-> RF

# One unrooted topology, written six ways: children rotated, rooted on three
# different edges, rooted at a trifurcation, with branch lengths.
SAME_UNROOTED = [
    "((a,b),(c,d),(e,f));",
    "((f,e),(b,a),(d,c));",
    "(a,b,((c,d),(e,f)));",
    "(((a,b),(c,d)),(e,f));",
    "((c,d),((e,f),(a,b)));",
    "((a:0.1,b:0.2):0.3,(c:0.1,d:0.1):0.5,(e:1,f:2):0.01);",
]


@pytest.mark.parametrize("a, b", list(itertools.combinations(SAME_UNROOTED, 2)))
def test_rotation_and_rerooting_never_change_the_comparison(a, b):
    """newick.parse_newick -> splits.canonical_splits -> server.compare_trees:
    any two writings of one unrooted tree are at RF 0, with the same splits."""
    tips = set("abcdef")
    assert (
        _splits(a, tips)
        == _splits(b, tips)
        == {
            frozenset("cdef"),
            frozenset("cd"),
            frozenset("ef"),
        }
    )
    res = server.compare_trees(newick_a=a, newick_b=b)
    assert res == {
        "robinson_foulds": 0,
        "normalised_robinson_foulds": 0.0,
        "identical_topology": True,
        "n_shared_clades": 3,
        "only_in_a": [],
        "only_in_b": [],
        "shared_taxa": 6,
        "warnings": [],
    }
    # Positive control: swapping two tips across clades IS a different tree.
    other = server.compare_trees(newick_a=a, newick_b="((a,c),(b,d),(e,f));")
    assert other["robinson_foulds"] == 4
    assert other["identical_topology"] is False


DIFFERENT_PAIRS = [
    ("((a,b),(c,d),(e,f));", "((a,c),(b,d),(e,f));"),
    ("((a,b),(c,d),(e,f));", "(a,b,c,d,e,f);"),
    ("(((a,b),c),(d,(e,f)),g);", "(((a,g),c),(d,(e,b)),f);"),
    ("((a,b),(c,d),e);", "((a,b),c,d,e);"),
]


@pytest.mark.parametrize("a, b", DIFFERENT_PAIRS)
def test_compare_trees_is_symmetric_and_its_counts_are_conserved(a, b):
    """server.compare_trees over splits.*: swapping the trees swaps only_in_a
    and only_in_b and changes nothing else; RF is the two lists' lengths
    summed; each tree's splits are its shared plus its own; the normalised RF
    is RF over the total, in [0, 1]."""
    ab = server.compare_trees(newick_a=a, newick_b=b)
    ba = server.compare_trees(newick_a=b, newick_b=a)
    assert ab["only_in_a"] == ba["only_in_b"]
    assert ab["only_in_b"] == ba["only_in_a"]
    for key in ("robinson_foulds", "normalised_robinson_foulds", "n_shared_clades"):
        assert ab[key] == ba[key]

    tips = set(make_tree(a).get_tip_names())
    sa, sb = _splits(a, tips), _splits(b, tips)
    assert ab["robinson_foulds"] == len(ab["only_in_a"]) + len(ab["only_in_b"])
    assert ab["robinson_foulds"] == len(sa ^ sb) > 0
    assert ab["n_shared_clades"] + len(ab["only_in_a"]) == len(sa)
    assert ab["n_shared_clades"] + len(ab["only_in_b"]) == len(sb)
    assert ab["normalised_robinson_foulds"] == len(sa ^ sb) / (len(sa) + len(sb))
    assert 0 < ab["normalised_robinson_foulds"] <= 1
    # Positive control: each tree against itself is at 0.
    assert server.compare_trees(newick_a=a, newick_b=a)["robinson_foulds"] == 0


def test_comparing_on_shared_taxa_equals_comparing_the_pruned_trees():
    """server.compare_trees' pruning (cogent3 get_sub_tree) composed with
    splits.canonical_splits: a tree with extra taxa compares exactly as the
    tree pruned by hand to the shared ones, plus the taxon_sets_differ
    warning naming the extras."""
    a_big = "(((a,b),x),((c,y),d),(e,f));"
    a_pruned = "((a,b),(c,d),(e,f));"
    for b in ("((a,b),(c,d),(e,f));", "((a,c),(b,d),(e,f));", "(a,b,c,d,e,f);"):
        big = server.compare_trees(newick_a=a_big, newick_b=b)
        small = server.compare_trees(newick_a=a_pruned, newick_b=b)
        warnings = big.pop("warnings")
        assert small.pop("warnings") == []
        assert big == small
        assert [(w["code"], w["only_in_a"], w["only_in_b"]) for w in warnings] == [
            ("taxon_sets_differ", ["x", "y"], [])
        ]
    # Positive control: pruning leaves too few taxa -> refused, not RF 0.
    with pytest.raises(ValueError, match="Only 3 shared taxa"):
        server.compare_trees(newick_a=a_big, newick_b="(a,b,(c,z),w);")


SEVEN = "((a,b),((c,d),((e,f),g)));"


def test_splits_to_newick_round_trips_every_subset_of_a_trees_splits():
    """splits.splits_to_newick -> newick.parse_newick -> canonical_splits is
    the identity on every compatible family (all 16 subsets of a 7-taxon
    tree's 4 splits), and writing it again is idempotent: the same text."""
    tips = set("abcdefg")
    family = splits.canonical_splits(make_tree(SEVEN), tips)
    assert family == {
        frozenset("cdefg"),
        frozenset("cd"),
        frozenset("efg"),
        frozenset("ef"),
    }
    for r in range(len(family) + 1):
        for subset in itertools.combinations(sorted(family, key=sorted), r):
            want = set(subset)
            text = splits.splits_to_newick(tips, want)
            tree = parse_newick(text)
            assert set(tree.get_tip_names()) == tips
            assert splits.canonical_splits(tree, tips) == want
            assert (
                splits.splits_to_newick(tips, splits.canonical_splits(tree, tips))
                == text
            )
    assert splits.splits_to_newick(tips, family) == "(((c,d),((e,f),g)),a,b);"
    # Positive control: an incompatible pair is refused, not drawn.
    with pytest.raises(ValueError, match="not compatible"):
        splits.splits_to_newick(tips, {frozenset("cd"), frozenset("de")})


@pytest.mark.parametrize(
    "newick",
    [
        "((a:1,b:1):1,(c:1,d:1):1,e:1);",
        "(((a:1,b:1):1,c:1):1,(d:1,e:1):1);",  # two-way root: one split, two edges
        "((a,b),((c,d),(e,f)));",
        SEVEN,
    ],
)
def test_annotated_newick_reads_back_as_the_support_it_was_given(newick):
    """server._annotate writes each clade's support on its edge, and
    bootstrap.support_by_split, the reader of support labels, reads the same
    values back per canonical split (it divides by 100, the UFBoot2 scale, so
    a written 0.27 reads as 0.0027). The topology is unchanged (RF 0)."""
    tips = set(make_tree(newick).get_tip_names())
    family = sorted(splits.canonical_splits(make_tree(newick), tips), key=sorted)
    by_clade = {splits.format_split(s): (i + 1) * 0.137 for i, s in enumerate(family)}
    written = server._annotate(make_tree(newick), by_clade, tips)
    back = bootstrap.support_by_split(make_tree(written), tips, 1000)
    assert {splits.format_split(s): round(v * 100, 2) for s, v in back.items()} == {
        k: round(v, 2) for k, v in by_clade.items()
    }
    assert (
        server.compare_trees(newick_a=written, newick_b=newick)["robinson_foulds"] == 0
    )
    # Positive control: a clade missing from the dict leaves its edge unlabelled,
    # which the reader refuses rather than reading as 0.
    partial = dict(list(by_clade.items())[1:])
    with pytest.raises(RuntimeError, match="no UFBoot support"):
        bootstrap.support_by_split(
            make_tree(server._annotate(make_tree(newick), partial, tips)), tips, 1000
        )


# --------------------------------------- bootstrap counting <-> diagnostics

ML6 = "((A,B),(C,D),(E,F));"
SIGNAL6 = {
    "A": "AAAAGGGGAC",
    "B": "AAAAGGGGAC",
    "C": "CCCCGGGGAT",
    "D": "CCCCTTTTAT",
    "E": "GGGGTTTTAC",
    "F": "GGGGTTTTAT",
}


class _ScriptedEngine:
    """Returns the scripted replicate trees in order."""

    def __init__(self, newicks):
        self.trees = [make_tree(n) for n in newicks]
        self.n = 0

    def build_tree(self, alignment, model, **kwargs):
        self.n += 1
        return self.trees[self.n - 1]


def test_resampling_keeps_columns_whole_and_is_a_function_of_the_seed():
    """bootstrap.resample_columns, the step between alignment rows and the
    replicate the engine sees: every output column is one input column taken
    whole (the conservation the bootstrap rests on), a seed fixes it, and the
    resampled rows are still a valid alignment (alignment.validate)."""
    cols = list(zip(*SIGNAL6.values()))
    names = list(SIGNAL6)
    for seed in range(5):
        out = bootstrap.resample_columns(SIGNAL6, np.random.default_rng(seed))
        again = bootstrap.resample_columns(SIGNAL6, np.random.default_rng(seed))
        assert out == again
        assert list(out) == names
        idx = np.random.default_rng(seed).integers(0, 10, size=10)
        assert list(zip(*out.values())) == [cols[i] for i in idx]
        alignment.validate(out)
    # Positive control: a different seed draws different columns here.
    assert bootstrap.resample_columns(
        SIGNAL6, np.random.default_rng(0)
    ) != bootstrap.resample_columns(SIGNAL6, np.random.default_rng(1))


SCRIPTS = [
    # (replicate trees, as 20 of them)
    [ML6] * 20,
    [ML6] * 14 + ["((A,B),C,(D,(E,F)));"] * 5 + ["((A,C),(B,D),(E,F));"],
    [ML6] * 3 + ["((A,C),(B,D),(E,F));"] * 17,
    ["(A,B,C,D,E,F);"] * 10 + ["((A,B),(C,E),(D,F));"] * 10,
    # Two non-ML splits at exactly 14 of 20: conflicting, on the line.
    [ML6] * 6 + ["((A,C),(B,E),(D,F));"] * 14,
]


@pytest.mark.parametrize("script", SCRIPTS)
def test_bootstrap_counts_are_conserved_into_every_advisory(monkeypatch, script):
    """bootstrap.bootstrap_support counts each split over the replicate trees
    (splits.canonical_splits), and diagnostics.collect reads that count: each
    support is the share of replicate trees holding the clade, an ML clade is
    in exactly one of n_supported or the unsupported advisory, and the
    conflicting list is every non-ML split at or over the line."""
    monkeypatch.setattr(bootstrap, "piqtree", lambda: _ScriptedEngine(script))
    tips = set(SIGNAL6)
    ml = _splits(ML6, tips)
    result = bootstrap.bootstrap_support(SIGNAL6, make_tree(ML6), "JC", replicates=20)

    counts: dict[frozenset[str], int] = {}
    for nwk in script:
        for s in _splits(nwk, tips):
            counts[s] = counts.get(s, 0) + 1
    support = {frozenset(c.taxa): c.support for c in result.clades}
    assert support == {s: counts.get(s, 0) / 20 for s in ml}
    assert {frozenset(c.taxa): c.support for c in result.conflicting_clades} == {
        s: c / 20 for s, c in counts.items() if s not in ml and c / 20 >= 0.70
    }
    assert result.n_ml_clades == len(ml) == 3

    codes = {w["code"]: w for w in diagnostics.collect(result=result)}
    weak = codes.get("unsupported_clades", {"clades": []})["clades"]
    assert len(weak) + result.n_supported == result.n_ml_clades
    assert {c["clade"] for c in weak} == {
        splits.format_split(s) for s in ml if support[s] < 0.70
    }
    assert ("poorly_resolved" in codes) is (result.n_supported / 3 < 0.70)
    assert ("conflicting_support" in codes) is bool(result.conflicting_clades)


def _labels(newick_with_support: str, tips: set[str]) -> dict:
    """Each internal edge's support label, keyed by its split anchored on A.
    cogent3 reads a numeric internal label into the edge's `support`."""
    out = {}
    for e in make_tree(newick_with_support).get_edge_vector(include_root=False):
        if e.is_tip():
            continue
        below = frozenset(t.name for t in e.tips())
        out[below if "A" not in below else frozenset(tips) - below] = e.support
    return out


def test_newick_supported_keeps_exactly_the_clades_on_or_over_the_line(
    monkeypatch,
):
    """server.infer_tree over a scripted bootstrap (bootstrap.bootstrap_support,
    splits.splits_to_newick, server._annotate): C|D|E|F in 20 of 20, E|F in
    14 (exactly 0.70) and C|D in 13. newick_supported keeps the first two and
    collapses C|D; each label is the clade's support; n_supported counts the
    kept clades; the advisory names the collapsed one."""
    script = [ML6] * 13 + ["((A,B),C,(D,(E,F)));"] + ["((A,B),(C,E),(D,F));"] * 6
    monkeypatch.setattr(bootstrap, "piqtree", lambda: _ScriptedEngine(script))
    ml_tree = make_tree(ML6)
    ml_tree.params["lnL"] = -10.0
    monkeypatch.setattr(server, "build_ml_tree", lambda *a, **k: ml_tree)
    res = server.infer_tree(fasta=_fasta(SIGNAL6), model="JC", replicates=20)

    tips = set(SIGNAL6)
    cdef, ef, cd = frozenset("CDEF"), frozenset("EF"), frozenset("CD")
    assert _splits(res["newick_supported"], tips) == {cdef, ef}
    assert res["newick_supported"] == "(((E,F),C,D),A,B);"
    assert _labels(res["newick_with_support"], tips) == {cdef: 1.0, ef: 0.7, cd: 0.65}
    assert res["support"]["n_supported"] == 2
    assert res["support"]["fraction_resolved"] == round(2 / 3, 3)
    weak = [w for w in res["warnings"] if w["code"] == "unsupported_clades"]
    assert [c["clade"] for c in weak[0]["clades"]] == ["C|D"]
    assert res["support"]["conflicting_clades"] == []


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="newick_with_support rounds support to 2 places, so a clade at 0.699 "
    "is labelled 0.70 and collapsed in newick_supported",
)
def test_a_label_on_the_support_line_agrees_with_the_collapsed_tree(monkeypatch):
    """server.infer_tree's two Newick outputs over one bootstrap result
    (server._annotate, splits.splits_to_newick, bootstrap.as_dict): a clade
    whose label reads as at or over the method's line is kept in
    newick_supported, and one below it is collapsed.

    With 1000 replicates a clade in 699 of them has support 0.699, under the
    0.70 line: newick_supported collapses it and `support` lists it as
    unsupported, while newick_with_support labels the same node `0.70`. A
    reader of the annotated string sees a clade at the line that the other
    string, and the advisory, call unsupported."""
    # The other 301 trees share no split with ML6 (anchored on A: B|D|E|F,
    # B|E, D|F), so each ML clade is in exactly 699.
    script = [ML6] * 699 + ["((A,C),(B,E),(D,F));"] * 301
    monkeypatch.setattr(bootstrap, "piqtree", lambda: _ScriptedEngine(script))
    ml_tree = make_tree(ML6)
    ml_tree.params["lnL"] = -10.0
    monkeypatch.setattr(server, "build_ml_tree", lambda *a, **k: ml_tree)
    res = server.infer_tree(fasta=_fasta(SIGNAL6), model="JC", replicates=1000)

    tips = set(SIGNAL6)
    kept = _splits(res["newick_supported"], tips)
    labelled = _labels(res["newick_with_support"], tips)
    clades = {frozenset(c["taxa"]): c["support"] for c in res["support"]["clades"]}
    assert clades == dict.fromkeys(_splits(ML6, tips), 0.699)
    # Positive control: the structured output and the collapsed tree agree.
    assert kept == set()
    assert res["support"]["n_supported"] == 0
    assert set(labelled) == set(clades)
    assert {s for s, v in labelled.items() if v >= 0.70} == kept


# ------------------------------------------------------ positions round trips

MAP_ALN = {
    "a": "AC-GT--A",
    "b": "-CCG-TTA",
    "c": "---G----",
    "d": "ACGGTTTA",
}


def _oracle_cell(row: str, col: int) -> dict:
    before = sum(1 for ch in row[:col] if ch != "-")
    if row[col] != "-":
        return {"position": before + 1, "residue": row[col]}
    after = any(ch != "-" for ch in row[col + 1 :])
    return {
        "position": None,
        "residue": "-",
        "between": [before or None, before + 1 if after else None],
    }


@pytest.mark.parametrize("col", range(8))
def test_column_and_position_queries_are_inverse_maps(col):
    """positions.map_column by column, then by each row's residue position at
    that column, lands on the same column with the same rows (a bijection
    per row between residues and their columns), against an oracle written
    from the rows; server.map_positions(aligned=True) returns the same."""
    by_col = positions.map_column(MAP_ALN, None, None, col + 1)
    assert by_col["rows"] == {nm: _oracle_cell(r, col) for nm, r in MAP_ALN.items()}
    lo, hi = max(0, col - 5), min(8, col + 6)
    assert by_col["window"] == {
        "columns": [lo + 1, hi],
        "rows": {nm: r[lo:hi] for nm, r in MAP_ALN.items()},
    }
    for nm, cell in by_col["rows"].items():
        if cell["position"] is None:
            continue
        back = positions.map_column(MAP_ALN, nm, cell["position"], None)
        assert back["column"] == col + 1
        assert back["rows"] == by_col["rows"]
    via_server = server.map_positions(
        aligned=True, column=col + 1, fasta=_fasta(MAP_ALN)
    )
    assert via_server["rows"] == by_col["rows"]
    assert via_server["aligned_by"] is None
    # Positive control: a column past the end is refused by both.
    with pytest.raises(AlignmentError, match="column must be 1-8"):
        positions.map_column(MAP_ALN, None, None, 9)


def test_every_residue_of_every_row_has_exactly_one_column():
    """Conservation across positions._residue_index and map_column: each row's
    residues map to distinct, increasing columns, and their count is the
    row's length minus its gaps."""
    for nm, row in MAP_ALN.items():
        n_res = len(row) - row.count("-")
        cols = [
            positions.map_column(MAP_ALN, nm, p, None)["column"]
            for p in range(1, n_res + 1)
        ]
        assert cols == [i + 1 for i, ch in enumerate(row) if ch != "-"]
        with pytest.raises(AlignmentError, match=f"position must be 1-{n_res}"):
            positions.map_column(MAP_ALN, nm, n_res + 1, None)


# ---------------------------------------- real MAFFT: align -> map / reuse

UNALIGNED = [
    ({"a": "ACGUACGUAC", "b": "ACGUACGAC", "c": "ACGACGUAC"}, "dna"),
    ({"a": "acgtacgtac", "b": "ACGTACGAC", "c": "acgACGTAC"}, "dna"),
    ({"a": "ACGTRYKMSWACGT", "b": "ACGTBDHVNACGT", "c": "ACGTACGT"}, "dna"),
    ({"a": "MKVLAXBZ", "b": "MKVLAX", "c": "MKVLAB", "d": "MKVQAB"}, "protein"),
]


@pytest.mark.parametrize("seqs, moltype", UNALIGNED)
def test_alignment_conserves_every_residue_and_maps_like_the_aligned_text(
    seqs, moltype, tmp_path
):
    """Real MAFFT through server.align_sequences -> FASTA text -> file ->
    server.map_positions: each aligned row, degapped, is the input; the
    output passes the tree tools' alphabet check (alignment.validate's
    characters); and mapping residue 1 of every row over the unaligned input
    equals mapping it over the aligned text and over the written file."""
    res = server.align_sequences(fasta=_fasta(seqs), sequence_type=moltype)
    aligned = alignment.parse_fasta(res["fasta"])
    assert list(aligned) == list(seqs)
    assert {nm: r.replace("-", "") for nm, r in aligned.items()} == seqs
    assert (
        alignment.unrecognised_characters(
            {c for r in aligned.values() for c in r}, moltype
        )
        == set()
    )
    assert res["alignment"] == alignment.summarise(aligned, moltype).__dict__

    out = tmp_path / "aligned.fasta"
    written = server.align_sequences(
        fasta=_fasta(seqs), sequence_type=moltype, out_path=str(out)
    )
    assert written["fasta"] is None
    assert alignment.parse_fasta(out.read_text()) == aligned

    for nm in seqs:
        args = {"sequence": nm, "position": 1, "sequence_type": moltype}
        unal = server.map_positions(aligned=False, fasta=_fasta(seqs), **args)
        inline = server.map_positions(aligned=True, fasta=res["fasta"], **args)
        from_file = server.map_positions(aligned=True, fasta_path=str(out), **args)
        assert unal["rows"] == inline["rows"] == from_file["rows"]
        first = next(i for i, ch in enumerate(aligned[nm]) if ch != "-") + 1
        assert unal["column"] == inline["column"] == from_file["column"] == first
    # Positive control: the unaligned input itself is not an alignment, and
    # the aligned path refuses it rather than mapping it.
    with pytest.raises(AlignmentError, match="not all the same length"):
        server.map_positions(
            aligned=True, sequence=next(iter(seqs)), position=1, fasta=_fasta(seqs),
            sequence_type=moltype,
        )  # fmt: skip


# ------------------------------- compare_trees: trees_path vs inline strings

INLINE_OK = [
    ("((a,b),(c,d),(e,f));", "((a,c),(b,d),(e,f));"),
    ("((a:0.1,b:0.2):0.3,(c,d),e);", "(a,b,(c,(d,e)));"),
    ("(('a b',c),(d,e),f);", "(('a b',d),(c,e),f);"),
]


@pytest.mark.parametrize("a, b", INLINE_OK)
def test_a_trees_file_compares_exactly_as_the_two_strings_do(a, b, tmp_path):
    """server.compare_trees reached through inputs.text_or_path and
    server._two_trees equals the same call with the strings inline."""
    path = tmp_path / "trees.nwk"
    path.write_text(f"{a}\n{b}\n")
    assert server.compare_trees(trees_path=str(path)) == server.compare_trees(
        newick_a=a, newick_b=b
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="_two_trees splits a trees_path file on every ';', including one "
    "inside a quoted label or a [comment]",
)
@pytest.mark.parametrize(
    "a, b, n_taxa, rf",
    [
        ("('a;b',c,(d,e));", "('a;b',(c,d),e);", 4, 2),
        ("((a,b)[x;y],(c,d),e);", "((a,c),(b,d),e);", 5, 4),
    ],
)
def test_a_semicolon_inside_a_tree_does_not_split_the_trees_file(
    a, b, n_taxa, rf, tmp_path
):
    """server._two_trees against newick.parse_newick: cogent3 reads `;`
    inside a quoted label or a comment as part of the tree, so the inline
    call compares them. The same two trees in a `trees_path` file are split
    at every `;` and refused as holding 3 or 4 trees."""
    inline = server.compare_trees(newick_a=a, newick_b=b)
    # Positive control: the inline call is a real comparison, not a refusal.
    assert inline["shared_taxa"] == n_taxa
    assert inline["robinson_foulds"] == rf
    path = tmp_path / "trees.nwk"
    path.write_text(f"{a}\n{b}\n")
    try:
        via_path = server.compare_trees(trees_path=str(path))
    except ValueError as exc:  # the refusal text, compared as the result
        via_path = str(exc)
    assert via_path == inline


# ----------------------------------- real IQ-TREE: simulate -> infer -> compare

TRUE6 = "(((a:0.1,b:0.1):0.1,c:0.2):0.1,(d:0.1,(e:0.1,f:0.1):0.1):0.1);"


@pytest.fixture(scope="module")
def simulated() -> dict:
    return server.simulate_alignment(TRUE6, model="JC", length=300, seed=3)


def test_simulated_output_round_trips_through_every_reader(simulated):
    """server.simulate_alignment (real engine) -> alignment.parse_fasta /
    summarise and newick.parse_newick / compare_trees: the FASTA holds the
    tree's tips, its summary is the one reported, and true_newick is the
    tree given (RF 0, same lengths)."""
    seqs = alignment.parse_fasta(simulated["fasta"])
    assert sorted(seqs) == list("abcdef")
    assert {len(s) for s in seqs.values()} == {300}
    assert simulated["alignment"] == alignment.summarise(seqs, "dna").__dict__
    same = server.compare_trees(newick_a=simulated["true_newick"], newick_b=TRUE6)
    assert (same["robinson_foulds"], same["warnings"]) == (0, [])
    lengths = sorted(
        e.length
        for e in make_tree(simulated["true_newick"]).get_edge_vector(include_root=False)
    )
    assert lengths == [0.1] * 9 + [0.2]
    # Positive control: the simulated rows carry signal infer_tree accepts.
    alignment.require_phylogenetic_signal(seqs)
    assert simulated["alignment"]["n_parsimony_informative"] == _oracle_informative(
        seqs, str.upper
    )


@pytest.mark.parametrize("method", ["ufboot", "bootstrap"])
def test_infer_tree_outputs_are_one_tree_seen_four_ways(simulated, method):
    """server.infer_tree's four Newick strings (engine tree, splits.
    splits_to_newick, server._annotate, get_newick without lengths) and its
    support list (bootstrap.*): newick, newick_topology and
    newick_with_support are one topology (RF 0 by compare_trees);
    newick_supported holds exactly the clades at or over the method's line;
    n_supported counts them; and on 300 simulated sites the tree is the true
    one."""
    kw = {"replicates": 20} if method == "bootstrap" else {}
    res = server.infer_tree(
        fasta=simulated["fasta"], model="JC", seed=3, support_method=method, **kw
    )
    tips = set("abcdef")

    def rf(x, y):
        return server.compare_trees(newick_a=x, newick_b=y)["robinson_foulds"]

    assert rf(res["newick"], res["newick_topology"]) == 0
    assert rf(res["newick"], res["newick_with_support"]) == 0
    assert rf(res["newick"], TRUE6) == 0
    line = res["support"]["support_thresholds"]["supported"]
    clades = {frozenset(c["taxa"]): c["support"] for c in res["support"]["clades"]}
    assert set(clades) == _splits(res["newick"], tips) == _splits(TRUE6, tips)
    kept = {s for s, v in clades.items() if v >= line}
    assert _splits(res["newick_supported"], tips) == kept
    assert res["support"]["n_supported"] == len(kept)
    assert res["support"]["n_clades"] == 3
    # Positive control: the line is the method's own.
    assert line == {"ufboot": 0.95, "bootstrap": 0.70}[method]


# ------------------------------------- model ranking: deltas and orderings


def _stats(rows: dict[str, tuple[float, int]]) -> dict:
    return {n: SimpleNamespace(lnL=lnl, nfp=k) for n, (lnl, k) in rows.items()}


def _crit(lnl: float, k: int, n: int) -> dict[str, float | None]:
    aicc = None
    if n - k - 1 > 0:
        aicc = 2 * k - 2 * lnl + 2 * k * (k + 1) / (n - k - 1)
    return {"AIC": 2 * k - 2 * lnl, "AICc": aicc, "BIC": k * math.log(n) - 2 * lnl}


MODEL_TABLES = [
    ({"JC": (-1000.0, 9), "K2P": (-990.0, 10), "GTR+G": (-985.0, 15)}, 300),
    ({"JC": (-500.0, 5), "HKY": (-499.5, 6), "GTR": (-480.0, 10)}, 40),
    ({"A": (-50.0, 3), "B": (-50.0, 3), "C": (-49.0, 4)}, 1000),
]


@pytest.mark.parametrize("rows, n_sites", MODEL_TABLES)
def test_every_delta_is_a_difference_of_the_criterion_it_ranks_by(rows, n_sites):
    """inference.rank_models -> select_model's ties -> diagnostics.
    model_choice_is_close: under each criterion the order is ascending, each
    delta is the model's criterion minus the winner's (oracle), and the
    models within 2.0 are the ones the advisory names."""
    for criterion in inference.CRITERIA:
        ranked = inference.rank_models(_stats(rows), n_sites, criterion)
        value = {n: _crit(*rows[n], n_sites)[criterion] for n in rows}
        assert all(v is not None for v in value.values())
        assert [m.name for m in ranked] == sorted(rows, key=lambda n: (value[n],))
        best = value[ranked[0].name]
        assert [m.delta for m in ranked] == [value[m.name] - best for m in ranked]
        ties = [m.name for m in ranked[1:] if m.delta <= 2.0]
        warn = diagnostics.model_choice_is_close(
            {"indistinguishable_from_best": ties, "best_model": ranked[0].name}
        )
        assert (warn["models"] if warn else []) == ties


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="rank_models ranks a model with undefined AICc by its AIC under "
    "criterion='AICc', so it can win and every delta mixes the two scales",
)
def test_aicc_never_prefers_a_model_its_own_correction_rules_out():
    """inference.rank_models / select_model / diagnostics.criteria_disagree.

    AICc = AIC + 2k(k+1)/(n-k-1), and the correction grows without bound as
    k nears n-1; past it AICc is undefined (reported as None). So the AICc
    winner can never have more parameters than the AIC winner. On 12 sites,
    K3P (lnL -50, 7 parameters) has AICc 142.0; TIM+I (lnL -43.85, 11
    parameters) has none, but is ranked by its AIC, 109.7, and wins: the
    reply names an 11-parameter model best by AICc beside an AIC winner with
    7, and K3P's 'delta' is an AICc minus an AIC."""
    rows = {"K3P": (-50.0, 7), "TIM+I": (-43.85, 11)}
    # Positive control: with sites to spare, both are defined and AICc's
    # winner has no more parameters than AIC's.
    for n in (40, 1000):
        aic = inference.rank_models(_stats(rows), n, "AIC")[0]
        aicc = inference.rank_models(_stats(rows), n, "AICc")[0]
        assert aicc.aicc is not None
        assert aicc.n_free_parameters <= aic.n_free_parameters

    ranked = inference.rank_models(_stats(rows), 12, "AICc")
    assert inference.rank_models(_stats(rows), 12, "AIC")[0].name == "TIM+I"
    assert ranked[0].name == "K3P"
    assert ranked[0].aicc == pytest.approx(142.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="select_substitution_model(criterion='AICc') on a short alignment "
    "names a model whose AICc is undefined as best",
)
def test_real_modelfinder_aicc_winner_has_an_aicc():
    """The same ordering through real ModelFinder and server.
    select_substitution_model: on 5 taxa x 12 sites, every 11-parameter model
    has no AICc, and the AICc ranking is still headed by one (TIM+I), while
    AIC and BIC choose K3P."""
    seqs = {
        "a": "ACGTACGTAAGG",
        "b": "ACGTTCGTAAGA",
        "c": "ACCTTCGAATGA",
        "d": "TCCTTGGAATCA",
        "e": "TCCATGGTATCA",
    }
    res = server.select_substitution_model(
        fasta=_fasta(seqs), criterion="AICc", top_n=3
    )
    # Positive control: AIC and BIC agree on a model with every value defined.
    assert res["best_by_criterion"]["AIC"] == res["best_by_criterion"]["BIC"]
    assert res["ranking"][0]["aic"] is not None
    assert res["ranking"][0]["aicc"] is not None
