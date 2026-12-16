"""Boundary audit: zero, one, the maximum, one past it, empty, very long, and
negative, NaN, infinite or extreme numbers, at each tool's public entry point.

Real engine throughout. Every value a boundary test feeds in was first run
against IQ-TREE (piqtree 0.8.3) to see what it does there. A stub would only
replay what the test's author already believed.

The passing tests run the real engine at limits that other tests check only
through a stand-in or a validator: 200 tips, 100,000 sites, seed 0 and
2**31 - 1, a three-site alignment, four shared taxa, and a 100,000-character
label.

Each strict xfail pins one defect, and its reason names where it is. The
assertion the xfail targets raises a different exception (`raises=`) from the
positive control beside it. So if the positive control breaks, the test fails
outright instead of hiding as an expected failure. Defects that another open
pull request also fixes or pins say so in their reason. Those xfails turn into
XPASS(strict) when that pull request merges, and their markers come off then.
"""

from __future__ import annotations

import re

import pytest
from piqtree.exceptions import IqTreeError

from phylokit_mcp import server
from phylokit_mcp.alignment import (
    AlignmentError,
    parsimony_informative,
    require_phylogenetic_signal,
)
from phylokit_mcp.inference import build_ml_tree, require_model_for
from phylokit_mcp.newick import parse_newick
from phylokit_mcp.positions import map_column
from phylokit_mcp.server import (
    compare_trees,
    infer_tree,
    simulate_alignment,
)

from .conftest import TRUE_NEWICK

# Written out, not imported: a test that read the constants would agree with
# any value they took.
MAX_TAXA = 200
MAX_SITES = 100_000
SEED_MAX = 2**31 - 1

# Five tips, every edge with a length: the smallest kind of tree each
# simulate_alignment test below needs.
FIVE = "((a:0.1,b:0.2):0.05,(c:0.1,d:0.3):0.05,e:0.2);"

# The assertion a strict xfail targets fails through `pytest.fail`, and the
# xfail names that exception in `raises=`. A positive control's plain
# AssertionError is then not taken for the expected failure.
BUG = pytest.fail.Exception


def _fasta(rows: dict[str, str]) -> str:
    return "".join(f">{name}\n{row}\n" for name, row in rows.items())


def _names(fasta: str) -> list[str]:
    return [line[1:] for line in fasta.splitlines() if line.startswith(">")]


def _caterpillar(n: int, length: str = "0.1") -> str:
    tree = f"t0:{length}"
    for i in range(1, n):
        tree = f"({tree},t{i}:{length}):{length}"
    return tree + ";"


# ---------------------------------------------------------------------------
# Passing boundary tests: the real engine at each limit, and one past it.
# ---------------------------------------------------------------------------


def test_simulate_runs_the_engine_at_both_tip_limits_and_refuses_one_past():
    """4 and 200 tips simulate on the real engine. infer_tree's own reader
    then takes the 200-row output whole, as the docstring promises. 3 and 201
    tips are refused before the engine, with the range named."""
    at_max = simulate_alignment(_caterpillar(MAX_TAXA), length=5, seed=1)
    assert at_max["alignment"]["n_taxa"] == MAX_TAXA
    assert _names(at_max["fasta"]) == [f"t{i}" for i in range(MAX_TAXA)]
    loaded = server._load(at_max["fasta"])
    assert len(loaded) == MAX_TAXA
    assert {len(row) for row in loaded.values()} == {5}

    at_min = simulate_alignment(_caterpillar(4), length=5, seed=1)
    assert _names(at_min["fasta"]) == ["t0", "t1", "t2", "t3"]

    for n in (3, MAX_TAXA + 1):
        with pytest.raises(ValueError) as exc:
            simulate_alignment(_caterpillar(n), length=5, seed=1)
        assert str(exc.value) == (
            f"The tree has {n} tips; simulate_alignment takes 4-200, the same "
            "range infer_tree accepts, so that its output can be fed straight "
            "back in."
        )


def test_simulate_runs_one_site_and_the_site_cap_and_refuses_either_side():
    """Length 1 and length MAX_SITES both reach the engine and come back with
    exactly that many columns. The cap's output passes infer_tree's checks.
    0 and MAX_SITES + 1 are refused with the range named."""
    one = simulate_alignment(FIVE, length=1, seed=1)
    assert one["alignment"]["n_sites"] == 1
    assert [len(r) for r in one["fasta"].splitlines()[1::2]] == [1] * 5

    cap = simulate_alignment(FIVE, length=MAX_SITES, seed=1)
    assert cap["alignment"]["n_sites"] == MAX_SITES
    assert {len(r) for r in server._load(cap["fasta"]).values()} == {MAX_SITES}

    for bad in (0, MAX_SITES + 1, -1):
        with pytest.raises(ValueError) as exc:
            simulate_alignment(FIVE, length=bad, seed=1)
        assert str(exc.value) == (
            f"length must be an integer between 1 and {MAX_SITES}, got {bad!r}."
        )


def test_both_ends_of_the_seed_range_run_the_real_engine():
    """validate_seed is tested alone elsewhere. This runs the engine and the
    numpy column resampling at seed 0 and at 2**31 - 1, the largest C int.
    One past that is refused before any work is done."""
    for seed in (0, SEED_MAX):
        sim = simulate_alignment(FIVE, length=30, seed=seed)
        assert sim["seed"] == seed
        assert len(_names(sim["fasta"])) == 5

    rows = {"a": "AAA", "b": "AAA", "c": "CCC", "d": "CCC"}
    top = infer_tree(_fasta(rows), model="JC", replicates=20, seed=SEED_MAX)
    assert top["support"]["seed"] == SEED_MAX
    assert top["support"]["replicates"] == 20

    with pytest.raises(ValueError) as exc:
        simulate_alignment(FIVE, length=30, seed=SEED_MAX + 1)
    assert str(exc.value) == (
        f"seed must be an integer between 0 and {SEED_MAX} (IQ-TREE takes a "
        f"32-bit signed seed), got {SEED_MAX + 1}."
    )


@pytest.mark.parametrize("method", ["bootstrap", "ufboot"])
def test_three_sites_on_four_taxa_is_inferred_with_exact_support(method):
    """The smallest alignment both bootstraps handle on four taxa. Every
    column is AACC, so every resample of it is the same alignment, and c|d is
    in every replicate: its support is exactly 1.0. This is also the positive
    control for the one- and two-site xfail below."""
    rows = {"a": "AAA", "b": "AAA", "c": "CCC", "d": "CCC"}
    out = infer_tree(
        _fasta(rows),
        model="JC",
        support_method=method,
        replicates=20 if method == "bootstrap" else 1000,
        seed=1,
    )
    assert out["newick_topology"] == "(a,b,(c,d));"
    assert out["support"]["clades"] == [
        {"taxa": ["c", "d"], "clade": "c|d", "support": 1.0, "in_ml_tree": True}
    ]
    assert out["alignment"]["n_sites"] == 3
    assert out["alignment"]["n_parsimony_informative"] == 3


def test_compare_trees_at_exactly_four_shared_taxa_and_one_below():
    """Four shared taxa is the least with an internal edge. Two different
    quartets differ in their one clade each: RF 2 of a possible 2. Two star
    trees have nothing to compare, so the normalised distance is None, not
    0.0. Three shared taxa are refused."""
    differ = compare_trees("((a,b),(c,d));", "((a,c),(b,d));")
    assert {k: differ[k] for k in differ if k != "warnings"} == {
        "robinson_foulds": 2,
        "normalised_robinson_foulds": 1.0,
        "identical_topology": False,
        "n_shared_clades": 0,
        "only_in_a": ["c|d"],
        "only_in_b": ["b|d"],
        "shared_taxa": 4,
    }
    stars = compare_trees("(a,b,c,d);", "(d,c,b,a);")
    assert stars["robinson_foulds"] == 0
    assert stars["normalised_robinson_foulds"] is None
    assert stars["identical_topology"] is True

    with pytest.raises(ValueError) as exc:
        compare_trees("((a,b),(c,x));", "((a,b),(c,y));")
    assert str(exc.value) == (
        "Only 3 shared taxa; at least 4 are needed for an unrooted tree to have "
        "any internal edge to compare."
    )


def test_a_100k_character_label_compares_like_a_one_character_one():
    """A very long tip label is one taxon, compared by its full name. The
    result is the short-label result with the name substituted."""
    long = "x" * 100_000
    short = compare_trees("((x,b),(c,d));", "((x,c),(b,d));")
    big = compare_trees(f"(({long},b),(c,d));", f"(({long},c),(b,d));")
    assert big["robinson_foulds"] == short["robinson_foulds"] == 2
    assert big["only_in_a"] == short["only_in_a"] == ["c|d"]
    # Splits are named from the side without the smallest taxon, b.
    assert short["only_in_b"] == ["c|x"]
    assert big["only_in_b"] == [f"c|{long}"]
    # A long name that differs only in its LAST character is another taxon,
    # which leaves three shared.
    with pytest.raises(ValueError, match="^Only 3 shared taxa;"):
        compare_trees(f"(({long},b),(c,d));", f"(({long[:-1]}y,b),(c,d));")


def test_map_column_on_one_column_and_on_a_row_with_no_residue():
    """One column is a whole alignment. A row of gaps alone has no residue
    position to ask for, and at any column it lies between nothing and
    nothing."""
    one = map_column({"a": "A", "b": "-"}, "a", 1, None)
    assert one["rows"] == {
        "a": {"position": 1, "residue": "A"},
        "b": {"position": None, "residue": "-", "between": [None, None]},
    }
    assert one["window"] == {"columns": [1, 1], "rows": {"a": "A", "b": "-"}}

    by_column = map_column({"a": "----", "b": "ACGT"}, None, None, 4)
    assert by_column["rows"]["a"] == {
        "position": None,
        "residue": "-",
        "between": [None, None],
    }
    assert by_column["rows"]["b"] == {"position": 4, "residue": "T"}
    with pytest.raises(AlignmentError) as exc:
        map_column({"a": "----", "b": "ACGT"}, "a", 1, None)
    assert str(exc.value) == (
        "position must be 1-0: 'a' has 0 residues (gaps not counted); got 1."
    )


# ---------------------------------------------------------------------------
# Defects, pinned as strict xfails. Each one fails today for the reason given.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def six_taxa_fasta() -> str:
    return simulate_alignment(TRUE_NEWICK, model="JC", length=200, seed=3)["fasta"]


@pytest.mark.xfail(
    strict=True,
    raises=IqTreeError,
    reason=(
        "inference.py:356 checks only that fixed rates are finite: all-zero or "
        "1e15 GTR exchange rates reach IQ-TREE, whose 'Numerical underflow' "
        "IqTreeError an MCP client sees as a bare 'Error executing tool'"
    ),
)
@pytest.mark.parametrize(
    ("bad", "good"),
    [
        ("GTR{0,0,0,0,0}", "GTR{0,1,1,1,1}"),
        ("GTR{1e15,1,1,1,1}", "GTR{1e6,1,1,1,1}"),
    ],
)
def test_extreme_exchange_rates_are_refused_with_a_reason(six_taxa_fasta, bad, good):
    # Positive control: one zero rate, or a rate a million times the others,
    # fits and is reported as given.
    ok = infer_tree(six_taxa_fasta, model=good, replicates=20, seed=1)
    assert ok["model"] == good
    assert ok["log_likelihood"] < 0
    # The defect: the model passes require_model_for, and the ML search then
    # raises IqTreeError ("Numerical underflow (lh-derivative)").
    with pytest.raises(ValueError, match=re.escape(bad)):
        infer_tree(six_taxa_fasta, model=bad, replicates=20, seed=1)


@pytest.mark.xfail(
    strict=True,
    raises=BUG,
    reason=(
        "inference.py:356: simulate_alignment accepts GTR{0,0,0,0,0}, a rate "
        "matrix that allows no substitution, and returns variable rows labelled "
        "as simulated under it"
    ),
)
def test_all_zero_exchange_rates_are_not_simulated_as_some_other_model():
    # Positive control: one zero rate is a real model, and it simulates.
    ok = simulate_alignment(FIVE, model="GTR{0,1,1,1,1}", length=30, seed=1)
    assert ok["model"] == "GTR{0,1,1,1,1}"
    try:
        out = simulate_alignment(FIVE, model="GTR{0,0,0,0,0}", length=30, seed=1)
    except ValueError as exc:
        assert "GTR{0,0,0,0,0}" in str(exc)
        return
    # Measured: 5 rows, all distinct, reported as model "GTR{0,0,0,0,0}". With
    # no rate above zero there is nothing to simulate under; the engine
    # substituted some other process and said nothing.
    rows = set(out["fasta"].splitlines()[1::2])
    pytest.fail(
        f"GTR{{0,0,0,0,0}} was simulated, with {len(rows)} distinct rows, "
        f"and returned as model {out['model']!r}"
    )


@pytest.mark.xfail(
    strict=True,
    raises=IqTreeError,
    reason=(
        "inference.py:356 refuses only non-finite fixed values: a negative "
        "exchange rate or state frequency raises IqTreeError, a masked crash "
        "(also pinned by open PRs #173, #178)"
    ),
)
@pytest.mark.parametrize(
    ("bad", "good"),
    [
        ("HKY{-2}", "HKY{2}"),
        ("JC+F{-0.1,0.4,0.4,0.3}", "JC+F{0.1,0.4,0.4,0.1}"),
    ],
)
def test_negative_rates_and_frequencies_are_refused_with_a_reason(bad, good):
    ok = simulate_alignment(FIVE, model=good, length=30, seed=1)
    assert ok["model"] == good
    with pytest.raises(ValueError, match=re.escape(bad)):
        simulate_alignment(FIVE, model=bad, length=30, seed=1)


@pytest.mark.xfail(
    strict=True,
    raises=BUG,
    reason=(
        "inference.py:391: a fixed gamma shape of 0 or less passes "
        "require_model_for; IQ-TREE estimates the shape instead and the result "
        "reports the model as given (fixed by open PR #162)"
    ),
)
@pytest.mark.parametrize("shape", ["-1", "0"])
def test_a_nonpositive_fixed_gamma_shape_is_refused(shape):
    rows = {
        "a": "AAACCCGGGTTTAAACC",
        "b": "AAACCCGGGTTTAAAGC",
        "c": "AAACCCGGCTTAAAACC",
        "d": "AATCCCGGCTTAAATCC",
        "e": "ATTCCGGGCTTAAATCA",
    }
    # Positive control: a positive fixed shape is fitted as written.
    fixed = build_ml_tree(rows, "JC+G{0.5}", seed=1)
    assert fixed.params["RateGamma"]["gamma_shape"] == 0.5
    # The mechanism, on the real engine: the non-positive value is not used.
    given = build_ml_tree(rows, f"JC+G{{{shape}}}", seed=1)
    assert given.params["RateGamma"]["gamma_shape"] > 0
    try:
        require_model_for(f"JC+G{{{shape}}}", "dna")
    except ValueError:
        return
    pytest.fail(
        f"JC+G{{{shape}}} was accepted and fitted with gamma shape "
        f"{given.params['RateGamma']['gamma_shape']}"
    )


@pytest.mark.xfail(
    strict=True,
    raises=BUG,
    reason=(
        "inference.py:391: a finite but huge gamma shape (1e20) passes "
        "require_model_for, and IQ-TREE then runs for minutes under the "
        "engine lock (fixed by open PR #162, pinned by #173)"
    ),
)
def test_a_huge_fixed_gamma_shape_is_refused_before_the_engine():
    # Positive control: IQ-TREE's own largest estimated shape, 1000, is fine.
    require_model_for("JC+G{1000}", "dna")
    # Measured on this host: +G{1e12} simulates in about 4 s; +G{1e20} did not
    # return within 40 s, and infer_tree with +G{1e50} not within 300 s. Only
    # the refusal is asserted, so the test never starts the stalled call.
    try:
        require_model_for("JC+G{1e20}", "dna")
    except ValueError:
        return
    pytest.fail("JC+G{1e20} passed require_model_for and would reach IQ-TREE")


@pytest.mark.xfail(
    strict=True,
    raises=IqTreeError,
    reason=(
        "bootstrap.py:286 omits -st: a one-site alignment builds its ML tree, "
        "but the UFBoot2 run fails 'Caught an unknown exception!' "
        "(fixed by open PR #160)"
    ),
)
def test_a_one_site_alignment_is_ufbooted_or_refused_by_name():
    rows = {"a": "A", "b": "A", "c": "C", "d": "C", "e": "C"}
    # Positive control: the same rows with a second column run.
    two = infer_tree(
        _fasta({k: v * 2 for k, v in rows.items()}), model="JC", support_method="ufboot"
    )
    assert two["alignment"]["n_sites"] == 2
    # The ML step, which passes -st DNA, builds the one-site tree too.
    assert sorted(build_ml_tree(rows, "JC", seed=1).get_tip_names()) == list("abcde")
    try:
        out = infer_tree(_fasta(rows), model="JC", support_method="ufboot")
    except AlignmentError as exc:
        assert "site" in str(exc)
    else:
        assert out["alignment"]["n_sites"] == 1


@pytest.mark.xfail(
    strict=True,
    raises=IqTreeError,
    reason=(
        "bootstrap.py:206,286 omit -st: declared protein of only A/C/G/T builds "
        "its ML tree under LG, then the bootstrap fails 'File not found LG' "
        "(fixed by open PR #160)"
    ),
)
@pytest.mark.parametrize("method", ["bootstrap", "ufboot"])
def test_declared_protein_of_dna_letters_is_bootstrapped_as_protein(method):
    rows = {
        "a": "ACGTACGTACGTAAGTACGTACCTACGTACGGTACCA",
        "b": "ACGTACGTACGTAAGTACGTACCTACGTAAGGTACCA",
        "c": "ACGTTCGTACGAACGTACGAACGTACGTTCGGTTCCA",
        "d": "ACGTTCGTACGAACGTACGAACGTACGTTAGGTTCCT",
        "e": "TCGTTCGAACGAACGTTCGAACGTAGGTTCGCTTGCT",
        "f": "TCGTTCGAACGAACGTTCGAACGTAGGTTAGCTTGCA",
    }
    # Positive control: the ML step, which declares the type, fits LG.
    ml = build_ml_tree(rows, "LG", seed=1, moltype="protein")
    assert sorted(ml.get_tip_names()) == list("abcdef")
    out = infer_tree(
        _fasta(rows),
        model="LG",
        sequence_type="protein",
        support_method=method,
        replicates=20 if method == "bootstrap" else 1000,
    )
    assert out["alignment"]["moltype"] == "protein"


@pytest.mark.xfail(
    strict=True,
    raises=BUG,
    reason=(
        "alignment.py:24,226 count DNA U and T as two states, though cogent3 "
        "and IQ-TREE read U as T: a signal-free alignment passes the no-signal "
        "check (fixed by open PR #159)"
    ),
)
def test_dna_u_and_t_are_one_state_in_the_signal_count():
    # Positive control: two real states, each in two taxa, at two sites.
    real = {"a": "TTAC", "b": "TTAC", "c": "GGAC", "d": "GGAC"}
    assert parsimony_informative(real) == 2
    with pytest.raises(AlignmentError, match="no phylogenetic signal"):
        require_phylogenetic_signal({k: "TTAC" for k in "abcd"})
    # The same columns with U for T in two rows: one state, no signal. The
    # engine agrees: infer_tree on these rows fits lnL 4*ln(1/4).
    tu = {"a": "TTAC", "b": "TTAC", "c": "UUAC", "d": "UUAC"}
    counted = parsimony_informative(tu)
    if counted != 0:
        pytest.fail(f"T/U rows counted {counted} informative sites, not 0")
    with pytest.raises(AlignmentError, match="no phylogenetic signal"):
        require_phylogenetic_signal(tu)


@pytest.mark.parametrize(
    "label",
    [
        pytest.param(
            "'a,b'",
            marks=pytest.mark.xfail(
                strict=True,
                raises=BUG,
                reason=(
                    "server.py:600: simulate_alignment does not refuse a tip "
                    "label infer_tree would; quoted 'a,b' is simulated as two "
                    "tips while true_newick keeps one (fixed by open PR #161)"
                ),
            ),
        ),
        pytest.param(
            "'a b'",
            marks=pytest.mark.xfail(
                strict=True,
                raises=IqTreeError,
                reason=(
                    "server.py:600: a quoted label with a space reaches IQ-TREE "
                    "unquoted and raises IqTreeError, a masked crash (fixed by "
                    "open PR #161)"
                ),
            ),
        ),
    ],
)
def test_simulated_rows_name_exactly_the_tips_of_the_true_tree(label):
    # Positive control: every character infer_tree accepts in a name.
    ok = simulate_alignment("((a_b.c-1:0.1,c:0.2):0.05,(d:0.1,e:0.3):0.05,f:0.2);")
    assert _names(ok["fasta"]) == ["a_b.c-1", "c", "d", "e", "f"]
    tree = f"(({label}:0.1,c:0.2):0.05,(d:0.1,e:0.3):0.05,f:0.2);"
    try:
        out = simulate_alignment(tree, length=20, seed=1)
    except ValueError as exc:
        assert label.strip("'") in str(exc)
        return
    tips = sorted(parse_newick(out["true_newick"]).get_tip_names())
    rows = sorted(_names(out["fasta"]))
    if rows != tips:
        pytest.fail(f"rows {rows} for the tips {tips} of true_newick")


@pytest.mark.xfail(
    strict=True,
    raises=BUG,
    reason=(
        "server.py:488 splits a trees_path file at every ';', inside a quoted "
        "label too: two trees with tip 'a;b' are refused as 'found 4' "
        "(fixed by open PR #161)"
    ),
)
def test_trees_path_reads_a_quoted_semicolon_as_the_inline_form_does(tmp_path):
    a, b = "(('a;b',c),(d,e));", "(('a;b',d),(c,e));"
    inline = compare_trees(a, b)
    assert inline["robinson_foulds"] == 2
    assert inline["shared_taxa"] == 4
    path = tmp_path / "two.nwk"
    path.write_text(f"{a}\n{b}\n")
    try:
        from_file = compare_trees(trees_path=str(path))
    except ValueError as exc:
        pytest.fail(f"refused: {exc}")
    assert from_file == inline
