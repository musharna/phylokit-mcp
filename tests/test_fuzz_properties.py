"""Property tests over the public entry points: what a Python caller, the CLI or
an MCP client can pass, and what must come back.

Each property is one of two kinds. Refusal properties: whatever the input,
the call returns or raises one of the deliberate refusal types (ValueError and
its subclasses here, which the server turns into ToolError text), never a bare
TypeError, KeyError, IndexError or a codec's or an engine's own error, which an
MCP client receives as a masked crash. Invariant properties: round trips,
symmetry and bounds the tools document. A refusal property alone would pass on
code that refuses everything, so each one also counts or asserts accepted
inputs.

Found by an earlier run of these properties, each now pinned by its own test:
a Newick string ending in ':' (`test_parse_newick_exact.py`), unusable branch
lengths in `simulate_alignment` (`test_simulate_branch_lengths.py`), a
non-integer `top_n` (`test_select_model_top_n.py`) and a lone surrogate
(`test_surrogate_characters.py`).

Deterministic and bounded: `derandomize=True`, no example database, a fixed
`max_examples` per property. Engine and MAFFT calls are scripted where a real
one would only add run time (the post-engine logic of `infer_tree`, MAFFT's
output); `simulate_alignment` runs the real engine, which is where one of the
crashes was. hypothesis is not a locked dependency, so this module is skipped
where it is not installed; CI installs it for this file alone.
"""

from __future__ import annotations

import math
import os
import random
from unittest import mock

import pytest

hypothesis = pytest.importorskip("hypothesis")

from cogent3 import make_tree
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from phylokit_mcp import (
    bootstrap,
    engine,
    inference,
    inputs,
    msa,
    positions,
    roots,
    server,
)
from phylokit_mcp.alignment import (
    AlignmentError,
    parse_fasta,
    require_phylogenetic_signal,
    validate,
)
from phylokit_mcp.newick import TreeInputError, parse_newick
from phylokit_mcp.splits import canonical_splits, splits_to_newick


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
    )


def _is_refusal(exc: BaseException) -> bool:
    """A deliberate refusal: a ValueError, but not one of the standard
    library's ValueError subclasses that only look like one."""
    return isinstance(exc, ValueError) and not isinstance(exc, UnicodeError)


def _refused_or(call):
    """`call()`'s value, or None if it was refused; anything else fails."""
    try:
        return call()
    except Exception as exc:  # noqa: BLE001 - classified on the next line
        assert _is_refusal(exc), f"{type(exc).__name__}: {exc}"
        return None


# ---------------------------------------------------------------- strategies

# Residues, ambiguity codes, gaps, stops, letters protein rejects, characters
# FASTA and Newick treat as syntax, and one lone surrogate.
SEQ_CHARS = list("ACGTUNacgtn-?.*XJOZ>;,() é") + ["\udcff"]
FASTA_CHARS = list(">\n\r\t ACGTNacgt-?.*XJ;,():_é") + ["\udcff", "\x00", " "]
NEWICK_CHARS = list("(),:;abcde0123.'\"[] _e-+\n")
NAMES = st.text(alphabet="abAB_.-1 ,é", min_size=1, max_size=4)
TAXA = list("abcdefghij")


@st.composite
def newick_trees(draw, min_taxa=1, lengths=None):
    """A Newick tree on distinct taxa, of any shape, with optional lengths."""
    lengths = st.none() if lengths is None else lengths
    taxa = draw(
        st.lists(st.sampled_from(TAXA), min_size=min_taxa, max_size=9, unique=True)
    )

    def length() -> str:
        value = draw(lengths)
        return "" if value is None else f":{value}"

    nodes = [t + length() for t in taxa]
    while len(nodes) > 3:
        k = draw(st.integers(2, min(3, len(nodes) - 1)))
        picked = sorted(
            draw(
                st.lists(
                    st.integers(0, len(nodes) - 1), min_size=k, max_size=k, unique=True
                )
            ),
            reverse=True,
        )
        group = [nodes.pop(i) for i in picked]
        nodes.append("(" + ",".join(group) + ")" + length())
    return "(" + ",".join(nodes) + ");"


@st.composite
def alignments(draw, chars="ACGT-N", min_taxa=4, max_taxa=8):
    n = draw(st.integers(min_taxa, max_taxa))
    width = draw(st.integers(1, 12))
    names = draw(
        st.lists(
            st.text("abAB_.-19", min_size=1, max_size=3),
            min_size=n,
            max_size=n,
            unique=True,
        )
    )
    return {
        nm: "".join(
            draw(st.lists(st.sampled_from(chars), min_size=width, max_size=width))
        )
        for nm in names
    }


def _fasta(rows: dict[str, str]) -> str:
    return "".join(f">{k}\n{v}\n" for k, v in rows.items())


ANY_OBJECT = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-5, 2**32),
    st.floats(),
    st.text(max_size=3),
    st.lists(st.integers(), max_size=2),
)


# ------------------------------------------------------ alignment inputs


@_settings(300)
@given(st.lists(st.sampled_from(FASTA_CHARS), max_size=60).map("".join))
def test_parse_fasta_returns_named_records_or_refuses(text):
    seqs = _refused_or(lambda: parse_fasta(text))
    if seqs is not None:
        assert seqs and all(isinstance(k, str) and k for k in seqs)
        assert all(isinstance(v, str) for v in seqs.values())


@_settings(300)
@given(
    st.dictionaries(NAMES, st.text(st.sampled_from(SEQ_CHARS), max_size=6), max_size=7),
    st.sampled_from(["dna", "protein"]),
)
def test_the_character_and_shape_checks_only_ever_refuse(seqs, moltype):
    _refused_or(lambda: validate(seqs, moltype))
    _refused_or(lambda: msa.validate_unaligned(seqs, moltype))


def test_the_character_and_shape_checks_accept_well_formed_rows():
    # Positive control for the property above.
    rows = {"a": "ACGT", "b": "ACGA", "c": "AGGT", "d": "ACTT"}
    validate(rows, "dna")
    msa.validate_unaligned(rows, "protein")


# ------------------------------------------------------------- tree inputs


@_settings(400)
@given(st.lists(st.sampled_from(NEWICK_CHARS), max_size=40).map("".join))
def test_parse_newick_returns_a_tree_or_refuses_with_its_own_type(text):
    try:
        parse_newick(text)
    except TreeInputError:
        pass


@_settings(150)
@given(
    newick_trees(lengths=st.one_of(st.none(), st.floats(0, 5).map("{:.3f}".format))),
    newick_trees(),
)
def test_compare_trees_is_a_symmetric_bounded_distance(a, b):
    ab = _refused_or(lambda: server.compare_trees(a, b))
    if ab is None:
        # Refused only for fewer than four shared taxa.
        tips = set(parse_newick(a).get_tip_names()) & set(
            parse_newick(b).get_tip_names()
        )
        assert len(tips) < 4
        return
    ba = server.compare_trees(b, a)
    assert ab["robinson_foulds"] == ba["robinson_foulds"]
    assert ab["only_in_a"] == ba["only_in_b"]
    assert ab["identical_topology"] == (ab["robinson_foulds"] == 0)
    nrf = ab["normalised_robinson_foulds"]
    assert nrf is None or 0 <= nrf <= 1
    same = server.compare_trees(a, a)
    assert same["robinson_foulds"] == 0 and same["identical_topology"]


@_settings(150)
@given(newick_trees(min_taxa=4), st.data())
def test_splits_to_newick_writes_back_exactly_the_splits_it_is_given(text, data):
    tree = parse_newick(text)
    tips = set(tree.get_tip_names())
    splits = canonical_splits(tree, tips)
    kept = {s for s in splits if data.draw(st.booleans())}
    written = splits_to_newick(tips, kept)
    back = parse_newick(written)
    assert set(back.get_tip_names()) == tips
    assert canonical_splits(back, tips) == kept


# ------------------------------------------------------------- positions


@_settings(200)
@given(st.integers(1, 5), st.integers(1, 12), st.data())
def test_a_position_and_its_column_map_to_each_other(n_rows, n_cols, data):
    rows = {
        f"s{i}": "".join(
            data.draw(
                st.lists(st.sampled_from("ACGT-N"), min_size=n_cols, max_size=n_cols)
            )
        )
        for i in range(n_rows)
    }
    name = data.draw(st.sampled_from(sorted(rows)))
    n_res = sum(c != "-" for c in rows[name])
    assume(n_res > 0)
    pos = data.draw(st.integers(1, n_res))
    by_pos = server.map_positions(
        aligned=True, sequence=name, position=pos, fasta=_fasta(rows)
    )
    assert by_pos["rows"][name]["position"] == pos
    by_col = positions.map_column(rows, None, None, by_pos["column"])
    assert by_col["rows"] == by_pos["rows"]
    for at in by_col["rows"].values():
        if at["position"] is None:
            before, after = at["between"]
            if before is not None and after is not None:
                assert after == before + 1


@_settings(300)
@given(
    st.dictionaries(
        st.text("ab", min_size=1, max_size=2), st.text("AC-?.", max_size=6), max_size=4
    ),
    st.one_of(st.none(), st.text("ab", max_size=2)),
    ANY_OBJECT,
    ANY_OBJECT,
)
def test_map_column_answers_inside_the_alignment_or_refuses(rows, seq, pos, col):
    out = _refused_or(lambda: positions.map_column(rows, seq, pos, col))
    if out is not None:
        assert 1 <= out["column"] <= out["n_columns"]


# ------------------------------------------------------- count arguments


@_settings(200)
@given(ANY_OBJECT, st.one_of(st.sampled_from(bootstrap.SUPPORT_METHODS), ANY_OBJECT))
def test_seed_and_replicate_checks_only_ever_refuse(value, method):
    _refused_or(lambda: engine.validate_seed(value))
    _refused_or(lambda: bootstrap.validate_replicates(value, method))


def _scored_models():
    stat = lambda lnl, k: mock.Mock(lnL=lnl, nfp=k)
    return {
        "JC": stat(-100.0, 0),
        "K2P": stat(-99.0, 1),
        "HKY+F": stat(-98.0, 4),
        "F81": stat(-100.0, 0),
    }


# Each argument is drawn valid often enough that the others' checks are
# reached: top_n, for one, is read only when `models` is not given.
SEEDS = st.one_of(st.integers(0, 10), ANY_OBJECT)


@_settings(150)
@given(
    alignments(chars="ACGT"),
    SEEDS,
    ANY_OBJECT,
    st.one_of(st.sampled_from(inference.CRITERIA), st.text(max_size=3)),
    st.one_of(
        st.none(),
        st.lists(st.sampled_from(["JC", "K80", "HKY85", "F81", "x"]), max_size=3),
    ),
)
def test_select_substitution_model_arguments_only_ever_refuse(
    rows, seed, top_n, crit, models
):
    with mock.patch.object(
        inference, "model_finder_stats", lambda aln, seed: _scored_models()
    ):
        out = _refused_or(
            lambda: server.select_substitution_model(
                fasta=_fasta(rows),
                criterion=crit,
                seed=seed,
                top_n=top_n,
                models=models,
            )
        )
    if out is not None:
        assert out["ranking"] and out["best_model"] == out["ranking"][0]["model"]


class _EngineReached(Exception):
    pass


@_settings(150)
@given(
    alignments(chars="ACGT"),
    SEEDS,
    st.one_of(st.integers(20, 30), ANY_OBJECT),
    st.sampled_from(["GTR+G", "LG", "JC", "zz"]),
    st.one_of(st.sampled_from(bootstrap.SUPPORT_METHODS), st.text(max_size=3)),
)
def test_infer_tree_arguments_are_refused_before_the_engine(
    rows, seed, reps, model, method
):
    reached = _EngineReached()
    with (
        mock.patch.object(server, "build_ml_tree", side_effect=reached),
        mock.patch.object(server, "ufboot_tree", side_effect=reached),
    ):
        try:
            server.infer_tree(
                fasta=_fasta(rows),
                model=model,
                replicates=reps,
                seed=seed,
                support_method=method,
            )
        except _EngineReached:
            pass
        except Exception as exc:  # noqa: BLE001 - classified on the next line
            assert _is_refusal(exc), f"{type(exc).__name__}: {exc}"


# ------------------------------------------------ infer_tree after the engine


class _ScriptedEngine:
    """Stands in for piqtree: each tree is a random tree on the taxa, with
    UFBoot labels when asked. Never a two-way root, which IQ-TREE does not
    return for an unrooted search."""

    __version__ = "scripted"
    __iqtree_version__ = "scripted"

    def __init__(self, taxa, seed):
        self.taxa, self.rng = list(taxa), random.Random(seed)

    def build_tree(
        self, aln, model, rand_seed=0, bootstrap_replicates=None, other_options=""
    ):
        r = self.rng
        nodes = [f"{t}:{r.uniform(0, 12):.4f}" for t in self.taxa]
        r.shuffle(nodes)
        while len(nodes) > 3:
            k = r.randint(2, min(3, len(nodes) - 2))
            group = [nodes.pop(r.randrange(len(nodes))) for _ in range(k)]
            nodes.append("(" + ",".join(group) + f"):{r.uniform(0, 1):.3f}")
        tree = make_tree("(" + ",".join(nodes) + ");")
        tree.params["lnL"] = -123.4
        if bootstrap_replicates:
            for edge in tree.get_edge_vector(include_root=False):
                if not edge.is_tip():
                    edge.support = float(r.randint(0, 100))
        return tree


@_settings(100)
@given(alignments(), st.sampled_from(bootstrap.SUPPORT_METHODS), st.integers(0, 10**6))
def test_infer_tree_reports_support_its_newick_supported_agrees_with(
    rows, method, tseed
):
    try:
        validate(rows)
        require_phylogenetic_signal(rows)
    except AlignmentError:
        return
    with mock.patch.object(engine, "_piqtree", _ScriptedEngine(rows, tseed)):
        res = server.infer_tree(
            fasta=_fasta(rows),
            support_method=method,
            replicates=bootstrap.default_replicates(method)
            if method == "ufboot"
            else 20,
        )
    support = res["support"]
    line = support["support_thresholds"]["supported"]
    assert all(0 <= c["support"] <= 1 for c in support["clades"])
    assert support["n_supported"] <= support["n_clades"]
    tips = set(rows)
    supported = {
        frozenset(c["taxa"]) for c in support["clades"] if c["support"] >= line
    }
    collapsed = make_tree(res["newick_supported"])
    assert set(collapsed.get_tip_names()) == tips
    assert canonical_splits(collapsed, tips) == supported
    assert set(make_tree(res["newick_with_support"]).get_tip_names()) == tips


# ------------------------------------------------------ simulate_alignment

LENGTHS = st.one_of(
    st.floats(0, 3).map("{:.3f}".format),
    st.sampled_from(["0", "-1", "nan", "inf", "-inf", "40", "1e308"]),
)


@_settings(60)
@given(
    st.one_of(
        newick_trees(min_taxa=3, lengths=LENGTHS),
        newick_trees(min_taxa=3, lengths=st.one_of(st.none(), LENGTHS)),
        st.lists(st.sampled_from(NEWICK_CHARS), max_size=20).map("".join),
    ),
    st.sampled_from(["JC", "LG", "bogus"]),
    st.one_of(st.integers(-2, 50), st.none(), st.floats(), st.text(max_size=2)),
)
def test_simulate_alignment_simulates_the_tree_it_returns_or_refuses(
    newick, model, length
):
    """Runs the real engine: its errors are what this property is about."""
    out = _refused_or(
        lambda: server.simulate_alignment(newick, model=model, length=length, seed=1)
    )
    if out is not None:
        true = make_tree(out["true_newick"])
        assert all(
            math.isfinite(e.length) and e.length >= 0
            for e in true.get_edge_vector(include_root=False)
        )
        assert set(parse_fasta(out["fasta"])) == set(true.get_tip_names())


def test_simulate_alignment_simulates_a_well_formed_tree():
    # Positive control for the property above.
    out = server.simulate_alignment("((a:0.1,b:0.1):0.1,c:0.1,d:0.1);", length=20)
    assert set(parse_fasta(out["fasta"])) == {"a", "b", "c", "d"}


# ------------------------------------------------------------- MAFFT output


@_settings(200)
@given(
    st.lists(st.sampled_from(list(">\nACGT-s01 \t")), max_size=40).map("".join),
    st.integers(-2, 2),
)
def test_mafft_output_is_an_alignment_of_the_input_or_a_named_failure(stdout, rc):
    seqs = {"a": "ACGT", "b": "ACG"}
    done = mock.Mock(returncode=rc, stdout=stdout, stderr="")
    with (
        mock.patch.object(msa, "find_mafft", lambda: "/usr/bin/mafft"),
        mock.patch.object(msa, "_run", lambda *a, **k: done),
    ):
        try:
            out = msa.align(seqs)
        except msa.MafftFailedError:
            return
    assert list(out) == ["a", "b"] and len({len(v) for v in out.values()}) == 1
    assert {k: v.replace("-", "") for k, v in out.items()} == seqs


def test_mafft_output_that_aligns_the_input_is_returned():
    # Positive control for the property above.
    # MAFFT is handed the records as s0, s1, ... and the names are restored.
    done = mock.Mock(returncode=0, stdout=">s0\nACGT\n>s1\nACG-\n", stderr="")
    with (
        mock.patch.object(msa, "find_mafft", lambda: "/usr/bin/mafft"),
        mock.patch.object(msa, "_run", lambda *a, **k: done),
    ):
        assert msa.align({"a": "ACGT", "b": "ACG"}) == {"a": "ACGT", "b": "ACG-"}


# --------------------------------------------------------------- file paths

PATH_CHARS = st.sampled_from(list("ab./~-_ \x00é") + ["\udcff"])


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    base = tmp_path_factory.mktemp("paths")
    (base / "a").write_text(">a\nACGT\n")
    (base / "b").mkdir()
    return str(base)


@_settings(200)
@given(st.lists(PATH_CHARS, max_size=12).map("".join), st.booleans())
def test_a_path_argument_is_read_or_refused(sandbox, raw, confined):
    """Read-only on whatever path is drawn: it may name anything, including
    `~user` forms and NUL bytes, but it only ever reads. Written paths stay
    inside the sandbox, since no character drawn for them is a separator."""
    roots.set_roots([sandbox] if confined else None)
    try:
        text = _refused_or(
            lambda: inputs.text_or_path(None, raw, "fasta", "fasta_path")
        )
        if text is not None:
            assert isinstance(text, str)
        name = raw.replace("/", "")
        if name:
            target = os.path.join(sandbox, name)
            existed = os.path.lexists(target)
            written = _refused_or(
                lambda: inputs.write_new_file(target, ">x\nA\n", "out_path")
            )
            if written is not None:
                assert not existed
                with open(written, encoding="utf-8") as fh:
                    assert fh.read() == ">x\nA\n"
                os.remove(written)
    finally:
        roots.set_roots(None)


def test_a_path_argument_inside_the_sandbox_is_read(sandbox):
    # Positive control for the property above.
    assert inputs.read_path(os.path.join(sandbox, "a"), "fasta_path") == ">a\nACGT\n"
