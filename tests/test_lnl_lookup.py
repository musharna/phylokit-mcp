"""The log-likelihood of a tree search is found even when IQ-TREE's final tree
drifts from its own candidate-set entry.

piqtree 0.8.3 (and 0.8.4) reads the lnL of the tree it returns by finding that
tree in IQ-TREE's CandidateSet, comparing every branch length with `==`. IQ-TREE
reads the wall clock during its search (engine.py), and now and then the final
tree's lengths differ from its candidate's in the last digits. piqtree then
raises `ParseIqTreeError: IQ-TREE output is malformed, likelihood not found`,
which an MCP caller sees as `Error executing tool infer_tree`. Measured on the
replicate below: about 1 call in 20. CI on #204 failed on it.

`engine.build_tree` keeps piqtree's own call as the normal path. Only on that
exact error does it search again and take the lnL from the candidate whose
unrooted topology is the final tree's.
"""

from __future__ import annotations

import math

import pytest
import yaml
from piqtree.exceptions import ParseIqTreeError
from piqtree.iqtree import _tree as iq

from phylokit_mcp import engine
from phylokit_mcp.alignment import to_cogent3
from phylokit_mcp.inference import build_ml_tree, tree_log_likelihood
from phylokit_mcp.splits import canonical_splits

# Bootstrap replicate 2 of seed 1 on the rows of
# test_audit_boundaries.py::test_declared_protein_of_dna_letters_is_bootstrapped_as_protein,
# the replicate that failed in CI. Protein, LG.
REPLICATE = {
    "a": "GTTAAGATAGTCCCAGCGAGATGCAGGCACTTACATC",
    "b": "GTTAAGATAGTCACAGCGAGATGCAGGCAATTAAATC",
    "c": "GATACGATTGTCCCAGCGAGATGCAGGCTCTTACCTC",
    "d": "GATACGATTGTCACAGCGAGTTGCAGGCTATTAACTC",
    "e": "GATTCGTTTCACCCACCGAGTTGCAGGGTCTAACCAC",
    "f": "GATTCGTTTCACACACCGAGATGCAGGGTATAAACAC",
}
TIPS = set(REPLICATE)

# An iteration bound, not a time budget. Measured on main: the first failure
# came at call 14, 34 and 37 of three runs (~5% per call), so 400 calls miss it
# with probability about 0.95**400, 1e-9.
MAX_CALLS = 400

# Written out, not imported from engine: a test that read the text from the
# module would agree with whatever it held. This copy and `engine.LNL_NOT_FOUND`
# are each checked against the message piqtree itself raises (in
# test_the_lnl_is_read_from_the_candidate_with_the_final_topology), so a
# rewording on either side fails there by name.
LNL_NOT_FOUND = "IQ-TREE output is malformed, likelihood not found."


def test_a_search_whose_final_tree_drifts_from_its_candidate_still_returns(
    monkeypatch,
):
    """Seen failing on main: `build_ml_tree` raised ParseIqTreeError
    ('likelihood not found') within the loop."""
    pt = engine.piqtree()
    real = pt.build_tree
    raw_failures: list[str] = []

    def watched(*args, **kwargs):
        try:
            return real(*args, **kwargs)
        except ParseIqTreeError as exc:
            raw_failures.append(str(exc))
            raise

    monkeypatch.setattr(pt, "build_tree", watched)

    # Positive control: a call piqtree answers itself. Bounded like the loop
    # below: if piqtree's own lookup failed on every call, an unbounded wait
    # here would hang the run instead of reporting it.
    normal = None
    for _ in range(MAX_CALLS):
        n_before = len(raw_failures)
        tree = build_ml_tree(REPLICATE, "LG", seed=1, moltype="protein")
        if len(raw_failures) == n_before:
            normal = tree
            break
    assert normal is not None, (
        f"piqtree's own lookup failed on all {MAX_CALLS} calls "
        f"({len(raw_failures)} raw failures, the last {raw_failures[-1]!r}), so "
        "no tree from the normal path exists to compare a recovered one with"
    )
    normal_splits = canonical_splits(normal, TIPS)
    normal_lnl = tree_log_likelihood(normal)

    recovered = None
    for _ in range(MAX_CALLS):
        n_before = len(raw_failures)
        tree = build_ml_tree(REPLICATE, "LG", seed=1, moltype="protein")
        assert sorted(tree.get_tip_names()) == sorted(TIPS)
        assert math.isfinite(tree_log_likelihood(tree))
        if len(raw_failures) > n_before:
            recovered = tree
            break
    assert recovered is not None, (
        f"piqtree's lookup never failed in {MAX_CALLS} calls, so this host did not "
        "reach the path under test"
    )
    assert raw_failures[-1] == LNL_NOT_FOUND
    # The recovered tree is the same answer as the normal path: same topology,
    # an lnL equal up to the clock drift in its last digits.
    assert canonical_splits(recovered, TIPS) == normal_splits
    assert tree_log_likelihood(recovered) == pytest.approx(normal_lnl, abs=1e-3)
    assert recovered.params["model"] == normal.params["model"]


def _real_yaml() -> dict:
    """A real IQ-TREE search on REPLICATE, as piqtree receives it, whose final
    tree agrees with its candidate: one search in about 20 drifts on its own
    (the bug above), and a single search made the positive control below fail
    that often (CI on #214). Bounded like the loops above. Only the drift's
    own error is retried, as `engine.build_tree` retries only it: any other
    ParseIqTreeError is a different fault and is raised, not counted as drift."""
    aln = to_cogent3(REPLICATE, "protein")
    names = list(aln.names)
    seqs = [str(s) for s in aln.iter_seqs(names)]
    for _ in range(MAX_CALLS):
        tree_yaml = yaml.safe_load(
            iq.iq_build_tree(names, seqs, "LG", 1, 0, 1, "-st AA")
        )
        try:
            iq._process_tree_yaml(tree_yaml, list("abcdef"), iq.make_model("LG"))
        except ParseIqTreeError as exc:
            if str(exc) != LNL_NOT_FOUND:
                raise
            continue
        return tree_yaml
    pytest.fail(
        f"every one of {MAX_CALLS} real searches drifted from its candidate "
        f"(piqtree raised {LNL_NOT_FOUND!r} for each), so no agreeing output "
        "exists to drift by hand"
    )


def _best(tree_yaml: dict) -> tuple[float, str]:
    best = max(
        (c.split(" ") for c in tree_yaml["CandidateSet"].values()),
        key=lambda c: float(c[0]),
    )
    return float(best[0]), best[1]


def test_the_lnl_is_read_from_the_candidate_with_the_final_topology():
    """Deterministic: the drift is applied by hand to a real search's output."""
    tree_yaml = _real_yaml()
    lnl, cand = _best(tree_yaml)
    # Positive control: on output that agrees, piqtree finds the lnL itself.
    assert iq._process_tree_yaml(tree_yaml, list("abcdef"), iq.make_model("LG"))
    # Make the final tree the best candidate with its last edge moved in the
    # 7th digit, as the clock does; piqtree's exact match then fails.
    assert cand.endswith(");")
    head, last_length = cand[: -len(");")].rsplit(":", 1)
    drifted_newick = f"{head}:{float(last_length) * (1 + 1e-6):.10f});"
    assert drifted_newick != cand
    drifted = dict(tree_yaml, PhyloTree={"newick": drifted_newick})
    with pytest.raises(ParseIqTreeError) as exc:
        iq._process_tree_yaml(drifted, list("abcdef"), iq.make_model("LG"))
    assert str(exc.value) == LNL_NOT_FOUND
    assert engine.LNL_NOT_FOUND == str(exc.value), (
        "engine.build_tree recovers only from this exact text, and it is no "
        "longer the message piqtree raises"
    )

    matched = engine.match_final_topology(drifted)
    tree = iq._process_tree_yaml(matched, list("abcdef"), iq.make_model("LG"))
    assert tree.params["lnL"] == lnl
    # The tree returned is IQ-TREE's final tree, lengths and all.
    assert matched["PhyloTree"]["newick"] == drifted_newick

    # A final tree whose topology no candidate has is still refused: the lnL
    # of some other tree is never reported for it.
    others = [
        c.split(" ")[1]
        for c in tree_yaml["CandidateSet"].values()
        if c.split(" ")[1] != cand
    ]
    assert others, "the search kept one candidate; no other topology to test with"
    lonely = dict(tree_yaml, CandidateSet={0: f"{lnl} {others[0]}"})
    lonely["PhyloTree"] = {"newick": drifted_newick}
    with pytest.raises(ParseIqTreeError) as none:
        engine.match_final_topology(lonely)
    assert str(none.value) == (
        f"{LNL_NOT_FOUND} 0 of IQ-TREE's 1 candidate trees have the final "
        "tree's topology; exactly one must."
    )

    # Two candidates with the final tree's topology are refused too: which
    # lnL belongs to it cannot be told, so neither is reported. IQ-TREE keeps
    # one per topology; this is the guard if it ever does not.
    twice = dict(
        tree_yaml,
        CandidateSet={0: f"{lnl} {cand}", 1: f"{lnl - 1.0} {cand}"},
        PhyloTree={"newick": drifted_newick},
    )
    with pytest.raises(ParseIqTreeError) as two:
        engine.match_final_topology(twice)
    assert str(two.value) == (
        f"{LNL_NOT_FOUND} 2 of IQ-TREE's 2 candidate trees have the final "
        "tree's topology; exactly one must."
    )


def test_any_other_parse_error_is_not_retried(monkeypatch):
    """Only piqtree's exact lookup message triggers the second search."""
    pt = engine.piqtree()
    calls = []

    def broken(*args, **kwargs):
        calls.append(kwargs)
        raise ParseIqTreeError("IQ-TREE output is malformed, something else.")

    monkeypatch.setattr(pt, "build_tree", broken)
    monkeypatch.setattr(
        engine,
        "_search_again",
        lambda *a, **k: pytest.fail("searched again on another parse error"),
    )
    with pytest.raises(ParseIqTreeError) as exc:
        build_ml_tree(REPLICATE, "LG", seed=1, moltype="protein")
    assert str(exc.value) == "IQ-TREE output is malformed, something else."
    assert len(calls) == 1
    # Positive control: with piqtree's own call restored, the same request
    # returns a tree.
    monkeypatch.undo()
    tree = build_ml_tree(REPLICATE, "LG", seed=1, moltype="protein")
    assert sorted(tree.get_tip_names()) == sorted(TIPS)


def test_the_test_helper_retries_only_the_drift_and_raises_any_other_error(
    monkeypatch,
):
    """`_real_yaml` retries a real search only on the drift's own error, as
    `engine.build_tree` does (test above): another ParseIqTreeError from
    piqtree's lookup propagates from the first search, not counted as drift.
    The real engine runs throughout; only piqtree's lookup is wrapped."""
    real_lookup = iq._process_tree_yaml
    raised: list[str] = []
    lookups: list[int] = []

    def raising_first(message: str):
        def lookup(*args, **kwargs):
            lookups.append(1)
            if not raised:
                raised.append(message)
                raise ParseIqTreeError(message)
            return real_lookup(*args, **kwargs)

        return lookup

    other = "IQ-TREE output is malformed, something else."
    monkeypatch.setattr(iq, "_process_tree_yaml", raising_first(other))
    with pytest.raises(ParseIqTreeError) as exc:
        _real_yaml()
    assert str(exc.value) == other
    assert len(lookups) == 1  # not retried

    # Positive control: the drift's own error is retried, and the search
    # returned is one piqtree's real lookup accepts.
    raised.clear()
    lookups.clear()
    monkeypatch.setattr(iq, "_process_tree_yaml", raising_first(LNL_NOT_FOUND))
    tree_yaml = _real_yaml()
    assert raised == [LNL_NOT_FOUND]
    assert len(lookups) >= 2
    assert real_lookup(tree_yaml, list("abcdef"), iq.make_model("LG"))
