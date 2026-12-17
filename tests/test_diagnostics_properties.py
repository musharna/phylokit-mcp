"""Invariants of every advisory in `diagnostics`, over generated inputs, and the
saturation trigger against the real IQ-TREE.

The exact tests (`test_*_exact.py`, `test_poorly_resolved.py`,
`test_gappy_alignment.py`) pin each advisory whole at hand-picked boundaries.
These ask the other question: over many inputs no one picked, does each
advisory fire exactly when its documented condition holds, carry the records
that condition selects, and stay a JSON object an MCP client can read?

hypothesis is not a dev dependency, so the inputs are drawn from a seeded
`random.Random`: table-driven, reproducible, and each failure names the case.
Every `AlignmentStats` is measured by `summarise` and every `BootstrapResult`
built by `_summarise`, the builders the tools use, so no input is one a tool
could not produce. Supports are drawn on a 0.01 grid that includes both
support lines exactly, so the comparisons are tried on their boundaries.
"""

from __future__ import annotations

import json
import random

from phylokit_mcp.alignment import summarise
from phylokit_mcp.bootstrap import (
    NONPARAMETRIC,
    STRONG_SUPPORT,
    UFBOOT,
    UFBOOT_SUPPORT,
    WEAK_SUPPORT,
    BootstrapResult,
    CladeSupport,
    _summarise,
)
from phylokit_mcp.diagnostics import (
    POORLY_RESOLVED,
    THIN_INFORMATION,
    collect,
    conflicting_support,
    criteria_disagree,
    duplicate_sequences,
    gappy_alignment,
    model_choice_is_close,
    poorly_resolved,
    saturated_branch_lengths,
    thin_information,
    threads_not_pinned,
    unsupported_clades,
)

CASES = 300
# Tip names from the whole alphabet `validate` allows, chosen to look like
# branch lengths (`1e1`, `9.95`) so a reader keyed on anything but the `:`
# would count them.
NAMES = ["1e1", "9.95", "a-1", "x.9", "b_c", "T10", "E", "e5", "0", "Z.Z"]


def _result(rng: random.Random, n: int, method: str) -> BootstrapResult:
    """`n` clades of `method`. One draw in four puts the resolved share
    exactly on the 0.70 line, or one clade below it, when `n` allows."""
    if method == UFBOOT:
        replicates, line, strong = 1000, UFBOOT_SUPPORT, UFBOOT_SUPPORT
    else:
        replicates, line, strong = 100, WEAK_SUPPORT, STRONG_SUPPORT
    grid = [i / 100 for i in range(101)] + [line, line, POORLY_RESOLVED]
    if n % 10 == 0 and n and rng.random() < 0.25:
        k = n * 7 // 10 - rng.choice([0, 1])
        values = [line] * k + [round(line - 0.01, 2)] * (n - k)
    else:
        values = [rng.choice(grid) for _ in range(n)]
    clades = [CladeSupport([f"a{i}", f"b{i}"], v, True) for i, v in enumerate(values)]
    conflicting = [
        CladeSupport([f"c{i}", f"d{i}"], rng.choice([line, 0.8, 1.0]), False)
        for i in range(rng.choice([0, 0, 1, 3]))
    ]
    return _summarise(clades, conflicting, replicates, 1, method, line, strong)


def _stats(rng: random.Random):
    """A small alignment; one draw in five is built to hold exactly 10, or
    9, informative sites per taxon, the `thin_information` line."""
    n_taxa = rng.randint(4, 9)
    if rng.random() < 0.2:
        # Column: A in two taxa, C in the rest, so each one is informative.
        col = "AA" + "C" * (n_taxa - 2)
        width = n_taxa * rng.choice([9, 10])
        rows = {f"t{i}": col[i] * width + "A" for i in range(n_taxa)}
        stats = summarise(rows)
        assert stats.n_parsimony_informative == width
        return stats
    n_sites = rng.randint(1, 40)
    alphabet = rng.choice(["AC", "ACGT", "ACGT-", "A-?", "ACGT--??"])
    base = "".join(rng.choice(alphabet) for _ in range(n_sites))
    rows = {}
    for i in range(n_taxa):
        # Some rows copy an earlier one, so duplicate groups occur.
        if rows and rng.random() < 0.3:
            rows[f"t{i}"] = rng.choice(list(rows.values()))
        else:
            rows[f"t{i}"] = "".join(
                c if rng.random() < 0.5 else rng.choice(alphabet) for c in base
            )
    return summarise(rows)


def _is_advisory(w: object, code: str) -> None:
    """Every advisory is a JSON object with its own code and a message."""
    assert isinstance(w, dict), w
    assert w["code"] == code
    assert isinstance(w["message"], str) and w["message"]
    assert json.loads(json.dumps(w)) == w


def test_support_advisories_fire_exactly_on_their_documented_condition():
    """Over generated results of both methods: `unsupported_clades` lists
    exactly the clades below the result's own line, in the result's order;
    `poorly_resolved` fires exactly below 0.70 of clades resolved; and
    `conflicting_support` exactly when a conflicting clade exists, listing
    them all. A clade ON the line is supported in each."""
    rng = random.Random(20261215)
    for case in range(CASES):
        method = rng.choice([NONPARAMETRIC, UFBOOT])
        result = _result(rng, rng.choice([rng.randint(1, 25), 10, 20]), method)
        line = result.supported_at
        ctx = f"case {case}: {result}"

        weak = [c.as_dict() for c in result.clades if c.support < line]
        w = unsupported_clades(result)
        if weak:
            _is_advisory(w, "unsupported_clades")
            assert w["clades"] == weak, ctx
            assert w["message"].startswith(
                f"{len(weak)} of {result.n_ml_clades} clades in this tree fall "
                f"below {line:.2f} "
            ), ctx
        else:
            assert w is None, ctx

        fraction = result.n_supported / result.n_ml_clades
        w = poorly_resolved(result)
        if fraction < POORLY_RESOLVED:
            _is_advisory(w, "poorly_resolved")
            assert w["fraction_resolved"] == round(fraction, 3), ctx
        else:
            assert w is None, ctx

        w = conflicting_support(result)
        if result.conflicting_clades:
            _is_advisory(w, "conflicting_support")
            assert w["clades"] == [c.as_dict() for c in result.conflicting_clades]
        else:
            assert w is None, ctx


def test_alignment_advisories_fire_exactly_on_their_documented_condition():
    """Over generated alignments, with and without a result: `thin_information`
    fires exactly below 10 informative sites per taxon AND (no result, or some
    clade below the line); `duplicate_sequences` exactly when `summarise`
    found a group, passing the groups on; `gappy_alignment` exactly at half
    the characters missing or more."""
    rng = random.Random(1215)
    fired = {"thin_information": 0, "duplicate_sequences": 0, "gappy_alignment": 0}
    for case in range(CASES):
        stats = _stats(rng)
        result = (
            None
            if rng.random() < 0.4
            else _result(rng, rng.randint(0, 6), rng.choice([NONPARAMETRIC, UFBOOT]))
        )
        ctx = f"case {case}: {stats} {result}"

        thin = stats.n_parsimony_informative / stats.n_taxa < THIN_INFORMATION
        unexplained = result is None or any(
            c.support < result.supported_at for c in result.clades
        )
        w = thin_information(stats, result)
        if thin and unexplained:
            _is_advisory(w, "thin_information")
            assert w["n_parsimony_informative"] == stats.n_parsimony_informative
            assert w["n_sites"] == stats.n_sites, ctx
            tail = "Expect low support" if result is None else "At least one clade"
            assert tail in w["message"], ctx
            fired["thin_information"] += 1
        else:
            assert w is None, ctx

        w = duplicate_sequences(stats)
        if stats.duplicate_sequences:
            _is_advisory(w, "duplicate_sequences")
            assert w["groups"] == stats.duplicate_sequences, ctx
            fired["duplicate_sequences"] += 1
        else:
            assert w is None, ctx

        w = gappy_alignment(stats)
        if stats.fraction_gaps >= 0.5:
            _is_advisory(w, "gappy_alignment")
            assert w["fraction_gaps"] == stats.fraction_gaps, ctx
            fired["gappy_alignment"] += 1
        else:
            assert w is None, ctx
    # The generator reaches both sides of every condition.
    assert all(0 < n < CASES for n in fired.values()), fired


def _random_tree(rng: random.Random, names: list[str]) -> str:
    """A random binary Newick over `names`, each length written one of the
    ways a float can be (plain, exponent in either case, signed exponent,
    integer), about a fifth of them at or past the 9.9 trigger."""

    def length() -> str:
        v = rng.choice(
            [
                rng.uniform(0, 2),
                rng.uniform(9.8, 10.0),
                rng.choice([9.9, 10.0, 9.8999999, 1e-06, 0.0, 12.5, 100.0]),
            ]
        )
        style = rng.choice(["{!r}", "{:.10f}", "{:e}", "{:E}", "{:g}", "{:.0f}"])
        return style.format(v)

    nodes = [f"{nm}:{length()}" for nm in names]
    while len(nodes) > 2:
        a = nodes.pop(rng.randrange(len(nodes)))
        b = nodes.pop(rng.randrange(len(nodes)))
        nodes.append(f"({a},{b}):{length()}")
    return f"({nodes[0]},{nodes[1]});"


def test_saturation_counts_every_branch_at_the_trigger_as_cogent3_reads_it():
    """Over generated trees, written once by hand in mixed float styles and
    once by cogent3's own writer (the one `infer_tree` uses), the advisory
    counts exactly the edges whose length cogent3 parses as 9.9 or more and
    names the largest. Tip names that look like numbers are never counted."""
    from cogent3 import make_tree

    rng = random.Random(9)
    fired = 0
    for case in range(CASES):
        names = rng.sample(NAMES, rng.randint(4, len(NAMES)))
        text = _random_tree(rng, names)
        tree = make_tree(treestring=text, underscore_unmunge=False)
        lengths = [e.length for e in tree.get_edge_vector(include_root=False)]
        hit = [x for x in lengths if x >= 9.9]
        for newick in (text, tree.get_newick(with_distances=True)):
            w = saturated_branch_lengths(newick)
            if hit:
                _is_advisory(w, "saturated_branch_lengths")
                assert w["n_saturated"] == len(hit), f"case {case}: {newick}"
                assert w["max_branch_length"] == max(hit), f"case {case}: {newick}"
            else:
                assert w is None, f"case {case}: {newick}"
        fired += bool(hit)
    assert 0 < fired < CASES


def test_model_advisories_key_on_the_measurement_fields_only():
    """`model_choice_is_close` fires exactly when some model is within the
    margin (an empty or missing list is silence); `criteria_disagree` exactly
    when `criteria_agree` is False (a missing key is agreement)."""
    table = [
        ({"best_model": "HKY", "indistinguishable_from_best": ["K80"]}, True),
        ({"best_model": "HKY", "indistinguishable_from_best": ["K80", "F81"]}, True),
        ({"best_model": "HKY", "indistinguishable_from_best": []}, False),
        ({"best_model": "HKY", "indistinguishable_from_best": None}, False),
        ({"best_model": "HKY"}, False),
    ]
    for selection, close in table:
        w = model_choice_is_close(selection)
        if close:
            _is_advisory(w, "model_choice_is_close")
            assert w["models"] == selection["indistinguishable_from_best"]
        else:
            assert w is None, selection

    by = {"AIC": "GTR", "AICc": "GTR", "BIC": "HKY"}
    for selection, disagree in [
        ({"criteria_agree": False, "best_by_criterion": by}, True),
        ({"criteria_agree": True, "best_by_criterion": by}, False),
        ({"best_by_criterion": by}, False),
    ]:
        w = criteria_disagree(selection)
        if disagree:
            _is_advisory(w, "criteria_disagree")
            assert w["best_by_criterion"] == by
            assert str(by) in w["message"]
        else:
            assert w is None, selection

    assert threads_not_pinned(True) is None
    _is_advisory(threads_not_pinned(False), "threads_not_pinned")


ORDER = [
    "saturated_branch_lengths",
    "thin_information",
    "duplicate_sequences",
    "gappy_alignment",
    "poorly_resolved",
    "unsupported_clades",
    "conflicting_support",
    "model_choice_is_close",
    "criteria_disagree",
    "threads_not_pinned",
]


def test_collect_is_the_firing_advisories_in_order_and_nothing_else():
    """Over generated combinations of inputs, `collect` returns exactly the
    advisories that fire for the inputs given, each once, in the documented
    order, with no None among them, and the whole list survives JSON."""
    rng = random.Random(42)
    for case in range(CASES):
        stats = _stats(rng) if rng.random() < 0.7 else None
        result = (
            _result(rng, rng.randint(1, 10), rng.choice([NONPARAMETRIC, UFBOOT]))
            if rng.random() < 0.7
            else None
        )
        selection = (
            {
                "best_model": "HKY",
                "indistinguishable_from_best": rng.choice([[], ["K80"]]),
                "best_by_criterion": {"AIC": "HKY", "BIC": "K80"},
                "criteria_agree": rng.choice([True, False]),
            }
            if rng.random() < 0.5
            else None
        )
        newick = (
            _random_tree(rng, rng.sample(NAMES, 4))
            if rng.random() < 0.5
            else rng.choice([None, ""])
        )
        pinned = rng.choice([True, False])

        expected = []
        if newick:
            expected.append(saturated_branch_lengths(newick))
        if stats is not None:
            expected += [
                thin_information(stats, result),
                duplicate_sequences(stats),
                gappy_alignment(stats),
            ]
        if result is not None:
            expected += [
                poorly_resolved(result),
                unsupported_clades(result),
                conflicting_support(result),
            ]
        if selection is not None:
            expected += [model_choice_is_close(selection), criteria_disagree(selection)]
        expected.append(threads_not_pinned(pinned))
        expected = [w for w in expected if w is not None]

        got = collect(
            stats=stats,
            result=result,
            selection=selection,
            pinned=pinned,
            newick=newick,
        )
        assert got == expected, f"case {case}"
        codes = [w["code"] for w in got]
        assert codes == sorted(codes, key=ORDER.index), f"case {case}: {codes}"
        assert len(set(codes)) == len(codes)
        assert ("threads_not_pinned" in codes) is (not pinned)
        assert json.loads(json.dumps(got)) == got


def test_the_real_engine_stops_a_branch_at_the_ceiling_the_advisory_names():
    """System boundary: the 9.9 trigger and the stated ceiling of 10 are
    beliefs about IQ-TREE, so they are checked against it. Four rows in two
    near-identical pairs carry signal; two more are random, so IQ-TREE has no
    finite length that fits them and stops at its bound. The advisory must
    fire on `infer_tree`'s own Newick, first in its warnings, and every length
    it counts must sit in [9.9, 10.0]: a longer one means the ceiling moved
    and the message's "at least 10.0" is wrong.

    Positive control in the same run: the near-identical pairs' tips are
    short, and are not counted."""
    from cogent3 import make_tree

    from phylokit_mcp.server import infer_tree

    rng = random.Random(5)
    a = "".join(rng.choice("ACGT") for _ in range(300))
    b = "".join(rng.choice("ACGT") for _ in range(300))

    def near(s: str) -> str:
        return "".join(rng.choice("ACGT") if rng.random() < 0.02 else c for c in s)

    seqs = {"t0": near(a), "t1": near(a), "t2": near(b), "t3": near(b)}
    for nm in ("t4", "t5"):
        seqs[nm] = "".join(rng.choice("ACGT") for _ in range(300))
    fasta = "".join(f">{k}\n{v}\n" for k, v in seqs.items())

    r = infer_tree(fasta=fasta, model="JC", support_method="ufboot", replicates=1000)
    tree = make_tree(treestring=r["newick"], underscore_unmunge=False)
    lengths = {e.name: e.length for e in tree.get_edge_vector(include_root=False)}
    hit = [x for x in lengths.values() if x >= 9.9]
    assert hit, lengths
    assert all(x <= 10.0 for x in lengths.values()), lengths
    assert r["warnings"][0] == saturated_branch_lengths(r["newick"])
    assert r["warnings"][0]["n_saturated"] == len(hit)
    assert all(lengths[nm] < 1.0 for nm in ("t0", "t1", "t2", "t3")), lengths
