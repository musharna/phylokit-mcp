"""Reproducibility audit: the same arguments give byte-identical replies.

Every reply is compared WHOLE, as the JSON a client receives, across fresh
interpreters that differ in what should not matter:

- `PYTHONHASHSEED`, which reorders every `set` and `frozenset` of strings. The
  splits, tip sets, rejected-character sets and duplicate-name counts all pass
  through one before reaching a reply; only a `sorted` keeps that order out.
- The wall clock, through an `LD_PRELOAD` shim of `gettimeofday` (the one clock
  IQ-TREE's drift was traced to; `tests/test_support.py` has the measurement).
  Two shims, each deterministic: one frozen and one that steps the microseconds
  on every read. A reply that differs between them depends on the clock. One
  that is identical under both, and under the real clock, does not.

What the server already discloses as clock-dependent (`infer_tree`'s branch
lengths and log-likelihood, UFBoot2 support) is tested in `test_support.py` and
is not re-tested here. With the clock frozen, `infer_tree` is checked whole.

One defect is kept as a strict xfail: `select_substitution_model`'s reply moves
with the clock (the best model at a fixed seed is TPM2 under one clock and
TPM2u under the other), while its `seed` is documented as fixing the search and
its reply, unlike `infer_tree`'s, carries no `reproducibility` disclosure.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from phylokit_mcp import bootstrap
from phylokit_mcp.alignment import parse_fasta
from phylokit_mcp.newick import parse_newick
from tests.conftest import TRUE_NEWICK

# The repository root. Children start here, not in a temporary directory:
# under mutmut that is where its configuration is found (LESSONS, 2026-12-14).
_ROOT = Path(__file__).resolve().parents[1]

# One fresh interpreter, one task, one JSON line on stdout: the reply or
# replies exactly as the tool functions return them. argv[1] names the task.
_CHILD = r"""
import json, sys
from phylokit_mcp import server as S

NW = (
    "(((A:0.05,B:0.05):0.05,(C:0.05,D:0.05):0.05):0.05,(E:0.05,F:0.05):0.05,G:0.1);"
)


def refusal(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError as exc:
        return [type(exc).__name__, str(exc)]
    raise SystemExit(f"{fn.__name__} did not refuse")


task = sys.argv[1]
if task == "compare":
    out = S.compare_trees(
        "(a,(b,(c,(d,(e,(f,(g,(h,(z9,(y8,x7))))))))));",
        "(a,(c,(e,(g,(b,(d,(f,(h,(q1,p2)))))))));",
    )
elif task == "refusals":
    bad = "EFIJLOPQZ!X"
    out = [
        refusal(
            S.infer_tree,
            "".join(f">t{i}\n{'ACGT' * 3}{bad}\n" for i in range(4)),
            model="JC",
            replicates=20,
        ),
        refusal(
            S.infer_tree,
            "".join(
                f">n{c}\n{'ACGT' * (1 + i % 3)}\n" for i, c in enumerate("qwertyuiop")
            ),
            model="JC",
            replicates=20,
        ),
        refusal(
            S.compare_trees,
            "(" + ",".join(f"{c},{c}" for c in "zyxwvutsrq") + ");",
            "(a,b,c,d);",
        ),
        refusal(
            S.map_positions,
            True,
            "nope",
            column=1,
            fasta="".join(
                f">{c}{i}\nACGT\n" for i, c in enumerate("zyxwvutsrqponmlkjihgfedcba")
            ),
        ),
    ]
elif task == "simulate":
    out = [
        S.simulate_alignment(NW, "JC", 60, 42),
        S.simulate_alignment(NW, "HKY{2.0}+G4{0.5}", 200, 3),
    ]
elif task == "align":
    fasta = (
        ">s1\nATGCGTACGTTAGCATGCATGCAAAT\n>s2\nATGCGTACCGTTAGCATGCATGCAT\n"
        ">s3\nATGCTACGTTAGCAGGCATGCAAAT\n>s4\nATGCGTACGTAGCATGCATGCTAAAT\n"
        ">s5\nATGGGTACGTTAGCATCATGCAAATGG\n"
    )
    out = [
        S.align_sequences(fasta),
        S.map_positions(False, "s1", 10, fasta=fasta),
    ]
elif task == "infer":
    fasta = S.simulate_alignment(NW, "JC", 60, 42)["fasta"]
    out = [S.infer_tree(fasta, model="JC", replicates=20, seed=s) for s in (7, 8)]
elif task == "select":
    # Simulation seed 9 is an alignment whose best model moves with the clock;
    # 42 is the suite's `hard_alignment`, whose ranked numbers move.
    out = [
        S.select_substitution_model(
            S.simulate_alignment(NW, "JC", 60, sim)["fasta"], seed=1, top_n=1000
        )
        for sim in (9, 42)
    ]
else:
    raise SystemExit(f"unknown task {task!r}")
print(json.dumps(out))
"""

_FROZEN_C = """
#include <sys/time.h>
int gettimeofday(struct timeval *tv, void *tz) {
    (void)tz; tv->tv_sec = 1000000000; tv->tv_usec = 123457; return 0;
}
"""

_STEPPING_C = """
#include <sys/time.h>
static long n = 0;
int gettimeofday(struct timeval *tv, void *tz) {
    (void)tz; n++; tv->tv_sec = 1000000000;
    tv->tv_usec = (104729L + n * 7919L) % 1000000L; return 0;
}
"""


@pytest.fixture(scope="module")
def clocks(tmp_path_factory) -> dict[str, str]:
    """`gettimeofday` shims by name, as `LD_PRELOAD` values; "real" is none."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler to build the clock shims")
    out = {"real": ""}
    where = tmp_path_factory.mktemp("clocks")
    for name, source in (("frozen", _FROZEN_C), ("stepping", _STEPPING_C)):
        src, lib = where / f"{name}.c", where / f"{name}.so"
        src.write_text(source)
        subprocess.run([cc, "-shared", "-fPIC", "-o", str(lib), str(src)], check=True)
        out[name] = str(lib)
    return out


def _child(task: str, hashseed: int, preload: str = "") -> str:
    """The reply text of `task`, from a fresh interpreter."""
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed)}
    env.pop("LD_PRELOAD", None)
    if preload:
        env["LD_PRELOAD"] = preload
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, task],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        cwd=_ROOT,
        check=False,  # the returncode is checked below, with stderr
    )
    if proc.returncode != 0:
        pytest.fail(f"{task} child failed:\n{proc.stderr[-3000:]}")
    return proc.stdout.strip().splitlines()[-1]


def _children(runs: list[tuple[str, int, str]]) -> list[str]:
    """Several `_child` runs, at most three at a time."""
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(lambda r: _child(*r), runs))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_compare_trees_reply_is_one_text_whatever_the_hash_seed():
    """Splits and tip sets are frozensets; the reply lists them in name order.

    Three fresh interpreters with different hash seeds must send the same
    bytes, and those bytes are the hand-counted answer: A is the caterpillar
    a..h, B the caterpillar a,c,e,g,b,d,f,h, so no clade is shared and all
    five of each tree's splits differ (RF 10 of a possible 10). The extra tips
    are listed in name order, not the order written.
    """
    replies = _children([("compare", seed, "") for seed in (0, 1, 4242)])
    assert len(set(replies)) == 1, "compare_trees' reply depends on PYTHONHASHSEED"
    assert json.loads(replies[0]) == {
        "robinson_foulds": 10,
        "normalised_robinson_foulds": 1.0,
        "identical_topology": False,
        "n_shared_clades": 0,
        "only_in_a": ["c|d|e|f|g|h", "d|e|f|g|h", "e|f|g|h", "f|g|h", "g|h"],
        "only_in_b": ["b|d|e|f|g|h", "b|d|f|g|h", "b|d|f|h", "d|f|h", "f|h"],
        "shared_taxa": 8,
        "warnings": [
            {
                "code": "taxon_sets_differ",
                "message": (
                    "The two trees do not have the same taxa, so the distance is "
                    "computed on the shared subset only and is not comparable to "
                    "an RF distance between trees on the full taxon set."
                ),
                "only_in_a": ["x7", "y8", "z9"],
                "only_in_b": ["p2", "q1"],
            }
        ],
    }


def test_refusals_name_the_same_items_whatever_the_hash_seed():
    """Each refusal that lists items from a set or a count cuts a SORTED list.

    The rejected characters (nine here, cut to eight), the names per length of
    a ragged alignment (cut to four), the repeated tips of a tree (ten, cut to
    eight) and the names offered for an unknown sequence (26, cut to 20) each
    come from a set or a dict. Unsorted, the cut would keep a different subset
    on each hash seed, and a caller comparing two refusals would see two
    different inputs. The exact text is the positive control: each refusal is
    the deliberate type, not a crash, and names the expected first items.
    """
    replies = _children([("refusals", seed, "") for seed in (0, 1, 4242)])
    assert len(set(replies)) == 1, "a refusal's text depends on PYTHONHASHSEED"
    chars, ragged, dupes, names = json.loads(replies[0])
    assert chars == [
        "AlignmentError",
        (
            "Unrecognised characters for dna: ['!', 'E', 'F', 'I', 'J', 'L', 'O', 'P']."
            " If this is a protein alignment, pass sequence_type='protein': the "
            "molecule type is declared, never guessed, because an alignment of only "
            "A/C/G/T is a valid protein alignment too and guessing wrong silently "
            "fits the wrong substitution model."
        ),
    ]
    assert ragged == [
        "AlignmentError",
        (
            "Sequences are not all the same length, so this is not an alignment. "
            "Lengths present — 4 sites: np, nq, nr, nu; 8 sites: ni, nt, nw; "
            "12 sites: ne, no, ny. If they are unaligned, run align_sequences first; "
            "the tree tools will not guess an alignment."
        ),
    ]
    assert dupes == [
        "TreeInputError",
        (
            "newick_a names the same tip more than once: "
            "['q', 'r', 's', 't', 'u', 'v', 'w', 'x']. A tree cannot hold one taxon "
            "at two places; the parser would otherwise rename the repeat (e.g. 'a' "
            "-> 'a.2') and the result would describe a taxon that is not in your data."
        ),
    ]
    assert names == [
        "AlignmentError",
        (
            "No sequence named 'nope'. Names: ['a25', 'b24', 'c23', 'd22', 'e21', "
            "'f20', 'g19', 'h18', 'i17', 'j16', 'k15', 'l14', 'm13', 'n12', 'o11', "
            "'p10', 'q9', 'r8', 's7', 't6'] ..."
        ),
    ]


def test_simulate_alignment_is_one_text_under_any_clock_and_hash_seed(clocks):
    """AliSim's output is fixed by the seed alone: no clock reaches it.

    Unlike the tree search, measured: frozen, stepping and the real clock, on
    three hash seeds, give one reply, and its FASTA is the one pinned here. The
    positive control is that the pinned values differ between the two
    simulations (seed, model and length all change), so the comparison can
    see a different alignment.
    """
    replies = _children(
        [
            ("simulate", 0, clocks["frozen"]),
            ("simulate", 1, clocks["stepping"]),
            ("simulate", 4242, clocks["real"]),
        ]
    )
    assert len(set(replies)) == 1, "simulate_alignment's reply moved"
    jc, hky = json.loads(replies[0])
    assert [jc["seed"], hky["seed"]] == [42, 3]
    assert _sha(jc["fasta"]) == (
        "f46ec6080cdb1192c96c7de9955add5143732f27638780712f93c470c3278a5c"
    )
    assert _sha(hky["fasta"]) == (
        "5331d6a95d339ac824e18aacc2fa5579a9edccfbbfeae18cd5825e18680e4489"
    )
    assert list(parse_fasta(jc["fasta"])) == list("ABCDEFG")


def test_align_sequences_and_map_positions_are_one_text_under_any_clock(clocks):
    """MAFFT runs single-threaded (`--thread 1`): its alignment is a constant.

    Three fresh interpreters on different hash seeds and clocks, driving the
    real MAFFT binary, return one reply, and its rows are the ones written out
    here. `map_positions` on unaligned input aligns again, so it must land on
    the same column.
    """
    replies = _children(
        [
            ("align", 0, clocks["frozen"]),
            ("align", 1, clocks["stepping"]),
            ("align", 4242, clocks["real"]),
        ]
    )
    assert len(set(replies)) == 1, "align_sequences' reply moved"
    aligned, mapped = json.loads(replies[0])
    assert aligned["fasta"] == (
        ">s1\nATGCGTA-CGTTAGCATGCATGCAAAT--\n"
        ">s2\nATGCGTACCGTTAGCATGCATGCAT----\n"
        ">s3\nATGC-TA-CGTTAGCAGGCATGCAAAT--\n"
        ">s4\nATGCGTA-CG-TAGCATGCATGCTAAAT-\n"
        ">s5\nATGGGTA-CGTTAGCAT-CATGCAAATGG\n"
    )
    # Residue 10 of s1 is its 'T' in column 11 (s1 has one gap before it).
    assert mapped["column"] == 11
    assert mapped["rows"]["s1"]["position"] == 10
    assert mapped["rows"]["s4"]["position"] is None  # s4 has a gap there


def test_infer_tree_with_the_clock_frozen_is_one_text_whatever_the_hash_seed(
    clocks,
):
    """With the clock frozen, all of `infer_tree`'s reply is a constant.

    `test_support.py` compares the newick, log-likelihood and support under a
    frozen clock. This compares every key, in the order sent, across hash
    seeds: the clade lists, `newick_supported` (built from a set of splits),
    the warnings and their clade lists. The positive control is in the same
    reply: seed 8 draws different columns from seed 7, and its support and
    supported tree differ.
    """
    replies = _children(
        [("infer", 0, clocks["frozen"]), ("infer", 1, clocks["frozen"])]
    )
    assert replies[0] == replies[1], "infer_tree's reply depends on PYTHONHASHSEED"
    seven, eight = json.loads(replies[0])
    assert [seven["support"]["seed"], eight["support"]["seed"]] == [7, 8]
    assert seven["support"] != eight["support"]
    assert seven["newick_topology"] == "(A,B,(((C,D),G),(E,F)));"
    assert seven["newick_supported"] == "(((C,D),(E,F),G),A,B);"
    # Clades best first; C|D|G, the false clade of this 60-site fixture, last.
    assert [c["clade"] for c in seven["support"]["clades"]] == [
        "C|D|E|F|G",
        "C|D",
        "E|F",
        "C|D|G",
    ]
    # Seed 8's draws put C|D|G over the line, so its supported tree differs.
    assert eight["newick_supported"] == "((((C,D),G),(E,F)),A,B);"


def test_bootstrap_column_draws_are_fixed_by_the_seed(fasta_hard, monkeypatch):
    """`bootstrap_resampling_exact: True` holds: the seed fixes every replicate.

    The engine is replaced by a recorder that returns the ML tree, so what is
    compared is exactly what the bootstrap handed IQ-TREE: 20 resampled
    alignments, in order. They are the same on a repeat, and pinned by digest,
    so a numpy whose stream changed, or a seed no longer passed to
    `default_rng`, fails here. A different seed draws different columns.
    """
    seqs = parse_fasta(fasta_hard)
    ml = parse_newick(TRUE_NEWICK)
    seen: list[dict] = []

    class Recorder:
        def build_tree(self, aln, model, rand_seed, other_options):
            # Each replicate also states the declared type, as the ML step does.
            assert (model, rand_seed, other_options) == ("JC", seen_seed[0], "-st DNA")
            seen.append(aln.to_dict())
            return ml

    seen_seed = [7]
    monkeypatch.setattr(bootstrap, "piqtree", Recorder)

    def draws(seed: int) -> str:
        seen.clear()
        seen_seed[0] = seed
        result = bootstrap.bootstrap_support(seqs, ml, "JC", replicates=20, seed=seed)
        assert result.min_support == 1.0  # every replicate returned the ML tree
        return json.dumps(seen)

    first, again, other = draws(7), draws(7), draws(8)
    assert first == again
    assert first != other
    assert len(json.loads(first)) == 20
    assert _sha(first) == (
        "de4f6b12fa4e4aeeb74f27c1d8898ad91aae2d423813c2aa13dd840143e7d0f4"
    )


@pytest.fixture(scope="module")
def model_replies(clocks) -> dict[str, list[str]]:
    """`select_substitution_model` replies by clock, each on two hash seeds."""
    replies = _children(
        [
            ("select", 0, clocks["frozen"]),
            ("select", 1, clocks["frozen"]),
            ("select", 0, clocks["stepping"]),
            ("select", 2, clocks["stepping"]),
        ]
    )
    return {"frozen": replies[:2], "stepping": replies[2:]}


def test_model_selection_under_one_fixed_clock_is_one_text(model_replies):
    """The control for the xfail below: each clock alone gives one reply.

    So a difference between the two clocks is the clock's doing, not the hash
    seed's or the harness's. The reply is a ranking, not a refusal: every
    model ModelFinder fitted is listed, best first.
    """
    for clock, (a, b) in model_replies.items():
        assert a == b, f"under the {clock} clock the reply depends on PYTHONHASHSEED"
    for clock, (text, _) in model_replies.items():
        for reply in json.loads(text):
            assert reply["seed"] == 1
            assert reply["ranking"][0]["model"] == reply["best_model"], clock
            assert reply["n_models_compared"] == len(reply["ranking"])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "select_substitution_model's reply depends on the wall clock (best_model "
        "TPM2 vs TPM2u at seed 1) yet says the seed fixes the search and has no "
        "reproducibility disclosure"
    ),
)
def test_model_selection_is_fixed_by_its_arguments_or_says_it_is_not(model_replies):
    """`seed: Fixes the engine's search.` The measurement says it does not.

    ModelFinder reads the wall clock as the tree search does. Under a frozen
    and a stepping clock, the same alignment and seed give different replies:
    on simulation seed 9 the best model is TPM2 under one and TPM2u under the
    other, with `indistinguishable_from_best` and the warnings changing with
    it; on the suite's 60-site alignment, log-likelihoods and deltas move in
    the last printed digit. Under the real clock the same happens between two
    calls in one process (2 of 6 repeats, measured).

    `infer_tree` states the same limit in `reproducibility`. This tool must do
    one of the two: reply identically, or say that it does not. Controls run
    first (`model_replies` and the test above), and fail as errors rather than
    as this xfail: `raises=AssertionError` admits only the assertion below.
    """
    under_frozen = json.loads(model_replies["frozen"][0])
    under_stepping = json.loads(model_replies["stepping"][0])
    if under_frozen == under_stepping:
        return  # the reply is a function of its arguments: the claim holds
    for reply in (*under_frozen, *under_stepping):
        claim = reply.get("reproducibility") or {}
        assert claim.get("bit_exact_on_repeat_within_process") is False and (
            claim.get("deterministic_across_processes") is False
        ), (
            "same alignment, same seed, different reply, and no disclosure: "
            f"best_model {under_frozen[0]['best_model']} (frozen clock) vs "
            f"{under_stepping[0]['best_model']} (stepping clock)"
        )
