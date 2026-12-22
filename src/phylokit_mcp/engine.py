"""The IQ-TREE binding, and what can and cannot be made reproducible about it.

Threads are pinned before piqtree is imported. IQ-TREE parallelises the
likelihood evaluation, and floating-point addition is not associative, so the
order in which partial likelihoods are summed changes the last bits of the
log-likelihood — which changes which of two near-tied topologies wins. A run
that is not thread-pinned is not reproducible even with a fixed seed. Pinning is
necessary but NOT sufficient -- see the measurement below.
"""

from __future__ import annotations

import contextlib
import importlib
import numbers
import os
import signal
import threading
from collections.abc import Callable
from typing import Any

# Set BEFORE the import below. IQ-TREE reads these when its thread pool
# initialises, which happens at import, so setting them afterwards is a no-op
# that looks like it worked.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_INSTALL_HINT = (
    "phylokit-mcp needs piqtree, the official IQ-TREE Python bindings (IQ-TREE 3 in piqtree 0.8).\n"
    "Install it with:  pip install 'piqtree>=0.8,<0.9'\n"
    "piqtree publishes prebuilt wheels for Python 3.12+ on Linux and macOS; if "
    "pip is trying to build from source, check that your Python is 3.12 or newer."
)

_piqtree: Any = None


class PiqtreeUnavailableError(RuntimeError, ValueError):
    """piqtree cannot be imported. A refusal: the message is the instruction.

    A ValueError because that is what the server passes on to an MCP caller
    whole (as `msa.MafftUnavailableError` is for MAFFT); as a RuntimeError only,
    the install hint was masked as a crash. Still a RuntimeError for code that
    catches it as one.
    """


def piqtree() -> Any:
    """The piqtree module, with an install error that names the fix.

    Imported through a function rather than at module scope so that an import
    sorter cannot hoist it above the thread pinning above, which would silently
    remove the reproducibility guarantee this module exists to provide.
    """
    global _piqtree
    if _piqtree is None:
        try:
            import piqtree as _p
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise PiqtreeUnavailableError(_INSTALL_HINT) from exc
        _piqtree = _p
    return _piqtree


def uninterrupted(call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """`call(*args, **kwargs)`, with Python signal handlers held until it ends.

    For the length of an engine call piqtree (0.8.3, `iqtree._decorator`)
    chdirs into a scratch directory and points fds 1 and 2 at /dev/null, and
    puts both back in a `finally`. Python runs a signal's handler at its next
    check after IQ-TREE returns, which is often inside that `finally`: a
    handler that raises (Ctrl-C's KeyboardInterrupt, a SIGTERM handler that
    exits, a SIGALRM timeout) stopped it part-way, and the process was left in
    a deleted directory, or with its output on /dev/null, or with the scratch
    directory on disk. So every handler written in Python is held here and run
    once the call is over. That delays no one: IQ-TREE cannot be interrupted,
    so the handler was already waiting for it.

    Python runs handlers in the main thread only, so on any other thread (the
    server's engine calls) there is nothing to hold, and `signal.signal` would
    refuse.
    """
    if threading.current_thread() is not threading.main_thread():
        return call(*args, **kwargs)
    handlers: dict[int, Any] = {
        signum: handler
        for signum in signal.valid_signals()
        if callable(handler := signal.getsignal(signum))
    }
    arrived: dict[int, Any] = {}

    def deliver() -> None:
        # Every held signal's handler runs, even after one of them raises.
        with contextlib.ExitStack() as due:
            for signum, frame in arrived.items():
                due.callback(handlers[signum], signum, frame)

    # Left in reverse: each handler is put back, then the held ones run.
    with contextlib.ExitStack() as after:
        after.callback(deliver)
        for signum, handler in handlers.items():
            after.callback(signal.signal, signum, handler)
            # Called as (signum, frame): records the first of each signal.
            signal.signal(signum, arrived.setdefault)
        return call(*args, **kwargs)


def engine_version() -> str:
    """piqtree's version. Not IQ-TREE's: see `iqtree_version`."""
    return str(getattr(piqtree(), "__version__", "unknown"))


def iqtree_version() -> str:
    """The version of the IQ-TREE build compiled into piqtree (3.x for 0.8)."""
    return str(getattr(piqtree(), "__iqtree_version__", "unknown"))


def threads_pinned() -> bool:
    return os.environ.get("OMP_NUM_THREADS") == "1"


# piqtree's message when the tree it returns is not in IQ-TREE's CandidateSet.
# Matched whole: any other parse error is a different failure.
LNL_NOT_FOUND = "IQ-TREE output is malformed, likelihood not found."

# IQ-TREE's ascertainment-bias correction, a model component of its own.
ASCERTAINMENT = "ASC"
# IQ-TREE's refusal of +ASC on an alignment with invariant sites (main
# function `Invalid use of +ASC because of N invariant sites in the alignment`).
ASC_INVARIANT_SITES = "Invalid use of +ASC because of "


def engine_model(model: str) -> Any:
    """The model as the engine is handed it: piqtree's `Model`, with +ASC kept.

    piqtree's `make_model` knows no ascertainment-bias component, and refuses
    one as "contains unexpected component". ModelFinder adds it to every model
    it scores on an alignment of variable sites only, so on a SNP alignment
    `select_substitution_model` named 'HKY+ASC' best and `infer_tree` refused
    that very name. IQ-TREE takes +ASC anywhere after the substitution model
    (measured on piqtree 0.8.3: 'GTR+F+ASC+G4' and 'GTR+F+G4+ASC' fit the same
    model), so the rest is parsed by piqtree and +ASC is written after it.
    """
    piqtree()  # its refusal names the install; the import below has none
    from piqtree.model import Model, make_model

    head, *components = model.split("+")
    rest = [c for c in components if c != ASCERTAINMENT]
    if len(rest) == len(components):
        return make_model(model)
    if len(components) - len(rest) > 1:
        raise ValueError(f"Model {model!r} contains +{ASCERTAINMENT} more than once.")

    class AscertainedModel(Model):
        def __str__(self) -> str:
            return f"{super().__str__()}+{ASCERTAINMENT}"

    spec = AscertainedModel.__new__(AscertainedModel)
    spec.__dict__.update(vars(make_model("+".join([head, *rest]))))
    return spec


def build_tree(
    pt: Any,
    aln: Any,
    model: str,
    *,
    rand_seed: int,
    other_options: str,
    bootstrap_replicates: int | None = None,
) -> Any:
    """piqtree's `build_tree`, with its log-likelihood lookup made to hold.

    piqtree (0.8.3, still in 0.8.4) reads the lnL of the tree it returns by
    finding that tree in IQ-TREE's CandidateSet, comparing every branch length
    with `==`. IQ-TREE reads the wall clock during its search (see below), and
    now and then the final tree's lengths differ from its own candidate's in
    the last digits. piqtree then raises ParseIqTreeError "likelihood not
    found" for a search that succeeded: about 1 call in 20 on a 6-taxon
    protein replicate, and one replicate failing fails the whole infer_tree.

    `pt` is the caller's piqtree (`piqtree()` as the caller's module sees it),
    and its own `build_tree` stays the normal path. On that exact error the search
    is run again through piqtree's internals, and the lnL is taken from the
    candidate with the final tree's unrooted topology (`match_final_topology`).
    Any other error, and a final tree with no such candidate, is raised as
    before.

    A model with +ASC is handed over as `engine_model` builds it, since
    piqtree's own parser refuses that component; any other model goes as the
    string. IQ-TREE refuses +ASC on an alignment with invariant sites, by its
    own count of them (a column that varies only by gaps is one); that refusal
    is about the caller's model and data, so it is passed on as one.
    """
    kwargs: dict[str, Any] = {"rand_seed": rand_seed, "other_options": other_options}
    if bootstrap_replicates is not None:
        kwargs["bootstrap_replicates"] = bootstrap_replicates
    spec = engine_model(model) if ASCERTAINMENT in model.split("+") else model
    errors = importlib.import_module("piqtree.exceptions")
    try:
        return uninterrupted(pt.build_tree, aln, spec, **kwargs)
    except errors.ParseIqTreeError as exc:
        if str(exc) != LNL_NOT_FOUND:
            raise
    except errors.IqTreeError as exc:
        if not str(exc).startswith(ASC_INVARIANT_SITES):
            raise
        raise ValueError(
            f"Model {model!r} has +{ASCERTAINMENT}, the correction for an "
            "alignment of variable sites only, and IQ-TREE refuses it here: "
            f"{exc}. Drop +{ASCERTAINMENT} from the model, or remove the "
            "invariant sites (including columns that vary only by gaps)."
        ) from exc
    return _search_again(aln, spec, rand_seed, other_options, bootstrap_replicates)


def _search_again(
    aln: Any,
    model: Any,
    rand_seed: int,
    other_options: str,
    bootstrap_replicates: int | None,
) -> Any:
    """piqtree's `build_tree` body (0.8.3 and 0.8.4), with the CandidateSet
    matched first.

    The internals are piqtree's private module, under `piqtree>=0.8,<0.9`;
    tests/test_lnl_lookup.py drives them on the real engine, so a release that
    moves them fails there.
    """
    iq = importlib.import_module("piqtree.iqtree._tree")
    # 0.8.4 parses with its own `load_yaml`; 0.8.3 with `yaml.safe_load`, which
    # 0.8.4 documents as equivalent. pyyaml is a dependency of both.
    load_yaml = (
        getattr(iq, "load_yaml", None) or importlib.import_module("yaml").safe_load
    )
    # A string as piqtree's own path parses it; a model `engine_model` built
    # (+ASC) as it is.
    model_spec = iq.make_model(model) if isinstance(model, str) else model
    names = aln.names
    seqs = [str(seq) for seq in aln.iter_seqs(names)]
    tree_yaml = load_yaml(
        uninterrupted(
            iq.iq_build_tree,
            names,
            seqs,
            str(model_spec),
            iq.process_rand_seed_nonzero(rand_seed),
            bootstrap_replicates or 0,
            1,  # piqtree's default thread count, as the normal path uses
            other_options,
        )
    )
    return iq._process_tree_yaml(match_final_topology(tree_yaml), names, model_spec)


def match_final_topology(tree_yaml: dict) -> dict:
    """`tree_yaml` with its CandidateSet reduced to the final tree's own entry.

    IQ-TREE keeps one candidate per topology (two would be refused below), so
    the candidate whose unrooted topology is the final tree's is that tree
    before its last lengths moved.
    Its lnL is paired with the final tree's own Newick, which piqtree's exact
    comparison then finds. None, or more than one, is refused: the lnL of some
    other tree is never reported for this one.
    """
    from cogent3 import make_tree

    from .splits import canonical_splits

    final = tree_yaml["PhyloTree"]["newick"]
    final_tree = make_tree(final)
    tips = sorted(final_tree.get_tip_names())
    want = canonical_splits(final_tree, tips)
    hits = []
    for entry in tree_yaml["CandidateSet"].values():
        lnl, newick = str(entry).split(" ")
        candidate = make_tree(newick)
        if sorted(candidate.get_tip_names()) == tips and (
            canonical_splits(candidate, tips) == want
        ):
            hits.append(lnl)
    if len(hits) != 1:
        raise importlib.import_module("piqtree.exceptions").ParseIqTreeError(
            f"{LNL_NOT_FOUND} {len(hits)} of IQ-TREE's "
            f"{len(tree_yaml['CandidateSet'])} candidate trees have the final "
            "tree's topology; exactly one must."
        )
    return {**tree_yaml, "CandidateSet": {0: f"{hits[0]} {final}"}}


# Measured on piqtree 0.8.3, not assumed. The same request with the same
# `rand_seed` does NOT reproduce bit-exactly -- neither on repeat within one
# process NOR across fresh processes. Eight fresh processes building the same
# ML tree gave five distinct log-likelihoods (spread ~2e-6) and branch lengths
# differing from the 7th significant digit.
#
# The cause is IQ-TREE reading the wall clock during the search. Freezing
# gettimeofday() alone (an LD_PRELOAD shim; freezing time(), clock() or
# getrusage() instead changed nothing) made every run bit-identical, in-process
# and across processes. The thread count was already 1 (piqtree's default, and
# OMP_NUM_THREADS above), and the seed does reach the engine, so neither of
# those is the lever. piqtree exposes no option to take the clock out of the
# search, so this server cannot make the result exact and does not claim to.
# An earlier version reported deterministic_across_processes=True on the
# strength of a test that compared support values only -- the one output
# coarse enough to hide the drift.
#
# The practical size: branch lengths and the log-likelihood move in the
# trailing digits, and the bootstrap replicates are subject to the same drift,
# so a support value can move by a replicate flipping. Over six repeated
# 50-replicate calls, three of four clades were bit-identical and one moved
# 0.02 -- well inside the bootstrap's own sampling error (about 0.07 at 50
# replicates). The column resampling itself is numpy-seeded and exact.
SUPPORT_DRIFT = 0.05
# Kept under its old name because the test suite imports it. The within-process
# bound is unchanged; it is now known to apply across processes too.
IN_PROCESS_DRIFT = SUPPORT_DRIFT

# UFBoot2 support moves much more, and not by a replicate flipping. IQ-TREE
# draws the replicates itself and scores them on the trees its clock-dependent
# search happens to visit, so the support is a different estimate on every run.
# The 0.05 above was measured on the nonparametric bootstrap and was reported
# for UFBoot calls too. Measured on the 60-site test fixture, seed 7, 1000
# replicates: 48 fresh processes gave one clade list and 48 distinct results;
# the weakest clade ranged 0.22 to 0.34 (sd 0.025 per run), the others 0.08,
# 0.04 and 0.02; 12 repeats in one process ranged 0.07. With the clock frozen
# (the gettimeofday shim) every run was identical, so the clock is the whole
# cause.
#
# 0.8.1 reported a bound of 0.15, four sd out from that one host's spread. Six
# runs on a GitHub runner (main CI, 2026-11-06, same piqtree 0.8.3) moved that
# clade 0.16: the spread depends on the host, so a bound measured on one says
# nothing about the next. No bound is claimed; the note gives what was seen.
UFBOOT_SUPPORT_DRIFT = None

# The claim per support method: (drift bound or None, how far support moves,
# what the seed does and does not fix).
_CLAIMS = {
    "bootstrap": (
        SUPPORT_DRIFT,
        f"a support value that differs by up to about {SUPPORT_DRIFT:.2f}.",
        (
            "That is a replicate flipping, smaller than the bootstrap's own "
            "sampling error. The seed does fix the column resampling exactly."
        ),
    ),
    "ufboot": (
        UFBOOT_SUPPORT_DRIFT,
        (
            "support values that differ by no fixed bound: on a 60-site test "
            "alignment one clade moved 0.16 across 6 calls on one machine and "
            "0.12 across 48 on another, so none is claimed."
        ),
        (
            "IQ-TREE draws the UFBoot2 replicates inside its search, so the "
            "seed does not pin the support either. A clade near the 0.95 line "
            "can be called supported on one call and not on the next."
        ),
    ),
}
# Built once here, so a call pays a lookup (benchmarks/perf counts the calls).
_NOTES = {
    method: (
        "Not bit-exact, in any setting: IQ-TREE reads the wall clock during its "
        "search, so the same request with the same seed -- repeated in this "
        "process or sent to a fresh one -- can return branch lengths and a "
        f"log-likelihood that differ in the trailing digits, and {moves} "
        f"{seed_fixes} Compare trees with compare_trees, and numbers with a "
        "tolerance, never by string equality."
    )
    for method, (_, moves, seed_fixes) in _CLAIMS.items()
}


SEED_MIN = 0
# IQ-TREE takes the seed as a C int; numpy's generator needs it non-negative.
SEED_MAX = 2**31 - 1


# The seed the simulator is handed for SEED_MAX. Given 2**31 - 1, AliSim
# (piqtree 0.8.3) draws a new seed of its own on every call, where 0 and
# 2**31 - 2 are fixed. No value is spare (-s simulates as s does), so this one
# simulates as another does, chosen once at random, as piqtree does for the
# entry points that read 0 that way (`process_rand_seed_nonzero`). The tree
# search takes SEED_MAX as it is: with the clock frozen, 12 searches under it
# gave one tree, where 12 other seeds gave three.
_SEED_MAX_SIMULATES_AS = 1929191114


def simulator_seed(seed: int) -> int:
    """The seed to hand AliSim so that `seed` fixes the simulation."""
    return _SEED_MAX_SIMULATES_AS if seed == SEED_MAX else seed


def is_integer(value: object) -> bool:
    """True for an int (numpy's included), False for bool and everything else.

    Every count check calls this BEFORE comparing against its range. The range
    comparison alone raised a bare TypeError on a string, None or list, which
    the server's refusal wrapper does not convert; let a float through to crash
    inside piqtree's binding; and took True as 1.
    """
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def validate_seed(seed: int) -> None:
    """Refuse a seed the engine cannot take, BEFORE any work is done.

    Outside this range the failure was a pybind TypeError (masked as a crash)
    or, for a negative seed, numpy's ValueError -- raised by the bootstrap only
    after the full maximum-likelihood search had already run.
    """
    if not is_integer(seed) or not SEED_MIN <= seed <= SEED_MAX:
        raise ValueError(
            f"seed must be an integer between {SEED_MIN} and {SEED_MAX} "
            f"(IQ-TREE takes a 32-bit signed seed), got {seed!r}."
        )


def reproducibility(support_method: str) -> dict:
    """What a repeat of this call can and cannot reproduce, for its method.

    Only a str is looked up: a dict lookup hashes its key, so an unhashable
    method (a list, a set) raised a bare TypeError instead of this refusal.
    """
    if not isinstance(support_method, str) or support_method not in _CLAIMS:
        raise ValueError(
            f"no measured support drift for support_method {support_method!r}"
        )
    drift = _CLAIMS[support_method][0]
    return {
        "deterministic_across_processes": False,
        "bit_exact_on_repeat_within_process": False,
        "max_support_drift_within_process": drift,
        "max_support_drift_across_processes": drift,
        "bootstrap_resampling_exact": support_method == "bootstrap",
        "threads_pinned": threads_pinned(),
        "note": _NOTES[support_method],
    }
