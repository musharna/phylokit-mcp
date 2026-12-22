"""MCP server. Five tools over IQ-TREE, one over MAFFT, and a position mapper.

`engine` is imported FIRST and deliberately: it pins OMP_NUM_THREADS before
piqtree loads, and IQ-TREE reads that variable when its thread pool initialises.
Import order here is load-bearing, not incidental.

Tools are synchronous, and they run one at a time under `_ENGINE_LOCK`.
Each call runs in a worker thread (`anyio.to_thread`, see `_as_tool`), so
calls a client sends together run concurrently unless something stops them,
and
piqtree's engine wrapper changes process-global state for the length of a call:
it chdirs into a temporary directory it then deletes, and points file
descriptors 1 and 2 at /dev/null. Interleaved, two calls left the process in a
deleted directory and every later call failed (the 2026-10-18 benchmark re-run,
three `infer_tree` calls in one turn). The fd swap does not reach the JSON-RPC
stream: mcp's stdio transport serves it from a private duplicate of fd 1 and
points fd 1 itself at stderr, so a progress notification sent during an engine
call still arrives (`tests/test_mcp_protocol.py` checks it on a real process).

Every tool sends `notifications/progress` every `HEARTBEAT_S` while it runs or
queues for the lock, when the client asked for progress. A client with an idle
timeout otherwise aborts a long call that is working: on the field benchmark
every 89-taxon `infer_tree` went silent for the whole bootstrap and Claude Code
aborted it at 1822 s, ten runs in ten.
"""

# isort: off  -- engine MUST come before anything that could pull in piqtree.
from . import engine  # noqa: I001

# isort: on
# stdlib TypedDict is safe here: pydantic only rejects it under Python < 3.12,
# and piqtree ships wheels for 3.12+ only, so this package cannot run on a
# version where the typing_extensions backport would be required.
import contextlib
import contextvars
import functools
import inspect
import logging
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
import types
import typing
from collections.abc import Iterator
from typing import Annotated, Any, Literal, NotRequired, TypedDict

import anyio.from_thread
import anyio.to_thread
import numpy as np

# mcp 2.x renamed FastMCP to MCPServer and moved it out of mcp.server.fastmcp,
# which no longer exists. The class is the same one — same decorator, same
# `annotations` and `structured_output` kwargs — so this is a rename, not a
# rewrite. ToolAnnotations below did not move.
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import TypeAdapter, WithJsonSchema, WrapValidator

from . import __version__, diagnostics, msa, positions
from . import alignment as aln_mod
from .inputs import check_new_file, text_or_path, write_new_file
from .alignment import (
    MOLTYPES,
    AlignmentError,
    parse_fasta,
    require_phylogenetic_signal,
    summarise,
    validate,
)
from .bootstrap import (
    MAX_REPLICATES,
    MIN_REPLICATES,
    STRONG_SUPPORT,
    UFBOOT_MAX_REPLICATES,
    UFBOOT_MIN_REPLICATES,
    UFBOOT_SUPPORT,
    WEAK_SUPPORT,
    bootstrap_support,
    cancel_requested,
    default_replicates,
    ufboot_tree,
    validate_replicates,
)
from .inference import (
    CRITERIA,
    DELTA_INDISTINGUISHABLE,
    build_ml_tree,
    model_moltype,
    require_model_for,
    select_model,
    tree_log_likelihood,
)
from .newick import parse_newick
from .splits import (
    MAX_SHARED_TAXA,
    canonical_splits,
    format_split,
    normalised_robinson_foulds,
    robinson_foulds,
    splits_to_newick,
)

# The start of IQ-TREE's refusal to simulate along a tree whose mean branch
# length is 10 or more (piqtree 0.8.3: 9.999999 simulates, 10 does not). tests/test_simulate_branch_lengths.py
# asks the engine for it each run, so a piqtree that rewords it fails there.
LONG_BRANCHES = "Extremely long mean branch length"

INSTRUCTIONS = f"""\
Phylogenetic inference over IQ-TREE 3, through piqtree.

The rule this server is built around: **a topology without support is not a
result.** `infer_tree` always runs a bootstrap and always returns per-clade
support. There is no way to ask it for a bare tree, because a bare tree from a
60-site alignment and one from a 3000-site alignment are indistinguishable to
look at and one of them is wrong.

Two bootstraps. `support_method="bootstrap"` (the default) is the nonparametric
one: each replicate is a full ML search, so its cost is replicates x one search
(on 89 taxa x 435 sites, 25-93 s per replicate: 100 replicates is over an hour).
`support_method="ufboot"` is IQ-TREE's UFBoot2: 1000 replicates in about the
time of two or three searches (83 s on the same data). Their values are on
different scales: nonparametric clades are supported at {WEAK_SUPPORT:.2f},
UFBoot2 clades at {UFBOOT_SUPPORT:.2f} (Hoang et al. 2018). Each result names its
method and its own thresholds in `support`. Only the nonparametric method can
report `conflicting_support`.

Read the output in this order:
1. `support.fraction_resolved` — the share of clades clearing the method's line.
   Below ~0.7 the tree is partially resolved and should be described that way.
2. `warnings` with code `conflicting_support` — clades the DATA support that the
   reported tree does NOT contain. A Newick string cannot express these, so they
   are the finding most often missed.
3. Individual clade support before repeating any specific grouping as a fact.

To report only the supported clades, use `newick_supported`: the ML tree with
every clade below the method's line collapsed into a polytomy. For the full ML
topology without branch lengths, use `newick_topology`. Copy either as is; do
not rebuild a tree by hand.

`select_substitution_model` returns the ranking and the margin, not just a
winner. Models within {DELTA_INDISTINGUISHABLE} of the best are conventionally
indistinguishable; when the tool says so, do not report the winner as "the
best-fitting model" without that caveat.

Alignment LENGTH is not evidence — `n_parsimony_informative` is. The tree tools
refuse ragged input rather than guess. `align_sequences` is the step before
them: it runs MAFFT on unaligned sequences and returns FASTA that `infer_tree`
accepts as is. An alignment is an inference too — read its `fraction_gaps` and
`n_parsimony_informative` before building on it.

Data in a file: pass its path (`fasta_path`, `trees_path`) instead of the text.
The server reads the file itself, so there is no need to read it first or to
paste it into the call. `align_sequences(out_path=...)` writes the alignment
to a new file instead of returning it; pass that path to `infer_tree` or
`map_positions` as `fasta_path`, rather than copying rows between calls.
`map_positions` answers which residue of one sequence
shares an alignment column with a residue of another; do not count columns by
hand.
"""

# snake_case spellings. The camelCase aliases are still accepted as constructor
# kwargs and build an EQUAL object -- measured, not assumed -- so this is a
# consistency change with the sibling servers, not a bug fix.
_READ_ONLY = ToolAnnotations(
    read_only_hint=True, idempotent_hint=True, open_world_hint=False
)


class CladeDict(TypedDict):
    taxa: list[str]
    clade: str
    support: float
    in_ml_tree: bool


class SupportDict(TypedDict):
    replicates: int
    method: str
    seed: int
    n_clades: int
    n_supported: int
    n_strongly_supported: int
    fraction_resolved: float
    mean_support: float
    min_support: float | None
    support_thresholds: dict[str, float]
    clades: list[CladeDict]
    conflicting_clades: list[CladeDict]


class AlignmentDict(TypedDict):
    n_taxa: int
    n_sites: int
    moltype: str
    n_parsimony_informative: int
    fraction_gaps: float
    duplicate_sequences: list[list[str]]


class TreeResult(TypedDict):
    newick: str
    newick_with_support: str
    # Topology only: the ML tree with every clade below `support`'s own
    # "supported" line collapsed, which is what a caller reports.
    newick_supported: str
    # The ML tree with no branch lengths, for an answer that wants topology.
    newick_topology: str
    model: str
    log_likelihood: float | None
    alignment: AlignmentDict
    support: SupportDict
    reproducibility: dict[str, Any]
    # Which engine produced this, travelling WITH the tree. The version was
    # already reachable via `capabilities`, but a stored or forwarded newick
    # could not say what built it, and two trees could not be told apart.
    engine: dict[str, Any]
    # Newick carries bare numbers after the colons. They are substitutions per
    # site — not time, not percent divergence — and the distinction decides
    # whether a distance read off this tree means anything.
    branch_length_units: str
    warnings: list[dict[str, Any]]


class ModelResult(TypedDict):
    criterion: str
    best_model: str
    n_models_compared: int
    ranking: list[dict[str, Any]]
    indistinguishable_from_best: list[str]
    best_by_criterion: dict[str, str]
    criteria_agree: bool
    seed: int
    alignment: AlignmentDict
    # What a repeat can reproduce: the seed does not fix the reply (see
    # `_MODEL_SELECTION_NOTE`), so the result says so, as infer_tree's does.
    reproducibility: dict[str, Any]
    warnings: list[dict[str, Any]]
    # Only when `models` was given: the IQ-TREE names ranked, and any textbook
    # name (JC69, K80, HKY85) that was read as one of them.
    restricted_to: NotRequired[list[str]]
    resolved_names: NotRequired[dict[str, str]]


class SimulationResult(TypedDict):
    fasta: str
    true_newick: str
    model: str
    alignment: AlignmentDict
    seed: int
    warnings: list[dict[str, Any]]


class AlignResult(TypedDict):
    # None when `out_path` was given: the rows are in the file at `written_to`.
    fasta: str | None
    written_to: str | None
    alignment: AlignmentDict
    sequence_type: str
    # Longest and shortest INPUT sequence. Against `alignment.n_sites` this is
    # how much of the alignment is gap the aligner introduced.
    input_lengths: dict[str, int]
    engine: dict[str, Any]
    ready_for_infer_tree: bool
    warnings: list[dict[str, Any]]


class PositionsResult(TypedDict):
    column: int
    n_columns: int
    query: dict[str, Any]
    # Per sequence: its residue position and residue at `column`, or at a gap
    # position None, residue "-" and `between`, the residues either side.
    rows: dict[str, dict[str, Any]]
    window: dict[str, Any]
    # None when the input was already aligned; MAFFT's version and options
    # when this call aligned it.
    aligned_by: dict[str, Any] | None
    warnings: list[dict[str, Any]]


class CompareResult(TypedDict):
    robinson_foulds: int
    normalised_robinson_foulds: float | None
    identical_topology: bool
    n_shared_clades: int
    only_in_a: list[str]
    only_in_b: list[str]
    shared_taxa: int
    warnings: list[dict[str, Any]]


class CapabilitiesResult(TypedDict):
    engine: str
    # piqtree's version, not IQ-TREE's; the key name is kept for existing
    # callers. IQ-TREE's own version is `iqtree_version`.
    engine_version: str
    iqtree_version: str
    substitution_models: NotRequired[list[str]]
    n_substitution_models: int
    criteria: list[str]
    # MAFFT's version string, or None when it is not installed. None is an
    # answer, not a failure: only `align_sequences` needs it.
    aligner_version: str | None
    # Set only when MAFFT is installed and broken, so that state does not read
    # as "not installed". The tree tools are unaffected either way.
    aligner_error: str | None
    limits: dict[str, int]
    support_thresholds: dict[str, float]
    threads_pinned: bool


def _load(fasta: str, sequence_type: str = "dna") -> dict[str, str]:
    if sequence_type not in MOLTYPES:
        raise AlignmentError(
            f"Unknown sequence_type {sequence_type!r}. Valid: {list(MOLTYPES)}."
        )
    aln_mod.refuse_too_many_records(fasta, aln_mod.TREE_CAP_REASON)
    seqs = parse_fasta(fasta)
    validate(seqs, sequence_type)
    return seqs


def _annotate(tree, support_by_clade: dict[str, float], tips: set[str]) -> str:
    """Newick with support values on internal nodes.

    Emitted alongside the structured clade list, not instead of it: the string
    is what other tools consume, but it cannot carry the conflicting clades, so
    it is the lossy view by construction. Each label is the support itself,
    to at least two places and to as many more as it takes to read back as
    the same number. Rounded to two places, 699 of 1000 replicates (0.699)
    was written `0.70`, on the line, for a clade every other output counts
    as unsupported and `newick_supported` collapses.
    """
    for edge in tree.get_edge_vector(include_root=False):
        if edge.is_tip():
            continue
        below = frozenset(t.name for t in edge.tips())
        ref = min(tips)
        side = below if ref not in below else frozenset(tips) - below
        key = format_split(side)
        if key in support_by_clade:
            edge.name = np.format_float_positional(
                support_by_clade[key], unique=True, min_digits=2
            )
    return tree.get_newick(with_node_names=True, with_distances=True)


def infer_tree(
    fasta: str | None = None,
    model: str = "GTR+G",
    replicates: int | None = None,
    seed: int = 1,
    sequence_type: str = "dna",
    fasta_path: str | None = None,
    support_method: Literal["bootstrap", "ufboot"] = "bootstrap",
) -> TreeResult:
    """Build a maximum-likelihood tree and measure how well the data support it.

    Always bootstraps. There is deliberately no option to skip it: an
    unsupported topology is the failure mode this server exists to prevent.
    `support_method` picks which bootstrap; see its entry for the cost.

    Args:
        fasta: Aligned sequences in FASTA, nucleotide or protein as declared by
            `sequence_type`. All sequences must be the same length — run
            `align_sequences` first if they are not.
        model: Substitution model, e.g. "JC", "HKY", "GTR+G" (or "LG+G" for
            protein). Run `select_substitution_model` first if you do not have a
            reason to prefer one.
        replicates: Bootstrap replicates. Nonparametric: 20-1000, default 100,
            and each one costs a full ML search, so the call takes about
            replicates x one search. UFBoot2: 1000-10000, default 1000.
        seed: 0 to 2**31-1. Fixes the nonparametric bootstrap's column
            resampling exactly; the engine's search, and with it UFBoot2's
            support, is seeded too but is not bit-exact (see `reproducibility`).
        sequence_type: "dna" (default) or "protein". DECLARED, never sniffed: an
            alignment of only A/C/G/T is a valid protein alignment too, so
            guessing would silently fit a nucleotide model to protein data. A
            protein alignment also needs a protein model — "LG+G" or "WAG",
            not the nucleotide default — so run select_substitution_model with
            the same sequence_type first.
        fasta_path: Path of a FASTA file to read instead of `fasta`.
        support_method: "bootstrap" (default): the nonparametric bootstrap,
            clades supported at 0.70, and the only method that reports
            well-supported clades the ML tree lacks (`conflicting_support`).
            "ufboot": IQ-TREE's ultrafast bootstrap (UFBoot2, Hoang et al.
            2018), clades supported at 0.95; far faster, use it when the
            nonparametric cost (replicates x one ML search) is too high, e.g.
            more than a few dozen taxa.
    """
    seqs = _load(text_or_path(fasta, fasta_path, "fasta", "fasta_path"), sequence_type)
    if replicates is None:
        replicates = default_replicates(support_method)
    # Every argument check runs BEFORE the maximum-likelihood search. The
    # bootstrap used to be the first thing to look at `replicates` and `seed`,
    # so a bad value was refused only after the most expensive single step had
    # already run.
    engine.validate_seed(seed)
    validate_replicates(replicates, support_method)
    require_model_for(model, sequence_type)
    # Only tree inference needs this. `_load` is shared with tools that can
    # legitimately work on a signal-free alignment, so the check lives here
    # rather than inside validate().
    require_phylogenetic_signal(seqs, sequence_type)
    stats = summarise(seqs, sequence_type)
    if support_method == "ufboot":
        tree, support = ufboot_tree(
            seqs, model, replicates=replicates, seed=seed, moltype=sequence_type
        )
    else:
        tree = build_ml_tree(seqs, model, seed=seed, moltype=sequence_type)
        support = bootstrap_support(
            seqs, tree, model, replicates=replicates, seed=seed, moltype=sequence_type
        )
    by_clade = {c.as_dict()["clade"]: c.support for c in support.clades}
    newick = tree.get_newick(with_distances=True)
    supported = {
        frozenset(c.taxa) for c in support.clades if c.support >= support.supported_at
    }
    return TreeResult(
        newick=newick,
        newick_with_support=_annotate(tree, by_clade, set(seqs)),
        newick_supported=splits_to_newick(set(seqs), supported),
        newick_topology=tree.get_newick(with_distances=False),
        model=model,
        log_likelihood=tree_log_likelihood(tree),
        alignment=stats.__dict__,  # type: ignore[typeddict-item]
        support=support.as_dict(),  # type: ignore[typeddict-item]
        reproducibility=engine.reproducibility(support_method),
        engine={
            "name": "IQ-TREE 3 via piqtree",
            "version": engine.engine_version(),
            "iqtree_version": engine.iqtree_version(),
        },
        branch_length_units="substitutions per site",
        warnings=diagnostics.collect(
            stats=stats,
            result=support,
            pinned=engine.threads_pinned(),
            newick=newick,
        ),
    )


# Measured (tests/test_audit_repro.py): the same alignment and seed under a
# frozen and a stepping wall clock gave best_model TPM2 under one and TPM2u
# under the other; under the real clock, 2 of 6 repeats in one process
# differed.
_MODEL_SELECTION_NOTE = (
    "Not bit-exact, in any setting: ModelFinder reads the wall clock while it "
    "fits each model, so the same request with the same seed -- repeated in "
    "this process or sent to a fresh one -- can return log-likelihoods and "
    "deltas that differ in the trailing digits, and, between models whose "
    "scores are close, a different ranking or best_model. Treat models within "
    "the indistinguishable margin as tied, and compare numbers with a "
    "tolerance, never by string equality."
)


def select_substitution_model(
    fasta: str | None = None,
    criterion: str = "AIC",
    seed: int = 1,
    top_n: int = 5,
    sequence_type: str = "dna",
    fasta_path: str | None = None,
    models: list[str] | None = None,
) -> ModelResult:
    """Compare substitution models and report how much the winner won by.

    A single model name reads as a finding. The ranking, the delta to the next
    model, and whether AIC/AICc/BIC agree are what make it one.

    Args:
        fasta: Aligned sequences in FASTA, nucleotide or protein as declared by
            `sequence_type`.
        criterion: "AIC", "AICc" or "BIC". BIC penalises parameters more heavily.
        seed: Seeds the engine's search. It does not make the reply exact:
            ModelFinder reads the wall clock, so see `reproducibility`.
        top_n: How many ranked models to return.
        sequence_type: "dna" (default) or "protein". Ranks within that molecule
            type's model set — nucleotide and protein models are not comparable.
        fasta_path: Path of a FASTA file to read instead of `fasta`.
        models: Rank only these models (IQ-TREE names, e.g. ["JC", "K2P",
            "F81+F", "HKY+F"]), all returned. Bare "F81"/"HKY" have equal base
            frequencies in IQ-TREE; JC69, K80 and HKY85 are accepted.
    """
    seqs = _load(text_or_path(fasta, fasta_path, "fasta", "fasta_path"), sequence_type)
    engine.validate_seed(seed)
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}, got {criterion!r}")
    # Checked here, before ModelFinder: `select_model` first reads top_n after
    # every model has been fitted, where a string, None or float was a bare
    # TypeError. Values below 1 still return the best model alone.
    if not engine.is_integer(top_n):
        raise ValueError(
            "top_n must be an integer (how many ranked models to return), "
            f"got {top_n!r}."
        )
    stats = summarise(seqs, sequence_type)
    selection = select_model(
        seqs,
        criterion=criterion,
        seed=seed,
        top_n=top_n,
        moltype=sequence_type,
        models=models,
    )
    extra = selection.pop("model_warnings", [])
    pinned = engine.threads_pinned()
    return ModelResult(
        **selection,  # type: ignore[typeddict-item]
        alignment=stats.__dict__,
        reproducibility={
            "deterministic_across_processes": False,
            "bit_exact_on_repeat_within_process": False,
            "threads_pinned": pinned,
            "note": _MODEL_SELECTION_NOTE,
        },
        warnings=diagnostics.collect(stats=stats, selection=selection, pinned=pinned)
        + extra,
    )


# The characters that end an unquoted label in cogent3's Newick tokeniser.
_NEWICK_DELIMITERS = "\n[]():,;"


def _split_trees(text: str) -> Iterator[str]:
    """The text before, between and after the `;`s that end trees, as written.

    A `;` inside a quoted label (`'a;b'`, `"a;b"`) or a `[comment]` does not
    end a tree. This reads quotes and brackets the way cogent3's tokeniser
    does, so a text it parses as one tree inline is one tree here too
    (`tests/test_two_trees_quoting.py` compares the two on generated text):
    a quote opens a label only where a label starts, so `a'b` is a label
    with a quote in it; a doubled quote inside a label is an escaped quote;
    quotes inside a comment, and brackets inside a quoted label, open nothing.
    The tokeniser holds a comment's text as a label: one with any text in it
    is complete at `]`, but an empty `[]` leaves an empty label open, which
    only a delimiter after some text completes. While it is open, a quote is
    part of it and opens nothing.
    """
    # The tokeniser's unquoted label: not started, open but empty, or holding
    # text (which the next delimiter completes).
    none, empty, held = 0, 1, 2
    start, quote, in_comment, comment_empty, label = 0, "", False, False, none
    for i, ch in enumerate(text):
        if in_comment:
            if ch == "]":
                in_comment, label = False, empty if comment_empty else none
            comment_empty = False
        elif quote:
            # A doubled quote closes the label and reopens it at once, which
            # is the state an escaped quote character leaves.
            if ch == quote:
                quote = ""
        elif ch in _NEWICK_DELIMITERS:
            if label == held:
                label = none
            if ch == "[":
                in_comment, comment_empty = True, True
            elif ch == ";":
                yield text[start:i]
                start = i + 1
        elif label != none:
            label = held
        elif ch in "'\"":
            quote = ch
        elif not ch.isspace():
            label = held
    if quote or in_comment:
        what = "a quoted label" if quote else "a [comment]"
        raise ValueError(
            f"trees_path ends inside {what}: a quote or bracket opened in the "
            "file is never closed, so where each tree ends cannot be read."
        )
    yield text[start:]


def _two_trees(text: str) -> tuple[str, str]:
    """The two Newick trees in a `trees_path` file, A then B."""
    trees: list[str] = []
    found = 0
    for piece in _split_trees(text):
        tree = piece.strip()
        if tree:
            found += 1
            # Past two, a tree is counted and not kept.
            if found <= 2:
                trees.append(tree + ";")
    if found != 2:
        raise ValueError(
            f"trees_path must hold exactly two Newick trees (each ending in ';'), "
            f"tree A then tree B; found {found}."
        )
    return trees[0], trees[1]


def compare_trees(
    newick_a: str | None = None,
    newick_b: str | None = None,
    trees_path: str | None = None,
) -> CompareResult:
    """Robinson-Foulds distance between two trees, and which clades differ.

    Compares SPLITS, not strings: the same topology has many valid Newick
    representations, so string equality answers a different question.

    Args:
        newick_a: First tree in Newick format.
        newick_b: Second tree in Newick format.
        trees_path: Instead of the two strings, the path of a file holding
            exactly two Newick trees, A then B.
    """
    if trees_path is not None:
        if newick_a is not None or newick_b is not None:
            raise ValueError("Give newick_a and newick_b, or trees_path, not both.")
        newick_a, newick_b = _two_trees(
            text_or_path(None, trees_path, "", "trees_path")
        )
    if newick_a is None or newick_b is None:
        raise ValueError("Give both newick_a and newick_b, or trees_path.")
    tree_a = parse_newick(newick_a, "newick_a")
    tree_b = parse_newick(newick_b, "newick_b")
    tips_a, tips_b = set(tree_a.get_tip_names()), set(tree_b.get_tip_names())
    shared = tips_a & tips_b
    warnings: list[dict[str, Any]] = []
    if tips_a != tips_b:
        warnings.append(
            {
                "code": "taxon_sets_differ",
                "message": (
                    "The two trees do not have the same taxa, so the distance is "
                    "computed on the shared subset only and is not comparable to "
                    "an RF distance between trees on the full taxon set."
                ),
                "only_in_a": sorted(tips_a - tips_b),
                "only_in_b": sorted(tips_b - tips_a),
            }
        )
    if len(shared) < 4:
        raise ValueError(
            f"Only {len(shared)} shared taxa; at least 4 are needed for an "
            "unrooted tree to have any internal edge to compare."
        )
    # Before the splits are built: their size, and the reply's, grow with the
    # square of the shared taxa (see MAX_SHARED_TAXA).
    if len(shared) > MAX_SHARED_TAXA:
        raise ValueError(
            f"The trees share {len(shared)} taxa; compare_trees caps at "
            f"{MAX_SHARED_TAXA}, because the clades it builds and lists grow "
            "with the square of that number. Prune both trees to the taxa "
            "that matter first."
        )

    sa = canonical_splits(
        tree_a.get_sub_tree(shared) if tips_a != shared else tree_a, shared
    )
    sb = canonical_splits(
        tree_b.get_sub_tree(shared) if tips_b != shared else tree_b, shared
    )
    return CompareResult(
        robinson_foulds=robinson_foulds(sa, sb),
        normalised_robinson_foulds=normalised_robinson_foulds(sa, sb),
        identical_topology=sa == sb,
        n_shared_clades=len(sa & sb),
        only_in_a=sorted(format_split(s) for s in sa - sb),
        only_in_b=sorted(format_split(s) for s in sb - sa),
        shared_taxa=len(shared),
        warnings=warnings,
    )


# How IQ-TREE reads a tip label in the tree piqtree hands it as Newick text
# (piqtree 0.8.3; every ASCII character is measured against the engine by
# tests/test_simulate_tip_labels.py). It keeps letters, digits and `_-./|`, and
# reads any other printable character as `_`, except the ones below: there its
# tree reader fails (whitespace, control and non-ASCII characters, `():;[]`)
# or reads one label as two (`,`).
_IQTREE_RENAMES = re.compile(r"[^A-Za-z0-9_\-./|]")
_IQTREE_CANNOT_READ = re.compile(r"[\x00-\x20(),:;\[\]]|[^\x00-\x7f]")


def _refuse_unreadable_tip_labels(tips: list[str]) -> None:
    """Refuse tip labels whose sequences IQ-TREE would not return one apiece.

    A label it cannot read fails the engine call (an IqTreeError, a masked
    crash) or splits the tip in two (`'a,b'`: five rows for a four-tip tree).
    Labels it renames to the same name (`a+b`, `a#b`, `a_b`) come back as one
    row, so the alignment silently holds fewer sequences than the tree. In
    both cases `true_newick` would name tips the alignment was not simulated
    on.

    What is left must also come back as written and be a name `infer_tree`
    takes, since the output is meant to be fed straight back in: the label set
    is `alignment._NAME_OK`. A label IQ-TREE renames alone (`x>y` simulated as
    `x_y`) returned FASTA whose names were not `true_newick`'s tips, and one it
    keeps but `infer_tree` refuses (`a|b`, `a/b`) returned FASTA no tool here
    could read back.
    """
    unreadable = sorted(t for t in tips if _IQTREE_CANNOT_READ.search(t))
    if unreadable:
        raise ValueError(
            f"Tip label(s) {unreadable[:8]} cannot be passed to IQ-TREE: its tree "
            "reader stops at, or splits a label on, whitespace, control "
            "characters, non-ASCII characters and any of ( ) , : ; [ ]. Rename "
            "those tips; letters, digits and _ - . / | are kept as written."
        )
    as_read: dict[str, list[str]] = {}
    unnamed = []
    for t in tips:
        as_read.setdefault(_IQTREE_RENAMES.sub("_", t), []).append(t)
        if not aln_mod._NAME_OK.fullmatch(t):
            unnamed.append(t)
    merged = sorted(t for group in as_read.values() if len(group) > 1 for t in group)
    if merged:
        raise ValueError(
            "IQ-TREE reads any character other than letters, digits and _ - . / | "
            "as '_', so these tip labels would become one name and all but one of "
            f"their sequences would be lost: {merged[:8]}. Rename them apart."
        )
    if unnamed:
        raise ValueError(
            f"Tip label(s) {sorted(unnamed)[:8]} would not name the simulated sequences "
            "as written: IQ-TREE reads any character other than letters, digits "
            "and _ - . / | as '_', and infer_tree takes sequence names of "
            "letters, digits and _ - . only, so the alignment could not be "
            "matched to true_newick or fed back in. Rename those tips using "
            "letters, digits and _ - . only."
        )


def _edge_as_written(edge) -> str:
    """An edge as the caller's Newick names it: its label, or the tips below it.

    cogent3 names an unlabelled internal node itself (`edge.0`, `edge.1`, ...),
    which is nowhere in the caller's text and may be a real tip's label too.
    """
    if edge.name_loaded:
        return edge.name
    return "(" + ",".join(sorted(edge.get_tip_names())) + ")"


def simulate_alignment(
    newick: str | None = None,
    model: str = "JC",
    length: int = 500,
    seed: int = 1,
    newick_path: str | None = None,
) -> SimulationResult:
    """Generate sequences along a tree you specify, so the true answer is known.

    This is the positive control for everything else here: infer a tree from the
    output and compare it back with `compare_trees`. If inference cannot recover
    a topology you generated from, the problem is the data or the settings, not
    the biology.

    Args:
        newick: The true tree, with a branch length on every edge.
        model: Substitution model to simulate under. A protein model ("LG",
            "WAG", ...) simulates protein; pass the output to `infer_tree` with
            sequence_type="protein". `alignment.moltype` says which it is.
        length: Number of sites.
        seed: Fixes the simulation.
        newick_path: Path of a file holding the tree, instead of `newick`.
    """
    newick = text_or_path(newick, newick_path, "newick", "newick_path")
    if not engine.is_integer(length) or not 1 <= length <= aln_mod.MAX_SITES:
        raise ValueError(
            f"length must be an integer between 1 and {aln_mod.MAX_SITES}, "
            f"got {length!r}."
        )
    engine.validate_seed(seed)
    # The molecule type comes from the model, as piqtree classifies it. It was
    # hard-wired to DNA, so an LG simulation came back summarised in the DNA
    # alphabet: 3 parsimony-informative sites where the protein count was 48.
    moltype = model_moltype(model)

    def check_tip_count(n: int, least: int = 0) -> None:
        if not least <= n <= aln_mod.MAX_TAXA:
            raise ValueError(
                f"The tree has {n} tips; simulate_alignment takes "
                f"{aln_mod.MIN_TAXA}-{aln_mod.MAX_TAXA}, the same range infer_tree "
                "accepts, so that its output can be fed straight back in."
            )

    # Too many tips is refused before the tree is built; too few after, so a
    # string that is not one whole tree is refused for that instead.
    tree = parse_newick(newick, check_size=check_tip_count)
    tips = tree.get_tip_names()
    check_tip_count(len(tips), aln_mod.MIN_TAXA)
    _refuse_unreadable_tip_labels(tips)
    missing = [
        _edge_as_written(e)
        for e in tree.get_edge_vector(include_root=False)
        if e.length is None
    ]
    if missing:
        raise ValueError(
            f"{len(missing)} edge(s) have no branch length (e.g. "
            f"{sorted(missing)[:4]}). Branch lengths are the amount of change to "
            "simulate; without them every sequence comes back identical to the "
            "root, which is an alignment with no signal, not a simulation."
        )
    # Present is not usable. IQ-TREE simulates a negative or NaN length as 0
    # while `true_newick` reports the value given, and cannot read an infinite
    # one (its IqTreeError, masked as a crash). The root's own length, when
    # written, is passed to IQ-TREE too, so it is checked with the rest.
    lengths = [e.length for e in tree.get_edge_vector(include_root=False)]
    if tree.length is not None:
        lengths.append(tree.length)
    unusable = [x for x in lengths if not (math.isfinite(x) and x >= 0)]
    if unusable:
        raise ValueError(
            f"{len(unusable)} branch length(s) are not finite and non-negative "
            f"({unusable[:4]}). IQ-TREE simulates a negative or NaN length as 0 "
            "and cannot read an infinite one, so the tree returned as the true "
            "tree would not be the tree simulated."
        )
    # A node with one child (`((a:0.1):0.05,...)`) splits nothing: the path
    # through it is one edge, the sum of its two lengths, and IQ-TREE refuses
    # to read it ("Redundant double-bracket", an IqTreeError masked as a
    # crash). It is merged away here, after every length was checked as
    # written, so IQ-TREE and `true_newick` both get the tree as merged.
    tree.prune()
    pt = engine.piqtree()
    # Imported by name, not read as `pt.exceptions`: that attribute exists only
    # if some piqtree submodule happened to import it, and a catch that names a
    # missing attribute raises AttributeError in place of the error it was
    # written for. (Threads are already pinned: `engine` sets them when it is
    # imported, before piqtree is.)
    from piqtree.exceptions import IqTreeError

    try:
        aln = engine.uninterrupted(
            pt.simulate_alignment,
            tree=tree,
            model=model,
            length=length,
            rand_seed=engine.simulator_seed(seed),
        )
    except IqTreeError as exc:
        # IQ-TREE refuses a tree whose mean branch length is 10 or more, by its
        # own count of the edges (a two-way root adds one of length 0). That
        # refusal is about the caller's lengths, so it is passed on as one; the
        # options it suggests are not arguments this tool takes. Any other
        # engine error is not the caller's, and stays a crash.
        reason = str(exc)
        if not reason.startswith(LONG_BRANCHES):
            raise
        raise ValueError(
            "IQ-TREE will not simulate along this tree: "
            f"{reason.split(' detected', 1)[0]}. It refuses a mean branch length "
            "of 10 substitutions per site or more; lengths in generations or "
            "years must be rescaled first."
        ) from exc
    seqs = {nm: str(aln.get_seq(nm)) for nm in aln.names}
    stats = summarise(seqs, moltype)
    return SimulationResult(
        fasta="".join(f">{nm}\n{s}\n" for nm, s in seqs.items()),
        true_newick=tree.get_newick(with_distances=True),
        model=model,
        alignment=stats.__dict__,  # type: ignore[typeddict-item]
        seed=seed,
        warnings=diagnostics.collect(stats=stats, pinned=engine.threads_pinned()),
    )


def align_sequences(
    fasta: str | None = None,
    sequence_type: str = "dna",
    fasta_path: str | None = None,
    out_path: str | None = None,
) -> AlignResult:
    """Align unaligned sequences with MAFFT, ready for `infer_tree`.

    The returned `fasta` has every row the same length and can be passed to
    `infer_tree` or `select_substitution_model` unchanged. Each output row, with
    its gaps removed, is verified to equal the input sequence before it is
    returned.

    Args:
        fasta: UNALIGNED sequences in FASTA, 2-200 of them. Gap characters are
            refused: input that is already aligned does not need this tool.
        sequence_type: "dna" (default) or "protein". Declared, never sniffed,
            and passed to MAFFT explicitly so it does not guess either.
        fasta_path: Path of a FASTA file to read instead of `fasta`.
        out_path: Write the aligned FASTA to this NEW file (never overwritten;
            its directory must exist) instead of returning it: `fasta` comes
            back None and `written_to` holds the absolute path, which
            `infer_tree`, `select_substitution_model` and `map_positions` take
            as `fasta_path`. Use it rather than copying rows between calls.
    """
    if sequence_type not in MOLTYPES:
        raise AlignmentError(
            f"Unknown sequence_type {sequence_type!r}. Valid: {list(MOLTYPES)}."
        )
    text = text_or_path(fasta, fasta_path, "fasta", "fasta_path")
    aln_mod.refuse_too_many_records(text)
    seqs = parse_fasta(text)
    # An unusable out_path is known from the path alone: refused before MAFFT
    # runs, not after the whole alignment. The write below checks again.
    if out_path is not None:
        check_new_file(out_path, "out_path")
    aligned = msa.align(seqs, sequence_type)
    stats = summarise(aligned, sequence_type)
    warnings = diagnostics.collect(stats=stats, pinned=engine.threads_pinned())
    # `ready_for_infer_tree` is infer_tree's own input checks run on the output,
    # not a second opinion about them. It used to be a taxon count alone, and
    # said True for output infer_tree then could not parse.
    ready = len(aligned) >= aln_mod.MIN_TAXA
    if ready:
        try:
            validate(aligned, sequence_type)
            require_phylogenetic_signal(aligned, sequence_type)
        except AlignmentError as exc:
            ready = False
            warnings.append({"code": "infer_tree_would_refuse", "message": str(exc)})
    else:
        warnings.append(
            {
                "code": "too_few_taxa_for_a_tree",
                "message": (
                    f"{len(aligned)} sequences were aligned, but infer_tree needs "
                    f"at least {aln_mod.MIN_TAXA}: an unrooted tree on fewer has "
                    "only one topology."
                ),
            }
        )
    lengths = [len(s) for s in seqs.values()]
    text = "".join(f">{nm}\n{s}\n" for nm, s in aligned.items())
    # Every step that can fail runs before the file is created. `mafft_version`
    # is a second subprocess, and when it ran after the write a failure left
    # the file behind, so the same call retried was refused as "already exists".
    aligner = {
        "name": "MAFFT",
        "version": msa.mafft_version(),
        "options": msa.mafft_args(sequence_type),
    }
    written = None if out_path is None else write_new_file(out_path, text, "out_path")
    return AlignResult(
        fasta=None if written else text,
        written_to=written,
        alignment=stats.__dict__,  # type: ignore[typeddict-item]
        sequence_type=sequence_type,
        input_lengths={"min": min(lengths), "max": max(lengths)},
        engine=aligner,
        ready_for_infer_tree=ready,
        warnings=warnings,
    )


def map_positions(
    aligned: bool,
    sequence: str | None = None,
    position: int | None = None,
    column: int | None = None,
    fasta: str | None = None,
    fasta_path: str | None = None,
    sequence_type: str = "dna",
) -> PositionsResult:
    """Map a residue to its alignment column, and the column to every sequence.

    Answers "which residue of B is in the same column as residue N of A" without
    counting by hand. Positions count residues from 1, gaps not counted; columns
    count from 1. At a gap, a row's position is null and `between` gives the
    residues either side.

    Args:
        aligned: true if the input is an alignment; false if unaligned, and it
            is aligned with MAFFT first, as `align_sequences` would.
        sequence: The sequence whose residue `position` is meant.
        position: A residue position in `sequence`. Give this or `column`.
        column: An alignment column. Give this or `position`.
        fasta: The sequences in FASTA.
        fasta_path: Path of a FASTA file to read instead of `fasta`.
        sequence_type: "dna" (default) or "protein".
    """
    if sequence_type not in MOLTYPES:
        raise AlignmentError(
            f"Unknown sequence_type {sequence_type!r}. Valid: {list(MOLTYPES)}."
        )
    text = text_or_path(fasta, fasta_path, "fasta", "fasta_path")
    if not aligned:
        # Reading an alignment has no sequence cap; making one does.
        aln_mod.refuse_too_many_records(text)
    seqs = parse_fasta(text)
    warnings: list[dict[str, Any]] = []
    aligned_by = None
    if aligned:
        bad = aln_mod.unrecognised_characters(
            {c for s in seqs.values() for c in s} - {positions.GAP, "?", "."},
            sequence_type,
        )
        if bad:
            raise AlignmentError(
                f"Unrecognised characters for {sequence_type}: {sorted(bad)[:8]}."
            )
    else:
        # The query is judged on what the input already says, the names and
        # the residue counts, which aligning cannot change: an impossible one
        # is refused before MAFFT runs. map_column checks it again, with the
        # column bound, once there are columns.
        msa.validate_unaligned(seqs, sequence_type)
        positions.check_query(seqs, sequence, position, column)
        seqs = msa.align(seqs, sequence_type, tool="map_positions")
        aligned_by = {
            "name": "MAFFT",
            "version": msa.mafft_version(),
            "options": msa.mafft_args(sequence_type),
        }
        warnings.append(
            {
                "code": "column_is_an_inference",
                "message": (
                    "The column comes from this MAFFT alignment. Another aligner or "
                    "settings can place a residue elsewhere, most often inside "
                    "gappy stretches: check `window` before relying on it."
                ),
            }
        )
    out = positions.map_column(seqs, sequence, position, column)
    return PositionsResult(**out, aligned_by=aligned_by, warnings=warnings)  # type: ignore[typeddict-item]


def capabilities(include_models: bool = False) -> CapabilitiesResult:
    """What this server can do, and the bounds it enforces.

    `engine_version` is the installed piqtree version (e.g. "0.8.3");
    `iqtree_version` is the IQ-TREE build inside it (e.g. "3.1.2").

    Args:
        include_models: Include the full substitution-model list (long).
    """
    # available_models() returns a cogent3 Table, not a mapping. Reading it
    # under a bare `except` previously turned that into a silent 0, which is a
    # worse answer than an error: it reads as "this engine has no models".
    models = sorted(
        str(v) for v in engine.piqtree().available_models().columns["Abbreviation"]
    )
    aligner_version, aligner_error = None, None
    try:
        aligner_version = msa.mafft_version()
    except msa.MafftFailedError as exc:
        aligner_error = str(exc)
    out = CapabilitiesResult(
        engine="IQ-TREE 3 via piqtree",
        engine_version=engine.engine_version(),
        iqtree_version=engine.iqtree_version(),
        n_substitution_models=len(models),
        criteria=list(CRITERIA),
        aligner_version=aligner_version,
        aligner_error=aligner_error,
        limits={
            "min_sequences_to_align": msa.MIN_SEQUENCES,
            "min_taxa": aln_mod.MIN_TAXA,
            "max_taxa": aln_mod.MAX_TAXA,
            "max_sites": aln_mod.MAX_SITES,
            "min_replicates": MIN_REPLICATES,
            "max_replicates": MAX_REPLICATES,
            "ufboot_min_replicates": UFBOOT_MIN_REPLICATES,
            "ufboot_max_replicates": UFBOOT_MAX_REPLICATES,
            "max_compare_shared_taxa": MAX_SHARED_TAXA,
        },
        support_thresholds={
            "supported": WEAK_SUPPORT,
            "strong": STRONG_SUPPORT,
            "ufboot_supported": UFBOOT_SUPPORT,
        },
        threads_pinned=engine.threads_pinned(),
    )
    if include_models:
        out["substitution_models"] = models
    return out


# One tool call at a time per process; see the module docstring.
_ENGINE_LOCK = threading.Lock()


_DEFAULT_HEARTBEAT = "15"


def _heartbeat_interval(raw: str) -> float:
    """`PHYLOKIT_HEARTBEAT_S` as seconds; blank means unset, as for PHYLOKIT_ROOTS.

    Any number `float` reads is kept as written, "nan", "inf" and "1e300"
    included: `_with_heartbeat` decides what each means for `join` (see
    `_beat_wait`). Text that is not a number is refused here, by the
    variable's name. `float`'s own error ("could not convert string to float:
    '15s'") named only the value, and ended the server at import.
    """
    if not raw.strip():
        raw = _DEFAULT_HEARTBEAT
    try:
        return float(raw)
    except ValueError:
        raise ValueError(
            "PHYLOKIT_HEARTBEAT_S must be a number of seconds (e.g. 15), or 0 or "
            f"less to send no heartbeat; got {raw!r}."
        ) from None


def _beat_wait(interval: float) -> float | None:
    """The timeout `_with_heartbeat` gives `join`: `interval`, or None for no beat.

    `join` raises on NaN (ValueError) and past `threading.TIMEOUT_MAX`
    (OverflowError, "inf" included), and it raised on the caller's thread
    after the helper thread had started the call and taken the engine lock:
    every call failed while its work ran on unwatched. None waits for the work
    to end, so such an interval sends no beat, which is what "inf" asks for.
    """
    return interval if interval <= threading.TIMEOUT_MAX else None


# Seconds between progress notifications. Well under any client idle timeout
# worth having; the env override exists for the protocol test.
HEARTBEAT_S = _heartbeat_interval(
    os.environ.get("PHYLOKIT_HEARTBEAT_S", _DEFAULT_HEARTBEAT)
)


# When a tool call began, set by `_as_tool` before the call waits for a worker
# thread, so that `_with_heartbeat` counts its elapsed seconds from there: the
# beats sent while the call waited and those sent once it runs then rise as one
# sequence, as the protocol requires of a progress token's values.
_CALL_STARTED: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "phylokit_call_started", default=None
)


def _with_heartbeat(call, ctx: Context | None, name: str):
    """Run `call`, sending progress every HEARTBEAT_S until it returns.

    The work runs on a helper thread so this worker thread stays free to send.
    It covers the wait for `_ENGINE_LOCK` too, because `call` takes the lock.
    `report_progress` is a no-op when the client sent no progress token, so a
    client that did not ask gets nothing extra. The value is elapsed seconds,
    which only increases, as the protocol requires. It is not rounded: to a
    tenth of a second, two beats less than 0.1 s apart sent the same value.

    A Context with no request behind it (`mcp.call_tool` in-process) has no
    client to notify, so it gets no heartbeat: `report_progress` raises there.
    A heartbeat that fails while sending fails the call, but only after the
    work has finished and released the lock. Raising at once left the engine
    call running on its helper thread, and the next call raced it.
    """
    if ctx is None or HEARTBEAT_S <= 0 or not _has_request(ctx):
        return call()
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = call()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
            box["error"] = exc

    wait = _beat_wait(HEARTBEAT_S)
    start = _CALL_STARTED.get()
    if start is None:
        start = time.monotonic()
    worker = threading.Thread(target=target, name=f"phylokit-{name}", daemon=True)
    worker.start()
    while True:
        worker.join(wait)
        if not worker.is_alive():
            break
        elapsed = time.monotonic() - start
        try:
            anyio.from_thread.run(
                ctx.report_progress,
                elapsed,
                None,
                f"{name} still running, {elapsed:.0f} s",
            )
        except Exception as exc:
            worker.join()
            raise RuntimeError(
                f"{name}: progress notification failed after {elapsed:.0f} s "
                f"({type(exc).__name__}: {exc}); the call ran to completion "
                "but its result was not returned."
            ) from exc
    if "error" in box:
        raise box["error"]
    return box["value"]


def _has_request(ctx: Context) -> bool:
    """Whether `ctx` belongs to a client request (the SDK raises if not)."""
    try:
        _ = ctx.request_context
    except ValueError:
        return False
    return True


def _surfaces_refusals(fn):
    """Re-raise an anticipated refusal as ToolError so its text reaches the model.

    Since mcp 2.1 (python-sdk #3314) MCPServer treats any exception other than
    ToolError as a crash: the model sees only `Error executing tool <name>` and
    the reason stays in the server log. Under mcp 2.0 the text went through
    regardless, which is why nothing here needed to say so. Every refusal this
    server raises on purpose is a ValueError — AlignmentError and the argument
    checks in bootstrap and inference — and the message is the product: a ragged
    alignment, an unknown criterion, too few replicates, each says what to do
    instead. The conversion happens once, at registration, so the tool functions
    keep raising their own types for the unit tests that import them directly.
    Anything else IS a crash and stays masked as the SDK intends.

    The libraries underneath do not share that convention: cogent3 reports bad
    input as AlphabetError or TreeParseError, piqtree an out-of-range seed as a
    pybind TypeError and a model for the wrong molecule as a RuntimeError. None
    is a ValueError, so each reached the caller as a bare crash. The fix is not
    to widen this net -- a TypeError or RuntimeError is also what a real bug
    raises -- but to classify at the input boundary, where it is known that the
    caller's argument is at fault: `alignment.to_cogent3` and `newick.parse_newick`
    translate the parse errors into ValueError subclasses, and the seed and
    model/molecule checks run before the engine is called at all.
    """

    def locked(*args, **kwargs):
        with _ENGINE_LOCK:
            return fn(*args, **kwargs)

    @functools.wraps(fn)
    def wrapper(*args, ctx: Context | None = None, **kwargs):
        # The call runs in this thread's context even on the heartbeat's helper
        # thread, which a plain `threading.Thread` would start without it: that
        # context carries `cancel_requested`, set by `_stop_when_cancelled`.
        run = contextvars.copy_context().run
        try:
            return _with_heartbeat(
                functools.partial(run, locked, *args, **kwargs), ctx, fn.__name__
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    # MCPServer injects a Context into the parameter annotated with it and
    # leaves it out of the tool's input schema. `functools.wraps` copies the
    # tool's own signature and annotations, which have no such parameter, so
    # both are extended here rather than adding `ctx` to every tool function.
    sig = inspect.signature(fn)
    ctx_param = inspect.Parameter(
        "ctx", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Context | None
    )
    wrapper.__signature__ = sig.replace(
        parameters=[*sig.parameters.values(), ctx_param]
    )
    wrapper.__annotations__ = {**typing.get_type_hints(fn), "ctx": Context | None}
    return wrapper


def _bool_as_sent(value, handler):
    """A JSON boolean reaches the tool as a bool; anything else as `int` reads it."""
    return value if isinstance(value, bool) else handler(value)


def _null_as_sent(value, handler):
    """A JSON null reaches the tool as None; anything else as `str` reads it."""
    return None if value is None else handler(value)


# What the SDK's argument model reads an `int` or a `str | None` parameter as.
# Each validates as before and publishes the same schema, but hands the tool
# the value the client sent where the SDK would have changed it:
#
# - pydantic's lax mode reads JSON `true` as the integer 1, so `length: true`
#   simulated one site and `seed: true` ran seed 1, past the `engine.is_integer`
#   check every count argument has, which refuses a bool on a direct call.
#   The bool now reaches that check, and its refusal names it.
# - the SDK JSON-decodes a string given for any parameter not declared exactly
#   `str`, so `"null"` for a `str | None` became None: a row or a file named
#   null could not be addressed, and the call was refused as if it were absent.
#   Declared `str`, with JSON null let through as None, it is not decoded.
_INT_AS_SENT = Annotated[int, WrapValidator(_bool_as_sent)]
_NULLABLE_STR_AS_SENT = Annotated[
    str,
    WrapValidator(_null_as_sent),
    WithJsonSchema(TypeAdapter(str | None).json_schema()),
]


def _as_sent(annotation):
    """`annotation` with each `int` and `str | None` in it read as sent."""
    if annotation is int:
        return _INT_AS_SENT
    if annotation == str | None:
        return _NULLABLE_STR_AS_SENT
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        # A union of a tuple built at run time has no `X | Y` spelling.
        parts = tuple(_as_sent(a) for a in typing.get_args(annotation))
        return typing.Union[parts]  # noqa: UP007
    return annotation


def _as_tool(fn):
    """The coroutine `build_server` registers for the tool function `fn`.

    It runs `_surfaces_refusals(fn)` on anyio's shared worker pool, as
    MCPServer runs a sync tool, and covers the wait for a thread itself.
    `_with_heartbeat` beats from the call's worker thread, and the pool lends
    40 threads at once: with the engine busy, the 41st and later calls of a
    turn queued for a thread with nothing to send their progress, silent for
    as long as the call ahead of them ran, and a client with an idle timeout
    aborted them. A queued call now beats from the event loop, a coroutine
    holding no thread, until its thread starts and `_with_heartbeat` takes
    over, counting from the same start (`_CALL_STARTED`). The pool's cap stays:
    a burst of calls costs 40 threads (and their helpers) at most, not one
    each. Cancellation is as for a sync tool: a call still queued is dropped,
    and one whose thread runs is not abandoned.

    A heartbeat that fails while the call is queued fails the call, which then
    never runs: its thread, if it has started, returns before the work.

    Its signature is the tool's, with `_as_sent` applied, so the argument model
    the SDK builds from it hands the tool each argument as the client sent it.
    """
    guarded = _surfaces_refusals(fn)
    name = fn.__name__

    async def tool(**kwargs):
        ctx = kwargs.get("ctx")
        work = functools.partial(guarded, **kwargs)
        if (
            ctx is None
            or not HEARTBEAT_S > 0
            or _beat_wait(HEARTBEAT_S) is None
            or not _has_request(ctx)
        ):
            return await anyio.to_thread.run_sync(work)
        start = time.monotonic()
        sending = anyio.Lock()
        admitted = False
        failed: list[tuple[float, Exception]] = []

        async def admit() -> bool:
            # Run from the worker thread as it starts: once this returns, no
            # queued beat is in flight or will be sent.
            nonlocal admitted
            async with sending:
                admitted = True
            return not failed

        def run():
            if not anyio.from_thread.run(admit):
                return None
            return work()

        async def beat_while_queued(waiting: anyio.CancelScope) -> None:
            while True:
                await anyio.sleep(HEARTBEAT_S)
                async with sending:
                    if admitted:
                        return
                    elapsed = time.monotonic() - start
                    try:
                        await ctx.report_progress(
                            elapsed, None, f"{name} queued, {elapsed:.0f} s"
                        )
                    except Exception as exc:  # noqa: BLE001 - raised as the call's failure below
                        failed.append((elapsed, exc))
                        waiting.cancel()
                        return

        # The call's own exception is raised after the task group, not in it:
        # one raised inside reaches the SDK wrapped in an ExceptionGroup, and a
        # refusal's ToolError is then reported as a crash.
        result, error = None, None
        token = _CALL_STARTED.set(start)
        try:
            with anyio.CancelScope() as waiting:
                async with anyio.create_task_group() as tg:
                    tg.start_soon(beat_while_queued, waiting)
                    try:
                        result = await anyio.to_thread.run_sync(run)
                    except Exception as exc:  # noqa: BLE001 - raised below
                        error = exc
                    finally:
                        tg.cancel_scope.cancel()
        finally:
            _CALL_STARTED.reset(token)
        if error is not None:
            raise error
        if failed:
            elapsed, cause = failed[0]
            raise RuntimeError(
                f"{name}: progress notification failed after {elapsed:.0f} s "
                f"queued ({type(cause).__name__}: {cause}); the call did not run."
            ) from cause
        return result

    functools.update_wrapper(tool, guarded)
    sig = inspect.signature(guarded)
    tool.__signature__ = sig.replace(
        parameters=[
            p.replace(annotation=_as_sent(p.annotation))
            for p in sig.parameters.values()
        ]
    )
    tool.__annotations__ = {
        name: _as_sent(hint) for name, hint in guarded.__annotations__.items()
    }
    return tool


# How long work waits between two engine calls for a cancellation already sent
# but still unread (see `_stop_when_cancelled`). From the end of an engine call
# to the Event being set took 1.5 to 2.5 ms when the work did not wait, so
# competing with it for the GIL; 10 ms is four times that. Each nonparametric
# replicate pays it once, against 25-93 s for one replicate on the field data.
_CANCEL_READ_S = 0.01


async def _stop_when_cancelled(ctx, call_next):
    """Tell a tool call's engine work to stop once the call is cancelled.

    On `notifications/cancelled` the SDK cancels the request's scope, which this
    middleware runs inside. A sync tool runs on a worker thread that scope
    cannot interrupt: anyio waits for the thread to return. So the work is
    handed a `cancelled()` to ask (`bootstrap.cancel_requested`), backed by an
    Event that a watcher task in the same scope sets when cancelled. It is also
    set once the call has returned, when nothing is left to ask.

    `cancelled()` waits up to `_CANCEL_READ_S` for the Event, not just reads
    it. IQ-TREE holds the GIL for a whole engine call, so a cancellation that
    arrives during one sits unread in the SDK's stdin thread until the call
    returns, and the next replicate began 0.7 ms later, before the event loop
    had read it. Waiting releases the GIL, and returns as soon as it is set.
    """
    if ctx.method != "tools/call":
        return await call_next(ctx)
    stop = threading.Event()

    def cancelled() -> bool:
        return stop.wait(_CANCEL_READ_S)

    async def watch() -> None:
        try:
            await anyio.sleep_forever()
        finally:
            stop.set()

    token = cancel_requested.set(cancelled)
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(watch)
            try:
                return await call_next(ctx)
            finally:
                tg.cancel_scope.cancel()
    finally:
        cancel_requested.reset(token)


def build_server() -> MCPServer:
    """Construct a fresh server.

    A factory rather than a module-level singleton, matching breedsim-mcp and
    plantcv-mcp: a test that needs a server gets its own, and importing this
    module no longer has the side effect of constructing one.

    The tool functions stay at module level and are registered here. The sibling
    servers nest their tool definitions inside this function, which they can do
    because their tools are thin wrappers over logic that lives in other modules.
    Here the tool functions ARE the implementation and are unit-tested by direct
    import, so nesting them would make the logic unreachable. Registering instead
    of nesting keeps both properties, and puts the whole tool surface in one place.
    """
    # `version` defaults to "" in MCPServer, which is what serverInfo carried.
    mcp = MCPServer("phylokit-mcp", version=__version__, instructions=INSTRUCTIONS)
    mcp.middleware.append(_stop_when_cancelled)
    mcp.tool(
        title="Infer a phylogenetic tree with bootstrap support",
        annotations=_READ_ONLY,
        structured_output=True,
    )(_as_tool(infer_tree))
    mcp.tool(
        title="Rank substitution models, with the margin over the runners-up",
        annotations=_READ_ONLY,
        structured_output=True,
    )(_as_tool(select_substitution_model))
    mcp.tool(
        title="Compare two tree topologies",
        annotations=_READ_ONLY,
        structured_output=True,
    )(_as_tool(compare_trees))
    mcp.tool(
        title="Simulate an alignment from a known tree",
        annotations=_READ_ONLY,
        structured_output=True,
    )(_as_tool(simulate_alignment))
    mcp.tool(
        title="Align sequences with MAFFT, ready for infer_tree",
        # Not read-only since `out_path`: it can create a file. Never destructive:
        # an existing file is refused, not overwritten.
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
        structured_output=True,
    )(_as_tool(align_sequences))
    mcp.tool(
        title="Map a residue to its alignment column and across sequences",
        annotations=_READ_ONLY,
        structured_output=True,
    )(_as_tool(map_positions))
    mcp.tool(
        title="Engine capabilities and limits",
        annotations=_READ_ONLY,
        structured_output=True,
    )(_as_tool(capabilities))
    return mcp


def main() -> None:
    import argparse

    from .roots import ENV as roots_env
    from .roots import set_roots

    parser = argparse.ArgumentParser(
        prog="phylokit-mcp",
        description="Phylogenetic inference as an MCP server (stdio).",
    )
    parser.add_argument(
        "--root",
        action="append",
        metavar="DIR",
        help=(
            "only open fasta_path and trees_path files, and only create out_path "
            f"files, under DIR (repeatable; also {roots_env}, os.pathsep-separated). "
            "Unset: open any path the host user can."
        ),
    )
    args = parser.parse_args()
    if args.root:
        set_roots(args.root)
    mcp = build_server()
    with _serving_as_a_process():
        mcp.run()


def _remove_engine_scratch() -> None:
    """Remove the scratch directory of the engine call in flight, if any.

    piqtree (0.8.3, `iqtree._decorator`) chdirs into a fresh
    `<TMPDIR>/piqtree_*` directory for the length of an engine call and
    removes it in a `finally`. A signal's default action skips that
    `finally`, so the directory, holding IQ-TREE's checkpoint, log and trees
    for the caller's data, was left behind by every interrupted call. Calls
    run one at a time (`_ENGINE_LOCK`), so the working directory names the
    only one there can be. IQ-TREE may still be writing into it, so a
    removal that races a new file is retried; once the directory is gone, no
    file can be created in it.
    """
    try:
        cwd = os.getcwd()
    except OSError:
        return
    tmp = os.path.realpath(tempfile.gettempdir())
    if os.path.dirname(cwd) != tmp or not os.path.basename(cwd).startswith("piqtree_"):
        return
    for _ in range(10):
        shutil.rmtree(cwd, ignore_errors=True)
        if not os.path.lexists(cwd):
            return


def _end_on_signal(signum: int, _frame: object) -> None:
    """End the process as `signum`'s default action would, after the cleanup
    that default action skips. Exiting from the event loop instead does not
    work: mcp's stdio transport reads stdin on a thread that a cancelled loop
    waits for, so Ctrl-C left the server running until stdin closed, then
    printed a KeyboardInterrupt traceback."""
    _remove_engine_scratch()
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


@contextlib.contextmanager
def _serving_as_a_process() -> typing.Iterator[None]:
    """What the stdio server needs from its process, undone on return.

    - SIGINT and SIGTERM end the process at once, as the signal it was sent
      (exit status -2 or -15), with no traceback, and with the in-flight
      engine call's scratch directory removed (`_end_on_signal`).
    - The log handlers the SDK pointed at stderr write to a private
      duplicate of fd 2. piqtree points fd 2 itself at /dev/null for the
      length of every engine call, so a line logged meanwhile for another
      call (a schema rejection, which does not wait for `_ENGINE_LOCK`) was
      lost. The stdio transport escapes the same swap of fd 1 the same way.
      #217 needed this half first: its wait between replicates moved most of
      the event loop's logging out of the engine's window, so the test
      pinning this bug passed by chance on CI while still losing about 1
      line in 80 on other hosts.
    """
    with open(
        os.dup(2),
        "w",
        encoding=sys.stderr.encoding or "utf-8",
        errors="backslashreplace",
        buffering=1,
    ) as stream:
        undo: list[typing.Callable[[], object]] = []
        for handler in logging.getLogger().handlers:
            # The SDK installs rich's RichHandler, whose console writes to
            # sys.stderr, or without rich a StreamHandler on sys.stderr.
            console = getattr(handler, "console", None)
            if console is not None and console.file is sys.stderr:
                console.file = stream
                undo.append(functools.partial(setattr, console, "file", None))
            elif (
                isinstance(handler, logging.StreamHandler)
                and handler.stream is sys.stderr
            ):
                handler.setStream(stream)
                undo.append(functools.partial(handler.setStream, sys.stderr))
        for signum in (signal.SIGINT, signal.SIGTERM):
            undo.append(
                functools.partial(signal.signal, signum, signal.getsignal(signum))
            )
            signal.signal(signum, _end_on_signal)
        try:
            yield
        finally:
            for step in reversed(undo):
                step()


# `python -m phylokit_mcp.server` must work, not just the console script — it is
# what a client config most often points at, and it is what the protocol test
# launches.
if __name__ == "__main__":
    main()


__all__ = ["AlignmentError", "build_server", "main"]
