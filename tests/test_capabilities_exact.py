"""`capabilities()` called directly, its whole result compared.

27 of its 61 mutants survived the nightly mutation run (#51, at c11d960).
Each test that called it read a field or two: `test_align.py` the aligner's
two and `limits["min_sequences_to_align"]`, `test_audit_findings.py` the two
version strings and that `engine` contains "IQ-TREE 3", and the protocol
tests only that it answers. So no test observed the default that leaves the
model list out (flipped to True), the model names (each one `str(None)`, the
count unchanged), the `engine` text past "IQ-TREE 3", the other seven
`limits` keys or any `support_thresholds` key (each renamed), or the list
`include_models=True` adds (None, or under another key). The protocol layer
could not see them either: through MCP the schema fills in
`include_models=False`, and it types `limits` and `support_thresholds` as
maps from any string, so a renamed key passes its validation.

Each test here compares a whole result. What `capabilities` chooses (the
engine's name, the criteria, the limits and the support lines) is written
out; what it reports from elsewhere is read from that source: piqtree's
installed metadata, its compiled extension, its model registry and its own
model-name parser, and the `mafft` binary. The limits are also checked
against the checks that apply them, since a caller sizes its input by them.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import shutil
import stat
import subprocess
from pathlib import Path

import anyio
import piqtree
import pytest
from piqtree.model import get_substitution_model

from phylokit_mcp.alignment import AlignmentError, validate
from phylokit_mcp.bootstrap import validate_replicates
from phylokit_mcp.msa import validate_unaligned
from phylokit_mcp.server import build_server, capabilities

# Written out, not imported: a test that read the constants `capabilities`
# reports would agree with any value they took.
LIMITS = {
    "min_sequences_to_align": 2,
    "min_taxa": 4,
    "max_taxa": 200,
    "max_sites": 100_000,
    "min_replicates": 20,
    "max_replicates": 1000,
    "ufboot_min_replicates": 1000,
    "ufboot_max_replicates": 10_000,
    "max_compare_shared_taxa": 1000,
}
# The nonparametric bootstrap's customary lines, and UFBoot2's: its authors
# read a clade as supported at 95 (Hoang et al. 2018).
SUPPORT_THRESHOLDS = {"supported": 0.70, "strong": 0.95, "ufboot_supported": 0.95}
# The models `infer_tree`'s own docs name ("JC", "HKY", "GTR+G", "LG+G", "WAG").
DOCUMENTED_MODELS = {"JC", "HKY", "GTR", "LG", "WAG"}


def _mafft_version_line() -> str:
    """The first line the `mafft` on PATH prints for `--version` (MAFFT writes
    it to stderr), asked of the binary here rather than through `msa`."""
    exe = shutil.which("mafft")
    assert exe is not None, "MAFFT is not on PATH; see tests/test_align.py"
    done = subprocess.run(
        [exe, "--version"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    line = (done.stderr + done.stdout).strip().splitlines()[0]
    assert line.startswith("v"), line
    return line


def _engine_models() -> list[str]:
    """Every model in piqtree's registry, read per molecule type, sorted."""
    return sorted(
        str(name)
        for moltype in ("dna", "protein")
        for name in piqtree.available_models(moltype).columns["Abbreviation"]
    )


def test_the_whole_result_names_the_engine_its_limits_and_its_support_lines(
    monkeypatch,
):
    """Called with no argument, the result is every field but the model list,
    each exact: the versions are piqtree's installed distribution and the
    IQ-TREE build in its compiled extension (`_piqtree`), the model count is
    the registry's, and the aligner is the binary's own version line."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert capabilities() == {
        "engine": "IQ-TREE 3 via piqtree",
        "engine_version": importlib.metadata.version("piqtree"),
        "iqtree_version": importlib.import_module("_piqtree").__iqtree_version__,
        "n_substitution_models": len(_engine_models()),
        "criteria": ["AIC", "AICc", "BIC"],
        "aligner_version": _mafft_version_line(),
        "aligner_error": None,
        "limits": LIMITS,
        "support_thresholds": SUPPORT_THRESHOLDS,
        "threads_pinned": True,
    }


def test_include_models_adds_every_model_in_the_registry_and_nothing_else():
    """`include_models=True` adds one key, `substitution_models`: every model
    in piqtree's registry, sorted, once each, as many as
    `n_substitution_models` says. Each name is one piqtree's own model-name
    parser reads back as itself, which is what a caller does with it
    (`model="HKY"`), and the models `infer_tree`'s docs name are among them."""
    full = capabilities(include_models=True)
    models = full["substitution_models"]
    assert full == {**capabilities(), "substitution_models": models}
    assert models == _engine_models()
    assert len(set(models)) == len(models) == full["n_substitution_models"]
    assert DOCUMENTED_MODELS <= set(models)
    assert [get_substitution_model(name).iqtree_str() for name in models] == models


def test_threads_pinned_is_reported_true_only_while_omp_num_threads_is_1(
    monkeypatch,
):
    """The field is `engine.threads_pinned()`, read at call time: pinned only
    while OMP_NUM_THREADS is "1", the value `engine` sets before piqtree loads.
    Another value, an empty one or none is reported unpinned, and nothing else
    in the result moves."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    pinned = capabilities()
    assert pinned["threads_pinned"] is True
    for value in ("4", ""):
        monkeypatch.setenv("OMP_NUM_THREADS", value)
        assert capabilities() == {**pinned, "threads_pinned": False}
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert capabilities() == {**pinned, "threads_pinned": False}


def _stand_in(directory: Path, body: str) -> str:
    directory.mkdir()
    exe = directory / "mafft"
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return str(exe)


def test_a_broken_aligner_is_named_and_an_absent_one_is_not_an_error(
    monkeypatch, tmp_path
):
    """Three states, told apart by the two aligner fields alone. Working: the
    binary's version line and no error, the positive control for the other
    two. Installed but broken: no version, and the error's whole message,
    which names the binary and its exit status, so the state does not read as
    "not installed". Absent: neither, because only `align_sequences` needs
    MAFFT. Nothing else in the result moves."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    working = capabilities()
    assert working["aligner_version"] == _mafft_version_line()
    assert working["aligner_error"] is None

    broken = _stand_in(tmp_path / "broken", "exit 3\n")
    monkeypatch.setenv("PATH", str(tmp_path / "broken"))
    assert capabilities() == {
        **working,
        "aligner_version": None,
        "aligner_error": f"`{broken} --version` printed nothing (exit 3).",
    }

    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert capabilities() == {
        **working,
        "aligner_version": None,
        "aligner_error": None,
    }


def test_the_tool_returns_the_same_result_through_mcp():
    """The protocol layer passes the result through whole: with no arguments
    the input schema's default leaves the list out, as a direct call does,
    and the output schema neither drops nor renames a field, with the list
    or without it."""
    mcp = build_server()

    async def call(arguments: dict) -> dict | None:
        return (await mcp.call_tool("capabilities", arguments)).structured_content

    assert anyio.run(call, {}) == capabilities()
    assert anyio.run(call, {"include_models": True}) == capabilities(
        include_models=True
    )


def _taxa(n: int, sites: int = 4) -> dict[str, str]:
    return {f"t{i:03d}": "ACGT"[i % 4] * sites for i in range(n)}


def _refusal(error: type[Exception], check, *args) -> str:
    with pytest.raises(error) as exc:
        check(*args)
    return str(exc.value)


def test_each_reported_limit_is_the_edge_its_check_enforces():
    """A caller sizes its input by these numbers, so each is where the check
    that applies it draws the line: accepted at the reported edge, refused one
    past it, by a refusal that names the same number. `infer_tree` and
    `select_substitution_model` apply the taxon and site limits through
    `validate`, `align_sequences` through `validate_unaligned`, and
    `infer_tree` each bootstrap's replicate range through
    `validate_replicates`."""
    limits = capabilities()["limits"]
    low, high = limits["min_taxa"], limits["max_taxa"]
    sites, pair = limits["max_sites"], limits["min_sequences_to_align"]

    assert validate(_taxa(low)) is None
    assert _refusal(AlignmentError, validate, _taxa(low - 1)) == (
        f"Need at least {low} sequences, got {low - 1}. An unrooted tree on "
        "three or fewer taxa has only one topology, so there is nothing to "
        "infer and no clade that could be supported."
    )
    assert validate(_taxa(high)) is None
    assert _refusal(AlignmentError, validate, _taxa(high + 1)) == (
        f"Got {high + 1} sequences; this server caps at {high}. Bootstrap cost "
        "grows with taxon count and the server is synchronous."
    )
    assert validate(_taxa(low, sites)) is None
    assert _refusal(AlignmentError, validate, _taxa(low, sites + 1)) == (
        f"Alignment is {sites + 1} sites; this server caps at {sites}."
    )

    assert validate_unaligned(_taxa(pair)) is None
    assert _refusal(AlignmentError, validate_unaligned, _taxa(pair - 1)) == (
        f"Need at least {pair} sequences to align, got {pair - 1}."
    )
    assert validate_unaligned(_taxa(high)) is None
    assert _refusal(AlignmentError, validate_unaligned, _taxa(high + 1)) == (
        f"Got {high + 1} sequences; this server caps at {high}."
    )
    assert validate_unaligned(_taxa(pair, sites)) is None
    assert _refusal(AlignmentError, validate_unaligned, _taxa(pair, sites + 1)) == (
        f"Sequence 't000' is {sites + 1} residues; this server caps at {sites}."
    )

    ranges = {
        "bootstrap": (
            limits["min_replicates"],
            limits["max_replicates"],
            (
                "replicates must be between {low} and {high}, got {n}. Fewer "
                "than {low} gives a support value whose own sampling error is "
                "larger than the differences it is being used to judge."
            ),
        ),
        "ufboot": (
            limits["ufboot_min_replicates"],
            limits["ufboot_max_replicates"],
            (
                "ufboot replicates must be between {low} and {high}, got {n}. "
                "IQ-TREE refuses UFBoot2 below {low}; it is cheap enough that "
                "the floor costs little."
            ),
        ),
    }
    for method, (least, most, message) in ranges.items():
        assert validate_replicates(least, method) is None
        assert validate_replicates(most, method) is None
        for n in (least - 1, most + 1):
            assert _refusal(ValueError, validate_replicates, n, method) == (
                message.format(low=least, high=most, n=n)
            )
