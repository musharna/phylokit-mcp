"""Audit: what each tool does when something it relies on outside Python is
absent or unusable -- the MAFFT binary, the piqtree package, the server's
working directory.

The bar is a clear error at the point of use, not a crash deep inside: a
refusal that names the fix reaches an MCP caller as text (`ToolError`), while
any other exception is masked by the SDK as "Error executing tool <name>".
Every check here goes through `build_server().call_tool` or the module the
tool calls, with the real MAFFT, the real piqtree and the real file system.
The stand-in `mafft` files are real executables on a real PATH; they exist to
reach states (a missing interpreter, a file the kernel cannot exec) that an
installed MAFFT never shows.

Each test that records a bug is a strict xfail with the bug in its reason, and
asserts the valid path first, so it fails for the stated reason and not
because the fixture is broken.
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
from pathlib import Path

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from phylokit_mcp import engine, inputs, msa
from phylokit_mcp.inputs import InputFileError
from phylokit_mcp.server import build_server

# Written out, not imported: a test that read the module's constant would
# agree with any text it held.
MAFFT_HINT = (
    "align_sequences needs the MAFFT binary on PATH and it was not found. "
    "Install it with `apt install mafft`, `brew install mafft` or "
    "`conda install -c bioconda mafft`, then restart the server. The tree tools "
    "do not need it and keep working without it."
)
PIQTREE_HINT = (
    "phylokit-mcp needs piqtree, the official IQ-TREE Python bindings (IQ-TREE 3 in piqtree 0.8).\n"
    "Install it with:  pip install 'piqtree>=0.8,<0.9'\n"
    "piqtree publishes prebuilt wheels for Python 3.12+ on Linux and macOS; if "
    "pip is trying to build from source, check that your Python is 3.12 or newer."
)

TREE = "(((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1):0.1,(E:0.1,F:0.1):0.1,G:0.2);"
TREE_A = "((A,B),(C,D),(E,F));"
TREE_B = "((A,C),(B,D),(E,F));"
# Already aligned: row b has a gap at column 3.
ALIGNED = ">a\nACGTACGT\n>b\nAC-TACGT\n"
UNALIGNED = ">a\nACGTACGTAC\n>b\nACGTACTAC\n"


def _call(mcp, name: str, arguments: dict) -> dict:
    async def go():
        return (await mcp.call_tool(name, arguments)).structured_content

    return anyio.run(go)


def _refused(mcp, name: str, arguments: dict) -> ToolError:
    with pytest.raises(ToolError) as exc:
        _call(mcp, name, arguments)
    return exc.value


def _executable(directory: Path, content: bytes) -> Path:
    """`directory/mafft`, executable, holding exactly `content`."""
    directory.mkdir()
    exe = directory / "mafft"
    exe.write_bytes(content)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return exe


# Two ways a `mafft` on PATH passes `shutil.which` and still cannot be run:
# a wrapper script whose interpreter has gone (a moved conda env, a removed
# Homebrew prefix), where the kernel reports ENOENT for a file that exists;
# and a file that is no program at all, where it reports ENOEXEC.
UNRUNNABLE = {
    "missing_interpreter": b"#!/nonexistent/phylokit-audit/sh\nexit 0\n",
    "not_a_program": b"\x7fELF-truncated\x00\x01\x02",
}


@pytest.fixture
def real_mafft() -> str:
    exe = shutil.which("mafft")
    assert exe is not None, "MAFFT is not on PATH; see tests/test_align.py"
    return exe


# --- MAFFT absent -----------------------------------------------------------


def test_without_mafft_the_tree_tools_answer_and_unaligned_mapping_refuses(
    monkeypatch, tmp_path, real_mafft
):
    """The aligner's install hint promises "The tree tools do not need it and
    keep working without it". With PATH holding no `mafft`, each tree tool
    answers through MCP exactly as it does with MAFFT present (simulation and
    the RF distance compared whole; the ML tree by its clades, since IQ-TREE's
    search is not bit-exact), `capabilities` reports the aligner as absent
    rather than broken, `map_positions` on an alignment needs no aligner, and
    `map_positions` on unaligned input is refused with the install text, not
    masked as a crash. Positive control: the same unaligned call with MAFFT on
    PATH answers."""
    mcp = build_server()
    simulate = {"newick": TREE, "length": 300, "seed": 7}
    compare = {"newick_a": TREE_A, "newick_b": TREE_B}
    mapping = {"aligned": True, "fasta": ALIGNED, "sequence": "a", "position": 4}
    unaligned = {"aligned": False, "fasta": UNALIGNED, "sequence": "a", "position": 7}

    with_mafft = {
        "simulate": _call(mcp, "simulate_alignment", simulate),
        "compare": _call(mcp, "compare_trees", compare),
        "mapping": _call(mcp, "map_positions", mapping),
        "unaligned": _call(mcp, "map_positions", unaligned),
        "capabilities": _call(mcp, "capabilities", {}),
    }
    assert with_mafft["unaligned"]["aligned_by"]["name"] == "MAFFT"
    assert with_mafft["capabilities"]["aligner_version"] is not None
    fasta = with_mafft["simulate"]["fasta"]
    tree = _call(mcp, "infer_tree", {"fasta": fasta, "replicates": 20})
    select = {"fasta": fasta, "models": ["JC", "HKY"]}
    with_mafft_ranked = _call(mcp, "select_substitution_model", select)
    assert with_mafft_ranked["n_models_compared"] == 2

    nowhere = tmp_path / "nowhere"
    nowhere.mkdir()
    monkeypatch.setenv("PATH", str(nowhere))
    assert shutil.which("mafft") is None

    assert _call(mcp, "simulate_alignment", simulate) == with_mafft["simulate"]
    assert _call(mcp, "compare_trees", compare) == with_mafft["compare"]
    assert _call(mcp, "map_positions", mapping) == with_mafft["mapping"]
    assert _call(mcp, "capabilities", {}) == {
        **with_mafft["capabilities"],
        "aligner_version": None,
        "aligner_error": None,
    }
    no_mafft_tree = _call(mcp, "infer_tree", {"fasta": fasta, "replicates": 20})
    assert no_mafft_tree["newick_topology"] == tree["newick_topology"]
    assert [c["clade"] for c in no_mafft_tree["support"]["clades"]] == [
        c["clade"] for c in tree["support"]["clades"]
    ]
    ranked = _call(mcp, "select_substitution_model", select)
    assert ranked["n_models_compared"] == 2
    assert sorted(ranked["restricted_to"]) == ["HKY", "JC"]
    assert ranked["best_model"] == with_mafft_ranked["best_model"]

    refusal = _refused(mcp, "map_positions", unaligned)
    assert type(refusal) is ToolError  # a refusal, not UnexpectedToolError
    assert str(refusal) == f"Error executing tool map_positions: {MAFFT_HINT}"

    monkeypatch.setenv("PATH", os.path.dirname(real_mafft))
    assert _call(mcp, "map_positions", unaligned) == with_mafft["unaligned"]


# --- MAFFT installed but not runnable ---------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "msa.mafft_version lets the OSError from an unrunnable `mafft` escape "
        "and capabilities catches only MafftFailedError, so the whole "
        "capabilities tool crashes instead of filling aligner_error"
    ),
    raises=UnexpectedToolError,
)
@pytest.mark.parametrize("kind", sorted(UNRUNNABLE))
def test_capabilities_reports_an_unrunnable_mafft_as_aligner_error(
    monkeypatch, tmp_path, kind
):
    """`capabilities` has an `aligner_error` field for an installed MAFFT that
    does not work, and the tree tools do not need MAFFT, so an unrunnable one
    must not take `capabilities` down with it. Positive control: a stand-in
    that prints a version line is reported as that version, from the same
    PATH arrangement."""
    mcp = build_server()
    good = _executable(
        tmp_path / "good", b"#!/bin/sh\necho 'v7.999 (2099/01/01)' >&2\n"
    )
    monkeypatch.setenv("PATH", str(good.parent))
    working = _call(mcp, "capabilities", {})
    assert working["aligner_version"] == "v7.999 (2099/01/01)"
    assert working["aligner_error"] is None

    bad = _executable(tmp_path / kind, UNRUNNABLE[kind])
    monkeypatch.setenv("PATH", str(bad.parent))
    assert shutil.which("mafft") == str(bad)
    result = _call(mcp, "capabilities", {})  # today: UnexpectedToolError
    assert result["aligner_version"] is None
    assert isinstance(result["aligner_error"], str)
    assert str(bad) in result["aligner_error"]
    assert {k: v for k, v in result.items() if not k.startswith("aligner_")} == {
        k: v for k, v in working.items() if not k.startswith("aligner_")
    }


@pytest.mark.xfail(
    strict=True,
    reason=(
        "msa.align lets the OSError from an unrunnable `mafft` escape raw: "
        "a missing interpreter reads as FileNotFoundError naming the mafft "
        "file, which exists, instead of MafftFailedError"
    ),
    raises=OSError,
)
@pytest.mark.parametrize("kind", sorted(UNRUNNABLE))
def test_align_with_an_unrunnable_mafft_is_a_mafft_failure_that_names_it(
    monkeypatch, tmp_path, real_mafft, kind
):
    """MAFFT found on PATH but not runnable is the module's own failure,
    `MafftFailedError` ("MAFFT ran and did not produce a usable alignment",
    the type `mafft_version` already uses for a `--version` that hangs), and
    its message names the binary. Positive control: the real MAFFT aligns the
    same input."""
    seqs = {"a": "ACGTACGTAC", "b": "ACGTACTAC"}
    monkeypatch.setenv("PATH", os.path.dirname(real_mafft))
    assert msa.align(seqs) == {"a": "ACGTACGTAC", "b": "ACGTAC-TAC"}

    bad = _executable(tmp_path / kind, UNRUNNABLE[kind])
    monkeypatch.setenv("PATH", str(bad.parent))
    with pytest.raises(msa.MafftFailedError) as exc:  # today: raw OSError
        msa.align(seqs)
    assert type(exc.value) is msa.MafftFailedError
    assert str(bad) in str(exc.value)


# --- piqtree not importable --------------------------------------------------


def _without_piqtree(monkeypatch) -> None:
    """Make `import piqtree` fail as it does when the package or its compiled
    extension cannot load, and drop engine's cached module."""
    monkeypatch.setattr(engine, "_piqtree", None)
    monkeypatch.setitem(sys.modules, "piqtree", None)


ENGINE_TOOLS = {
    "capabilities": lambda fasta: {},
    "simulate_alignment": lambda fasta: {"newick": TREE, "length": 300, "seed": 7},
    "infer_tree": lambda fasta: {"fasta": fasta, "replicates": 20},
    "select_substitution_model": lambda fasta: {
        "fasta": fasta,
        "models": ["JC", "HKY"],
    },
}


@pytest.mark.xfail(
    strict=True,
    reason=(
        "engine.piqtree raises its install hint as RuntimeError, which "
        "_surfaces_refusals does not convert, so an MCP caller sees only "
        "'Error executing tool <name>' and never the install instruction"
    ),
    raises=AssertionError,
)
@pytest.mark.parametrize("tool", sorted(ENGINE_TOOLS))
def test_without_piqtree_each_engine_tool_names_the_install_through_mcp(
    monkeypatch, tool
):
    """With piqtree not importable, each tool that needs it says how to
    install it, as `align_sequences` does for MAFFT (whose refusal is a
    ValueError precisely so "the text must survive, not be masked as a crash",
    tests/test_align.py). Positive control: with piqtree importable the same
    call answers."""
    mcp = build_server()
    fasta = _call(mcp, "simulate_alignment", ENGINE_TOOLS["simulate_alignment"](""))[
        "fasta"
    ]
    arguments = ENGINE_TOOLS[tool](fasta)
    assert _call(mcp, tool, arguments) is not None

    _without_piqtree(monkeypatch)
    refusal = _refused(mcp, tool, arguments)
    assert str(refusal) == f"Error executing tool {tool}: {PIQTREE_HINT}"
    assert type(refusal) is ToolError


# --- the server's working directory removed ----------------------------------


@pytest.fixture
def cwd_removed(monkeypatch, tmp_path):
    """Run the test with the process's working directory deleted, as when the
    server was started inside a directory that was later cleaned up. The
    original directory is restored by monkeypatch afterwards."""
    gone = tmp_path / "started-here"
    gone.mkdir()
    monkeypatch.chdir(gone)
    data = tmp_path / "data"
    data.mkdir()

    def remove():
        gone.rmdir()
        with pytest.raises(FileNotFoundError):
            os.getcwd()

    return data, remove


@pytest.mark.xfail(
    strict=True,
    reason=(
        "inputs._as_path calls os.getcwd() for every path, absolute or not, "
        "so once the server's working directory is removed every fasta_path, "
        "trees_path and out_path call raises a bare FileNotFoundError"
    ),
    raises=FileNotFoundError,
)
@pytest.mark.parametrize(
    "operation", ["read_absolute", "write_absolute", "read_relative"]
)
def test_path_arguments_still_work_after_the_working_directory_is_removed(
    cwd_removed, operation
):
    """An absolute path does not depend on the working directory, so it must
    read and write the same with the directory gone; a relative one that
    cannot resolve must be refused as an InputFileError, not escape as an
    OSError. Positive control: each operation before the removal."""
    data, remove = cwd_removed
    existing = data / "in.fa"
    existing.write_text(ALIGNED)
    assert inputs.read_path(str(existing), "fasta_path") == ALIGNED
    assert inputs.write_new_file(str(data / "before.fa"), ALIGNED, "out_path") == str(
        data / "before.fa"
    )
    with pytest.raises(InputFileError):
        inputs.read_path("missing.fa", "fasta_path")

    remove()
    if operation == "read_absolute":
        assert inputs.read_path(str(existing), "fasta_path") == ALIGNED
    elif operation == "write_absolute":
        target = data / "after.fa"
        assert inputs.write_new_file(str(target), ALIGNED, "out_path") == str(target)
        assert target.read_text() == ALIGNED
    else:
        with pytest.raises(InputFileError) as exc:
            inputs.read_path("missing.fa", "fasta_path")
        assert type(exc.value) is InputFileError
        assert str(exc.value).startswith("fasta_path: ")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "with the server's working directory removed, compare_trees given an "
        "absolute trees_path to an existing file is masked as a crash, from "
        "os.getcwd() in inputs._as_path"
    ),
    raises=UnexpectedToolError,
)
def test_compare_trees_reads_an_absolute_trees_path_after_the_cwd_is_removed(
    cwd_removed,
):
    """The same defect at the protocol boundary: the tool's answer must not
    depend on whether the working directory still exists. Positive control:
    the identical call before the removal, whose result is the expectation."""
    data, remove = cwd_removed
    trees = data / "two.nwk"
    trees.write_text(f"{TREE_A}\n{TREE_B}\n")
    mcp = build_server()
    before = _call(mcp, "compare_trees", {"trees_path": str(trees)})
    assert before == _call(
        mcp, "compare_trees", {"newick_a": TREE_A, "newick_b": TREE_B}
    )

    remove()
    assert _call(mcp, "compare_trees", {"trees_path": str(trees)}) == before
