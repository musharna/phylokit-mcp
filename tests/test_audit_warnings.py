"""Warnings audit: every public path, run with every warning recorded.

Nothing in this repo runs the suite with warnings as errors, and running it so
would not be enough. cogent3 issues its deprecations through
`scinexus.warning.deprecated`, which wraps `warn()` in
`catch_warnings(); simplefilter("always")`, so `-W error` (or pytest's
`filterwarnings = error`) can never turn one into a failure: it is printed and
the call goes on. A server prints it to its stderr, or, during an engine call,
to /dev/null, where piqtree points fds 1 and 2. A deprecation on a path this
server uses would be seen first as the removal that breaks it.

So each test here RECORDS warnings (`_recorded`), with the filter at "always"
so a warning already shown once in this process is shown again, and asserts
the list is empty beside an exact check of the result. `gc.collect()` runs
inside the recording, so an object leaked by the call and closed by the
collector (an unclosed file: ResourceWarning) is attributed to the call. The
first test is the control: the recorder catches each category this audit is
about, including the cogent3 deprecation an error filter lets through.

Some state is per process and hides a warning on a repeat: `_accepts` caches
its answers per character (cleared before each call), and import-time warnings
fire once per interpreter. The last test therefore starts the real server in a
fresh interpreter, with `-X dev -W error`, and reads its stderr.

Descriptors opened with `os.open` are not Python objects, so a leaked one
raises no ResourceWarning; the file-path tests count `/dev/fd` instead (Linux
and macOS both have it).
"""

from __future__ import annotations

import gc
import json
import os
import selectors
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import anyio
import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from phylokit_mcp import alignment, roots
from phylokit_mcp.alignment import AlignmentError, parse_fasta
from phylokit_mcp.inputs import InputFileError
from phylokit_mcp.newick import TreeInputError
from phylokit_mcp.server import (
    align_sequences,
    build_server,
    capabilities,
    compare_trees,
    infer_tree,
    map_positions,
    select_substitution_model,
    simulate_alignment,
)

from .conftest import TRUE_CLADES, TRUE_NEWICK


def _recorded(call):
    """`call()`'s result (or the exception it raised) and every warning it
    issued, as "Category: message" strings, in order."""
    alignment._accepts.cache_clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = call()
        except Exception as exc:  # noqa: BLE001 - returned, and compared exactly
            result = exc
        gc.collect()
    return result, [f"{w.category.__name__}: {w.message}" for w in caught]


def _open_fds() -> int:
    gc.collect()
    return len(os.listdir("/dev/fd"))


# --------------------------------------------------------------------------
# The control: the recorder can fail, for each category, and an error filter
# cannot see cogent3's deprecations.
# --------------------------------------------------------------------------


def test_the_recorder_catches_each_category_and_what_an_error_filter_lets_through(
    tmp_path,
):
    scinexus_warning = pytest.importorskip("scinexus.warning")

    def deprecated_inside_a_library():
        scinexus_warning.deprecated("function", "old", "new", "9.9")
        return "returned"

    # An error filter does not stop the call: the helper resets it to "always".
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        assert deprecated_inside_a_library() == "returned"
    assert [w.category for w in caught] == [DeprecationWarning]

    # The recorder sees it.
    assert _recorded(deprecated_inside_a_library) == (
        "returned",
        [
            (
                "DeprecationWarning: function old will be removed in version 9.9, "
                "use new instead"
            )
        ],
    )

    def leaks_a_file():
        (tmp_path / "f").write_text("x")
        fh = open(tmp_path / "f", encoding="utf-8")  # noqa: SIM115 - leaked on purpose
        del fh
        return "leaked"

    result, seen = _recorded(leaks_a_file)
    assert result == "leaked"
    assert seen == [
        (
            "ResourceWarning: unclosed file <_io.TextIOWrapper "
            f"name='{tmp_path / 'f'}' mode='r' encoding='utf-8'>"
        )
    ]

    def numpy_divides_by_zero():
        with np.errstate(all="warn"):
            return float(np.float64(1.0) / np.float64(0.0))

    assert _recorded(numpy_divides_by_zero) == (
        float("inf"),
        ["RuntimeWarning: divide by zero encountered in scalar divide"],
    )

    def future():
        warnings.warn("will change", FutureWarning, stacklevel=1)
        return 1

    assert _recorded(future) == (1, ["FutureWarning: will change"])

    # Positive control: a call that warns nothing records nothing.
    assert _recorded(lambda: 2) == (2, [])


# --------------------------------------------------------------------------
# The tools, each on its success path beside a refusal.
# --------------------------------------------------------------------------


def test_compare_trees_warns_nothing_on_equal_or_differing_taxa_or_bad_newick():
    out, seen = _recorded(
        lambda: compare_trees(
            "((a:0.1,b:0.2):0.3,(c:0.1,d:0.1):0.2,e:0.5);", "((a,c),(b,d),e);"
        )
    )
    assert seen == []
    assert out == {
        "robinson_foulds": 4,
        "normalised_robinson_foulds": 1.0,
        "identical_topology": False,
        "n_shared_clades": 0,
        "only_in_a": ["c|d", "c|d|e"],
        "only_in_b": ["b|d", "b|d|e"],
        "shared_taxa": 5,
        "warnings": [],
    }

    # Differing taxa: the pruning path (`get_sub_tree`).
    out, seen = _recorded(
        lambda: compare_trees("((a,b),(c,d),(e,f));", "((a,b),(c,d),(e,g));")
    )
    assert seen == []
    assert (out["robinson_foulds"], out["shared_taxa"], out["identical_topology"]) == (
        0,
        5,
        True,
    )
    assert [(w["code"], w["only_in_a"], w["only_in_b"]) for w in out["warnings"]] == [
        ("taxon_sets_differ", ["f"], ["g"])
    ]

    # Both of the parser's failure paths: its own error, and the bare TypeError
    # of a text that ends in ':'.
    for text, message in [
        (
            "((a,b),c,d",
            (
                'newick_a is not valid Newick: At char 10 "((a,b),c,d". '
                "Was expecting to end with ')'"
            ),
        ),
        (
            "((a,b),c,d):",
            (
                "newick_a is not valid Newick: it ends with ':', which must be "
                "followed by a branch length (e.g. 'a:0.1')."
            ),
        ),
    ]:
        exc, seen = _recorded(lambda text=text: compare_trees(text, "((a,b),(c,d));"))
        assert seen == []
        assert type(exc) is TreeInputError
        assert str(exc) == message


def test_simulate_alignment_warns_nothing_for_dna_protein_or_a_refused_tree():
    tree = "((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1,E:0.2);"
    dna, seen = _recorded(lambda: simulate_alignment(tree, length=12, seed=5))
    assert seen == []
    assert {k: dna[k] for k in ("true_newick", "model", "seed")} == {
        "true_newick": tree,
        "model": "JC",
        "seed": 5,
    }
    rows = parse_fasta(dna["fasta"])
    assert list(rows) == ["A", "B", "C", "D", "E"]
    assert {len(r) for r in rows.values()} == {12}
    assert (dna["alignment"]["n_taxa"], dna["alignment"]["moltype"]) == (5, "dna")

    protein, seen = _recorded(
        lambda: simulate_alignment(tree, model="LG", length=30, seed=5)
    )
    assert seen == []
    assert protein["alignment"]["moltype"] == "protein"
    assert {len(r) for r in parse_fasta(protein["fasta"]).values()} == {30}

    exc, seen = _recorded(
        lambda: simulate_alignment("((A:0.1,B:0.1):0.1,C:-1,D:0.1);", length=12)
    )
    assert seen == []
    assert type(exc) is ValueError
    assert str(exc).startswith(
        "1 branch length(s) are not finite and non-negative ([-1.0])."
    )


def test_infer_tree_warns_nothing_with_either_bootstrap(fasta_easy):
    boot, seen = _recorded(
        lambda: infer_tree(fasta_easy, model="JC", replicates=20, seed=3)
    )
    assert seen == []
    support = boot["support"]
    assert {c["clade"] for c in support["clades"]} == TRUE_CLADES
    assert (support["replicates"], support["seed"], support["n_clades"]) == (20, 3, 4)
    assert support["method"] == "nonparametric bootstrap over alignment columns"
    assert boot["alignment"]["n_taxa"] == 7 and boot["alignment"]["n_sites"] == 300

    ufb, seen = _recorded(
        lambda: infer_tree(fasta_easy, model="JC", support_method="ufboot", seed=3)
    )
    assert seen == []
    support = ufb["support"]
    assert {c["clade"] for c in support["clades"]} == TRUE_CLADES
    assert (support["replicates"], support["n_clades"]) == (1000, 4)
    assert support["conflicting_clades"] == []

    exc, seen = _recorded(lambda: infer_tree(fasta_easy, model="JC", replicates=19))
    assert seen == []
    assert type(exc) is ValueError
    assert str(exc).startswith("replicates must be between 20 and 1000, got 19.")


def test_infer_tree_warns_nothing_on_gaps_ambiguity_case_and_duplicates(
    easy_alignment,
):
    """The input shapes that take the diagnostics' other branches and cogent3's
    case folding, U->T coercion and ambiguity codes, all in one alignment."""
    rows = parse_fasta(easy_alignment["fasta"])
    edited = {}
    for name, row in rows.items():
        row = "-" * 160 + row[160:]  # over half gaps: gappy_alignment
        row = row[:160] + "N" + row[161:]  # an ambiguity code
        edited[name] = row.lower().replace("t", "u")  # lower case, RNA
    edited["B"] = edited["A"]  # duplicate_sequences
    fasta = "".join(f">{n}\n{r}\n" for n, r in edited.items())

    out, seen = _recorded(lambda: infer_tree(fasta, model="JC", replicates=20))
    assert seen == []
    codes = [w["code"] for w in out["warnings"]]
    assert "gappy_alignment" in codes and "duplicate_sequences" in codes
    assert out["alignment"]["duplicate_sequences"] == [["A", "B"]]
    assert out["alignment"]["fraction_gaps"] == round(160 / 300, 4)
    assert out["support"]["replicates"] == 20

    exc, seen = _recorded(
        lambda: infer_tree(fasta.replace("n", "*", 1), model="JC", replicates=20)
    )
    assert seen == []
    assert type(exc) is AlignmentError
    assert str(exc).startswith("Unrecognised characters for dna: ['*'].")


def test_select_substitution_model_warns_nothing_ranked_whole_or_restricted(
    fasta_easy,
):
    whole, seen = _recorded(
        lambda: select_substitution_model(fasta_easy, criterion="BIC", top_n=3)
    )
    assert seen == []
    assert whole["criterion"] == "BIC"
    assert len(whole["ranking"]) == 3
    assert whole["ranking"][0]["model"] == whole["best_model"]
    assert whole["ranking"][0]["delta"] == 0.0

    named, seen = _recorded(
        lambda: select_substitution_model(
            fasta_easy, models=["JC69", "K80", "HKY85", "F81"]
        )
    )
    assert seen == []
    assert named["restricted_to"] == ["JC", "K2P", "HKY+F", "F81"]
    assert named["resolved_names"] == {"JC69": "JC", "K80": "K2P", "HKY85": "HKY+F"}
    assert named["n_models_compared"] == 4
    assert [w["models"] for w in named["warnings"] if "models" in w][-1] == [
        "JC",
        "F81",
    ]

    exc, seen = _recorded(lambda: select_substitution_model(fasta_easy, top_n=None))
    assert seen == []
    assert type(exc) is ValueError
    assert str(exc) == (
        "top_n must be an integer (how many ranked models to return), got None."
    )


def test_align_and_map_positions_warn_nothing_through_mafft():
    unaligned = {
        "A": "ACGTACGTACGGTTAACCGT",
        "B": "ACGTACGTTTAACCGT",
        "C": "ACGAACGTTCGGTTAACCGA",
        "D": "TCGAACGTTAGGTTAACGA",
    }
    fasta = "".join(f">{n}\n{r}\n" for n, r in unaligned.items())
    out, seen = _recorded(lambda: align_sequences(fasta))
    assert seen == []
    rows = parse_fasta(out["fasta"])
    assert {n: r.replace("-", "") for n, r in rows.items()} == unaligned
    assert out["input_lengths"] == {"min": 16, "max": 20}
    assert out["ready_for_infer_tree"] is True

    # Identical rows: MAFFT has one alignment to give, whatever its version.
    same = ">a\nACGTACGTAC\n>b\nACGTACGTAC\n"
    mapped, seen = _recorded(
        lambda: map_positions(False, sequence="a", position=3, fasta=same)
    )
    assert seen == []
    assert mapped["rows"] == {
        "a": {"position": 3, "residue": "G"},
        "b": {"position": 3, "residue": "G"},
    }
    assert mapped["window"] == {
        "columns": [1, 8],
        "rows": {"a": "ACGTACGT", "b": "ACGTACGT"},
    }

    mapped, seen = _recorded(
        lambda: map_positions(
            True, sequence="a", position=2, fasta=">a\nA-CGT\n>b\nAAC-T\n"
        )
    )
    assert seen == []
    assert mapped == {
        "column": 3,
        "n_columns": 5,
        "query": {"sequence": "a", "position": 2, "column": None},
        "rows": {
            "a": {"position": 2, "residue": "C"},
            "b": {"position": 3, "residue": "C"},
        },
        "window": {"columns": [1, 5], "rows": {"a": "A-CGT", "b": "AAC-T"}},
        "aligned_by": None,
        "warnings": [],
    }

    exc, seen = _recorded(lambda: align_sequences(">a\nAC-GT\n>b\nACGT\n"))
    assert seen == []
    assert type(exc) is AlignmentError
    assert str(exc).startswith("Input contains gap or missing-data characters ['-'].")


def test_capabilities_warns_nothing():
    out, seen = _recorded(capabilities)
    assert seen == []
    assert out["limits"] == {
        "min_sequences_to_align": 2,
        "min_taxa": 4,
        "max_taxa": 200,
        "max_sites": 100000,
        "min_replicates": 20,
        "max_replicates": 1000,
        "ufboot_min_replicates": 1000,
        "ufboot_max_replicates": 10000,
        "max_compare_shared_taxa": 1000,
    }
    assert out["aligner_error"] is None
    assert "substitution_models" not in out

    with_models, seen = _recorded(lambda: capabilities(include_models=True))
    assert seen == []
    assert (
        len(with_models["substitution_models"]) == with_models["n_substitution_models"]
    )
    assert "GTR" in with_models["substitution_models"]


# --------------------------------------------------------------------------
# File paths: every refusal closes what it opened.
# --------------------------------------------------------------------------


@pytest.fixture(params=["unrestricted", "under_roots"])
def where(request, tmp_path, monkeypatch):
    """A directory to read and write in, with and without configured roots:
    the two take different code (a stat-then-open versus an fd-checked open)."""
    monkeypatch.delenv(roots.ENV, raising=False)
    monkeypatch.setattr(roots, "_env_snapshot", None)
    base = tmp_path.resolve()
    roots.set_roots([str(base)] if request.param == "under_roots" else None)
    yield base
    roots.set_roots(None)


def test_file_inputs_and_outputs_leak_no_descriptor_and_warn_nothing(where, fasta_easy):
    good = where / "easy.fa"
    good.write_text(fasta_easy)
    (where / "bad.fa").write_bytes(b">a\n\xff\n")
    (where / "dir").mkdir()
    os.mkfifo(where / "fifo")
    trees = where / "trees.nwk"
    trees.write_text("((a,b),(c,d),e);\n((a,c),(b,d),e);\n")

    before = _open_fds()

    # Success, read: a path in place of the text.
    out, seen = _recorded(lambda: compare_trees(trees_path=str(trees)))
    assert seen == []
    assert (out["robinson_foulds"], out["only_in_a"], out["only_in_b"]) == (
        4,
        ["c|d", "c|d|e"],
        ["b|d", "b|d|e"],
    )
    out, seen = _recorded(lambda: map_positions(True, column=1, fasta_path=str(good)))
    assert seen == []
    assert out["n_columns"] == 300

    # Success, write: a new file, then the same path refused.
    target = where / "aligned.fa"
    out, seen = _recorded(
        lambda: align_sequences(">a\nACGTAC\n>b\nACGTAC\n", out_path=str(target))
    )
    assert seen == []
    assert out["written_to"] == str(target)
    assert target.read_text() == ">a\nACGTAC\n>b\nACGTAC\n"

    refusals = [
        (
            lambda: map_positions(True, column=1, fasta_path=str(where / "nope")),
            f"fasta_path: no such file: {where / 'nope'}.",
        ),
        (
            lambda: map_positions(True, column=1, fasta_path=str(where / "dir")),
            f"fasta_path: {where / 'dir'} is a directory; give the path of a file.",
        ),
        (
            lambda: map_positions(True, column=1, fasta_path=str(where / "fifo")),
            f"fasta_path: {where / 'fifo'} is not a regular file; give the path of a file.",
        ),
        (
            lambda: map_positions(True, column=1, fasta_path=str(where / "bad.fa")),
            (
                f"fasta_path: {where / 'bad.fa'} is not UTF-8 text "
                "(invalid start byte at byte 3)."
            ),
        ),
        (
            lambda: align_sequences(">a\nACGTAC\n>b\nACGTAC\n", out_path=str(target)),
            f"out_path: {target} already exists; give a new path (it is never overwritten).",
        ),
    ]
    for call, message in refusals:
        exc, seen = _recorded(call)
        assert seen == []
        assert type(exc) is InputFileError
        assert str(exc) == message

    assert _open_fds() == before


# --------------------------------------------------------------------------
# The MCP layer: registration, the refusal wrapper, the event loop.
# --------------------------------------------------------------------------


def test_tool_calls_through_the_mcp_server_warn_nothing():
    """In process: no "coroutine was never awaited" and no SDK deprecation from
    the wrapper's signature rewriting or the ToolError conversion."""

    async def calls():
        server = build_server()
        tools = await server.list_tools()
        ok = await server.call_tool(
            "compare_trees",
            {"newick_a": "((a,b),(c,d),e);", "newick_b": "((a,c),(b,d),e);"},
        )
        try:
            await server.call_tool("compare_trees", {"newick_a": "((a,b),(c,d),e);"})
        except ToolError as exc:
            refused = str(exc)
        else:  # pragma: no cover - the assertion below names the failure
            refused = None
        return sorted(t.name for t in tools), ok, refused

    (names, ok, refused), seen = _recorded(lambda: anyio.run(calls))
    assert seen == []
    assert names == [
        "align_sequences",
        "capabilities",
        "compare_trees",
        "infer_tree",
        "map_positions",
        "select_substitution_model",
        "simulate_alignment",
    ]
    assert ok.structured_content["robinson_foulds"] == 4
    assert refused == (
        "Error executing tool compare_trees: Give both newick_a and newick_b, "
        "or trees_path."
    )


def _call(stdin, stdout, rid, method, params, deadline):
    stdin.write(
        json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        + "\n"
    )
    stdin.flush()
    sel = selectors.DefaultSelector()
    sel.register(stdout, selectors.EVENT_READ)
    try:
        while time.monotonic() < deadline:
            if not sel.select(timeout=deadline - time.monotonic()):
                break
            line = stdout.readline()
            if not line:
                break
            msg = json.loads(line)
            if msg.get("id") == rid:
                return msg
    finally:
        sel.close()
    raise AssertionError(f"no answer to {method} id {rid}")


def test_the_real_server_process_writes_no_warning_under_dev_mode_and_w_error():
    """A fresh interpreter, so import-time warnings fire; `-X dev` turns on
    ResourceWarning and asyncio's debug checks; `-W error` makes any warning
    not reset by a library helper into a failure the call reports. The
    heartbeat is shortened so a call's helper-thread path runs too."""
    env = {
        **os.environ,
        "PYTHONWARNINGS": "error",
        "PYTHONDEVMODE": "1",
        "PHYLOKIT_HEARTBEAT_S": "0.05",
    }
    with tempfile.TemporaryFile(mode="w+") as stderr_file:
        proc = subprocess.Popen(
            [sys.executable, "-X", "dev", "-W", "error", "-m", "phylokit_mcp.server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
            bufsize=1,
            env=env,
        )
        stdin, stdout = proc.stdin, proc.stdout
        assert stdin is not None and stdout is not None
        deadline = time.monotonic() + 300
        try:
            init = _call(
                stdin,
                stdout,
                1,
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "warnings-audit", "version": "0"},
                },
                deadline,
            )
            stdin.write(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
                + "\n"
            )
            results = {}
            for rid, name, args in [
                (
                    2,
                    "simulate_alignment",
                    {"newick": TRUE_NEWICK, "length": 60, "seed": 4},
                ),
                (
                    3,
                    "compare_trees",
                    {"newick_a": "((a,b),(c,d),e);", "newick_b": "((a,c),(b,d),e);"},
                ),
                (4, "capabilities", {}),
                (5, "compare_trees", {"newick_a": "((a,b),c,d):"}),
            ]:
                results[rid] = _call(
                    stdin,
                    stdout,
                    rid,
                    "tools/call",
                    {
                        "name": name,
                        "arguments": args,
                        "_meta": {"progressToken": f"t{rid}"},
                    },
                    deadline,
                )["result"]
        finally:
            if not stdin.closed:
                stdin.close()
            try:
                code = proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = proc.wait(timeout=60)
            # Closed here: left to the collector, the pipe is itself a
            # ResourceWarning, in whichever test happens to collect it.
            stdout.close()
        stderr_file.seek(0)
        stderr = stderr_file.read()

    assert init["result"]["serverInfo"]["name"] == "phylokit-mcp"
    for rid in (2, 3, 4):
        assert not results[rid].get("isError"), results[rid]
    assert results[2]["structuredContent"]["alignment"]["n_sites"] == 60
    assert results[3]["structuredContent"]["robinson_foulds"] == 4
    assert results[4]["structuredContent"]["threads_pinned"] is True
    # The refusal: its text reaches the client, and the SDK logs it to stderr,
    # which is the positive control that stderr is the stream being read.
    assert results[5]["isError"] is True
    assert results[5]["content"][0]["text"] == (
        "Error executing tool compare_trees: Give both newick_a and newick_b, "
        "or trees_path."
    )
    assert "Tool 'compare_trees' failed" in stderr
    assert [ln for ln in stderr.splitlines() if "Warning" in ln] == []
    assert code == 0, stderr[-2000:]


def test_the_server_module_imports_in_a_fresh_interpreter_without_a_warning():
    """Import time, apart from any call: the engine module too, since piqtree
    is imported lazily on the first call. Recorded, not raised, for the reason
    in the module docstring."""
    script = (
        "import warnings, gc\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        "    from phylokit_mcp import server\n"
        "    server.engine.piqtree()\n"
        "    import piqtree.iqtree._model_finder, piqtree.util, yaml\n"
        "    import cogent3.parse.newick, cogent3.core.tree\n"
        "    gc.collect()\n"
        "print(repr([f'{x.category.__name__}: {x.message}' for x in w]))\n"
        "print(server.__name__)\n"
    )
    done = subprocess.run(
        [sys.executable, "-X", "dev", "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.splitlines() == ["[]", "phylokit_mcp.server"]
