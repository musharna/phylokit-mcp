"""Documentation drift: what README.md, docs/, SECURITY.md and the tool
docstrings say, run against the real code.

Each test reads the claim out of the document where it can (so editing the
text without the code, or the code without the text, fails here), drives the
real engine, MAFFT, file system or subprocess behind it, and asserts the exact
value the document states. Each also carries a positive control: the legitimate
path the refusal sits beside still succeeds, or the parser that reads the claim
is shown to notice a change.

Tests marked `xfail(strict=True, raises=KnownBug)` reproduce a place where the
documented behaviour and the code disagree today. Only `known_bug(...)`, at the
one line that states the documented behaviour, raises KnownBug, so a positive
control that fails earlier in the same test is an ordinary failure, never
absorbed as "the bug is still there". They pass (as xfail) while the bug is
there and fail the suite once it is fixed, so the marker comes off with the fix.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import subprocess
import sys
import tomllib
from importlib.metadata import version as dist_version
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from phylokit_mcp import inputs, msa, roots, server
from phylokit_mcp.alignment import AlignmentError
from phylokit_mcp.inputs import InputFileError, PathOutsideRootsError
from phylokit_mcp.server import (
    align_sequences,
    capabilities,
    compare_trees,
    infer_tree,
    map_positions,
    select_substitution_model,
    simulate_alignment,
)

from .conftest import TRUE_NEWICK

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()
SECURITY = (ROOT / "SECURITY.md").read_text()
INSTALL = (ROOT / "docs" / "INSTALL.md").read_text()
REPRO = (ROOT / "docs" / "REPRODUCIBILITY.md").read_text()
EVAL = (ROOT / "docs" / "EVAL.md").read_text()
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())


def _section(doc: str, heading: str) -> str:
    """The body of the `## heading` section of `doc`."""
    return doc.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]


def _fasta(seqs: dict[str, str]) -> str:
    return "".join(f">{k}\n{v}\n" for k, v in seqs.items())


def _call(name: str, args: dict):
    """Call a tool the way a client does: through MCPServer.call_tool."""
    return asyncio.run(server.build_server().call_tool(name, args))


class KnownBug(Exception):
    """The documented behaviour is not what the code does. Raised only by
    `known_bug`, so `xfail(raises=KnownBug)` cannot match an AssertionError,
    IqTreeError or ValueError from anything else in the test."""


def known_bug(holds: bool, claim: str) -> None:
    """The one line an xfail test names: raise KnownBug if `claim` is false."""
    if not holds:
        raise KnownBug(claim)


@pytest.fixture
def no_roots(monkeypatch):
    """Paths unrestricted, and whatever a test sets is undone after it."""
    monkeypatch.delenv(roots.ENV, raising=False)
    monkeypatch.setattr(roots, "_env_snapshot", None)
    roots.set_roots(None)
    yield
    roots.set_roots(None)


# --------------------------------------------------------------------------
# README.md: the tool table and the numbers in it
# --------------------------------------------------------------------------


def _readme_tool_rows(text: str) -> dict[str, str]:
    table = _section(text, "Tools")
    return dict(re.findall(r"^\| `(\w+)`\s*\| (.+?)\s*\|$", table, re.MULTILINE))


def test_readme_tool_table_names_exactly_the_tools_the_server_registers():
    rows = _readme_tool_rows(README)
    tools = asyncio.run(server.build_server().list_tools())
    assert (
        list(rows)
        == [t.name for t in tools]
        == [
            "infer_tree",
            "select_substitution_model",
            "compare_trees",
            "simulate_alignment",
            "align_sequences",
            "map_positions",
            "capabilities",
        ]
    )
    # The reader notices a row that goes missing.
    dropped = README.replace("| `compare_trees`", "| compare_trees", 1)
    assert "compare_trees" not in _readme_tool_rows(dropped)
    assert len(_readme_tool_rows(dropped)) == 6


def test_readme_capabilities_row_states_the_engine_model_count():
    row = _readme_tool_rows(README)["capabilities"]
    stated = int(re.search(r"(\d+) substitution models", row).group(1))
    caps = capabilities(include_models=True)
    assert stated == 215
    assert caps["n_substitution_models"] == stated
    assert len(caps["substitution_models"]) == stated
    # Without include_models the list is left out but the count is the same.
    lean = capabilities()
    assert "substitution_models" not in lean
    assert lean["n_substitution_models"] == stated
    # "piqtree and IQ-TREE versions": the two version fields are what they say.
    assert caps["engine_version"] == dist_version("piqtree")
    assert caps["iqtree_version"].startswith("3.")  # "IQ-TREE 3"
    assert caps["aligner_version"] == msa.mafft_version()
    assert caps["aligner_version"].startswith("v7")


def test_readme_model_selection_claim_on_the_300_site_alignment(easy_alignment):
    """`Ranks 100+ models`, the TPM2u/TPM2 winner, JC at dAIC 0.7 inside +-2,
    and the criteria disagreeing, as the README states them."""
    row = _readme_tool_rows(README)["select_substitution_model"]
    floor = int(re.search(r"Ranks (\d+)\+ models", row).group(1))
    claim = _section(README, "What it reports that a Newick string cannot")
    winner = re.search(r"the AIC winner is \*\*not JC\*\* \(it is (\w+),", claim)
    twin = re.search(r"which ModelFinder scores the same as (\w+)\)", claim)
    jc = re.search(r"JC among\s+them at ΔAIC ([\d.]+)", claim)
    margin = re.search(r"inside the conventional ±(\d+) margin", claim)
    seed = int(re.search(r"`select_substitution_model` with `seed=(\d+)`", claim)[1])
    assert (floor, winner[1], twin[1], jc[1], margin[1], seed) == (
        100,
        "TPM2u",
        "TPM2",
        "0.7",
        "2",
        1,
    )

    out = select_substitution_model(fasta=easy_alignment["fasta"], seed=seed)
    assert out["n_models_compared"] >= floor
    assert out["best_model"] == winner[1] != "JC"
    ranked = {r["model"]: r["delta"] for r in out["ranking"]}
    assert ranked[twin[1]] == 0.0
    assert round(ranked["JC"], 1) == float(jc[1])
    assert "JC" in out["indistinguishable_from_best"]
    assert all(ranked[m] <= float(margin[1]) for m in ranked if m != out["best_model"])
    pairs = [
        w["models"] for w in out["warnings"] if w["code"] == "same_model_two_names"
    ]
    assert sorted([twin[1], winner[1]]) in [sorted(p) for p in pairs]
    # "says when the criteria disagree" (the tool table).
    assert out["criteria_agree"] is False
    assert out["best_by_criterion"]["AIC"] == winner[1]
    assert out["best_by_criterion"]["BIC"] != winner[1]
    codes = [w["code"] for w in out["warnings"]]
    assert "criteria_disagree" in codes and "model_choice_is_close" in codes


def test_readme_limits_are_the_limits_the_server_enforces(fasta_easy):
    lim = " ".join(_section(README, "Limitations").split())
    taxa, reps, uf = map(
        int,
        re.search(
            r"Capped at (\d+) taxa, (\d+) nonparametric and (\d+) UFBoot2 replicates",
            lim,
        ).groups(),
    )
    n_seq, residues, secs = re.search(
        r"at most (\d+) sequences of ([\d,]+) residues and (\d+) s", lim
    ).groups()
    beat = int(re.search(r"progress notification every (\d+) s", lim)[1])
    weak = float(re.search(r"clades supported\s+at ([\d.]+); it is the only", lim)[1])
    strong = float(re.search(r"2018\), clades supported at ([\d.]+)\.", lim)[1])

    caps = capabilities()
    assert (taxa, reps, uf, weak, strong) == (200, 1000, 10000, 0.70, 0.95)
    assert caps["limits"]["max_taxa"] == taxa
    assert caps["limits"]["max_replicates"] == reps
    assert caps["limits"]["ufboot_max_replicates"] == uf
    assert caps["support_thresholds"] == {
        "supported": weak,
        "strong": 0.95,
        "ufboot_supported": strong,
    }
    assert int(n_seq) == caps["limits"]["max_taxa"] == 200
    assert int(residues.replace(",", "")) == caps["limits"]["max_sites"] == 100_000
    assert int(secs) == msa.TIMEOUT_SECONDS == 600
    # The heartbeat default, read in a fresh process with no override set.
    env = {k: v for k, v in os.environ.items() if k != "PHYLOKIT_HEARTBEAT_S"}
    got = subprocess.run(
        [
            sys.executable,
            "-c",
            "from phylokit_mcp import server; print(server.HEARTBEAT_S)",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=120,
    ).stdout.strip()
    assert got == f"{float(beat)}" == "15.0"

    # Enforced, not just reported: one past each replicate cap is refused by
    # infer_tree with the stated bound, before any search runs.
    with pytest.raises(ValueError) as over:
        infer_tree(fasta=fasta_easy, model="JC", replicates=reps + 1)
    assert str(over.value).startswith(
        f"replicates must be between 20 and {reps}, got {reps + 1}."
    )
    with pytest.raises(ValueError) as uf_over:
        infer_tree(
            fasta=fasta_easy, model="JC", replicates=uf + 1, support_method="ufboot"
        )
    assert str(uf_over.value).startswith(
        f"ufboot replicates must be between 1000 and {uf}, got {uf + 1}."
    )
    many = {f"t{i}": "ACGT" for i in range(taxa + 1)}
    with pytest.raises(AlignmentError) as wide:
        infer_tree(fasta=_fasta(many), model="JC")
    assert str(wide.value).startswith(
        f"Got {taxa + 1} sequences; this server caps at {taxa}."
    )
    with pytest.raises(AlignmentError) as wide_aln:
        align_sequences(fasta=_fasta(many))
    assert (
        str(wide_aln.value) == f"Got {taxa + 1} sequences; this server caps at {taxa}."
    )
    # Positive control: inside the caps the same call is accepted.
    ok = infer_tree(fasta=fasta_easy, model="JC", replicates=20)
    assert ok["support"]["replicates"] == 20


def test_readme_client_config_is_the_shipped_mcp_json_and_a_real_entry_point():
    block = re.search(
        r"```json\n(.*?)```", _section(README, "Configure your MCP client"), re.DOTALL
    )
    readme_cfg = json.loads(block[1])
    shipped = json.loads((ROOT / ".mcp.json").read_text())
    # docs/INSTALL.md: "The same config ships as .mcp.json".
    assert "The same config ships as [`.mcp.json`](../.mcp.json)" in INSTALL
    assert (
        readme_cfg
        == shipped
        == {"mcpServers": {"phylokit": {"command": "uvx", "args": ["phylokit-mcp"]}}}
    )
    # The name `uvx` runs is the console script pyproject declares, and it
    # points at a callable that exists.
    scripts = PYPROJECT["project"]["scripts"]
    assert scripts == {"phylokit-mcp": "phylokit_mcp.server:main"}
    assert callable(server.main)
    # "Requires **Python 3.12+**" is what pyproject requires.
    assert "Requires **Python 3.12+**" in README
    assert PYPROJECT["project"]["requires-python"] == ">=3.12"
    # "piqtree 0.8": the dependency range and the installed engine.
    assert "piqtree>=0.8,<0.9" in PYPROJECT["project"]["dependencies"]
    assert dist_version("piqtree").startswith("0.8.")
    # Control: a config that differs from the shipped one compares unequal.
    other = json.loads(block[1].replace('"uvx"', '"phylokit-mcp"'))
    assert other != shipped


def test_readme_root_example_confines_paths_through_main(
    monkeypatch, no_roots, tmp_path
):
    """`"args": ["phylokit-mcp", "--root", "/data/alignments"]`: the args after
    the package name are what main() receives, and they set the roots."""
    example = re.search(r'`"args": (\["phylokit-mcp", "--root", "[^"]+"\])`', README)
    args = json.loads(example[1])
    assert args == ["phylokit-mcp", "--root", "/data/alignments"]
    served = []

    class _Stub:
        def run(self):
            served.append(roots.configured_roots())

    monkeypatch.setattr(server, "build_server", _Stub)
    data = tmp_path / "data"
    data.mkdir()
    more = tmp_path / "more"
    more.mkdir()
    # The README's own argument shape, pointed at directories that exist,
    # with the flag repeated as the README says it can be.
    monkeypatch.setattr(sys, "argv", [args[0], args[1], str(data), "--root", str(more)])
    server.main()
    assert served == [[str(data.resolve()), str(more.resolve())]]
    inside = data / "t.nwk"
    inside.write_text("((a,b),(c,d));\n((a,c),(b,d));\n")
    outside = tmp_path / "t.nwk"
    outside.write_text(inside.read_text())
    assert compare_trees(trees_path=str(inside))["robinson_foulds"] == 2
    with pytest.raises(PathOutsideRootsError) as refused:
        compare_trees(trees_path=str(outside))
    # "A path outside the roots is refused by name".
    assert str(outside) in str(refused.value)
    assert str([str(data.resolve()), str(more.resolve())]) in str(refused.value)


def test_console_entry_point_help_documents_root_in_a_real_process():
    done = subprocess.run(
        [sys.executable, "-m", "phylokit_mcp.server", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    out = " ".join(done.stdout.split())
    assert out.startswith("usage: phylokit-mcp [-h] [--root DIR]")
    assert "repeatable; also PHYLOKIT_ROOTS, os.pathsep-separated" in out
    bad = subprocess.run(
        [sys.executable, "-m", "phylokit_mcp.server", "--no-such-flag"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert bad.returncode == 2
    assert "unrecognized arguments: --no-such-flag" in bad.stderr


def test_readme_relative_and_home_paths_resolve_on_the_server(
    monkeypatch, no_roots, tmp_path
):
    """ "a relative path resolves against the server's working directory"; and
    SECURITY.md: `~` reaches the server user's home."""
    assert "a relative path resolves\nagainst the server's working directory" in README
    there = tmp_path / "there"
    there.mkdir()
    (there / "t.nwk").write_text("((a,b),(c,d));\n((a,b),(c,d));\n")
    monkeypatch.chdir(there)
    assert compare_trees(trees_path="t.nwk")["robinson_foulds"] == 0
    monkeypatch.setenv("HOME", str(there))
    assert compare_trees(trees_path="~/t.nwk")["identical_topology"] is True
    # Elsewhere the same relative name misses, and the refusal names the cwd.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(InputFileError) as missed:
        compare_trees(trees_path="t.nwk")
    assert str(missed.value) == (
        "trees_path: no such file: t.nwk (relative paths resolve against the "
        f"server's working directory, {tmp_path})."
    )


@pytest.mark.xfail(
    strict=True,
    raises=KnownBug,
    reason="README/SECURITY say every tool taking FASTA or Newick takes a path; "
    "simulate_alignment takes Newick and has no path parameter",
)
def test_every_tool_that_takes_fasta_or_newick_also_takes_a_path():
    assert "Tools that take FASTA or Newick also take a file path" in " ".join(
        README.split()
    )
    assert "Every tool that takes FASTA or Newick also takes a path" in " ".join(
        SECURITY.split()
    )
    takes_text = {}
    for fn in (
        infer_tree,
        select_substitution_model,
        compare_trees,
        simulate_alignment,
        align_sequences,
        map_positions,
    ):
        params = inspect.signature(fn).parameters
        text = [p for p in params if p in {"fasta", "newick", "newick_a", "newick_b"}]
        assert text, fn.__name__
        takes_text[fn.__name__] = [
            p for p in params if p.endswith("_path") and p != "out_path"
        ]
    # Positive control: the five that do.
    assert takes_text["infer_tree"] == ["fasta_path"]
    assert takes_text["select_substitution_model"] == ["fasta_path"]
    assert takes_text["compare_trees"] == ["trees_path"]
    assert takes_text["align_sequences"] == ["fasta_path"]
    assert takes_text["map_positions"] == ["fasta_path"]
    # The documented claim, for the one that takes Newick as `newick`.
    known_bug(
        takes_text["simulate_alignment"] != [],
        "simulate_alignment takes Newick but no *_path parameter",
    )


def test_readme_alignment_refusals_gapped_and_ragged():
    """README Limitations: "Gapped input is refused, not degapped. The tree
    tools refuse ragged input rather than align it.\""""
    lim = " ".join(_section(README, "Limitations").split())
    assert "Gapped input is refused, not degapped" in lim
    assert "The tree tools refuse ragged input rather than align it" in lim
    ungapped = {
        "a": "ACGTACGTTA",
        "b": "ACGTTCGTAA",
        "c": "ACGAACG",
        "d": "ACCTACGTTAGC",
    }
    for gap in "-.?":
        gapped = {**ungapped, "c": "ACG" + gap + "AACG"}
        with pytest.raises(AlignmentError) as refused:
            align_sequences(fasta=_fasta(gapped))
        assert str(refused.value).startswith(
            f"Input contains gap or missing-data characters ['{gap}']."
        )
    # Positive control: the same rows without the gap are aligned.
    aligned = align_sequences(fasta=_fasta(ungapped))
    rows = server.parse_fasta(aligned["fasta"])
    assert {len(r) for r in rows.values()} == {aligned["alignment"]["n_sites"]}
    assert {k: v.replace("-", "") for k, v in rows.items()} == ungapped
    # Ragged into the tree tools: refused with the lengths, never aligned.
    for tool in (infer_tree, select_substitution_model):
        with pytest.raises(AlignmentError) as ragged:
            tool(fasta=_fasta(ungapped))
        assert str(ragged.value).startswith(
            "Sequences are not all the same length, so this is not an alignment. "
            "Lengths present — 7 sites: c; 10 sites: a, b; 12 sites: d."
        )


# Only A, C, G and T, so valid DNA and valid protein (Ala/Cys/Gly/Thr) alike.
ACGT_ONLY = {
    "a": "ACGTACGTAAGGCCTTACGT",
    "b": "ACGTACGTAAGGCCTTACGA",
    "c": "ACCTAGGTATGGCATTACCA",
    "d": "ACCTAGGTATGGCATTACCT",
    "e": "TCCAAGGAATGCCATAACCT",
}


def test_readme_molecule_type_is_declared_not_sniffed_and_no_codon_models():
    lim = " ".join(_section(README, "Limitations").split())
    assert "The molecule type is **declared, never sniffed**" in lim
    assert "an A/C/G/T-only alignment is also valid protein" in lim
    assert "Nucleotide and protein, no codon models." in lim
    fasta = _fasta(ACGT_ONLY)
    dna = infer_tree(fasta=fasta, model="JC", replicates=20)
    assert dna["alignment"]["moltype"] == "dna"
    assert dna["support"]["n_clades"] == 2
    # Declared protein reaches the ML search and ModelFinder as protein.
    from phylokit_mcp.inference import build_ml_tree

    ml = build_ml_tree(ACGT_ONLY, "LG", moltype="protein")
    assert sorted(ml.get_tip_names()) == list("abcde")
    ranked = select_substitution_model(
        fasta=fasta, sequence_type="protein", models=["LG", "WAG"]
    )
    assert ranked["restricted_to"] == ["LG", "WAG"]
    assert ranked["alignment"]["moltype"] == "protein"
    with pytest.raises(ValueError) as wrong:
        infer_tree(fasta=fasta, model="JC", replicates=20, sequence_type="protein")
    assert str(wrong.value).startswith(
        "Model 'JC' is a dna model but sequence_type is 'protein'."
    )
    for codon in ("GY", "MG", "KOSI07"):
        with pytest.raises(ValueError) as no_codon:
            infer_tree(fasta=fasta, model=codon, replicates=20)
        assert str(no_codon.value) == f"Unknown substitution model: '{codon}'"


@pytest.fixture(scope="module")
def lg_protein():
    """Protein simulated under LG: residues that cannot be read as DNA."""
    return simulate_alignment(TRUE_NEWICK, model="LG", length=80, seed=4)["fasta"]


def test_declared_protein_of_acgt_gets_a_nonparametric_bootstrap(lg_protein):
    """README: "declared, never sniffed". Each replicate is built with the
    declared type, so an A/C/G/T-only protein alignment is not read as DNA
    (it was, before 9a75278: IqTreeError 'File not found LG')."""
    # Positive control: protein IQ-TREE cannot mistake for DNA is bootstrapped.
    real = infer_tree(
        fasta=lg_protein, model="LG", replicates=20, sequence_type="protein"
    )
    assert real["alignment"]["moltype"] == "protein"
    assert real["support"]["replicates"] == 20
    out = infer_tree(
        fasta=_fasta(ACGT_ONLY), model="LG", replicates=20, sequence_type="protein"
    )
    assert out["alignment"]["moltype"] == "protein"
    assert out["support"]["replicates"] == 20


def test_declared_protein_of_acgt_gets_ufboot_support(lg_protein):
    """The same for UFBoot2, whose single IQ-TREE run builds the ML tree."""
    real = infer_tree(
        fasta=lg_protein, model="LG", sequence_type="protein", support_method="ufboot"
    )
    assert real["alignment"]["moltype"] == "protein"
    assert real["support"]["replicates"] == 1000
    out = infer_tree(
        fasta=_fasta(ACGT_ONLY),
        model="LG",
        sequence_type="protein",
        support_method="ufboot",
    )
    assert out["alignment"]["moltype"] == "protein"
    assert out["support"]["replicates"] == 1000


# --------------------------------------------------------------------------
# README "Reproducibility", docs/REPRODUCIBILITY.md, and the server
# instructions on reading a tree
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def two_methods(easy_alignment):
    fasta = easy_alignment["fasta"]
    return {
        "bootstrap": infer_tree(fasta=fasta, model="JC", replicates=20, seed=1),
        "ufboot": infer_tree(fasta=fasta, model="JC", support_method="ufboot", seed=1),
    }


def test_reproducibility_block_is_what_the_docs_promise(two_methods):
    sect = _section(README, "Reproducibility")
    assert "`deterministic_across_processes: false`" in sect
    assert "`null` for UFBoot2" in sect
    assert "by about 0.05" in sect
    assert "`max_support_drift_*: null`" in REPRO
    assert "`bootstrap_resampling_exact: false`" in REPRO
    boot = two_methods["bootstrap"]["reproducibility"]
    uf = two_methods["ufboot"]["reproducibility"]
    for rep in (boot, uf):
        assert rep["deterministic_across_processes"] is False
        assert rep["bit_exact_on_repeat_within_process"] is False
        assert rep["threads_pinned"] is True
        assert rep["note"].endswith(
            "Compare trees with compare_trees, and numbers with a tolerance, "
            "never by string equality."
        )
    assert boot["max_support_drift_within_process"] == 0.05
    assert boot["max_support_drift_across_processes"] == 0.05
    assert boot["bootstrap_resampling_exact"] is True
    assert uf["max_support_drift_within_process"] is None
    assert uf["max_support_drift_across_processes"] is None
    assert uf["bootstrap_resampling_exact"] is False
    # "Threads are pinned to 1 before piqtree is imported".
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert capabilities()["threads_pinned"] is True


def test_instructions_on_support_methods_and_their_lines(two_methods):
    boot = two_methods["bootstrap"]
    uf = two_methods["ufboot"]
    # infer_tree docstring: UFBoot2 default 1000; nonparametric as asked.
    assert uf["support"]["replicates"] == 1000
    assert boot["support"]["replicates"] == 20
    assert boot["support"]["support_thresholds"] == {"supported": 0.70, "strong": 0.95}
    assert uf["support"]["support_thresholds"] == {"supported": 0.95, "strong": 0.95}
    assert boot["support"]["method"] == "nonparametric bootstrap over alignment columns"
    assert uf["support"]["method"] == (
        "ultrafast bootstrap (UFBoot2, IQ-TREE), read from the ML tree"
    )
    # "Only the nonparametric method can report conflicting_support."
    assert uf["support"]["conflicting_clades"] == []
    assert "conflicting_support" not in [w["code"] for w in uf["warnings"]]
    # README: "`fraction_resolved`: the share of clades clearing 0.70" -- each
    # method's own line.
    for res in (boot, uf):
        sup = res["support"]
        line = sup["support_thresholds"]["supported"]
        n_ok = sum(c["support"] >= line for c in sup["clades"])
        assert sup["n_clades"] == len(sup["clades"]) == 4
        assert sup["n_supported"] == n_ok
        assert sup["fraction_resolved"] == round(n_ok / 4, 3)
        assert res["branch_length_units"] == "substitutions per site"
        assert res["engine"] == {
            "name": "IQ-TREE 3 via piqtree",
            "version": dist_version("piqtree"),
            "iqtree_version": capabilities()["iqtree_version"],
        }


def _splits(newick: str, tips: set[str]):
    from phylokit_mcp.newick import parse_newick
    from phylokit_mcp.splits import canonical_splits, format_split

    return {format_split(s) for s in canonical_splits(parse_newick(newick), tips)}


def test_instructions_newick_supported_and_newick_topology(fasta_hard):
    """INSTRUCTIONS: newick_supported is the ML tree with every clade below the
    method's line collapsed; newick_topology is the ML tree with no lengths."""
    assert "every clade below the method's line collapsed into a polytomy" in (
        " ".join(server.INSTRUCTIONS.split())
    )
    res = infer_tree(fasta=fasta_hard, model="JC", replicates=50, seed=1)
    tips = set("ABCDEFG")
    ml = _splits(res["newick"], tips)
    line = res["support"]["support_thresholds"]["supported"]
    kept = {c["clade"] for c in res["support"]["clades"] if c["support"] >= line}
    below = {c["clade"] for c in res["support"]["clades"] if c["support"] < line}
    assert ml == kept | below and len(ml) == 4
    assert _splits(res["newick_supported"], tips) == kept
    # The hard alignment's tree has a clade under the line (README table), so
    # the collapse is not vacuous.
    assert below
    assert ":" not in res["newick_supported"]
    assert ":" not in res["newick_topology"]
    assert _splits(res["newick_topology"], tips) == ml
    # newick_with_support labels each clade with its support to 2 dp.
    labels = sorted(
        float(x) for x in re.findall(r"\)([\d.]+):", res["newick_with_support"])
    )
    assert labels == sorted(round(c["support"], 2) for c in res["support"]["clades"])


# --------------------------------------------------------------------------
# docs/INSTALL.md: running without MAFFT, and with a broken one
# --------------------------------------------------------------------------


def test_install_without_mafft_the_other_tools_work(
    monkeypatch, tmp_path, easy_alignment
):
    # Positive control first: with MAFFT on PATH, it is found and reported.
    assert capabilities()["aligner_version"].startswith("v7")
    empty = tmp_path / "bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert msa.find_mafft() is None
    caps = capabilities()
    assert caps["aligner_version"] is None
    assert caps["aligner_error"] is None
    unaligned = _fasta(
        {"a": "ACGTACGT", "b": "ACGTTACGT", "c": "ACGACGT", "d": "ACCTACGTA"}
    )
    # "align_sequences returns a refusal naming the install rather than crashing":
    # a ToolError carrying the text, not the SDK's masked "Error executing tool".
    with pytest.raises(ToolError) as refusal:
        _call("align_sequences", {"fasta": unaligned})
    text = str(refusal.value)
    assert text.startswith(
        "Error executing tool align_sequences: align_sequences needs the MAFFT "
        "binary on PATH and it was not found."
    )
    for how in (
        "apt install mafft",
        "brew install mafft",
        "conda install -c bioconda mafft",
    ):
        assert f"`{how}`" in INSTALL
        assert f"`{how}`" in text
    # "as does map_positions on unaligned input"
    with pytest.raises(ToolError) as unmapped:
        _call(
            "map_positions",
            {"aligned": False, "fasta": unaligned, "sequence": "a", "position": 1},
        )
    # The refusal reaches the client and names the install. Which tool its
    # body names is test_map_positions_mafft_refusal_names_map_positions.
    unmapped_text = str(unmapped.value)
    assert unmapped_text.startswith("Error executing tool map_positions: ")
    assert " needs the MAFFT binary on PATH and it was not found." in unmapped_text
    for how in (
        "apt install mafft",
        "brew install mafft",
        "conda install -c bioconda mafft",
    ):
        assert f"`{how}`" in unmapped_text
    # "the other tools work without it" -- each one, for real.
    mapped = map_positions(aligned=True, fasta=">a\nAC-GT\n>b\nACAGT\n", column=3)
    assert mapped["rows"]["a"] == {"position": None, "residue": "-", "between": [2, 3]}
    sim = simulate_alignment(TRUE_NEWICK, length=50, seed=3)
    assert sim["alignment"]["n_sites"] == 50
    assert compare_trees(TRUE_NEWICK, TRUE_NEWICK)["robinson_foulds"] == 0
    tree = infer_tree(fasta=easy_alignment["fasta"], model="JC", replicates=20)
    assert tree["support"]["n_clades"] == 4
    best = select_substitution_model(
        fasta=easy_alignment["fasta"], models=["JC", "K2P"]
    )
    assert best["n_models_compared"] == 2


def test_install_broken_mafft_is_reported_in_aligner_error(monkeypatch, tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    exe = fake / "mafft"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake))
    caps = capabilities()
    assert caps["aligner_version"] is None
    assert caps["aligner_error"] == f"`{exe} --version` printed nothing (exit 0)."
    # Positive control: the same stub, answering --version, is a version.
    exe.write_text("#!/bin/sh\necho 'v9.999 (stub)' >&2\nexit 1\n")
    caps = capabilities()
    assert caps["aligner_version"] == "v9.999 (stub)"
    assert caps["aligner_error"] is None


# --------------------------------------------------------------------------
# SECURITY.md: roots, out_path, quoting, and the resource caps
# --------------------------------------------------------------------------


def test_security_roots_env_is_colon_separated_and_follows_symlinks(
    monkeypatch, no_roots, tmp_path
):
    assert "or set `PHYLOKIT_ROOTS`, separated by `:`" in " ".join(SECURITY.split())
    r1, r2, out = tmp_path / "r1", tmp_path / "r2", tmp_path / "out"
    for d in (r1, r2, out):
        d.mkdir()
    trees = "((a,b),(c,d));\n((a,c),(b,d));\n"
    for d in (r1, r2, out):
        (d / "t.nwk").write_text(trees)
    monkeypatch.setenv(roots.ENV, f"{r1}:{r2}")
    # Positive control: a file in either root is read.
    assert compare_trees(trees_path=str(r1 / "t.nwk"))["robinson_foulds"] == 2
    assert compare_trees(trees_path=str(r2 / "t.nwk"))["robinson_foulds"] == 2
    # "`..` and symlinks are followed before the path is judged".
    (r1 / "link.nwk").symlink_to(out / "t.nwk")
    for shown in (str(r1 / "link.nwk"), f"{r1}/../out/t.nwk", str(out / "t.nwk")):
        with pytest.raises(PathOutsideRootsError) as refused:
            compare_trees(trees_path=shown)
        assert str(refused.value) == (
            f"trees_path: {shown} resolves to {out / 't.nwk'}, which is outside the "
            f"configured roots {[str(r1), str(r2)]}. This server only opens files "
            "under those directories (PHYLOKIT_ROOTS / --root)."
        )


def test_security_outside_refusal_is_the_same_whether_or_not_the_file_exists(
    no_roots, tmp_path
):
    assert (
        "The refusal names the roots and is the same whether or not the outside file exists"
        in (" ".join(SECURITY.split()))
    )
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "real.fa").write_text(">a\nA\n")
    roots.set_roots([str(root)])

    def refusal(name: str) -> str:
        with pytest.raises(PathOutsideRootsError) as exc:
            infer_tree(fasta_path=str(tmp_path / name))
        return str(exc.value).replace(name, "NAME")

    assert refusal("real.fa") == refusal("ghost.fa")
    assert str(root) in refusal("ghost.fa")
    # Positive control: inside the root, a missing file is a different refusal.
    with pytest.raises(InputFileError) as missing:
        infer_tree(fasta_path=str(root / "ghost.fa"))
    assert str(missing.value) == f"fasta_path: no such file: {root / 'ghost.fa'}."


def test_security_non_fasta_file_is_refused_without_quoting_it(no_roots, tmp_path):
    assert (
        "A FASTA file that does not start with `>` is refused\n    without quoting it."
        in SECURITY
    )
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET-PASSWORD-1234\n>x\nACGT\n")
    expected = "The alignment does not start with a '>' header line; this does not look like FASTA."
    for tool, extra in (
        (infer_tree, {}),
        (select_substitution_model, {}),
        (align_sequences, {}),
        (map_positions, {"aligned": True, "column": 1}),
    ):
        with pytest.raises(AlignmentError) as exc:
            tool(fasta_path=str(secret), **extra)
        assert str(exc.value) == expected
        assert "TOPSECRET" not in str(exc.value)
    # Positive control: the same file with a header first is read as data.
    fine = tmp_path / "fine.fa"
    fine.write_text(">a\nAC-GT\n>b\nACAGT\n")
    out = map_positions(aligned=True, fasta_path=str(fine), sequence="b", position=3)
    assert out["column"] == 3
    assert out["rows"]["a"] == {"position": None, "residue": "-", "between": [2, 3]}


def test_out_path_creates_only_new_files_and_round_trips(no_roots, tmp_path):
    """align_sequences(out_path=...): new file only, never a directory, never
    over a symlink; `fasta` None, `written_to` absolute; and the INSTRUCTIONS'
    "pass that path to infer_tree or map_positions as fasta_path"."""
    sim = simulate_alignment(TRUE_NEWICK, length=120, seed=5)
    unaligned = sim["fasta"]  # ungapped equal-length rows: valid MAFFT input
    target = tmp_path / "aln.fa"
    res = align_sequences(fasta=unaligned, out_path=str(target))
    assert res["fasta"] is None
    assert res["written_to"] == str(target) and os.path.isabs(res["written_to"])
    assert res["ready_for_infer_tree"] is True
    rows = server.parse_fasta(target.read_text())
    assert list(rows) == list("ABCDEFG")
    tree = infer_tree(fasta_path=res["written_to"], model="JC", replicates=20)
    assert tree["alignment"]["n_taxa"] == 7
    assert tree["alignment"]["n_sites"] == res["alignment"]["n_sites"]
    mapped = map_positions(aligned=True, fasta_path=res["written_to"], column=1)
    assert set(mapped["rows"]) == set("ABCDEFG")
    models = select_substitution_model(fasta_path=res["written_to"], models=["JC"])
    assert models["best_model"] == "JC"
    before = target.read_text()
    # "never overwritten"
    with pytest.raises(InputFileError) as exists:
        align_sequences(fasta=unaligned, out_path=str(target))
    assert str(exists.value) == (
        f"out_path: {target} already exists; give a new path (it is never overwritten)."
    )
    assert target.read_text() == before
    # "including a symlink at that name" -- a dangling one is not followed.
    elsewhere = tmp_path / "elsewhere.fa"
    (tmp_path / "link.fa").symlink_to(elsewhere)
    with pytest.raises(InputFileError) as link:
        align_sequences(fasta=unaligned, out_path=str(tmp_path / "link.fa"))
    assert "already exists" in str(link.value)
    assert not elsewhere.exists()
    # "it never creates a directory"
    with pytest.raises(InputFileError) as nodir:
        align_sequences(fasta=unaligned, out_path=str(tmp_path / "new" / "aln.fa"))
    assert str(nodir.value) == (
        f"out_path: no such directory: {tmp_path / 'new'} for {tmp_path / 'new' / 'aln.fa'}."
    )
    assert not (tmp_path / "new").exists()
    # Without out_path the rows come back inline and written_to is None.
    inline = align_sequences(fasta=unaligned)
    assert inline["written_to"] is None
    assert inline["fasta"] == before


def test_security_caps_file_size_and_compare_shared_taxa(no_roots, tmp_path):
    prose = " ".join(SECURITY.split())
    assert "a file read at 32 MiB" in prose
    assert "the taxa two trees share in `compare_trees` at 1,000" in prose
    assert inputs.MAX_INPUT_BYTES == 32 * 1024 * 1024
    big = tmp_path / "big.txt"
    with open(big, "wb") as fh:
        fh.truncate(inputs.MAX_INPUT_BYTES)
    assert len(inputs.read_path(str(big), "fasta_path")) == inputs.MAX_INPUT_BYTES
    with open(big, "ab") as fh:
        fh.write(b"x")
    with pytest.raises(InputFileError) as over:
        inputs.read_path(str(big), "fasta_path")
    assert str(over.value) == (
        f"fasta_path: {big} is 33,554,433 bytes; the cap is 33,554,432 "
        "(the largest alignment the tools accept)."
    )
    big.unlink()

    def caterpillar(names):
        tree = names[0]
        for n in names[1:]:
            tree = f"({tree},{n})"
        return tree + ";"

    names = [f"t{i:04d}" for i in range(1001)]
    at_cap = compare_trees(caterpillar(names[:1000]), caterpillar(names[:1000]))
    assert at_cap["shared_taxa"] == 1000 and at_cap["robinson_foulds"] == 0
    with pytest.raises(ValueError) as wide:
        compare_trees(caterpillar(names), caterpillar(names))
    assert str(wide.value).startswith(
        "The trees share 1001 taxa; compare_trees caps at 1000,"
    )


def test_security_non_finite_model_parameters_are_refused(easy_alignment):
    assert "`nan` and `inf` are refused before the engine is called" in " ".join(
        SECURITY.split()
    )
    for bad in ("nan", "inf", "-inf"):
        with pytest.raises(ValueError) as refused:
            infer_tree(
                fasta=easy_alignment["fasta"], model=f"JC+G{{{bad}}}", replicates=20
            )
        assert str(refused.value) == (
            f"Model 'JC+G{{{bad}}}' has a parameter '{bad}' that is not a finite "
            "number. Fixed rates, frequencies and shape parameters must be finite, "
            "e.g. 'GTR+G{0.5}'."
        )
        with pytest.raises(ValueError):
            simulate_alignment(TRUE_NEWICK, model=f"JC+G{{{bad}}}", length=20)
    # Positive control: the finite example the refusal itself gives is accepted.
    sim = simulate_alignment(TRUE_NEWICK, model="GTR+G{0.5}", length=40, seed=2)
    assert sim["model"] == "GTR+G{0.5}" and sim["alignment"]["n_sites"] == 40


# --------------------------------------------------------------------------
# Tool docstrings
# --------------------------------------------------------------------------


def test_infer_tree_docstring_ranges_for_replicates_and_seed(easy_alignment):
    doc = " ".join(inspect.getdoc(infer_tree).split())
    assert "Nonparametric: 20-1000, default 100" in doc
    assert "UFBoot2: 1000-10000, default 1000" in doc
    assert "seed: 0 to 2**31-1." in doc
    fasta = easy_alignment["fasta"]
    for reps, method, msg in (
        (19, "bootstrap", "replicates must be between 20 and 1000, got 19."),
        (999, "ufboot", "ufboot replicates must be between 1000 and 10000, got 999."),
    ):
        with pytest.raises(ValueError) as low:
            infer_tree(fasta=fasta, model="JC", replicates=reps, support_method=method)
        assert str(low.value).startswith(msg)
    for seed in (-1, 2**31):
        with pytest.raises(ValueError) as bad:
            infer_tree(fasta=fasta, model="JC", replicates=20, seed=seed)
        assert str(bad.value) == (
            "seed must be an integer between 0 and 2147483647 (IQ-TREE takes a "
            f"32-bit signed seed), got {seed}."
        )
    # Positive control: both ends of the seed range run, and the default
    # replicate count is the documented 100.
    assert (
        infer_tree(fasta=fasta, model="JC", replicates=20, seed=0)["support"]["seed"]
        == 0
    )
    top = infer_tree(fasta=fasta, model="JC", seed=2**31 - 1)
    assert top["support"]["seed"] == 2**31 - 1
    assert top["support"]["replicates"] == 100
    # The examples the docstring gives for `model` are accepted for their type.
    from phylokit_mcp.inference import model_moltype

    assert [model_moltype(m) for m in ("JC", "HKY", "GTR+G", "LG+G", "WAG")] == [
        "dna",
        "dna",
        "dna",
        "protein",
        "protein",
    ]


def test_select_substitution_model_docstring_names_and_criteria(easy_alignment):
    doc = " ".join(inspect.getdoc(select_substitution_model).split())
    assert 'criterion: "AIC", "AICc" or "BIC".' in doc
    assert "JC69, K80 and HKY85 are accepted" in doc
    assert 'Bare "F81"/"HKY" have equal base frequencies in IQ-TREE' in doc
    out = select_substitution_model(
        fasta=easy_alignment["fasta"],
        models=["JC69", "K80", "HKY85", "F81"],
        criterion="BIC",
    )
    assert out["resolved_names"] == {"JC69": "JC", "K80": "K2P", "HKY85": "HKY+F"}
    assert out["restricted_to"] == ["JC", "K2P", "HKY+F", "F81"]
    # "all returned"
    assert sorted(r["model"] for r in out["ranking"]) == ["F81", "HKY+F", "JC", "K2P"]
    assert out["criterion"] == "BIC"
    assert set(out["best_by_criterion"]) == {"AIC", "AICc", "BIC"}
    # Bare F81 is JC in IQ-TREE: the two score identically and are flagged.
    ranked = {r["model"]: r for r in out["ranking"]}
    assert ranked["F81"]["n_free_parameters"] == ranked["JC"]["n_free_parameters"]
    assert abs(ranked["F81"]["log_likelihood"] - ranked["JC"]["log_likelihood"]) < 1e-3
    pairs = [
        w["models"] for w in out["warnings"] if w["code"] == "same_model_two_names"
    ]
    assert ["JC", "F81"] in pairs
    for bad in ("aic", "LRT"):
        with pytest.raises(ValueError) as refused:
            select_substitution_model(fasta=easy_alignment["fasta"], criterion=bad)
        assert str(refused.value) == (
            f"criterion must be one of ('AIC', 'AICc', 'BIC'), got {bad!r}"
        )


def test_compare_trees_docstring_trees_path_holds_a_then_b(no_roots, tmp_path):
    doc = " ".join(inspect.getdoc(compare_trees).split())
    assert "the path of a file holding exactly two Newick trees, A then B" in doc
    a, b = "((a,b),(c,d),e);", "((a,c),(b,d),e);"
    path = tmp_path / "ab.nwk"
    path.write_text(f"{a}\n{b}\n")
    inline = compare_trees(a, b)
    from_file = compare_trees(trees_path=str(path))
    assert from_file == inline
    assert inline["robinson_foulds"] == 4
    assert inline["only_in_a"] == ["c|d", "c|d|e"]
    assert inline["only_in_b"] == ["b|d", "b|d|e"]
    # Order matters: B then A swaps the two lists.
    path.write_text(f"{b}\n{a}\n")
    swapped = compare_trees(trees_path=str(path))
    assert swapped["only_in_a"] == inline["only_in_b"]
    assert swapped["only_in_b"] == inline["only_in_a"]
    path.write_text(f"{a}\n{b}\n{a}\n")
    with pytest.raises(ValueError) as three:
        compare_trees(trees_path=str(path))
    assert str(three.value) == (
        "trees_path must hold exactly two Newick trees (each ending in ';'), "
        "tree A then tree B; found 3."
    )
    # Compares splits, not strings: two spellings of one topology are RF 0.
    assert compare_trees("((a,b),(c,d),e);", "(e,(d,c),(b,a));")["robinson_foulds"] == 0


def test_trees_path_reads_two_trees_whose_quoted_labels_hold_a_semicolon(
    no_roots, tmp_path
):
    """compare_trees: trees_path holds "exactly two Newick trees". A ';' inside
    a quoted label is not a separator (split on every ';' before 74c3af3)."""
    a, b = "('a;x',b,(c,d));", "('a;x',c,(b,d));"
    inline = compare_trees(a, b)
    # Positive control: inline, these are two valid trees on taxa a;x, b, c, d.
    assert inline["shared_taxa"] == 4
    assert inline["robinson_foulds"] == 2
    path = tmp_path / "quoted.nwk"
    path.write_text(f"{a}\n{b}\n")
    assert compare_trees(trees_path=str(path)) == inline


def test_simulate_alignment_docstring_protein_models_and_branch_lengths():
    doc = " ".join(inspect.getdoc(simulate_alignment).split())
    assert 'A protein model ("LG", "WAG", ...) simulates protein' in doc
    assert "with a branch length on every edge" in doc
    prot = simulate_alignment(TRUE_NEWICK, model="LG", length=80, seed=4)
    assert prot["alignment"]["moltype"] == "protein"
    tree = infer_tree(
        fasta=prot["fasta"], model="LG", replicates=20, sequence_type="protein"
    )
    assert tree["alignment"]["n_sites"] == 80
    dna = simulate_alignment(TRUE_NEWICK, model="JC", length=80, seed=4)
    assert dna["alignment"]["moltype"] == "dna"
    assert dna["true_newick"] == TRUE_NEWICK
    with pytest.raises(ValueError) as bare:
        simulate_alignment("((a,b),(c,d));", length=10)
    assert str(bare.value).startswith("6 edge(s) have no branch length")
    # Length is "Number of sites": 1 to the server's site cap.
    assert simulate_alignment(TRUE_NEWICK, length=1)["alignment"]["n_sites"] == 1
    with pytest.raises(ValueError) as zero:
        simulate_alignment(TRUE_NEWICK, length=0)
    assert str(zero.value) == "length must be an integer between 1 and 100000, got 0."


def test_align_sequences_docstring_two_to_two_hundred():
    doc = " ".join(inspect.getdoc(align_sequences).split())
    assert "UNALIGNED sequences in FASTA, 2-200 of them" in doc
    with pytest.raises(AlignmentError) as one:
        align_sequences(fasta=">a\nACGT\n")
    assert str(one.value) == "Need at least 2 sequences to align, got 1."
    pair = align_sequences(fasta=">a\nACGTACGT\n>b\nACGACGT\n")
    assert pair["alignment"]["n_taxa"] == 2
    assert pair["ready_for_infer_tree"] is False
    assert [w["code"] for w in pair["warnings"]] == [
        "thin_information",
        "too_few_taxa_for_a_tree",
    ]
    assert pair["engine"]["options"] == [
        "--auto",
        "--thread",
        "1",
        "--preservecase",
        "--inputorder",
        "--nuc",
    ]
    assert pair["input_lengths"] == {"min": 7, "max": 8}
    # "Each output row, with its gaps removed, is verified to equal the input".
    rows = server.parse_fasta(pair["fasta"])
    assert {k: v.replace("-", "") for k, v in rows.items()} == {
        "a": "ACGTACGT",
        "b": "ACGACGT",
    }


def test_map_positions_docstring_counting_rules():
    """ "Positions count residues from 1, gaps not counted; columns count from
    1. At a gap, a row's position is null and `between` gives the residues
    either side." And positions.py: '?' and '.' are refused in a mapped row."""
    doc = " ".join(inspect.getdoc(map_positions).split())
    assert (
        "Positions count residues from 1, gaps not counted; columns count from 1."
        in doc
    )
    aln = ">a\n--ACG-T\n>b\nAAAC-GT\n"
    out = map_positions(aligned=True, fasta=aln, sequence="a", position=4)
    assert out["column"] == 7 and out["n_columns"] == 7
    assert out["rows"] == {
        "a": {"position": 4, "residue": "T"},
        "b": {"position": 6, "residue": "T"},
    }
    gap = map_positions(aligned=True, fasta=aln, column=5)
    assert gap["rows"]["b"] == {"position": None, "residue": "-", "between": [4, 5]}
    assert gap["rows"]["a"] == {"position": 3, "residue": "G"}
    lead = map_positions(aligned=True, fasta=aln, column=1)
    assert lead["rows"]["a"] == {"position": None, "residue": "-", "between": [None, 1]}
    assert gap["window"] == {
        "columns": [1, 7],
        "rows": {"a": "--ACG-T", "b": "AAAC-GT"},
    }
    for odd in "?.":
        with pytest.raises(AlignmentError) as refused:
            map_positions(
                aligned=True, fasta=aln.replace("--ACG", f"-{odd}ACG"), column=1
            )
        assert str(refused.value).startswith(f"Row 'a' contains ['{odd}'].")
    with pytest.raises(AlignmentError) as past:
        map_positions(aligned=True, fasta=aln, sequence="a", position=5)
    assert str(past.value) == (
        "position must be 1-4: 'a' has 4 residues (gaps not counted); got 5."
    )


def test_eval_doc_counts_seven_recovery_tests():
    """docs/EVAL.md: "five of the seven tests", "RED (7 tests)"."""
    assert "**five of the seven\ntests passing**" in EVAL
    assert "| RED (7 tests) |" in EVAL
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "tests/test_eval_topology_recovery.py",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    ids = [ln for ln in done.stdout.splitlines() if "::" in ln]
    assert len(ids) == 7, ids
    # The topology EVAL.md names is the one the test simulates down.
    assert "((a,b),(c,d))" in EVAL
    src = (ROOT / "tests" / "test_eval_topology_recovery.py").read_text()
    assert "((a,b),(c,d))" in src or '(("a", "b"), ("c", "d"))' in src


def test_readme_links_point_at_files_and_headings_that_exist():
    base = "https://github.com/musharna/phylokit-mcp/blob/main/"
    raw = "https://raw.githubusercontent.com/musharna/phylokit-mcp/main/"
    links = re.findall(r"\((" + re.escape(base) + r"[^)\s]+)\)", README)
    links += re.findall(r'src="(' + re.escape(raw) + r'[^"]+)"', README)
    assert len(links) >= 9
    checked = []
    for url in links:
        rel = url.removeprefix(base).removeprefix(raw)
        path, _, anchor = rel.partition("#")
        assert (ROOT / path).is_file(), url
        if anchor:
            heads = re.findall(r"^#+ (.+)$", (ROOT / path).read_text(), re.MULTILINE)
            slugs = {
                re.sub(r"[^\w\- ]", "", h).strip().lower().replace(" ", "-")
                for h in heads
            }
            assert anchor in slugs, (url, sorted(slugs))
        checked.append(path)
    assert "benchmarks/agent_qa/README.md" in checked
    assert "docs/INSTALL.md" in checked
    # Control: a link to a file that is not in the repo is noticed.
    assert not (ROOT / "docs/NOT-A-FILE.md").is_file()
    # docs/INSTALL.md's relative link.
    assert (ROOT / "docs" / "../.mcp.json").resolve().is_file()


@pytest.mark.xfail(
    strict=True,
    raises=KnownBug,
    reason="parsimony_informative/duplicate_groups treat DNA 'U' and 'T' as different "
    "states, so identical sequences pass the no-signal refusal and get a tree",
)
def test_signal_refusal_holds_for_rna_spelled_sequences():
    """require_phylogenetic_signal's docstring: an alignment that cannot support
    any tree is refused, naming identical sequences. cogent3 reads DNA 'U' as
    'T' (alignment._accepts), so ACGU and ACGT are the same sequence."""
    all_t = {"a": "AAAATTTT", "b": "AAAATTTT", "c": "AAAATTTT", "d": "AAAATTTT"}
    with pytest.raises(AlignmentError) as same:
        infer_tree(fasta=_fasta(all_t), model="JC", replicates=20)
    assert str(same.value).startswith(
        "This alignment carries no phylogenetic signal. All 4 sequences are identical."
    )
    # Positive control: real signal in the same shape is accepted.
    real = {"a": "AAAATTTT", "b": "AAAATTTT", "c": "AAAACCCC", "d": "AAAACCCC"}
    assert (
        infer_tree(fasta=_fasta(real), model="JC", replicates=20)["support"]["n_clades"]
        == 1
    )
    mixed = {"a": "AAAATTTT", "b": "AAAATTTT", "c": "AAAAUUUU", "d": "AAAAUUUU"}
    stats = server.summarise(mixed)
    known_bug(
        (stats.n_parsimony_informative, stats.duplicate_sequences)
        == (0, [["a", "b", "c", "d"]]),
        "U and T are counted as different DNA states",
    )
    with pytest.raises(AlignmentError) as refused:
        infer_tree(fasta=_fasta(mixed), model="JC", replicates=20)
    assert str(refused.value).startswith(
        "This alignment carries no phylogenetic signal. All 4 sequences are identical."
    )


@pytest.mark.xfail(
    strict=True,
    raises=KnownBug,
    reason="msa.py:50 _INSTALL_HINT always says 'align_sequences needs the MAFFT "
    "binary', so map_positions(aligned=False) refuses in another tool's name",
)
def test_map_positions_mafft_refusal_names_map_positions(monkeypatch, tmp_path):
    """docs/INSTALL.md: map_positions on unaligned input needs MAFFT too. Its
    refusal should say so of map_positions, the tool the caller called."""
    monkeypatch.setenv("PATH", str(tmp_path))
    unaligned = _fasta({"a": "ACGTACGT", "b": "ACGTTACGT"})
    # Positive control: align_sequences' refusal names align_sequences.
    with pytest.raises(msa.MafftUnavailableError) as aligning:
        align_sequences(fasta=unaligned)
    assert str(aligning.value).startswith("align_sequences needs the MAFFT binary")
    with pytest.raises(msa.MafftUnavailableError) as mapping:
        map_positions(aligned=False, fasta=unaligned, sequence="a", position=1)
    known_bug(
        not str(mapping.value).startswith("align_sequences ")
        and "map_positions" in str(mapping.value),
        "map_positions' MAFFT refusal names align_sequences",
    )


def test_known_bug_xfail_absorbs_only_the_named_line(tmp_path):
    """`xfail(strict=True, raises=KnownBug)`, run by a real pytest: the bug
    line raising is xfailed; a positive control failing BEFORE it, with the
    exception type the old markers named, is a plain failure; and the bug
    line passing is a strict XPASS, which fails the run."""
    probe = tmp_path / "test_probe.py"
    probe.write_text(
        "import pytest\n"
        "from tests.test_audit_docs import KnownBug, known_bug\n"
        "mark = pytest.mark.xfail(strict=True, raises=KnownBug, reason='r')\n"
        "@mark\n"
        "def test_bug_still_there():\n"
        "    assert 1 + 1 == 2\n"
        "    known_bug(False, 'the documented claim')\n"
        "@mark\n"
        "def test_control_broke():\n"
        "    assert 1 + 1 == 3\n"
        "    known_bug(False, 'the documented claim')\n"
        "@mark\n"
        "def test_control_raised_value_error():\n"
        "    int('not a number')\n"
        "    known_bug(False, 'the documented claim')\n"
        "@mark\n"
        "def test_bug_fixed():\n"
        "    known_bug(True, 'the documented claim')\n"
    )
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rA",
            "-p",
            "no:cacheprovider",
            "--rootdir",
            str(tmp_path),
            str(probe),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=300,
        check=False,
    )
    outcomes = {
        name: kind
        for kind, name in re.findall(
            r"^(XFAIL|FAILED|PASSED|XPASS)\S* \S*::(\w+)", done.stdout, re.MULTILINE
        )
    }
    assert outcomes == {
        "test_bug_still_there": "XFAIL",
        "test_control_broke": "FAILED",
        "test_control_raised_value_error": "FAILED",
        "test_bug_fixed": "FAILED",
    }, done.stdout
    assert done.returncode == 1
    assert "[XPASS(strict)]" in done.stdout
