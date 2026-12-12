"""Head-to-head: phylokit-mcp against the tools that do the same jobs.

    bash benchmarks/competitors/run.sh            # setup + full run, rewrites the tables
    bash benchmarks/competitors/run.sh --quick    # skip the 30-taxon task

Every tool gets the same input files (``inputs/``, sha256-checked against
``inputs/truth.json``; the primate alignment is fetched from Biopython's sdist
on PyPI and hash-checked). Each answer is scored against a known answer first:
the tree the data were simulated on, an RF distance counted by hand, the
alignment the sequences were evolved as, or, for the real primate data, the
accepted clades. Then coverage (what each tool can be asked at all) and wall
time.

Scoring parses every tree with DendroPy and compares unrooted splits; the RF
distance is the size of the symmetric difference of the two split sets. Before
any tool runs, the scorer is checked on the hand-counted pairs (RF 2 and RF 0)
and must refuse a pair with different taxa, so a broken scorer stops the run
instead of grading everyone.

The MCP servers are driven over real stdio JSON-RPC with the MCP client, one
session each, so their times are tools/call round trips with the server
already up; server start-up is timed separately. The command-line tools are
timed per process, start-up included. Everything runs single-threaded.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import dendropy
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
INPUTS = HERE / "inputs"
BENCH = HERE / ".bench"
CONDA_BIN = BENCH / "conda" / "bin"
DOC = HERE / "README.md"
RESULTS = HERE / "results.json"

MODEL = "GTR+G"
SEED = 1
NP_REPLICATES = 100
UF_REPLICATES = 1000
CALL_TIMEOUT = 7200.0

# Each tool's own line for "supported", on a 0-1 scale. FastTree's SH-like
# local support has no single convention; 0.90 is a common reading and is a
# choice made here, not by FastTree.
THRESHOLDS = {
    "phylokit-mcp bootstrap": 0.70,
    "phylokit-mcp UFBoot2": 0.95,
    "IQ-TREE 3 bootstrap": 0.70,
    "IQ-TREE 3 UFBoot2": 0.95,
    "RAxML-NG bootstrap": 0.70,
    "FastTree SH-like": 0.90,
    "biopython-mcp NJ": None,
}

# Base models whose name already implies equal frequencies, or no ts/tv split.
NO_TSTV = {"JC", "JC69", "F81"}


# ----------------------------------------------------------------- scoring


def taxa_of_fasta(text: str) -> list[str]:
    return [ln[1:].strip() for ln in text.splitlines() if ln.startswith(">")]


def read_fasta(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    name = None
    for ln in text.splitlines():
        if ln.startswith(">"):
            name = ln[1:].strip()
            out[name] = ""
        elif name is not None:
            out[name] += ln.strip()
    return out


def _num(label: str | None) -> float | None:
    if label is None:
        return None
    try:
        return float(label)
    except ValueError:
        return None


def splits(
    newick: str, taxa: list[str], scale: float = 1.0
) -> dict[frozenset, float | None]:
    """Unrooted non-trivial splits of a tree -> support on a 0-1 scale.

    A split is named by its side WITHOUT the alphabetically first taxon, so the
    two spellings of one bipartition are one key. A tree whose leaves are not
    exactly ``taxa`` raises: there is no RF distance between different sets.
    """
    tns = dendropy.TaxonNamespace(taxa)
    tree = dendropy.Tree.get(
        data=newick,
        schema="newick",
        taxon_namespace=tns,
        preserve_underscores=True,
        suppress_internal_node_taxa=True,
    )
    leaves = sorted(lf.taxon.label for lf in tree.leaf_node_iter())
    if leaves != sorted(taxa):
        raise ValueError(f"tree leaves {leaves} are not the taxa {sorted(taxa)}")
    every, anchor, n = frozenset(taxa), min(taxa), len(taxa)
    out: dict[frozenset, float | None] = {}
    for node in tree.postorder_internal_node_iter():
        if node is tree.seed_node:
            continue
        side = frozenset(lf.taxon.label for lf in node.leaf_iter())
        if anchor in side:
            side = every - side
        if 2 <= len(side) <= n - 2:
            sup = _num(node.label)
            sup = None if sup is None else sup / scale
            if out.get(side) is None:
                out[side] = sup
    return out


def rf(a: dict, b: dict) -> int:
    return len(set(a) ^ set(b))


def compatible(x: frozenset, y: frozenset, every: frozenset) -> bool:
    xc, yc = every - x, every - y
    return not (x & y and x & yc and xc & y and xc & yc)


def tip_names(newick: str) -> list[str]:
    return sorted(set(re.findall(r"[(,]\s*([A-Za-z]\w*)", newick)))


def pruned(newick: str, keep: list[str]) -> str:
    tree = dendropy.Tree.get(data=newick, schema="newick", preserve_underscores=True)
    tree.retain_taxa_with_labels(keep)
    return tree.as_string(schema="newick", suppress_rooting=True).strip()


def root_degree(newick: str) -> int:
    """Children of the root as written: 2 is a two-way (rooted) root."""
    tree = dendropy.Tree.get(data=newick, schema="newick", preserve_underscores=True)
    return len(tree.seed_node.child_nodes())


def rooted_rf(a: str, b: str) -> int:
    """RF on rooted clusters: every non-root internal node's leaf set."""

    def clusters(newick: str) -> set[frozenset]:
        tree = dendropy.Tree.get(
            data=newick, schema="newick", preserve_underscores=True
        )
        n = len(tree.leaf_nodes())
        out = set()
        for node in tree.postorder_internal_node_iter():
            if node is tree.seed_node:
                continue
            side = frozenset(lf.taxon.label for lf in node.leaf_iter())
            if 2 <= len(side) <= n - 1:
                out.add(side)
        return out

    return len(clusters(a) ^ clusters(b))


def scorer_selftest(truth: dict) -> None:
    """The scorer must reproduce the hand counts and refuse mismatched taxa.

    It also checks the inputs of the comparison task itself: each unrooted
    form is unrooted (a root of three or more) and has the same splits as the
    string it rewrites, and a hand-counted rooted RF holds for pairs whose
    strings both have a two-way root.
    """
    for name, case in truth["compare"].items():
        for side in ("a", "b"):
            written, unrooted = case[side], case[f"{side}_unrooted"]
            own = tip_names(written)
            if root_degree(unrooted) < 3:
                raise SystemExit(f"scorer self-test: {name} {side}_unrooted is rooted")
            if splits(written, own) != splits(unrooted, own):
                raise SystemExit(
                    f"scorer self-test: {name} {side}_unrooted is not {side} unrooted"
                )
        if "expected_rooted_rf" in case:
            if root_degree(case["a"]) != 2 or root_degree(case["b"]) != 2:
                raise SystemExit(f"scorer self-test: {name} is not written rooted")
            got = rooted_rf(case["a"], case["b"])
            if got != case["expected_rooted_rf"]:
                raise SystemExit(
                    f"scorer self-test: {name} rooted RF {got} != {case['expected_rooted_rf']}"
                )
        taxa = tip_names(case["a"])
        if case["expected_rf"] is None:
            try:
                splits(case["b"], taxa)
            except ValueError:
                shared = sorted(set(taxa) & set(tip_names(case["b"])))
                got = rf(
                    splits(pruned(case["a"], shared), shared),
                    splits(pruned(case["b"], shared), shared),
                )
                if got != case["expected_shared_rf"]:
                    raise SystemExit(
                        f"scorer self-test: {name} shared RF {got} != {case['expected_shared_rf']}"
                    ) from None
                continue
            raise SystemExit(f"scorer self-test: {name} should have been refused")
        got = rf(splits(case["a"], taxa), splits(case["b"], taxa))
        if got != case["expected_rf"]:
            raise SystemExit(
                f"scorer self-test: {name} RF {got} != {case['expected_rf']}"
            )


def score_tree(newick: str, taxa: list[str], truth_splits: dict, scale: float, thr):
    got = splits(newick, taxa, scale)
    supported = {
        s for s, v in got.items() if v is not None and thr is not None and v >= thr
    }
    true_sup = [v for s, v in got.items() if s in truth_splits and v is not None]
    false_sup = [v for s, v in got.items() if s not in truth_splits and v is not None]
    return {
        "rf": rf(got, truth_splits),
        "n_true": len(truth_splits),
        "true_found": len(set(got) & set(truth_splits)),
        "false_in_tree": len(set(got) - set(truth_splits)),
        "true_supported": len(supported & set(truth_splits))
        if thr is not None
        else None,
        "false_supported": len(supported - set(truth_splits))
        if thr is not None
        else None,
        "min_true_support": min(true_sup) if true_sup else None,
        "max_false_support": max(false_sup) if false_sup else None,
        "has_support": any(v is not None for v in got.values()),
    }


def score_reference(
    newick: str, taxa: list[str], ref: dict[str, list[str]], scale, thr
):
    """Real data: count reference clades recovered, and clades that conflict."""
    got = splits(newick, taxa, scale)
    every, anchor = frozenset(taxa), min(taxa)
    ref_splits = {}
    for name, members in ref.items():
        side = frozenset(members)
        ref_splits[name] = every - side if anchor in side else side
    found = [n for n, s in ref_splits.items() if s in got]
    supported = {
        s for s, v in got.items() if v is not None and thr is not None and v >= thr
    }
    conflicting = [
        s for s in got if any(not compatible(s, r, every) for r in ref_splits.values())
    ]
    return {
        "n_reference": len(ref_splits),
        "reference_found": len(found),
        "missing": [n for n in ref_splits if n not in found],
        "reference_supported": (
            sum(1 for n in found if ref_splits[n] in supported)
            if thr is not None
            else None
        ),
        "conflicting_in_tree": len(conflicting),
        "conflicting_supported": (
            sum(1 for s in conflicting if s in supported) if thr is not None else None
        ),
        "has_support": any(v is not None for v in got.values()),
    }


def alignment_scores(test: dict[str, str], true: dict[str, str]) -> dict[str, Any]:
    """Sum-of-pairs recall and total-column score against the true alignment."""

    def columns(aln: dict[str, str]) -> list[tuple]:
        names = sorted(aln)
        idx = dict.fromkeys(names, 0)
        cols = []
        for c in range(len(aln[names[0]])):
            col = []
            for nm in names:
                if aln[nm][c] == "-":
                    col.append(None)
                else:
                    col.append(idx[nm])
                    idx[nm] += 1
            cols.append(tuple(col))
        return cols

    def pairs(cols: list[tuple]) -> set:
        out = set()
        for col in cols:
            res = [(i, r) for i, r in enumerate(col) if r is not None]
            for a in range(len(res)):
                for b in range(a + 1, len(res)):
                    out.add((res[a], res[b]))
        return out

    tc, pc = columns(true), columns(test)
    tp, pp = pairs(tc), pairs(pc)
    return {
        "sp_recall": round(len(tp & pp) / len(tp), 4),
        "sp_precision": round(len(tp & pp) / len(pp), 4) if pp else 0.0,
        "tc": round(len(set(tc) & set(pc)) / len(tc), 4),
        "n_columns": len(pc),
        "n_true_columns": len(tc),
    }


# ----------------------------------------------------------------- tools


def run_cli(args: list[str], cwd: Path) -> tuple[float, subprocess.CompletedProcess]:
    env = dict(os.environ, OMP_NUM_THREADS="1")
    t0 = time.perf_counter()
    proc = subprocess.run(
        args, cwd=cwd, capture_output=True, text=True, env=env, check=False
    )
    return time.perf_counter() - t0, proc


def binpath(name: str) -> str:
    return str(CONDA_BIN / name)


def tool_version(args: list[str], pattern: str) -> str:
    try:
        out = subprocess.run(
            args, capture_output=True, text=True, timeout=60, check=False
        )
    except OSError as exc:
        return f"not installed ({exc.__class__.__name__})"
    m = re.search(pattern, out.stdout + out.stderr)
    return m.group(1) if m else "unknown"


class Mcp:
    """One stdio MCP session; call() returns (seconds, payload, is_error)."""

    def __init__(self, stack: contextlib.AsyncExitStack, params: StdioServerParameters):
        self.stack, self.params = stack, params
        self.session: ClientSession | None = None
        self.startup = 0.0
        self.server_info: Any = None

    async def start(self) -> None:
        t0 = time.perf_counter()
        read, write = await self.stack.enter_async_context(stdio_client(self.params))
        self.session = await self.stack.enter_async_context(ClientSession(read, write))
        init = await self.session.initialize()
        self.startup = time.perf_counter() - t0
        self.server_info = init.server_info if hasattr(init, "server_info") else None

    async def tools(self) -> list[str]:
        assert self.session is not None
        return sorted(t.name for t in (await self.session.list_tools()).tools)

    async def call(self, name: str, args: dict) -> tuple[float, Any, bool]:
        assert self.session is not None
        t0 = time.perf_counter()
        res = await self.session.call_tool(
            name, args, read_timeout_seconds=CALL_TIMEOUT
        )
        dt = time.perf_counter() - t0
        payload = getattr(res, "structured_content", None)
        if payload is None:
            payload = getattr(res, "structuredContent", None)
        if isinstance(payload, dict) and set(payload) == {"result"}:
            payload = payload["result"]
        if payload is None:
            text = "".join(getattr(c, "text", "") for c in res.content)
            try:
                payload = json.loads(text)
            except ValueError:
                payload = text
        return (
            dt,
            payload,
            bool(getattr(res, "is_error", getattr(res, "isError", False))),
        )


class Arms:
    """Tree builders, model selectors, tree comparers and aligners, one per tool."""

    def __init__(self, phylokit: Mcp, biopy: Mcp, work: Path):
        self.pk, self.bp, self.work = phylokit, biopy, work
        self.n = 0

    def _dir(self, tag: str) -> Path:
        self.n += 1
        d = self.work / f"{self.n:03d}_{tag}"
        d.mkdir(parents=True)
        return d

    # -- trees: each returns {seconds, newick|None, scale, error|None, extra}

    async def phylokit_tree(self, fasta: Path, method: str) -> dict:
        reps = NP_REPLICATES if method == "bootstrap" else UF_REPLICATES
        dt, out, err = await self.pk.call(
            "infer_tree",
            {
                "fasta_path": str(fasta),
                "model": MODEL,
                "replicates": reps,
                "seed": SEED,
                "support_method": method,
            },
        )
        if err or not isinstance(out, dict):
            return {"seconds": dt, "newick": None, "error": str(out)[:300]}
        sup = out["support"]
        return {
            "seconds": dt,
            "newick": out["newick_with_support"],
            "scale": 1.0,
            "extra": {
                "fraction_resolved": sup.get("fraction_resolved"),
                "conflicting_clades": len(sup.get("conflicting_clades") or []),
                "warnings": [w["code"] for w in out.get("warnings", [])],
            },
        }

    async def biopython_tree(self, fasta: Path) -> dict:
        seqs = read_fasta(fasta.read_text())
        dt, out, err = await self.bp.call(
            "build_phylogenetic_tree",
            {"sequences": list(seqs.values()), "method": "nj", "labels": list(seqs)},
        )
        if err or not isinstance(out, dict) or not out.get("success"):
            return {"seconds": dt, "newick": None, "error": str(out)[:300]}
        return {"seconds": dt, "newick": out["tree_newick"], "scale": 1.0}

    def iqtree_tree(self, fasta: Path, flag: str) -> dict:
        d = self._dir("iqtree")
        reps = str(NP_REPLICATES if flag == "-b" else UF_REPLICATES)
        dt, p = run_cli(
            [binpath("iqtree3"), "-s", str(fasta), "-m", MODEL, flag, reps]
            + ["-T", "1", "--seed", str(SEED), "--prefix", "run", "-quiet"],
            d,
        )
        tree = d / "run.treefile"
        if p.returncode or not tree.exists():
            return {"seconds": dt, "newick": None, "error": _err(p, d / "run.log")}
        return {"seconds": dt, "newick": tree.read_text().strip(), "scale": 100.0}

    def raxml_tree(self, fasta: Path) -> dict:
        d = self._dir("raxml")
        dt, p = run_cli(
            [binpath("raxml-ng"), "--all", "--msa", str(fasta), "--model", MODEL]
            + ["--bs-trees", str(NP_REPLICATES), "--seed", str(SEED)]
            + ["--threads", "1", "--prefix", "run"],
            d,
        )
        tree = d / "run.raxml.support"
        if p.returncode or not tree.exists():
            return {
                "seconds": dt,
                "newick": None,
                "error": _err(p, d / "run.raxml.log"),
            }
        return {"seconds": dt, "newick": tree.read_text().strip(), "scale": 100.0}

    def fasttree_tree(self, fasta: Path) -> dict:
        d = self._dir("fasttree")
        dt, p = run_cli(
            [
                binpath("FastTree"),
                "-nt",
                "-gtr",
                "-gamma",
                "-seed",
                str(SEED),
                str(fasta),
            ],
            d,
        )
        if p.returncode or not p.stdout.strip():
            return {"seconds": dt, "newick": None, "error": _err(p)}
        return {"seconds": dt, "newick": p.stdout.strip(), "scale": 1.0}

    async def tree(self, arm: str, fasta: Path) -> dict:
        if arm == "phylokit-mcp bootstrap":
            return await self.phylokit_tree(fasta, "bootstrap")
        if arm == "phylokit-mcp UFBoot2":
            return await self.phylokit_tree(fasta, "ufboot")
        if arm == "biopython-mcp NJ":
            return await self.biopython_tree(fasta)
        if arm == "IQ-TREE 3 bootstrap":
            return self.iqtree_tree(fasta, "-b")
        if arm == "IQ-TREE 3 UFBoot2":
            return self.iqtree_tree(fasta, "-B")
        if arm == "RAxML-NG bootstrap":
            return self.raxml_tree(fasta)
        if arm == "FastTree SH-like":
            return self.fasttree_tree(fasta)
        raise KeyError(arm)

    # -- model selection: {seconds, best, ranking: {model: delta_aic}, n_models}

    async def phylokit_models(self, fasta: Path) -> dict:
        dt, out, err = await self.pk.call(
            "select_substitution_model",
            {"fasta_path": str(fasta), "criterion": "AIC", "seed": SEED, "top_n": 1000},
        )
        if err or not isinstance(out, dict):
            return {"seconds": dt, "error": str(out)[:300]}
        return {
            "seconds": dt,
            "best": out["best_model"],
            "ranking": {r["model"]: r["delta"] for r in out["ranking"]},
            "n_models": out["n_models_compared"],
        }

    def iqtree_models(self, fasta: Path) -> dict:
        d = self._dir("modelfinder")
        dt, p = run_cli(
            [binpath("iqtree3"), "-s", str(fasta), "-m", "MF", "-merit", "AIC"]
            + ["-T", "1", "--seed", str(SEED), "--prefix", "run", "-quiet"],
            d,
        )
        report = d / "run.iqtree"
        if p.returncode or not report.exists():
            return {"seconds": dt, "error": _err(p, d / "run.log")}
        text = report.read_text()
        best = re.search(r"Best-fit model according to AIC: (\S+)", text)
        rows: dict[str, float] = {}
        lines = text.splitlines()
        start = next(
            i for i, ln in enumerate(lines) if ln.startswith("Model ") and "AIC" in ln
        )
        for ln in lines[start + 1 :]:
            if not ln.strip():
                break
            f = ln.split()
            rows.setdefault(f[0], float(f[2]))
        low = min(rows.values())
        return {
            "seconds": dt,
            "best": best.group(1) if best else None,
            "ranking": {m: round(a - low, 3) for m, a in rows.items()},
            "n_models": len(rows),
        }

    # -- tree comparison: {seconds, rf|None, error|None}

    async def phylokit_compare(self, a: str, b: str) -> dict:
        dt, out, err = await self.pk.call(
            "compare_trees", {"newick_a": a, "newick_b": b}
        )
        if err or not isinstance(out, dict):
            return {"seconds": dt, "rf": None, "error": str(out)[:300]}
        codes = [w["code"] for w in out.get("warnings", [])]
        return {
            "seconds": dt,
            "rf": out["robinson_foulds"],
            "warned": "taxon_sets_differ" in codes,
        }

    def iqtree_compare(self, a: str, b: str) -> dict:
        d = self._dir("iqtree_rf")
        (d / "a.nwk").write_text(a + "\n")
        (d / "b.nwk").write_text(b + "\n")
        dt, p = run_cli(
            [binpath("iqtree3"), "-rf", "a.nwk", "b.nwk", "--prefix", "run", "-quiet"],
            d,
        )
        out = d / "run.rfdist"
        if p.returncode or not out.exists():
            return {"seconds": dt, "rf": None, "error": _err(p, d / "run.log")}
        log_text = (d / "run.log").read_text() if (d / "run.log").exists() else ""
        warned = bool(re.search(r"WARNING", p.stdout + p.stderr + log_text))
        return {"seconds": dt, "rf": int(out.read_text().split()[-1]), "warned": warned}

    def raxml_compare(self, a: str, b: str) -> dict:
        d = self._dir("raxml_rf")
        (d / "ab.nwk").write_text(a + "\n" + b + "\n")
        dt, p = run_cli(
            [binpath("raxml-ng"), "--rfdist", "--tree", "ab.nwk", "--prefix", "run"], d
        )
        out = d / "run.raxml.rfDistances"
        if p.returncode or not out.exists():
            return {"seconds": dt, "rf": None, "error": _err(p, d / "run.raxml.log")}
        warned = "WARNING" in p.stdout + p.stderr
        return {"seconds": dt, "rf": int(out.read_text().split()[2]), "warned": warned}


def _err(p: subprocess.CompletedProcess, log: Path | None = None) -> str:
    text = p.stderr + p.stdout
    if log is not None and log.exists():
        text += log.read_text()
    errs = [
        ln.strip() for ln in text.splitlines() if "ERROR" in ln.upper() and ln.strip()
    ]
    msg = errs[0] if errs else text.strip().splitlines()[-1:] or ["(no output)"]
    return (msg if isinstance(msg, str) else msg[0])[:300] + f" (exit {p.returncode})"


# ----------------------------------------------------------------- inputs


def check_inputs(truth: dict) -> None:
    for name, sha in truth["files"].items():
        got = hashlib.sha256((INPUTS / name).read_bytes()).hexdigest()
        if got != sha:
            raise SystemExit(
                f"input {name} changed: sha256 {got} != {sha} in truth.json"
            )


def primates_fasta(truth: dict) -> Path:
    spec = truth["primates"]
    dl = BENCH / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    sdist = dl / spec["sdist"].rsplit("/", 1)[1]
    if not sdist.exists():
        urllib.request.urlretrieve(spec["sdist"], sdist)  # nosec B310 - fixed https PyPI URL from truth.json, sha256-checked next
    if hashlib.sha256(sdist.read_bytes()).hexdigest() != spec["sdist_sha256"]:
        raise SystemExit(f"{sdist} does not match the pinned sha256")
    with tarfile.open(sdist) as tf:
        member = tf.extractfile(spec["member"])
        assert member is not None
        text = member.read().decode()
    from Bio import AlignIO  # biopython is in the bench venv (biopython-mcp needs it)

    aln = AlignIO.read(io.StringIO(text), "phylip-relaxed")
    out = dl / "primates.fasta"
    out.write_text("".join(f">{r.id}\n{str(r.seq).upper()}\n" for r in aln))
    return out


# ----------------------------------------------------------------- the run

TREE_ARMS = [
    "phylokit-mcp bootstrap",
    "phylokit-mcp UFBoot2",
    "IQ-TREE 3 bootstrap",
    "IQ-TREE 3 UFBoot2",
    "RAxML-NG bootstrap",
    "FastTree SH-like",
    "biopython-mcp NJ",
]


async def run(args: argparse.Namespace) -> dict:
    truth = json.loads((INPUTS / "truth.json").read_text())
    check_inputs(truth)
    scorer_selftest(truth)
    primates = primates_fasta(truth)

    results: dict[str, Any] = {
        "settings": {},
        "versions": {},
        "trees": {},
        "models": {},
    }
    results["settings"] = {
        "model": MODEL,
        "seed": SEED,
        "nonparametric_replicates": NP_REPLICATES,
        "ufboot_replicates": UF_REPLICATES,
        "repeats": args.repeats,
        "slow_cutoff_s": args.slow_cutoff,
        "thresholds": THRESHOLDS,
        "host": f"{platform.machine()} {os.cpu_count()} CPUs, {platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }
    path = os.pathsep.join([str(CONDA_BIN), os.environ.get("PATH", "")])
    env = dict(os.environ, PATH=path, OMP_NUM_THREADS="1")
    pk_params = StdioServerParameters(
        command="uv",
        args=["run", "--frozen", "--project", str(ROOT), "phylokit-mcp"],
        env=env,
        cwd=str(ROOT),
    )
    bp_params = StdioServerParameters(
        command=str(BENCH / "venv" / "bin" / "biopython-mcp"),
        args=[],
        env=env,
        cwd=str(HERE),
    )

    async with contextlib.AsyncExitStack() as stack:
        pk, bp = Mcp(stack, pk_params), Mcp(stack, bp_params)
        await pk.start()
        await bp.start()
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="bench_")))
        arms = Arms(pk, bp, work)

        _, caps, _ = await pk.call("capabilities", {"include_models": False})
        from importlib.metadata import version

        results["versions"] = {
            "phylokit-mcp": _phylokit_version(caps),
            "biopython-mcp": f"{version('biopython-mcp')} (biopython {version('biopython')})",
            "IQ-TREE 3": tool_version(
                [binpath("iqtree3"), "--version"], r"version (\S+)"
            ),
            "RAxML-NG": tool_version(
                [binpath("raxml-ng"), "--version"], r"RAxML-NG v\. (\S+)"
            ),
            "FastTree": tool_version([binpath("FastTree")], r"FastTree Version (\S+)"),
            "MAFFT (used by phylokit-mcp)": tool_version(
                [binpath("mafft"), "--version"], r"(v\S+)"
            ),
            "DendroPy (scorer)": version("dendropy"),
        }
        results["startup_s"] = {"phylokit-mcp": pk.startup, "biopython-mcp": bp.startup}
        results["mcp_tools"] = {
            "phylokit-mcp": await pk.tools(),
            "biopython-mcp": await bp.tools(),
        }

        # 1. Trees against a known answer.
        tree_tasks = [(k, v) for k, v in truth["trees"].items()]
        if args.quick:
            tree_tasks = [(k, v) for k, v in tree_tasks if not k.startswith("sim30")]
        tree_tasks.append(("primates", {"file": None}))
        for task, spec in tree_tasks:
            fasta = primates if task == "primates" else INPUTS / spec["file"]
            taxa = taxa_of_fasta(fasta.read_text())
            results["trees"][task] = {}
            for arm in TREE_ARMS:
                runs = []
                for _ in range(args.repeats):
                    out = await arms.tree(arm, fasta)
                    runs.append(out)
                    log(
                        f"{task:12s} {arm:24s} {out['seconds']:8.2f}s {out.get('error') or ''}"
                    )
                    if out.get("newick") is None or out["seconds"] > args.slow_cutoff:
                        break
                scored = []
                for out in runs:
                    if out.get("newick") is None:
                        continue
                    thr = THRESHOLDS[arm]
                    if task == "primates":
                        ref = truth["primates"]["reference_clades"]
                        scored.append(
                            score_reference(out["newick"], taxa, ref, out["scale"], thr)
                        )
                    else:
                        tsplits = splits(spec["true_newick"], taxa)
                        scored.append(
                            score_tree(out["newick"], taxa, tsplits, out["scale"], thr)
                        )
                results["trees"][task][arm] = {
                    "seconds": [r["seconds"] for r in runs],
                    "error": runs[0].get("error"),
                    "score": scored[0] if scored else None,
                    "scores_all_runs": scored,
                    "newick_first_run": runs[0].get("newick"),
                    "extra": runs[0].get("extra"),
                }

        # 1b. The hard regime over ten seeds: one run per tool per alignment.
        results["replicates"] = {}
        for task, spec in truth["replicates"].items():
            results["replicates"][task] = {}
            for arm in TREE_ARMS:
                rows = []
                for fname in spec["files"]:
                    fasta = INPUTS / fname
                    taxa = taxa_of_fasta(fasta.read_text())
                    out = await arms.tree(arm, fasta)
                    log(
                        f"{fname:20s} {arm:24s} {out['seconds']:8.2f}s {out.get('error') or ''}"
                    )
                    if out.get("newick") is None:
                        rows.append({"file": fname, "error": out.get("error")})
                        continue
                    tsplits = splits(spec["true_newick"], taxa)
                    sc = score_tree(
                        out["newick"], taxa, tsplits, out["scale"], THRESHOLDS[arm]
                    )
                    rows.append({"file": fname, "seconds": out["seconds"], **sc})
                results["replicates"][task][arm] = rows

        # 2. Ragged input: every tree builder, once. The right answer is a refusal.
        ragged = INPUTS / truth["ragged"]["file"]
        results["ragged"] = {}
        for arm in TREE_ARMS:
            if arm == "IQ-TREE 3 bootstrap" or arm == "phylokit-mcp UFBoot2":
                continue  # same parser as the UFBoot2 / bootstrap arm of the same tool
            out = await arms.tree(arm, ragged)
            results["ragged"][arm.split(" ")[0]] = {
                "refused": out.get("newick") is None,
                "message": out.get("error"),
            }

        # 3. Model selection against the generating model.
        for task, spec in truth["models"].items():
            fasta = INPUTS / spec["file"]
            results["models"][task] = {}
            for arm, fn in (
                ("phylokit-mcp", arms.phylokit_models),
                ("IQ-TREE 3 ModelFinder", arms.iqtree_models),
            ):
                runs = []
                for _ in range(args.repeats):
                    out = fn(fasta)
                    out = await out if asyncio.iscoroutine(out) else out
                    runs.append(out)
                    log(
                        f"{task:12s} {arm:24s} {out['seconds']:8.2f}s {out.get('error') or ''}"
                    )
                    if "error" in out or out["seconds"] > args.slow_cutoff:
                        break
                first = runs[0]
                first["seconds"] = [r["seconds"] for r in runs]
                first["score"] = score_model(first, spec["generating_model"])
                first["ranking"] = dict(
                    sorted(first.get("ranking", {}).items(), key=lambda kv: kv[1])[:15]
                )
                results["models"][task][arm] = first

        # 4. Tree comparison against hand-counted RF.
        results["compare"] = await run_compare(arms, truth)

        # 5. Alignment against the true alignment, and homology queries.
        al = truth["alignment"]
        unaligned = INPUTS / al["unaligned"]
        true_aln = read_fasta((INPUTS / al["true_alignment"]).read_text())
        results["alignment"] = {}
        dt, out, err = await pk.call("align_sequences", {"fasta_path": str(unaligned)})
        results["alignment"]["phylokit-mcp"] = (
            {"seconds": dt, "error": str(out)[:300]}
            if err
            else {"seconds": dt, **alignment_scores(read_fasta(out["fasta"]), true_aln)}
        )
        seqs = read_fasta(unaligned.read_text())
        dt, out, err = await bp.call(
            "multiple_sequence_alignment", {"sequences": list(seqs.values())}
        )
        results["alignment"]["biopython-mcp"] = {
            "seconds": dt,
            "reported_success": isinstance(out, dict) and bool(out.get("success")),
            "returned_alignment": isinstance(out, dict)
            and any(k in out for k in ("alignment", "aligned_sequences", "fasta")),
            "message": out.get("message") if isinstance(out, dict) else str(out)[:200],
            "note": out.get("note") if isinstance(out, dict) else None,
        }
        hits = []
        for q in al["queries"]:
            dt, out, err = await pk.call(
                "map_positions",
                {
                    "aligned": False,
                    "fasta_path": str(unaligned),
                    "sequence": q["sequence"],
                    "position": q["position"],
                },
            )
            got = None if err else out["rows"][q["target"]]["position"]
            hits.append(
                {**q, "got": got, "right": got == q["expected_position"], "seconds": dt}
            )
        results["map_positions"] = {"phylokit-mcp": hits}

        # 6. Documented features we did not exercise: does the flag exist in --help?
        results["help_flags"] = help_flags()
    return results


COMPARE_ARMS = ("phylokit-mcp", "IQ-TREE 3 -rf", "RAxML-NG --rfdist")
FORMS = {"as written": ("a", "b"), "both unrooted": ("a_unrooted", "b_unrooted")}


async def run_compare(arms: Arms, truth: dict) -> dict:
    """Every pair, as written and with both trees written unrooted."""
    out: dict[str, Any] = {}
    for task, case in truth["compare"].items():
        out[task] = {
            "expected_rf": case["expected_rf"],
            "expected_shared_rf": case.get("expected_shared_rf"),
            "forms": {},
        }
        for form, (ka, kb) in FORMS.items():
            a, b = case[ka], case[kb]
            degrees = (root_degree(a), root_degree(b))
            row: dict[str, Any] = {
                "a": a,
                "b": b,
                "root_degrees": degrees,
                # Only a pair whose strings BOTH have a two-way root has a
                # rooted answer; truth.json gives it only for the written form.
                "expected_rooted_rf": case.get("expected_rooted_rf")
                if form == "as written"
                else None,
            }
            for arm, fn in zip(
                COMPARE_ARMS,
                (arms.phylokit_compare, arms.iqtree_compare, arms.raxml_compare),
                strict=True,
            ):
                res = fn(a, b)
                row[arm] = await res if asyncio.iscoroutine(res) else res
            out[task]["forms"][form] = row
    return out


def compare_cell(o: dict, r: dict, row: dict) -> str:
    """Label one tool's answer from the evidence, not from the bare number.

    "wrong" is kept for answers no reading of the input makes right: a number
    for a same-taxa pair that is neither the unrooted RF nor (when both strings
    have a two-way root, which IQ-TREE documents in its source as "rooted") the
    rooted-cluster RF; and, for different taxa, anything but a refusal or the
    shared-taxa RF with a warning.
    """
    exp, shared = r["expected_rf"], r.get("expected_shared_rf")
    rooted_exp = row.get("expected_rooted_rf")
    mixed = sorted(d == 2 for d in row["root_degrees"]) == [False, True]
    if o.get("rf") is None:
        return "refused" if exp is None else f"error: {o.get('error')} **(wrong)**"
    rfv = o["rf"]
    if exp is None:
        note = "with a warning" if o.get("warned") else "no warning"
        ok = rfv == shared and o.get("warned")
        return f"{rfv}, {note}" + ("" if ok else " **(wrong)**")
    if rfv == exp:
        return str(rfv)
    if rooted_exp is not None and rfv == rooted_exp:
        return f"{rfv} (rooted count; both strings have a two-way root)"
    if mixed:
        return f"{rfv} **(wrong: one string rooted, one not)**"
    return f"{rfv} **(wrong)**"


async def compare_only(args: argparse.Namespace) -> dict:
    """Re-run section 4 alone and splice it into the existing results.json."""
    truth = json.loads((INPUTS / "truth.json").read_text())
    check_inputs(truth)
    scorer_selftest(truth)
    res = json.loads(RESULTS.read_text())
    path = os.pathsep.join([str(CONDA_BIN), os.environ.get("PATH", "")])
    env = dict(os.environ, PATH=path, OMP_NUM_THREADS="1")
    params = StdioServerParameters(
        command="uv",
        args=["run", "--frozen", "--project", str(ROOT), "phylokit-mcp"],
        env=env,
        cwd=str(ROOT),
    )
    async with contextlib.AsyncExitStack() as stack:
        pk = Mcp(stack, params)
        await pk.start()
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="bench_")))
        res["compare"] = await run_compare(Arms(pk, pk, work), truth)
    return res


def _phylokit_version(caps: Any) -> str:
    import tomllib

    v = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    caps = caps if isinstance(caps, dict) else {}
    git = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return (
        f"{v} at {git} (IQ-TREE {caps.get('iqtree_version', '?')} via piqtree "
        f"{caps.get('engine_version', '?')})"
    )


def generating_delta(ranking: dict[str, float], generating: str) -> float | None:
    """ΔAIC of the generating model, or of its best rate variant.

    ModelFinder's search does not score every model: on hky10_3000 it scored
    HKY+F+G4, +I, +R2 and +I+G4 but never plain HKY+F. So the generating
    family is matched by name prefix (``HKY+F`` matches ``HKY+F+G4``) and the
    lowest ΔAIC among its members is reported.
    """
    hits = [
        d
        for m, d in ranking.items()
        if m == generating or m.startswith(generating + "+")
    ]
    return min(hits) if hits else None


def score_model(out: dict, generating: str) -> dict:
    if "error" in out:
        return {"error": out["error"]}
    best = out["best"] or ""
    base = best.split("+")[0]
    unequal = "+F" in best and "+FQ" not in best
    ranking = out["ranking"]
    within = generating_delta(ranking, generating)
    if generating == "JC":
        return {
            "rule": "JC (or a JC rate variant) within 2 AIC units of the best model",
            "right": within is not None and within <= 2.0,
            "generating_delta": within,
        }
    return {
        "rule": "best model has unequal base frequencies (+F) and a ts/tv split (not JC/F81)",
        "right": unequal and base not in NO_TSTV,
        "generating_delta": within,
    }


def help_flags() -> dict:
    checks = {
        "IQ-TREE 3": (
            [binpath("iqtree3"), "-h"],
            {
                "partition models": r"\n\s*-p\s",
                "SH-aLRT support": r"--alrt",
                "multithreading": r"\n\s*-T\s",
                "ancestral states": r"--ancestral|-asr",
                "dating": r"--date",
                "sequence simulation": r"--alisim",
            },
        ),
        "RAxML-NG": (
            [binpath("raxml-ng"), "-h"],
            {
                "partition models": r"partition",
                "multithreading": r"--threads",
                "ancestral states": r"--ancestral",
                "transfer bootstrap": r"tbe",
            },
        ),
        "FastTree": (
            [binpath("FastTree"), "-expert"],
            {"multithreading": r"OpenMP|threads", "protein": r"-wag|-lg"},
        ),
    }
    out = {}
    for tool, (cmd, flags) in checks.items():
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        text = p.stdout + p.stderr
        out[tool] = {
            k: bool(re.search(v, text, re.IGNORECASE)) for k, v in flags.items()
        }
    return out


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ----------------------------------------------------------------- report


def fmt_s(xs: list[float]) -> str:
    if not xs:
        return "–"
    m = statistics.median(xs)
    return (f"{m:.2f}" if m < 10 else f"{m:.0f}") + (
        f" (n={len(xs)})" if len(xs) > 1 else ""
    )


def report(res: dict) -> str:
    out = []
    v = res["versions"]
    out.append("Versions: " + "; ".join(f"{k} {val}" for k, val in v.items()) + ".")
    s = res["settings"]
    out.append(
        f"Settings: {s['model']}, seed {s['seed']}, {s['nonparametric_replicates']} nonparametric "
        f"/ {s['ufboot_replicates']} UFBoot2 replicates, 1 thread, host {s['host']}. "
        f"Times are wall seconds, median of up to {s['repeats']} runs (n shown when more than "
        f"one; a call over {s['slow_cutoff_s']:.0f} s was not repeated)."
    )
    out.append("")
    out.append("### 1. Trees against a known answer")
    out.append("")
    out.append(
        "RF = unrooted Robinson-Foulds distance to the true tree (0 is right). "
        "Supported = clades at or above the tool's own line "
        "(bootstrap 0.70, UFBoot2 0.95, FastTree SH-like 0.90). "
        "`false supported` is the number that matters most: a wrong clade the tool "
        "says is supported."
    )
    for task, arms in res["trees"].items():
        out.append("")
        if task == "primates":
            out.append(
                "**primates** (public data, 12 taxa x 898 sites; reference = 8 accepted clades)"
            )
            out.append("")
            out.append(
                "| Tool | Reference clades in tree | ...of them supported | Clades in tree that "
                "conflict with a reference clade | ...of them supported | Seconds |"
            )
            out.append("|---|---|---|---|---|---|")
            for arm, r in arms.items():
                sc = r["score"]
                if sc is None:
                    out.append(
                        f"| {arm} | error: {r['error']} | | | | {fmt_s(r['seconds'])} |"
                    )
                    continue
                out.append(
                    f"| {arm} | {sc['reference_found']} of {sc['n_reference']}"
                    + (
                        f" (missing: {', '.join(sc['missing'])})"
                        if sc["missing"]
                        else ""
                    )
                    + f" | {_na(sc['reference_supported'])} | {sc['conflicting_in_tree']} | "
                    f"{_na(sc['conflicting_supported'])} | {fmt_s(r['seconds'])} |"
                )
            continue
        out.append(f"**{task}**")
        out.append("")
        out.append(
            "| Tool | RF | True clades found | True supported | False clades in tree | "
            "False supported | Highest support on a false clade | Seconds |"
        )
        out.append("|---|---|---|---|---|---|---|---|")
        for arm, r in arms.items():
            sc = r["score"]
            if sc is None:
                out.append(
                    f"| {arm} | error: {r['error']} | | | | | | {fmt_s(r['seconds'])} |"
                )
                continue
            rfs = sorted({x["rf"] for x in r["scores_all_runs"]})
            rf_txt = str(sc["rf"]) if len(rfs) == 1 else f"{sc['rf']} (runs: {rfs})"
            out.append(
                f"| {arm} | {rf_txt} | {sc['true_found']} of {sc['n_true']} | "
                f"{_na(sc['true_supported'])} | {sc['false_in_tree']} | "
                f"{_na(sc['false_supported'])} | {_na(sc['max_false_support'])} | "
                f"{fmt_s(r['seconds'])} |"
            )
    for task, arms in res.get("replicates", {}).items():
        out.append("")
        out.append(
            f"**{task}** (the 7-taxon tree at 60 sites, ten more simulation seeds; "
            "one run per tool per alignment; totals over the ten)"
        )
        out.append("")
        out.append(
            "| Tool | Alignments with the true tree (RF 0) | True clades found | True supported | "
            "False clades in tree | False supported | Total seconds |"
        )
        out.append("|---|---|---|---|---|---|---|")
        for arm, rows in arms.items():
            ok = [r for r in rows if "error" not in r]
            if len(ok) < len(rows):
                out.append(
                    f"| {arm} | {len(rows) - len(ok)} error(s): {rows[0].get('error')} | | | | | |"
                )
                continue
            n_true = sum(r["n_true"] for r in ok)
            ts = [r["true_supported"] for r in ok]
            fs = [r["false_supported"] for r in ok]
            out.append(
                f"| {arm} | {sum(r['rf'] == 0 for r in ok)} of {len(ok)} | "
                f"{sum(r['true_found'] for r in ok)} of {n_true} | "
                f"{'–' if None in ts else sum(ts)} | {sum(r['false_in_tree'] for r in ok)} | "
                f"{'–' if None in fs else sum(fs)} | {sum(r['seconds'] for r in ok):.1f} |"
            )
    out.append("")
    out.append(
        "### 2. Ragged input (unequal lengths, no gaps): the right answer is a refusal"
    )
    out.append("")
    out.append("| Tool | Refused? | Message |")
    out.append("|---|---|---|")
    for tool, r in res["ragged"].items():
        msg = (r["message"] or "").replace("|", "/")[:140]
        out.append(
            f"| {tool} | {'yes' if r['refused'] else '**no, returned a tree**'} | {msg} |"
        )
    out.append("")
    out.append("### 3. Model selection against the generating model (AIC)")
    out.append("")
    out.append(
        "| Data | Tool | Best model | Right? | ΔAIC of the generating model (best rate variant) | Models scored | Seconds |"
    )
    out.append("|---|---|---|---|---|---|---|")
    for task, arms in res["models"].items():
        for arm, r in arms.items():
            sc = r["score"]
            if "error" in sc:
                out.append(f"| {task} | {arm} | error: {sc['error']} | | | | |")
                continue
            out.append(
                f"| {task} | {arm} | {r['best']} | {'yes' if sc['right'] else 'no'} "
                f"| {_na(sc['generating_delta'])} | {r['n_models']} | {fmt_s(r['seconds'])} |"
            )
    out.append("")
    out.append(
        "Rule: `hky10_3000` (simulated HKY+F) is right if the best model has unequal base "
        "frequencies and separates transitions from transversions; `sim7_300` (simulated JC) "
        "is right if JC is within 2 AIC units of the best."
    )
    out.append("")
    out.append("### 4. Tree comparison against a hand-counted RF distance")
    out.append("")
    out.append(
        "Each pair is run as written and again with both trees written unrooted "
        "(a three-way root, the form IQ-TREE writes). IQ-TREE reads a two-way root "
        "as a rooted tree and then counts rooted clusters; where both strings have "
        "a two-way root that count is labelled, not called wrong."
    )
    out.append("")
    out.append(
        "| Pair | Trees | Known answer | phylokit-mcp | IQ-TREE 3 -rf | RAxML-NG --rfdist |"
    )
    out.append("|---|---|---|---|---|---|")
    for task, r in res["compare"].items():
        exp, shared = r["expected_rf"], r.get("expected_shared_rf")
        for form, row in r["forms"].items():
            known = (
                f"RF {exp}"
                if exp is not None
                else f"refuse, or RF {shared} on the shared taxa with a warning"
            )
            if row.get("expected_rooted_rf") is not None:
                known += f" (rooted count: {row['expected_rooted_rf']})"
            degrees = "/".join(str(d) for d in row["root_degrees"])
            cells = [compare_cell(row[arm], r, row) for arm in COMPARE_ARMS]
            out.append(
                f"| {task} | {form} (root degree {degrees}) | {known} | "
                + " | ".join(cells)
                + " |"
            )
    out.append("")
    out.append(
        "### 5. Multiple alignment against the true alignment (8 sequences, 77 gap columns)"
    )
    out.append("")
    al = res["alignment"]
    pk = al["phylokit-mcp"]
    bp = al["biopython-mcp"]
    out.append(
        "| Tool | Sum-of-pairs recall | Sum-of-pairs precision | Columns exactly right | Seconds |"
    )
    out.append("|---|---|---|---|---|")
    if "error" in pk:
        out.append(f"| phylokit-mcp (MAFFT) | error: {pk['error']} | | | |")
    else:
        out.append(
            f"| phylokit-mcp (MAFFT) | {pk['sp_recall']:.3f} | {pk['sp_precision']:.3f} | "
            f"{pk['tc']:.3f} | {pk['seconds']:.2f} |"
        )
    out.append(
        f"| biopython-mcp | no alignment returned (reported success: "
        f'{"yes" if bp["reported_success"] else "no"}; message: "{bp["message"]}") | | | '
        f"{bp['seconds']:.2f} |"
    )
    hits = res["map_positions"]["phylokit-mcp"]
    out.append("")
    out.append(
        f"Residue-to-residue homology (`map_positions`, unaligned input, 6 questions at columns "
        f"with no gap within 8 columns): phylokit-mcp {sum(h['right'] for h in hits)} of "
        f"{len(hits)} right. No other tool here offers it."
    )
    out.append("")
    out.append("### 6. Server start-up and documented features not exercised here")
    out.append("")
    st = res["startup_s"]
    out.append(
        f"MCP start-up to initialized: phylokit-mcp {st['phylokit-mcp']:.2f} s (through "
        f"`uv run`), biopython-mcp {st['biopython-mcp']:.2f} s."
    )
    out.append("")
    out.append("| Tool | Feature | Flag present in its help? |")
    out.append("|---|---|---|")
    for tool, flags in res["help_flags"].items():
        for feat, ok in flags.items():
            out.append(f"| {tool} | {feat} | {'yes' if ok else 'no'} |")
    return "\n".join(out) + "\n"


def _na(x: Any) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.2f}"
    return str(x)


def write_doc(table: str) -> None:
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    text = DOC.read_text()
    if start not in text or end not in text:
        raise SystemExit(f"{DOC} has no {start} / {end} markers")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    DOC.write_text(f"{head}{start}\n\n{table}\n{end}{tail}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--slow-cutoff", type=float, default=60.0)
    ap.add_argument("--quick", action="store_true", help="skip the 30-taxon task")
    ap.add_argument("--no-doc", action="store_true", help="do not rewrite README.md")
    ap.add_argument(
        "--only-compare",
        action="store_true",
        help="re-run only the tree-comparison section into the existing results.json",
    )
    args = ap.parse_args()
    res = asyncio.run(compare_only(args) if args.only_compare else run(args))
    RESULTS.write_text(json.dumps(res, indent=1, default=str) + "\n")
    table = report(res)
    print(table)
    if not args.no_doc and not args.quick:
        write_doc(table)


if __name__ == "__main__":
    main()
