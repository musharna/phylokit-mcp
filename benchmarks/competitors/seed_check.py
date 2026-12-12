"""Follow-up to the sim7_60_x10 table: is a false clade at 0.70 a seed draw?

On seeds 103 and 108 phylokit-mcp's nonparametric bootstrap put 0.70 and 0.71
on a clade that is not in the true tree, and the IQ-TREE 3 CLI's ``-b 100``
put 0.59 and 0.67 on the same clades. This re-runs both with bootstrap seeds
1-5 and prints the highest support on a false clade for each run.

    bash benchmarks/competitors/setup.sh
    benchmarks/competitors/.bench/venv/bin/python benchmarks/competitors/seed_check.py

phylokit-mcp is driven over MCP exactly as in bench.py.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import statistics
import tempfile
from pathlib import Path

import bench
from mcp import StdioServerParameters

FILES = ("sim7_60_s103.fasta", "sim7_60_s108.fasta")
SEEDS = range(1, 6)


def max_false(newick: str, taxa: list[str], truth: dict, scale: float) -> float | None:
    got = bench.splits(newick, taxa, scale)
    vals = [v for s, v in got.items() if s not in truth and v is not None]
    return max(vals) if vals else None


async def main() -> None:
    spec = json.loads((bench.INPUTS / "truth.json").read_text())["replicates"][
        "sim7_60_x10"
    ]
    env = dict(
        os.environ,
        PATH=os.pathsep.join([str(bench.CONDA_BIN), os.environ.get("PATH", "")]),
    )
    params = StdioServerParameters(
        command="uv",
        args=["run", "--frozen", "--project", str(bench.ROOT), "phylokit-mcp"],
        env=env,
        cwd=str(bench.ROOT),
    )
    out: dict[str, dict[str, list]] = {}
    async with contextlib.AsyncExitStack() as stack:
        pk = bench.Mcp(stack, params)
        await pk.start()
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="seeds_")))
        for fname in FILES:
            fasta = bench.INPUTS / fname
            taxa = bench.taxa_of_fasta(fasta.read_text())
            truth = bench.splits(spec["true_newick"], taxa)
            row: dict[str, list] = {"phylokit-mcp": [], "IQ-TREE 3 -b": []}
            for seed in SEEDS:
                _, res, err = await pk.call(
                    "infer_tree",
                    {
                        "fasta_path": str(fasta),
                        "model": bench.MODEL,
                        "replicates": 100,
                        "seed": seed,
                    },
                )
                if err:
                    raise SystemExit(f"phylokit-mcp failed on {fname}: {res}")
                row["phylokit-mcp"].append(
                    max_false(res["newick_with_support"], taxa, truth, 1.0)
                )
                d = work / f"{fname}_{seed}"
                d.mkdir()
                _, p = bench.run_cli(
                    [
                        bench.binpath("iqtree3"),
                        "-s",
                        str(fasta),
                        "-m",
                        bench.MODEL,
                        "-b",
                        "100",
                    ]
                    + ["-T", "1", "--seed", str(seed), "--prefix", "run", "-quiet"],
                    d,
                )
                if p.returncode:
                    raise SystemExit(f"iqtree3 failed on {fname}: {p.stderr}")
                row["IQ-TREE 3 -b"].append(
                    max_false((d / "run.treefile").read_text(), taxa, truth, 100.0)
                )
            out[fname] = row
    for fname, row in out.items():
        for tool, vals in row.items():
            print(
                f"{fname}  {tool:14s} seeds 1-5: {vals}  "
                f"mean {statistics.mean(vals):.3f}  sd {statistics.stdev(vals):.3f}"
            )


if __name__ == "__main__":
    asyncio.run(main())
