"""Tool arguments that cost the server more than the caller's own call.

Two findings of the 2026-12-14 security review of the tools' inputs:

- A NaN in a model's fixed rates or state frequencies (`GTR{nan,...}`,
  `GTR+F{nan,...}`; `+R2{nan,...}` when simulating) passed piqtree's model
  parser, which reads each value with Python's `float`, and IQ-TREE then
  aborted the whole server process. Every later call, from any client, failed.
- `compare_trees` had no size cap. Its splits, and the reply listing those
  that differ, grow with the square of the shared taxa.

The NaN test drives the real server process over stdio, because the failure
is the process ending: in-process, the same call kills the test runner too.
On the unfixed code it fails with the server's exit status, -6 (SIGABRT).
Each refusal sits beside a call that must still succeed.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from typing import Any

import anyio
from mcp.client.client import Client

from phylokit_mcp import server
from phylokit_mcp.server import capabilities, compare_trees

from .conftest import TRUE_NEWICK

# Written out, not imported: a test that read the constant would agree with
# any value it took.
MAX_SHARED_TAXA = 1000


def _over_stdio(calls: list[tuple[str, dict[str, Any]]]) -> list[dict]:
    """Each tool call's JSON-RPC response from one real server process, in
    order. If the process ends before answering, the failure says how."""
    with tempfile.TemporaryFile(mode="w+") as err:
        proc = subprocess.Popen(
            [sys.executable, "-m", "phylokit_mcp.server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            bufsize=1,
        )

        def rpc(msg: dict) -> dict | None:
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()
            if "id" not in msg:
                return None
            while line := proc.stdout.readline():
                resp = json.loads(line)
                if resp.get("id") == msg["id"]:
                    return resp
            code = proc.wait(timeout=30)
            err.seek(0)
            called = msg["params"].get("name"), msg["params"].get("arguments", {})
            raise AssertionError(
                f"the server process ended with status {code} while answering "
                f"{called[0]} with model={called[1].get('model')!r}; stderr "
                f"tail: {err.read()[-500:]!r}"
            )

        try:
            rpc({
                "jsonrpc": "2.0", "id": 0, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "test", "version": "0"}},
            })  # fmt: skip
            rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
            return [
                rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": i,
                        "method": "tools/call",
                        "params": {"name": name, "arguments": args},
                    }
                )
                for i, (name, args) in enumerate(calls, start=1)
            ]
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _refusal(model: str, item: str) -> str:
    return (
        f"Model {model!r} has a parameter {item!r} that is not a finite "
        "number. Fixed rates, frequencies and shape parameters must be finite, "
        "e.g. 'GTR+G{0.5}'."
    )


def test_a_non_finite_model_parameter_is_refused_and_the_server_lives_on(
    fasta_easy,
):
    """Each NaN case aborted the server before this fix; each is now a refusal
    naming the value, and the same model with a finite value in its place then
    runs on the same process. `inf` reached IQ-TREE too and failed there as a
    masked crash; `+G{nan}` ran and returned a result fitted under a NaN shape."""
    infer = {"fasta": fasta_easy, "replicates": 20, "seed": 1}
    simulate = {"newick": TRUE_NEWICK, "length": 100, "seed": 42}
    refused = [
        ("infer_tree", "GTR{nan,1,1,1,1}", "nan"),
        ("infer_tree", "GTR+F{nan,0.2,0.3,0.4}", "nan"),
        ("simulate_alignment", "GTR+R2{nan,0.5,1,1}", "nan"),
        ("simulate_alignment", "GTR{nan,1,1,1,1}", "nan"),
        ("infer_tree", "GTR+G{nan}", "nan"),
        ("infer_tree", "HKY{1e999}", "inf"),
    ]
    accepted = [
        ("infer_tree", "GTR{1,1,1,1,1}"),
        ("infer_tree", "GTR+F{0.1,0.2,0.3,0.4}"),
        ("simulate_alignment", "GTR+R2{0.5,0.5,1,1}"),
        ("simulate_alignment", "GTR{1,1,1,1,1}"),
    ]
    calls = [
        (tool, {**(infer if tool == "infer_tree" else simulate), "model": model})
        for tool, model, *_ in refused + accepted
    ]
    responses = _over_stdio(calls)

    for (tool, model, item), resp in zip(refused, responses):
        assert resp["result"]["isError"] is True, (tool, model, resp)
        assert resp["result"]["content"][0]["text"] == (
            f"Error executing tool {tool}: {_refusal(model, item)}"
        )
    for (tool, model), resp in zip(accepted, responses[len(refused) :]):
        assert resp["result"].get("isError") is not True, (tool, model, resp)
        assert resp["result"]["structuredContent"]["model"] == model


def _caterpillar(names: list[str]) -> str:
    tree = names[0]
    for name in names[1:]:
        tree = f"({tree},{name})"
    return tree + ";"


def _call(tool: str, args: dict[str, Any]):
    async def go():
        async with Client(server.build_server()) as c:
            return await c.call_tool(tool, args)

    return anyio.run(go)


def test_compare_trees_caps_the_shared_taxa_and_still_prunes_a_large_tree():
    """One taxon past the cap is refused through MCP, by name, before any
    split is built; at the cap the comparison runs, every split counted; and a
    tree far larger than the cap, pruned to a small shared set, still compares,
    because pruning is linear and the quadratic work is on the shared set."""
    rng = random.Random(1)

    over = [f"t{i}" for i in range(MAX_SHARED_TAXA + 1)]
    shuffled = rng.sample(over, len(over))
    r = _call(
        "compare_trees",
        {"newick_a": _caterpillar(over), "newick_b": _caterpillar(shuffled)},
    )
    assert r.is_error, "compare_trees accepted one taxon past the cap"
    assert r.content[0].text == (
        f"Error executing tool compare_trees: The trees share "
        f"{MAX_SHARED_TAXA + 1} taxa; compare_trees caps at {MAX_SHARED_TAXA}, "
        "because the clades it builds and lists grow with the square of that "
        "number. Prune both trees to the taxa that matter first."
    )

    edge = over[:MAX_SHARED_TAXA]
    same = compare_trees(_caterpillar(edge), _caterpillar(edge))
    assert same["shared_taxa"] == MAX_SHARED_TAXA
    # A caterpillar on n taxa has n - 3 non-trivial splits.
    assert same["n_shared_clades"] == MAX_SHARED_TAXA - 3
    assert same["robinson_foulds"] == 0

    big = [f"t{i}" for i in range(20 * MAX_SHARED_TAXA)]
    small = big[:200]
    pruned = compare_trees(_caterpillar(big), _caterpillar(small[::-1]))
    assert pruned["shared_taxa"] == 200
    assert pruned["robinson_foulds"] == 0
    assert pruned["warnings"][0]["code"] == "taxon_sets_differ"
    # A caller sizes its input by the reported limit.
    assert capabilities()["limits"]["max_compare_shared_taxa"] == MAX_SHARED_TAXA
