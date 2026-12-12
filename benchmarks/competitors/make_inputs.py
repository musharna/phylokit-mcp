"""Write the frozen inputs and known answers for the competitor benchmark.

Run once, from the repository root, in the project environment (it uses the
server's own AliSim wrapper, the same call that makes the test fixtures):

    uv run --frozen python benchmarks/competitors/make_inputs.py

The outputs are committed under ``inputs/``; ``bench.py`` checks each file
against the sha256 recorded in ``inputs/truth.json`` before it runs anything,
so a regenerated input cannot silently change the table. Re-running this
script gave byte-identical files on the machine that made them (2026-12-12);
the committed files are the inputs, this script is the record of how they
were made.

Known answers:

- simulated alignments: the tree they were simulated on;
- the indel set: the alignment it was evolved as (deletions placed on
  branches, so a gap is shared by every descendant), and residue-to-residue
  homology read off that alignment;
- tree comparisons: RF distances counted by hand in the comments below;
- the primate set is fetched by ``bench.py`` (it is not ours to commit); its
  reference clades are listed in ``truth.json`` with the reason for each.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / "inputs"
sys.path.insert(0, str(ROOT))

from phylokit_mcp.server import simulate_alignment
from tests.conftest import TRUE_NEWICK

BASES = "ACGT"


def random_tree(n: int, seed: int, tip_mean: float, internal_mean: float) -> str:
    """A random rooted binary tree (random joins), names t01..tNN, with
    exponential branch lengths floored at 0.002 so no edge is zero."""
    rng = random.Random(seed)
    nodes = [f"t{i:02d}" for i in range(1, n + 1)]
    lengths = {nm: max(0.002, rng.expovariate(1 / tip_mean)) for nm in nodes}
    while len(nodes) > 2:
        a, b = rng.sample(nodes, 2)
        nodes.remove(a)
        nodes.remove(b)
        joined = f"({a}:{lengths[a]:.4f},{b}:{lengths[b]:.4f})"
        lengths[joined] = max(0.002, rng.expovariate(1 / internal_mean))
        nodes.append(joined)
    a, b = nodes
    return f"({a}:{lengths[a]:.4f},{b}:{lengths[b]:.4f});"


def parse_rooted(newick: str) -> tuple:
    """Minimal parser for the trees random_tree writes: (name|children, length)."""
    pos = 0

    def node() -> tuple:
        nonlocal pos
        if newick[pos] == "(":
            pos += 1
            kids = [node()]
            while newick[pos] == ",":
                pos += 1
                kids.append(node())
            assert newick[pos] == ")"
            pos += 1
            label = kids
        else:
            start = pos
            while newick[pos] not in ":,);":
                pos += 1
            label = newick[start:pos]
        length = 0.0
        if newick[pos] == ":":
            pos += 1
            start = pos
            while newick[pos] not in ",);":
                pos += 1
            length = float(newick[start:pos])
        return (label, length)

    return node()


def evolve_with_deletions(
    newick: str, root_len: int, seed: int, del_rate: float
) -> dict[str, list[tuple[int, str]]]:
    """JC69 substitutions plus deletions, down a rooted tree.

    Each tip is a list of (root_index, base). A deletion removes a run of 1-6
    surviving positions on one branch, so every descendant shares the gap and
    the true alignment is the union of surviving root indices. Written here,
    not with AliSim, so that the alignment task's truth shares no code with the
    aligner under test or with the server.
    """
    rng = random.Random(seed)
    root = [(i, rng.choice(BASES)) for i in range(root_len)]
    tips: dict[str, list[tuple[int, str]]] = {}

    def down(node: tuple, seq: list[tuple[int, str]]) -> None:
        label, t = node
        p_change = 0.75 * (1 - math.exp(-4 * t / 3))
        seq = [
            (
                i,
                rng.choice([x for x in BASES if x != b])
                if rng.random() < p_change
                else b,
            )
            for i, b in seq
        ]
        n_events = _poisson(rng, del_rate * t * len(seq))
        for _ in range(n_events):
            if len(seq) < 20:
                break
            run = rng.randint(1, 6)
            start = rng.randrange(0, len(seq) - run)
            del seq[start : start + run]
        if isinstance(label, list):
            for kid in label:
                down(kid, seq)
        else:
            tips[label] = seq

    down(parse_rooted(newick), root)
    return tips


def _poisson(rng: random.Random, lam: float) -> int:
    threshold, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= threshold:
            return k
        k += 1


def true_alignment(tips: dict[str, list[tuple[int, str]]]) -> dict[str, str]:
    cols = sorted({i for seq in tips.values() for i, _ in seq})
    out = {}
    for name, seq in tips.items():
        have = dict(seq)
        out[name] = "".join(have.get(c, "-") for c in cols)
    return out


def homology_queries(aln: dict[str, str], n: int, seed: int, margin: int = 8):
    """Residue -> residue questions whose answer the alignment fixes.

    Only columns with no gap in ANY row within ``margin`` columns either side
    are asked about: next to a gap the true alignment can be non-identifiable
    (a deleted A in AAA could be any of the three), and a question with two
    right answers is not a question.
    """
    rng = random.Random(seed)
    names = sorted(aln)
    width = len(aln[names[0]])
    clean = [
        c
        for c in range(margin, width - margin)
        if all("-" not in aln[nm][c - margin : c + margin + 1] for nm in names)
    ]
    queries = []
    for c in sorted(rng.sample(clean, n)):
        src, dst = rng.sample(names, 2)
        queries.append(
            {
                "sequence": src,
                "position": len(aln[src][: c + 1].replace("-", "")),
                "target": dst,
                "expected_position": len(aln[dst][: c + 1].replace("-", "")),
                "column": c + 1,
            }
        )
    return queries


def write(name: str, text: str) -> str:
    (OUT / name).write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def fasta(seqs: dict[str, str]) -> str:
    return "".join(f">{k}\n{v}\n" for k, v in seqs.items())


def main() -> None:
    OUT.mkdir(exist_ok=True)
    perf = json.loads((ROOT / "benchmarks" / "perf" / "fixtures.json").read_text())
    truth: dict = {"files": {}, "trees": {}, "models": {}, "compare": {}}

    # 1. The test-suite fixtures (tests/conftest.py), same call, same seed.
    for sites in (300, 60):
        sim = simulate_alignment(newick=TRUE_NEWICK, model="JC", length=sites, seed=42)
        fname = f"sim7_{sites}.fasta"
        truth["files"][fname] = write(fname, sim["fasta"])
        truth["trees"][f"sim7_{sites}"] = {
            "file": fname,
            "true_newick": TRUE_NEWICK,
            "source": f"tests/conftest.py fixture: JC, {sites} sites, seed 42",
        }

    # 1b. The hard regime is one draw at seed 42; ten more seeds say whether a
    # difference between tools on it is a property of the tool or of the draw.
    files = []
    for seed in range(101, 111):
        sim = simulate_alignment(newick=TRUE_NEWICK, model="JC", length=60, seed=seed)
        fname = f"sim7_60_s{seed}.fasta"
        truth["files"][fname] = write(fname, sim["fasta"])
        files.append(fname)
    truth["replicates"] = {
        "sim7_60_x10": {
            "files": files,
            "true_newick": TRUE_NEWICK,
            "source": "TRUE_NEWICK, JC, 60 sites, seeds 101-110",
        }
    }

    # 2. A larger tree with short internal edges, so some clades are hard.
    t30 = random_tree(30, seed=20261212, tip_mean=0.08, internal_mean=0.03)
    gtr = "GTR{1.0,4.0,1.0,1.0,4.0,1.0}+F{0.3,0.2,0.2,0.3}+G4{0.5}"
    sim = simulate_alignment(newick=t30, model=gtr, length=1000, seed=7)
    truth["files"]["sim30_1000.fasta"] = write("sim30_1000.fasta", sim["fasta"])
    truth["trees"]["sim30_1000"] = {
        "file": "sim30_1000.fasta",
        "true_newick": t30,
        "source": f"random 30-taxon tree, AliSim {gtr}, 1000 sites, seed 7",
    }

    # 3. Model selection with a known generating model.
    t10 = random_tree(10, seed=31, tip_mean=0.1, internal_mean=0.05)
    hky = "HKY{8.0}+F{0.4,0.1,0.1,0.4}"
    sim = simulate_alignment(newick=t10, model=hky, length=3000, seed=11)
    truth["files"]["hky10_3000.fasta"] = write("hky10_3000.fasta", sim["fasta"])
    truth["models"]["hky10_3000"] = {
        "file": "hky10_3000.fasta",
        "generating_model": "HKY+F",
        "source": f"random 10-taxon tree, AliSim {hky}, 3000 sites, seed 11",
    }
    truth["models"]["sim7_300"] = {
        "file": "sim7_300.fasta",
        "generating_model": "JC",
        "source": "tests/conftest.py fixture, simulated under JC",
    }

    # 4. Alignment and homology with a known true alignment.
    t8 = random_tree(8, seed=5, tip_mean=0.12, internal_mean=0.06)
    tips = evolve_with_deletions(t8, root_len=320, seed=9, del_rate=0.04)
    aln = true_alignment(tips)
    unaligned = {k: v.replace("-", "") for k, v in aln.items()}
    truth["files"]["indel8_unaligned.fasta"] = write(
        "indel8_unaligned.fasta", fasta(unaligned)
    )
    truth["files"]["indel8_true_alignment.fasta"] = write(
        "indel8_true_alignment.fasta", fasta(aln)
    )
    truth["alignment"] = {
        "unaligned": "indel8_unaligned.fasta",
        "true_alignment": "indel8_true_alignment.fasta",
        "tree": t8,
        "n_gap_columns": sum(1 for c in zip(*aln.values()) if "-" in c),
        "queries": homology_queries(aln, n=6, seed=3),
        "source": "JC69 + branch-placed deletions, own evolver in this file",
    }

    # 5. Ragged input: unequal lengths and no gaps. The right answer is a refusal.
    seqs = {}
    for block in (OUT / "sim7_60.fasta").read_text().split(">")[1:]:
        name, seq = block.split("\n", 1)
        seqs[name] = seq.replace("\n", "")
    seqs["C"] = seqs["C"][:-5]
    truth["files"]["ragged7.fasta"] = write("ragged7.fasta", fasta(seqs))
    truth["ragged"] = {"file": "ragged7.fasta", "expected": "refuse"}

    # 6. Tree comparisons, RF counted by hand on unrooted splits.
    #
    # Every pair is run twice: as written, and with both trees written
    # unrooted (a three-way root, the form IQ-TREE writes and expects). IQ-TREE
    # reads a two-way root as a rooted tree (tree/mtree.cpp readTree, "assuming
    # rooted tree if root node has two children") and then counts rooted
    # clusters, so a pair written rooted has a second, rooted answer:
    # ``expected_rooted_rf``, counted by hand below, for pairs where BOTH
    # strings have a two-way root.
    #
    # perf newick_a ((a,b),(c,(d,(e,(f,(g,h)))))) has splits ab, cdefgh(=ab),
    # defgh, efgh, fgh, gh -> {ab, defgh, efgh, fgh, gh}; newick_b swaps a/b's
    # partner for c: {ac, defgh, efgh, fgh, gh}. Symmetric difference {ab, ac}.
    # Rooted clusters: a = {ab, cdefgh, defgh, efgh, fgh, gh}, b = {ac, bdefgh,
    # defgh, efgh, fgh, gh}; symmetric difference {ab, cdefgh, ac, bdefgh} = 4.
    truth["compare"]["perf_a_vs_b"] = {
        "a": perf["newick_a"],
        "b": perf["newick_b"],
        "a_unrooted": "(a,b,(c,(d,(e,(f,(g,h))))));",
        "b_unrooted": "(a,c,(b,(d,(e,(f,(h,g))))));",
        "expected_rf": 2,
        "expected_rooted_rf": 4,
    }
    # Same unrooted topology as TRUE_NEWICK, rooted elsewhere, children
    # rotated, different lengths: splits AB, CD, EF, ABCD(=EFG) in both.
    # As written, a is unrooted and b has a two-way root: no rooted answer.
    truth["compare"]["rerooted_same"] = {
        "a": TRUE_NEWICK,
        "b": "(A:0.3,(B:0.1,((D:0.2,C:0.01):0.4,((F:0.1,E:0.1):0.2,G:0.5):0.1):0.3):0.1);",
        "a_unrooted": TRUE_NEWICK,
        "b_unrooted": "(A:0.4,B:0.1,((D:0.2,C:0.01):0.4,((F:0.1,E:0.1):0.2,G:0.5):0.1):0.3);",
        "expected_rf": 0,
    }
    # Taxon sets differ (h -> z in newick_b). There is no RF on the full set,
    # so a right answer is a refusal, or the RF on the 7 shared taxa WITH a
    # warning that the sets differ. Pruned to a..g: a = {ab, defg, efg, fg},
    # b = {ac, defg, efg, fg}, so the shared-taxa RF is 2. A tool that matches
    # taxa by sorted position also gets 2 here (z takes h's slot, both sort
    # last), so this pair cannot separate the two; the next one can.
    truth["compare"]["different_taxa"] = {
        "a": perf["newick_a"],
        "b": perf["newick_b"].replace("h", "z"),
        "a_unrooted": "(a,b,(c,(d,(e,(f,(g,h))))));",
        "b_unrooted": "(a,c,(b,(d,(e,(f,(z,g))))));",
        "expected_rf": None,
        "expected_shared_rf": 2,
    }
    # Taxon sets differ (a -> z in newick_b): z sorts LAST, so matching taxa by
    # sorted position shifts every taxon by one. Pruned to b..h, a becomes
    # (b,(c,(d,(e,(f,(g,h)))))) and b becomes (c,(b,(d,(e,(f,(h,g)))))): both
    # have the non-trivial splits {defgh, efgh, fgh, gh} (bc|defgh is one of
    # them), so the shared-taxa RF is 0.
    truth["compare"]["different_taxa_shifted"] = {
        "a": perf["newick_a"],
        "b": perf["newick_b"].replace("a", "z"),
        "a_unrooted": "(a,b,(c,(d,(e,(f,(g,h))))));",
        "b_unrooted": "(z,c,(b,(d,(e,(f,(h,g))))));",
        "expected_rf": None,
        "expected_shared_rf": 0,
    }

    # 7. Public data, fetched at run time; reference clades from the literature.
    truth["primates"] = {
        "sdist": "https://files.pythonhosted.org/packages/f6/a0/cf657d076ec56a5f9e5c29a560c1f97b8eb6ae6608dc8bc95b4e2437f129/biopython-1.88.tar.gz",
        "sdist_sha256": "9aaa31c0bda4d059f7b2ee00bfdb5cbb73ade3057aa4b737a7cc0187091d071a",
        "member": "biopython-1.88/Tests/ExtendedPhylip/primates.phyx",
        "source": "Hayasaka, Gojobori & Horai 1988, 12 primates x 898 bp mtDNA",
        "reference_clades": {
            "Homo+Pan": ["Homo_sapiens", "Pan"],
            "Homininae": ["Homo_sapiens", "Pan", "Gorilla"],
            "Hominidae": ["Homo_sapiens", "Pan", "Gorilla", "Pongo"],
            "Hominoidea": ["Homo_sapiens", "Pan", "Gorilla", "Pongo", "Hylobates"],
            "Macaca": [
                "Macaca_fuscus",
                "Macaca_mulatta",
                "Macaca_fascicularis",
                "Macaca_sylvanus",
            ],
            "Macaca minus sylvanus": [
                "Macaca_fuscus",
                "Macaca_mulatta",
                "Macaca_fascicularis",
            ],
            "Catarrhini": [
                "Homo_sapiens",
                "Pan",
                "Gorilla",
                "Pongo",
                "Hylobates",
                "Macaca_fuscus",
                "Macaca_mulatta",
                "Macaca_fascicularis",
                "Macaca_sylvanus",
            ],
            # Unrooted, with only Tarsius and Lemur outside it, this split holds
            # wherever the root sits outside the anthropoids.
            "Anthropoidea": [
                "Homo_sapiens",
                "Pan",
                "Gorilla",
                "Pongo",
                "Hylobates",
                "Macaca_fuscus",
                "Macaca_mulatta",
                "Macaca_fascicularis",
                "Macaca_sylvanus",
                "Saimiri_sciureus",
            ],
        },
        "note": (
            "Reference clades are the accepted primate classification, not the "
            "tree these 898 sites were generated on: a tool can miss one "
            "because the data do not hold it."
        ),
    }

    (OUT / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")
    print(json.dumps(truth["files"], indent=1))


if __name__ == "__main__":
    main()
