# Head-to-head: phylokit-mcp against the tools that do the same jobs

Run on 2026-12-12. One command reproduces every number below and rewrites the
tables between the markers:

```bash
bash benchmarks/competitors/run.sh          # 34 min on a 4-CPU VM, 1 thread per tool
```

`setup.sh` (called by `run.sh`) installs everything under
`benchmarks/competitors/.bench/` (gitignored): a Python 3.12 venv from
[`requirements.txt`](requirements.txt), and IQ-TREE 3, RAxML-NG, FastTree and
MAFFT from bioconda through a sha256-pinned micromamba. Nothing is installed
system-wide and `uv.lock` is not touched. Raw results, every tree included,
go to `results.json`.

## Summary

Tool against tool, task by task, from the tables under [Results](#results):

- **Trees: phylokit-mcp gives the same trees as IQ-TREE 3 run directly.** On
  every simulated set and on the primate data, both of its support methods
  matched the IQ-TREE 3 command line's tree (same RF), with the same number
  of supported true clades within one, at about the same time. RAxML-NG
  matched them on topology except on two of the ten 60-site seeds: one where
  its tree was 2 RF closer to the truth (4 against 6), and one where it was 2
  RF further (2 against 0).
- **No ML tool beat the others on topology; the cheap ones did worse where
  it was hard.** On the 30-taxon set the three ML programs all missed the
  same 2 of 27 clades (RF 4). FastTree missed 6 (RF 12) and put 0.95 SH-like
  support on one wrong clade. biopython-mcp's NJ missed 9 (RF 18) and
  reports no support.
- **A competitor won on one alignment, not overall.** On the headline 60-site
  alignment (`sim7_60`) biopython-mcp's NJ recovered the true tree and every
  ML tool, phylokit-mcp included, did not (RF 2). Over ten more seeds of the
  same setting, NJ and the ML tools recovered it equally often (7 of 10;
  RAxML-NG 6).
- **Support: wrong clades were mostly flagged, by every tool that reports
  support.** On the headline alignment the false clade got 0.24 to 0.43
  everywhere. Over the ten seeds, phylokit-mcp's nonparametric bootstrap
  put 0.70 and 0.71 on two wrong clades, just over its own 0.70 line, as did
  RAxML-NG (0.72, 0.89). IQ-TREE's `-b`, UFBoot2 in both wrappers and FastTree
  put none over their lines. A five-seed re-run (`seed_check.py`) shows
  phylokit-mcp's values on those two clades spread as bootstrap sampling
  predicts (sd 0.05, means 0.64 and 0.71). IQ-TREE's spread far less (sd
  0.01) and sat about 0.04 lower (0.59, 0.68). We have not explained that
  difference.
- **Speed: RAxML-NG's bootstrap is 7 to 10 times faster.** With 100
  nonparametric replicates, phylokit-mcp took 571 s on the 30-taxon set and
  108 s on the primates; IQ-TREE's `-b` 539 s and 99 s; RAxML-NG 58 s and
  15 s, including its 20 starting-tree searches. UFBoot2 took 8.5 s
  (phylokit-mcp) and 8.2 s (IQ-TREE). FastTree took under a second
  throughout.
- **Tree comparison: phylokit-mcp and RAxML-NG were right on all 8 rows.
  IQ-TREE 3.1.4's `-rf` was right on both same-taxa pairs written unrooted,
  gave a rooted count on the pair written rooted, and was wrong on the
  mixed-rooting row and on all 4 different-taxa rows.** Each pair was run as
  written and again with both trees written unrooted, the form IQ-TREE
  writes. Details for IQ-TREE:
  - With the trees unrooted it gave the hand-counted RF (2 and 0).
  - Written with a two-way root, it gave 4 where the unrooted RF is 2. Its
    source reads a two-way root as a rooted tree, and 4 is the
    rooted-cluster count, so that row is labelled, not called wrong.
  - It gave 24 when one string was rooted and the other not, a mix its
    source explicitly accepts. 24 is not an RF distance under either
    convention: 7 taxa allow at most 8 unrooted and 10 rooted.
  - Given different taxon sets it neither refused nor warned. It matches
    taxa by sorted position, so on a pair whose shared-taxa RF is 0 it
    returned 10 (unrooted) and 12 (as written).

  RAxML-NG refused every different-taxa pair. phylokit-mcp computed the
  shared-taxa RF and warned that the sets differ. See
  [IQ-TREE `-rf`: what its docs and source say](#iq-tree--rf-what-its-docs-and-source-say).
- **Model selection: same answer as IQ-TREE's ModelFinder** on both sets
  (phylokit-mcp scores a smaller candidate list: 136 and 104 models against
  200 and 232). Neither RAxML-NG, FastTree nor biopython-mcp selects
  models.
- **Alignment: biopython-mcp's `multiple_sequence_alignment` does not
  align.** It returns `success: true` and the message "Multiple sequence
  alignment would be performed here". phylokit-mcp's MAFFT recovered 96.8%
  of the true aligned residue pairs and 80% of columns exactly. Its
  residue-to-column mapping got 6 of 6; no other tool here offers that.
- **Every tool refused the ragged alignment.**
- **What the others can do that phylokit-mcp cannot** (flag present in the
  tool's own help; not exercised here): partitioned models, multithreading,
  SH-aLRT, ancestral states and dating (IQ-TREE); partitions,
  multithreading, ancestral states and transfer bootstrap (RAxML-NG).
  phylokit-mcp runs one thread by design.

## What was compared

phylokit-mcp builds maximum-likelihood trees with per-clade bootstrap support,
ranks substitution models, compares trees by RF distance, aligns with MAFFT
and maps residues to alignment columns, over MCP. The closest current
alternatives, found by searching PyPI, GitHub and the web on 2026-12-12:

| Tool | Kind | Why it is here | Run? |
|---|---|---|---|
| [biopython-mcp](https://pypi.org/project/biopython-mcp/) 0.1.8 | MCP server (PyPI) | The only other installable MCP server found that builds trees from an alignment (NJ/UPGMA) and offers multiple alignment | yes |
| IQ-TREE 3.1.4 command line | CLI (bioconda) | The engine phylokit-mcp wraps, used directly: what an agent with a shell would run instead | yes |
| RAxML-NG 2.0.4 | CLI (bioconda) | The other widely used ML tree builder with nonparametric bootstrap and RF distances | yes |
| FastTree 2.2.0 | CLI (bioconda) | The common fast approximate-ML alternative, with SH-like local support | yes |
| Jean by Melad Labs | hosted MCP server, 279-326 tools, lists phylogenetics | Broad bio MCP server that names phylogenetics among its tools | **no**: see below |

**Not run, and why** (no result is claimed for these):

- **Jean by Melad Labs**: hosted only. There is no PyPI or npm package. Its
  directory page (mcpservers.org) does not resolve from this environment's
  network allowlist, and its GitHub repository is outside the repositories
  this session may read, so its endpoint and its tree methods could not be
  established. Untested, not "worse".
- **FigTreeKit-MCP, PhyloRender, iTOL-MCP, Biloba**: MCP servers for
  drawing and styling trees that already exist. They do not infer trees, so
  there is no shared task.
- **GTDB-MCP, PhyloPic-MCP, phylohist**: database and lookup servers, not
  inference.
- **ModelTest-NG** (RAxML-NG's model selection): a separate program, not
  installed. RAxML-NG therefore has no model-selection row.

phylokit-mcp and biopython-mcp are driven over real stdio JSON-RPC with the
MCP client, one session each. Their times are `tools/call` round trips with
the server already running; start-up is in section 6. The command-line tools
are timed per process, start-up included. Every tool runs single-threaded
(`-T 1`, `--threads 1`, `OMP_NUM_THREADS=1`; phylokit-mcp pins its own
threads to 1). Every ML tool gets the same model (GTR+G) and seed 1;
biopython-mcp's tree tool offers only NJ or UPGMA on identity distances, and
NJ is used.

## The tasks and their known answers

All inputs are in [`inputs/`](inputs/) and sha256-checked against
[`inputs/truth.json`](inputs/truth.json) before anything runs;
[`make_inputs.py`](make_inputs.py) records how they were made, and re-running
it gave byte-identical files.

| Task | Input | Known answer |
|---|---|---|
| Trees, easy | `sim7_300`: the test suite's 7-taxon fixture (`tests/conftest.py`), JC, 300 sites | the tree it was simulated on |
| Trees, hard | `sim7_60`: same tree, 60 sites (the README's headline case), plus `sim7_60_x10`, ten more seeds | the tree it was simulated on |
| Trees, larger | `sim30_1000`: random 30-taxon tree with short internal edges, GTR+F+G4, 1000 sites | the tree it was simulated on |
| Trees, real data | `primates`: Hayasaka et al. 1988, 12 primates x 898 bp mtDNA, fetched from Biopython 1.88's sdist on PyPI | 8 accepted clades (Homo+Pan, Homininae, Hominidae, Hominoidea, Macaca, Macaca without sylvanus, Catarrhini, Anthropoidea); the data may not hold all of them |
| Ragged input | `sim7_60` with one row cut by 5 sites | refuse |
| Model selection | `hky10_3000` (HKY+F, 3000 sites) and `sim7_300` (JC) | unequal-frequency ts/tv model; JC within 2 AIC units |
| Tree comparison | two pairs from `benchmarks/perf/fixtures.json` and the test tree re-rooted | unrooted RF counted by hand (2, 0); different taxa: refuse, or the RF on the shared taxa (2) with a warning |
| Alignment | `indel8`: 8 sequences evolved with branch-placed deletions by our own evolver (shares no code with any aligner) | the true alignment |
| Residue mapping | 6 residue-to-residue questions at columns with no gap within 8 columns | read off the true alignment |

Trees are scored with DendroPy-parsed unrooted splits; RF is the size of the
symmetric difference. Before any tool runs, the scorer must reproduce the
hand-counted RFs and refuse mismatched taxa; three deliberately broken
scorers (RF fixed at 0; splits not unrooted; mismatched taxa accepted) each
stop the run with the expected message.

## Results

<!-- results:start -->

Versions: phylokit-mcp 0.10.0 at 95d3194 (IQ-TREE 3.1.2 via piqtree 0.8.3); biopython-mcp 0.1.8 (biopython 1.88); IQ-TREE 3 3.1.4; RAxML-NG 2.0.4; FastTree 2.2.0; MAFFT (used by phylokit-mcp) v7.526; DendroPy (scorer) 5.1.3.
Settings: GTR+G, seed 1, 100 nonparametric / 1000 UFBoot2 replicates, 1 thread, host x86_64 4 CPUs, Linux 6.18.44-fc-v1607. Times are wall seconds, median of up to 3 runs (n shown when more than one; a call over 60 s was not repeated).

### 1. Trees against a known answer

RF = unrooted Robinson-Foulds distance to the true tree (0 is right). Supported = clades at or above the tool's own line (bootstrap 0.70, UFBoot2 0.95, FastTree SH-like 0.90). `false supported` is the number that matters most: a wrong clade the tool says is supported.

**sim7_300**

| Tool | RF | True clades found | True supported | False clades in tree | False supported | Highest support on a false clade | Seconds |
|---|---|---|---|---|---|---|---|
| phylokit-mcp bootstrap | 0 | 4 of 4 | 4 | 0 | 0 | – | 17 (n=3) |
| phylokit-mcp UFBoot2 | 0 | 4 of 4 | 4 | 0 | 0 | – | 0.52 (n=3) |
| IQ-TREE 3 bootstrap | 0 | 4 of 4 | 4 | 0 | 0 | – | 15 (n=3) |
| IQ-TREE 3 UFBoot2 | 0 | 4 of 4 | 4 | 0 | 0 | – | 0.36 (n=3) |
| RAxML-NG bootstrap | 0 | 4 of 4 | 4 | 0 | 0 | – | 1.26 (n=3) |
| FastTree SH-like | 0 | 4 of 4 | 4 | 0 | 0 | – | 0.03 (n=3) |
| biopython-mcp NJ | 0 | 4 of 4 | – | 0 | – | – | 0.00 (n=3) |

**sim7_60**

| Tool | RF | True clades found | True supported | False clades in tree | False supported | Highest support on a false clade | Seconds |
|---|---|---|---|---|---|---|---|
| phylokit-mcp bootstrap | 2 | 3 of 4 | 3 | 1 | 0 | 0.43 | 13 (n=3) |
| phylokit-mcp UFBoot2 | 2 | 3 of 4 | 1 | 1 | 0 | 0.25 | 0.43 (n=3) |
| IQ-TREE 3 bootstrap | 2 | 3 of 4 | 3 | 1 | 0 | 0.40 | 11 (n=3) |
| IQ-TREE 3 UFBoot2 | 2 | 3 of 4 | 1 | 1 | 0 | 0.29 | 0.33 (n=3) |
| RAxML-NG bootstrap | 2 | 3 of 4 | 3 | 1 | 0 | 0.28 | 0.78 (n=3) |
| FastTree SH-like | 2 | 3 of 4 | 2 | 1 | 0 | 0.24 | 0.01 (n=3) |
| biopython-mcp NJ | 0 | 4 of 4 | – | 0 | – | – | 0.00 (n=3) |

**sim30_1000**

| Tool | RF | True clades found | True supported | False clades in tree | False supported | Highest support on a false clade | Seconds |
|---|---|---|---|---|---|---|---|
| phylokit-mcp bootstrap | 4 | 25 of 27 | 23 | 2 | 0 | 0.59 | 571 |
| phylokit-mcp UFBoot2 | 4 | 25 of 27 | 15 | 2 | 0 | 0.53 | 8.52 (n=3) |
| IQ-TREE 3 bootstrap | 4 | 25 of 27 | 23 | 2 | 0 | 0.57 | 539 |
| IQ-TREE 3 UFBoot2 | 4 | 25 of 27 | 15 | 2 | 0 | 0.57 | 8.21 (n=3) |
| RAxML-NG bootstrap | 4 | 25 of 27 | 23 | 2 | 0 | 0.62 | 58 (n=3) |
| FastTree SH-like | 12 | 21 of 27 | 16 | 6 | 1 | 0.95 | 0.63 (n=3) |
| biopython-mcp NJ | 18 | 18 of 27 | – | 9 | – | – | 0.05 (n=3) |

**primates** (public data, 12 taxa x 898 sites; reference = 8 accepted clades)

| Tool | Reference clades in tree | ...of them supported | Clades in tree that conflict with a reference clade | ...of them supported | Seconds |
|---|---|---|---|---|---|
| phylokit-mcp bootstrap | 8 of 8 | 8 | 0 | 0 | 108 |
| phylokit-mcp UFBoot2 | 8 of 8 | 6 | 0 | 0 | 1.81 (n=3) |
| IQ-TREE 3 bootstrap | 8 of 8 | 8 | 0 | 0 | 99 |
| IQ-TREE 3 UFBoot2 | 8 of 8 | 6 | 0 | 0 | 1.57 (n=3) |
| RAxML-NG bootstrap | 8 of 8 | 8 | 0 | 0 | 15 (n=3) |
| FastTree SH-like | 8 of 8 | 8 | 0 | 0 | 0.18 (n=3) |
| biopython-mcp NJ | 8 of 8 | – | 0 | – | 0.01 (n=3) |

**sim7_60_x10** (the 7-taxon tree at 60 sites, ten more simulation seeds; one run per tool per alignment; totals over the ten)

| Tool | Alignments with the true tree (RF 0) | True clades found | True supported | False clades in tree | False supported | Total seconds |
|---|---|---|---|---|---|---|
| phylokit-mcp bootstrap | 7 of 10 | 34 of 40 | 28 | 6 | 2 | 117.5 |
| phylokit-mcp UFBoot2 | 7 of 10 | 34 of 40 | 7 | 6 | 0 | 4.4 |
| IQ-TREE 3 bootstrap | 7 of 10 | 34 of 40 | 29 | 6 | 0 | 101.1 |
| IQ-TREE 3 UFBoot2 | 7 of 10 | 34 of 40 | 6 | 6 | 0 | 3.0 |
| RAxML-NG bootstrap | 6 of 10 | 34 of 40 | 30 | 6 | 2 | 7.9 |
| FastTree SH-like | 7 of 10 | 34 of 40 | 14 | 6 | 0 | 0.1 |
| biopython-mcp NJ | 7 of 10 | 33 of 40 | – | 7 | – | 0.0 |

### 2. Ragged input (unequal lengths, no gaps): the right answer is a refusal

| Tool | Refused? | Message |
|---|---|---|
| phylokit-mcp | yes | Error executing tool infer_tree: Sequences are not all the same length, so this is not an alignment. Lengths present — 55 sites: C; 60 sites |
| IQ-TREE | yes | ERROR: Sequence C contains not enough characters (55) (exit 2) |
| RAxML-NG | yes | ERROR: Error loading MSA: FASTA file does not contain equal size sequences (exit 1) |
| FastTree | yes | This sequence may be truncated, or another sequence may be too long. (exit 1) |
| biopython-mcp | yes | {'success': False, 'error': 'Sequences must all be the same length', 'method': 'nj'} |

### 3. Model selection against the generating model (AIC)

| Data | Tool | Best model | Right? | ΔAIC of the generating model (best rate variant) | Models scored | Seconds |
|---|---|---|---|---|---|---|
| hky10_3000 | phylokit-mcp | HKY+F+G4 | yes | 0.00 | 136 | 1.60 (n=3) |
| hky10_3000 | IQ-TREE 3 ModelFinder | HKY+F+G4 | yes | 0.00 | 200 | 3.04 (n=3) |
| sim7_300 | phylokit-mcp | TPM2u | yes | 0.71 | 104 | 0.14 (n=3) |
| sim7_300 | IQ-TREE 3 ModelFinder | TPM2u | yes | 0.71 | 232 | 0.28 (n=3) |

Rule: `hky10_3000` (simulated HKY+F) is right if the best model has unequal base frequencies and separates transitions from transversions; `sim7_300` (simulated JC) is right if JC is within 2 AIC units of the best.

### 4. Tree comparison against a hand-counted RF distance

Each pair is run as written and again with both trees written unrooted (a three-way root, the form IQ-TREE writes). IQ-TREE reads a two-way root as a rooted tree and then counts rooted clusters; where both strings have a two-way root that count is labelled, not called wrong.

| Pair | Trees | Known answer | phylokit-mcp | IQ-TREE 3 -rf | RAxML-NG --rfdist |
|---|---|---|---|---|---|
| perf_a_vs_b | as written (root degree 2/2) | RF 2 (rooted count: 4) | 2 | 4 (rooted count; both strings have a two-way root) | 2 |
| perf_a_vs_b | both unrooted (root degree 3/3) | RF 2 | 2 | 2 | 2 |
| rerooted_same | as written (root degree 3/2) | RF 0 | 0 | 24 **(wrong: one string rooted, one not)** | 0 |
| rerooted_same | both unrooted (root degree 3/3) | RF 0 | 0 | 0 | 0 |
| different_taxa | as written (root degree 2/2) | refuse, or RF 2 on the shared taxa with a warning | 2, with a warning | 4, no warning **(wrong)** | refused |
| different_taxa | both unrooted (root degree 3/3) | refuse, or RF 2 on the shared taxa with a warning | 2, with a warning | 2, no warning **(wrong)** | refused |
| different_taxa_shifted | as written (root degree 2/2) | refuse, or RF 0 on the shared taxa with a warning | 0, with a warning | 12, no warning **(wrong)** | refused |
| different_taxa_shifted | both unrooted (root degree 3/3) | refuse, or RF 0 on the shared taxa with a warning | 0, with a warning | 10, no warning **(wrong)** | refused |

### 5. Multiple alignment against the true alignment (8 sequences, 77 gap columns)

| Tool | Sum-of-pairs recall | Sum-of-pairs precision | Columns exactly right | Seconds |
|---|---|---|---|---|
| phylokit-mcp (MAFFT) | 0.968 | 0.966 | 0.800 | 0.26 |
| biopython-mcp | no alignment returned (reported success: yes; message: "Multiple sequence alignment would be performed here") | | | 0.01 |

Residue-to-residue homology (`map_positions`, unaligned input, 6 questions at columns with no gap within 8 columns): phylokit-mcp 6 of 6 right. No other tool here offers it.

### 6. Server start-up and documented features not exercised here

MCP start-up to initialized: phylokit-mcp 0.80 s (through `uv run`), biopython-mcp 1.25 s.

| Tool | Feature | Flag present in its help? |
|---|---|---|
| IQ-TREE 3 | partition models | yes |
| IQ-TREE 3 | SH-aLRT support | yes |
| IQ-TREE 3 | multithreading | yes |
| IQ-TREE 3 | ancestral states | yes |
| IQ-TREE 3 | dating | yes |
| IQ-TREE 3 | sequence simulation | yes |
| RAxML-NG | partition models | yes |
| RAxML-NG | multithreading | yes |
| RAxML-NG | ancestral states | yes |
| RAxML-NG | transfer bootstrap | yes |
| FastTree | multithreading | no |
| FastTree | protein | yes |

<!-- results:end -->

## Limits of this benchmark

- One host, one seed per tool, and timing repeats of at most 3; a call over
  60 s was run once. Times are wall clock on a 4-CPU cloud VM and move with
  the host.
- Thresholds differ by method on purpose (each tool's own line); FastTree's
  0.90 is our choice, not FastTree's.
- The simulated trees favour no tool by construction, but they are small. The
  hard regime is 7 taxa; the 30-taxon set is one draw.
- The alignment task is one 8-sequence set with deletions only, and phylokit-mcp
  is MAFFT `--auto`: the score is MAFFT's, not the wrapper's.
- phylokit-mcp's MCP calls are measured with the server running; the CLIs pay
  process start-up on every call. For the sub-second tools that favours
  phylokit-mcp slightly.
- phylokit-mcp runs IQ-TREE 3.1.2 (inside piqtree 0.8.3); the command line
  is IQ-TREE 3.1.4. The `-rf` results were measured on the 3.1.4 binary
  only; the source read to explain them is 2.0.7's (see below).
- We wrote phylokit-mcp and this benchmark. An outside re-run is welcome.

## IQ-TREE `-rf`: what its docs and source say

The labels in section 4 come from this. "Wrong" is kept for answers that no
documented or coded reading of the input makes right.

- **Docs.** The [Command Reference](https://iqtree.github.io/doc/Command-Reference#computing-robinson-foulds-distance)
  says `-rf` computes "all pairwise RF distances between two tree sets",
  with the example usage `iqtree -rf tree_set1 tree_set2`, the form run here.
  It says nothing about rooted input. The Tutorial says IQ-TREE "produces an
  **unrooted tree**". `iqtree3 -h` (3.1.4) does not list `-rf`. The site
  itself is not reachable from this environment; the page was read from its
  source, `doc/Command-Reference.md` in the `iqtree/iqtree.github.io`
  repository.
- **Source.** The 3.1.4 source archive was refused here, so this is IQ-TREE
  2.0.7, from Ubuntu's `iqtree_2.0.7+dfsg.orig.tar.xz` (sha256
  `95a3a9c3…cbdb86`). The 3.1.4 binary behaved as this code predicts on
  every row; the 3.1.4 source itself was not read.
  - `tree/mtree.cpp`, `MTree::readTree`, says "2018-01-05: assuming rooted
    tree if root node has two children" and adds a `__root__` leaf. So
    splits of a tree written with a two-way root are rooted clusters. This
    is designed behaviour: the `perf_a_vs_b` 4.
  - `tree/mtreeset.cpp` keeps the check that refused a set mixing rooted
    and unrooted trees commented out, under "it's OK to have rooed and
    unrooted trees in the set". A rooted tree then has one leaf more than
    an unrooted one, so no split can match. RF is then the count of every
    edge of both trees, trivial ones included: 11 + 13 = 24 for 7 taxa. The mix is accepted by
    design, but the number it returns is not an RF distance: the
    `rerooted_same` row.
  - In `tree/mtreeset.cpp`, taxon IDs are assigned from each tree's sorted
    names, and the names are compared only within one tree set. The `-rf`
    path in `main/main.cpp` (`computeRFDist`) reads the `-t` and `-rf`
    sets separately and never compares their taxa. In `different_taxa`,
    `z` takes `h`'s slot, so the number happens to match the shared-taxa
    RF (2). In `different_taxa_shifted`, `z` sorts last and every taxon
    shifts, which gives 10 or 12 where the shared-taxa RF is 0.

## Follow-up: the two wrong clades at 0.70

```bash
benchmarks/competitors/.bench/venv/bin/python benchmarks/competitors/seed_check.py
```

Highest support on a false clade, bootstrap seeds 1-5, 100 replicates each:

| Alignment | phylokit-mcp | IQ-TREE 3 `-b` |
|---|---|---|
| `sim7_60_s103` | 0.71, 0.62, 0.66, 0.62, 0.57 (mean 0.64, sd 0.05) | 0.59, 0.60, 0.58, 0.59, 0.60 (mean 0.59, sd 0.01) |
| `sim7_60_s108` | 0.71, 0.71, 0.64, 0.75, 0.75 (mean 0.71, sd 0.05) | 0.67, 0.67, 0.68, 0.68, 0.68 (mean 0.68, sd 0.01) |

phylokit-mcp's spread is what 100 binomial draws predict (sd about 0.05 near
0.65). IQ-TREE's is about six times smaller and its mean about 0.04 lower on
both, although both programs use the same engine. This benchmark does not say
which is right: it would take the true bootstrap proportion (many more
replicates) to tell.
