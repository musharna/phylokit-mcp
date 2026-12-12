# Head-to-head: phylokit-mcp against the tools that do the same jobs

Run on 2026-12-12. One command reproduces every number below and rewrites the
tables between the markers:

```bash
bash benchmarks/competitors/run.sh          # about 35 min on 4 CPUs, 1 thread per tool
```

`setup.sh` (called by `run.sh`) installs everything under
`benchmarks/competitors/.bench/` (gitignored): a Python 3.12 venv from
[`requirements.txt`](requirements.txt), and IQ-TREE 3, RAxML-NG, FastTree and
MAFFT from bioconda through a sha256-pinned micromamba. Nothing is installed
system-wide and `uv.lock` is not touched. Raw results, every tree included,
go to `results.json`.

## Summary

SUMMARY_PLACEHOLDER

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
- We wrote phylokit-mcp and this benchmark. An outside re-run is welcome.
