#!/usr/bin/env bash
# Install everything the competitor benchmark runs, under .bench/ (gitignored):
#   .bench/venv   Python 3.12: biopython-mcp, DendroPy, the MCP client
#   .bench/conda  IQ-TREE 3, RAxML-NG, FastTree and MAFFT from bioconda
# Nothing is installed system-wide and the project's uv.lock is not touched.
# Idempotent: a finished step is skipped on a re-run.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bench="$here/.bench"
mkdir -p "$bench"

if [ ! -x "$bench/venv/bin/python" ]; then
	uv venv -q -p 3.12 "$bench/venv"
fi
uv pip install -q -p "$bench/venv/bin/python" -r "$here/requirements.txt"

mm_pkg=micromamba-2.10.0-0.tar.bz2
mm_sha=9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b
if [ ! -x "$bench/mm/bin/micromamba" ]; then
	mkdir -p "$bench/mm"
	curl -fsSL -o "$bench/mm/$mm_pkg" "https://conda.anaconda.org/conda-forge/linux-64/$mm_pkg"
	echo "$mm_sha  $bench/mm/$mm_pkg" | sha256sum -c --quiet
	tar xjf "$bench/mm/$mm_pkg" -C "$bench/mm" bin/micromamba
fi

if [ ! -x "$bench/conda/bin/iqtree3" ]; then
	MAMBA_ROOT_PREFIX="$bench/mamba" "$bench/mm/bin/micromamba" create -y -q \
		-p "$bench/conda" -c conda-forge -c bioconda \
		iqtree=3.1.4 raxml-ng=2.0.4 fasttree=2.2.0 mafft=7.526
fi
echo "setup.sh: ready under $bench"
