"""model_finder_stats makes piqtree's own engine call, argument for argument.

It calls piqtree's private `iq_model_finder` itself, because piqtree 0.8.3's
public `model_finder` fails outright on a best-model name its parser does not
know (see `model_finder_stats`' docstring). Its one other test
(test_models.py) compares the STATISTICS the two calls return, and ModelFinder
returns the same statistics under any seed and with `None` for an empty option
string, so a call that dropped the seed or passed `None` for the empty
model, frequency, rate or option sets passed it (#51 sweep, mutants 7, 8, 9, 11
and 22; 7 to 9 segfault the engine, which mutmut does not count as a kill).

Here the engine entry point is recorded on the public call, given the same
`-st` option ours adds (see `sequence_type_option`), then replayed for ours,
so the arguments are compared exactly and a mutant that would crash the
engine fails an assertion instead.
"""

from __future__ import annotations

import pytest

from phylokit_mcp.alignment import parse_fasta, to_cogent3
from phylokit_mcp.engine import piqtree
from phylokit_mcp.inference import model_finder_stats


@pytest.mark.parametrize(
    ("seed", "seed_sent"),
    # piqtree sends 0 as a fixed nonzero seed (process_rand_seed_nonzero);
    # any other seed is sent as given.
    [(1, 1), (7, 7), (0, 1074213633)],
)
def test_the_engine_gets_piqtrees_own_arguments_and_its_output_is_read_whole(
    monkeypatch, fasta_easy, seed, seed_sent
):
    from piqtree.iqtree import _model_finder as mf

    aln = to_cogent3(parse_fasta(fasta_easy))
    real = mf.iq_model_finder
    calls: list[tuple] = []
    outputs: list[str] = []

    def record(*args):
        calls.append(args)
        outputs.append(real(*args))
        return outputs[-1]

    monkeypatch.setattr(mf, "iq_model_finder", record)
    public = (
        piqtree().model_finder(aln, rand_seed=seed, other_options="-st DNA").model_stats
    )
    [public_args] = calls
    [public_output] = outputs

    def replay(*args):
        calls.append(args)
        return public_output

    # Ours gets the engine's real output from the public call, so a wrong
    # argument is seen in `calls` and never reaches the engine.
    monkeypatch.setattr(mf, "iq_model_finder", replay)
    ours = model_finder_stats(aln, seed)
    [_, our_args] = calls

    names = aln.names
    assert our_args == public_args
    assert our_args == (
        names,
        [str(s) for s in aln.iter_seqs(names)],
        seed_sent,
        "",
        "",
        "",
        1,
        "-st DNA",
    )
    # Every statistic piqtree keys by name, and nothing else.
    assert ours == {k: v for k, v in public.items() if isinstance(k, str)}
    assert len(ours) > 100


def test_a_protein_alignment_is_declared_protein_to_the_engine(monkeypatch):
    """The sequence type is the one `to_cogent3` built the alignment with, so
    rows of A, C, G and T reach the engine as DNA or as protein as declared
    (tests/test_declared_sequence_type_reaches_iqtree.py has the consequence)."""
    from piqtree.iqtree import _model_finder as mf

    rows = {
        "a": "ACGTACGTACGTAAGTACGT",
        "b": "ACGTACGTACGTAAGTACGA",
        "c": "ACGTTCGTACGAACGTACGA",
        "d": "TCGTTCGAACGAACGTTCGA",
    }
    real = mf.iq_model_finder
    options: list[str] = []

    def record(*args):
        options.append(args[7])
        return real(*args)

    monkeypatch.setattr(mf, "iq_model_finder", record)
    as_protein = model_finder_stats(to_cogent3(rows, "protein"), 1)
    as_dna = model_finder_stats(to_cogent3(rows, "dna"), 1)
    assert options == ["-st AA", "-st DNA"]
    assert "LG" in as_protein and "LG" not in as_dna
    assert "JC" in as_dna and "JC" not in as_protein
