"""`align_sequences` checks its output as the type it was declared, silently.

One of its mutants survived the whole-module sweep of #51 (38): the readiness
check `validate(aligned, sequence_type)` with `None` for the type. The result is
the same: MAFFT's rows are the input plus gaps (checked in `msa.align`), the
input already passed the declared alphabet, and cogent3's ASCII moltype, which
`None` selects, accepts every character the DNA and protein alphabets accept.
What changes is a side effect: cogent3 warns "no moltype specified, defaulting
to ASCII" for each character it has not yet been asked about, which a server
writes to its stderr on every call. That the tool warns nothing is pinned here.

`alignment._accepts` caches its answers per (type, character), so its cache is
cleared first; otherwise a test that ran earlier in the process could have
asked already and the warning would not repeat.
"""

from __future__ import annotations

import warnings

from phylokit_mcp import alignment
from phylokit_mcp.alignment import parse_fasta
from phylokit_mcp.server import align_sequences

# B lacks its first four bases and D one C: MAFFT has to put gaps in both.
INPUT = {
    "A": "ACGTACGTACGGTTAACCGT",
    "B": "ACGTACGTTTAACCGT",
    "C": "ACGAACGTTCGGTTAACCGA",
    "D": "TCGAACGTTAGGTTAACGA",
}
FASTA = "".join(f">{name}\n{row}\n" for name, row in INPUT.items())


def test_a_ready_alignment_is_checked_without_a_warning():
    alignment._accepts.cache_clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = align_sequences(FASTA)
    assert [f"{w.category.__name__}: {w.message}" for w in caught] == []

    assert out["ready_for_infer_tree"] is True
    assert "infer_tree_would_refuse" not in {w["code"] for w in out["warnings"]}
    rows = parse_fasta(out["fasta"])
    assert {name: row.replace("-", "") for name, row in rows.items()} == INPUT
    assert len({len(row) for row in rows.values()}) == 1
    assert "-" in rows["B"] and "-" in rows["D"]
    assert out["input_lengths"] == {"min": 16, "max": 20}
