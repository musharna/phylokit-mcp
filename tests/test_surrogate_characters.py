"""A lone surrogate in a sequence is refused as an unrecognised character.

Found by the property tests (`test_fuzz_properties.py`): `_accepts` asks cogent3
about each character after encoding it as UTF-8, and a lone surrogate has no
UTF-8 form, so the encode raised the codec's UnicodeEncodeError ("surrogates
not allowed") out of every tool's character check: `infer_tree` and
`select_substitution_model` through `validate`, `align_sequences` through
`validate_unaligned`, `map_positions` through its own check. A Python caller
gets one by reading a file that is not UTF-8 with `errors="surrogateescape"`.
MCP clients cannot send one: the SDK's JSON parser refuses the escape, and a
`fasta_path` file is decoded strictly.

Each refusal sits beside the same input without the surrogate, accepted.
"""

from __future__ import annotations

import pytest

from phylokit_mcp import msa
from phylokit_mcp.alignment import AlignmentError, unrecognised_characters, validate
from phylokit_mcp.server import map_positions

LONE = "\udcff"  # what surrogateescape makes of the byte 0xff
ROWS = {"a": "ACGTA", "b": "ACGTC", "c": "ACGAA", "d": "ACGAC"}


def _refusal(call) -> str:
    with pytest.raises(AlignmentError) as exc:
        call()
    assert type(exc.value) is AlignmentError
    return str(exc.value)


def test_a_lone_surrogate_is_an_unrecognised_character_in_both_alphabets():
    for moltype in ("dna", "protein"):
        assert unrecognised_characters({"A", LONE}, moltype) == {LONE}
        # Positive control: the other characters are still asked of cogent3.
        assert unrecognised_characters({"A", "C"}, moltype) == set()


def test_each_tools_character_check_refuses_it_by_name():
    bad = {**ROWS, "d": "ACGA" + LONE}
    assert _refusal(lambda: validate(bad, "protein")) == (
        f"Unrecognised characters for protein: [{LONE!r}]."
    )
    assert _refusal(lambda: msa.validate_unaligned(bad, "dna")).startswith(
        f"Unrecognised characters for dna: [{LONE!r}]. If these are protein"
    )
    fasta = "".join(f">{k}\n{v}\n" for k, v in bad.items())
    assert _refusal(
        lambda: map_positions(aligned=True, sequence="a", position=1, fasta=fasta)
    ) == (f"Unrecognised characters for dna: [{LONE!r}].")
    # Positive controls: without it, the same rows pass each check.
    validate(ROWS, "protein")
    msa.validate_unaligned(ROWS, "dna")
    good = "".join(f">{k}\n{v}\n" for k, v in ROWS.items())
    mapped = map_positions(aligned=True, sequence="a", position=5, fasta=good)
    assert mapped["column"] == 5
    assert mapped["rows"]["d"] == {"position": 5, "residue": "C"}
