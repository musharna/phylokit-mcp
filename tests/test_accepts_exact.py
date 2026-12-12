"""`_accepts` on characters outside ASCII.

mutmut 3.8.1 does not mutate a decorated function, and `_accepts` is under
`functools.cache`, so no nightly run has ever mutated it. Hand mutants of
it (dropping cogent3's coercion, a fixed molecule type, an inverted or
constant answer) are killed by the existing tests, except one: encoding the
character as latin-1 rather than UTF-8. That changes nothing for the
printable ASCII the agreement test in `test_input_boundary.py` tries, but
raises UnicodeEncodeError for any character above U+00FF, which the server
can only report as a crash. Text pasted from a word processor brings exactly
those (an en dash, a non-breaking space, a full-width letter), so each one
here must come back as a refusal that names it.
"""

from __future__ import annotations

import pytest

from phylokit_mcp.alignment import AlignmentError, validate

# Latin-1 range (é, no-break space) and above it (en dash, Greek, emoji,
# full-width A).
FOREIGN = ["é", " ", "–", "Ω", "😀", "Ａ"]


@pytest.mark.parametrize("ch", FOREIGN)
def test_a_non_ascii_character_is_refused_by_name(ch):
    seqs = {"a": "MKV" + ch, "b": "MKVL", "c": "MRVL", "d": "MRVE"}
    with pytest.raises(AlignmentError) as exc:
        validate(seqs, "protein")
    assert str(exc.value) == f"Unrecognised characters for protein: [{ch!r}]."
    # Positive control: the same rows with an amino acid in its place pass.
    assert validate({**seqs, "a": "MKVE"}, "protein") is None
