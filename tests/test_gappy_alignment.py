"""`gappy_alignment`, called directly, on alignments whose gap count is known.

The 2026-12-09 nightly (#51) left all 15 of its mutants alive. Its only caller
is `collect`, and no test read the advisory firing: even `< 1.5`, which never
fires, survived, as did `<=` for `<` at the 0.5 line and every key and literal
of the advisory.

Each case measures its `AlignmentStats` with `summarise`, as every tool that
reaches the advisory does, on sequences planted so the gap count is chosen in
advance, and compares the advisory whole. `summarise` rounds the fraction to
four places, or to as many more as keep a share below the line below it.

mutmut 3.8.1 does not mutate text inside an f-string, so the percentage and
the site count in the message never reach a survivor list; they are compared
whole all the same, on a case where each differs from what a slip would print.
Both firing cases read the same whether the percentage is rounded or truncated
(50%, 58%). From 0.995 up to 1 the message reads "100%" while the alignment
still holds data; whether that should read otherwise is a wording decision for
the owner, so no case here pins it.
"""

from __future__ import annotations

from phylokit_mcp.alignment import summarise
from phylokit_mcp.diagnostics import gappy_alignment


def test_half_the_alignment_missing_is_gappy_and_one_gap_short_of_half_is_not():
    """The line is a share of characters, 0.5, and an alignment on it is gappy:
    10 of 20 characters a gap or '?' is the whole advisory. One gap short of
    half in 10,000 characters (0.4999) is silence, as is an alignment with no
    gaps at all."""
    clean = summarise({"a": "ACGTA", "b": "ACGTT", "c": "TCGTA", "d": "TCGAA"})
    assert clean.fraction_gaps == 0.0
    assert gappy_alignment(clean) is None

    # 4 rows of 2,500 sites, each row half gaps except the last, one gap short.
    below = summarise(
        {
            "a": "A" * 1250 + "-" * 1250,
            "b": "C" * 1250 + "-" * 1250,
            "c": "G" * 1250 + "-" * 1250,
            "d": "T" * 1251 + "-" * 1249,
        }
    )
    assert below.fraction_gaps == 0.4999
    assert gappy_alignment(below) is None

    half = summarise({"a": "AC-?-", "b": "AG---", "c": "TCG--", "d": "TGC--"})
    assert half.fraction_gaps == 0.5
    assert gappy_alignment(half) == {
        "code": "gappy_alignment",
        "message": (
            "50% of the alignment is gaps or missing data. Sites are still "
            "resampled whole by the bootstrap, so support values remain "
            "interpretable, but the effective information is far below the "
            "nominal 5 sites."
        ),
        "fraction_gaps": 0.5,
    }


def test_a_share_that_rounds_to_the_line_is_reported_and_judged_below_it():
    """49,996 of 100,000 characters: to four places 0.5, so the advisory fired
    and `fraction_gaps` said half. It is reported as 0.49996, so a caller who
    applies the 0.5 line to the reply gets the advisory's answer. Positive
    controls: one character over half is rounded to four places and fires, and
    a share nowhere near the line keeps four places."""

    def rows(gaps: int) -> dict[str, str]:
        per_row = [gaps // 4 + (i < gaps % 4) for i in range(4)]
        return {
            t: base * (25_000 - n) + "-" * n
            for t, base, n in zip("abcd", "ACGT", per_row)
        }

    short = summarise(rows(49_996))
    assert short.fraction_gaps == 0.49996
    assert gappy_alignment(short) is None

    over = summarise(rows(50_001))
    assert over.fraction_gaps == 0.5
    advisory = gappy_alignment(over)
    assert advisory is not None
    assert advisory["fraction_gaps"] == 0.5
    assert summarise(rows(33_333)).fraction_gaps == 0.3333


def test_the_message_gives_the_measured_share_and_the_nominal_length():
    """Away from the line, each number differs from what a slip would print:
    14 of 24 characters missing is 58% (its complement 42%, to one place
    58.3%), the alignment is 6 sites long and 4 taxa wide, and `fraction_gaps`
    is passed on as `summarise` measured it (0.5833, not 0.58 or 0.583)."""
    above = summarise({"a": "ACGT--", "b": "ACG---", "c": "TT-?--", "d": "T?----"})
    assert (above.n_taxa, above.n_sites, above.fraction_gaps) == (4, 6, 0.5833)
    assert gappy_alignment(above) == {
        "code": "gappy_alignment",
        "message": (
            "58% of the alignment is gaps or missing data. Sites are still "
            "resampled whole by the bootstrap, so support values remain "
            "interpretable, but the effective information is far below the "
            "nominal 6 sites."
        ),
        "fraction_gaps": 0.5833,
    }
