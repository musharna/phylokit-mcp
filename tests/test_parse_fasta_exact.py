"""`parse_fasta()` pinned to exact values: every record it returns, in order,
and each refusal's whole text, each refusal beside an accepted input.

19 of its 48 mutants survived the nightly mutation run (#51), and 18 of them
were changes no test observed. The earlier tests matched a fragment of two of
its four refusals (`match="Duplicate sequence name"`, `match="does not look
like FASTA"`) and none observed the other two, so every sentence outside a
matched fragment could change, and the bare-'>' and no-records refusals could
change entirely. A bare '>' could stop being refused, or be refused with an
IndexError, which is not a ValueError, so the server reports it as a crash
(`Error executing tool ...`) instead of naming the problem. No test input had
a blank line between records, so a blank line could end the parse and drop
every record after it. Each test here compares the whole result or the whole
message, and puts the accepted case at the boundary next to the refused one,
so a parser that refuses everything fails too.

The 19th survivor is equivalent: `chunks` starting as None instead of []. It
is read only after a header, and every header resets it.
"""

from __future__ import annotations

import pytest

from phylokit_mcp.alignment import AlignmentError, parse_fasta


def _refusal(text: str) -> str:
    with pytest.raises(AlignmentError) as exc:
        parse_fasta(text)
    return str(exc.value)


def test_records_are_joined_stripped_and_returned_in_file_order():
    """Blank lines inside and between records are skipped, not read as the end
    of the input. Every line is stripped (CRLF, indents, tabs), a name is its
    header up to the first whitespace, a record's lines are joined in order,
    and records come back in file order, which `msa.align` relies on to check
    that MAFFT kept it. The last record spans lines too: it is stored after the
    loop, by a line of its own."""
    text = (
        ">b listed first\r\n"
        "  AC  \r\n"
        "\r\n"
        "GT\r\n"
        "\n"
        ">a\tlisted second\n"
        "\tTT\t\n"
        "\n"
        "\n"
        "GG\n"
        ">c\n"
        "CC\n"
        "CC"
    )
    assert list(parse_fasta(text).items()) == [
        ("b", "ACGT"),
        ("a", "TTGG"),
        ("c", "CCCC"),
    ]


def test_a_bare_header_is_refused_and_a_one_character_name_accepted():
    message = "A FASTA record has an empty name (a bare '>')."
    assert _refusal(">\nACGT\n") == message
    # Whitespace after the '>' is still no name, and the check holds for a
    # record after the first, not only on the first line.
    assert _refusal(">a\nACGT\n> \t\nACGT\n") == message
    # Positive control: the shortest header that names a record.
    assert list(parse_fasta(">a\nACGT\n").items()) == [("a", "ACGT")]


def test_a_repeated_name_is_refused_whole_and_names_differing_in_case_accepted():
    # The two 'a' headers carry different descriptions: a name is the header
    # up to its first whitespace, so they are one name.
    assert _refusal(">a first\nAC\n>b\nGT\n>a second\nTT\n") == (
        "Duplicate sequence name 'a'. Names must be unique — a tree cannot "
        "have two tips with the same label."
    )
    # Positive control: names are compared exactly, so case keeps them apart.
    assert list(parse_fasta(">a\nAC\n>A\nGT\n").items()) == [("a", "AC"), ("A", "GT")]


def test_text_before_the_first_header_is_refused_whole_and_blank_lines_accepted():
    assert _refusal("ACGT\n>a\nACGT\n") == (
        "The alignment does not start with a '>' header line; this does not "
        "look like FASTA."
    )
    # Positive control: blank and whitespace-only lines before the first
    # header are not text before it.
    assert list(parse_fasta("\n \t\n>a\nACGT\n").items()) == [("a", "ACGT")]


def test_input_with_no_header_is_refused_whole_and_one_header_is_a_record():
    message = "No sequences found in the input."
    assert _refusal("") == message
    assert _refusal("\n \r\n\t\n") == message
    # Positive control: one header with no sequence lines is already a record,
    # with an empty sequence; validate() refuses that with its own message.
    assert list(parse_fasta(">a\n").items()) == [("a", "")]
