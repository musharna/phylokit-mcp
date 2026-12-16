"""Defects found by a correctness review of `alignment.py`, each pinned by a
test that failed on the code before its fix, with the legitimate path asserted
beside it.

- DNA `U` was counted as a state distinct from `T`. cogent3 reads `U` as `T`
  for DNA (`coerce_to`), so the engine saw identical rows where the signal
  count, the duplicate groups and the no-signal refusal saw variation.
- A leading UTF-8 byte order mark, which Windows editors write, made a FASTA
  file read as "does not look like FASTA".
- The taxon-name pattern ended in `$`, which matches before a trailing newline,
  so a name ending in one passed the check that exists to keep names
  Newick-safe.
- `summarise` and `parsimony_informative` on no sequences leaked
  `StopIteration` and `IndexError`.
- `_accepts` cached every character it was asked about, forever, keyed by
  caller input.
- `_accepts` took cogent3's `is_valid` as "cogent3 holds this character", but
  `is_valid` reads a byte below the alphabet's size as an alphabet INDEX. A tab
  inside a sequence line passed `validate` and reached the engine as `S` (DNA)
  or `L` (protein); NUL as `T` or `A`. The tools then answered for data the
  caller never sent.
"""

from __future__ import annotations

import pytest

from phylokit_mcp import alignment, msa
from phylokit_mcp.alignment import (
    AlignmentError,
    AlignmentStats,
    duplicate_groups,
    parse_fasta,
    parsimony_informative,
    require_phylogenetic_signal,
    summarise,
    to_cogent3,
    unrecognised_characters,
    validate,
)
from phylokit_mcp.server import infer_tree, map_positions

# The engine reads these four rows as one sequence: `U` is `T` in DNA.
T_OR_U = {
    "a": "TACGTACGAC",
    "b": "TACGTACGAC",
    "c": "UACGTACGAC",
    "d": "uACGTACGAC",
}


def _fasta(seqs: dict[str, str]) -> str:
    return "".join(f">{k}\n{v}\n" for k, v in seqs.items())


# ------------------------------------------------------------ U read as T


def test_rows_differing_only_in_t_and_u_are_what_the_engine_reads_as_identical():
    """The premise of the next tests, asserted against cogent3 itself rather
    than restated: if cogent3 ever stopped folding U to T for DNA, these tests
    would be asserting the wrong thing, and this one would say so."""
    aln = to_cogent3(T_OR_U, "dna")
    assert {str(aln.get_seq(n)) for n in aln.names} == {"TACGTACGAC"}


def test_a_t_u_column_is_not_parsimony_informative_and_a_t_c_column_is():
    assert parsimony_informative(T_OR_U, "dna") == 0
    # Positive control: the same column with C in place of U is two states,
    # each in two taxa.
    t_or_c = {**T_OR_U, "c": "CACGTACGAC", "d": "cACGTACGAC"}
    assert parsimony_informative(t_or_c, "dna") == 1


def test_u_is_folded_only_for_dna():
    """In protein, U (selenocysteine) and T (threonine) are different residues;
    the fold is cogent3's DNA reading, not a rule about the letter."""
    assert duplicate_groups(T_OR_U) == [["a", "b", "c", "d"]]
    protein = {"a": "TK", "b": "TK", "c": "UK", "d": "UK"}
    assert duplicate_groups(protein, "protein") == [["a", "b"], ["c", "d"]]


def test_t_u_only_variation_is_refused_as_identical_and_real_variation_passes():
    with pytest.raises(AlignmentError, match="All 4 sequences are identical"):
        require_phylogenetic_signal(T_OR_U, "dna")
    require_phylogenetic_signal({**T_OR_U, "c": "CACGTACGAC", "d": "CACGTACGAC"})


def test_summarise_reports_what_the_engine_reads():
    stats = summarise(T_OR_U, "dna")
    assert stats.n_parsimony_informative == 0
    assert stats.duplicate_sequences == [["a", "b", "c", "d"]]


def test_infer_tree_refuses_t_u_only_variation_before_the_engine():
    """Before the fix this ran the engine and returned a tree, a support table
    and a warning that the rows fell into two duplicate groups, for input the
    engine had read as one sequence four times. The refusal is raised by
    `require_phylogenetic_signal`, before any engine call. The positive
    control for this path is every other `infer_tree` test in the suite."""
    with pytest.raises(AlignmentError, match="no phylogenetic signal"):
        infer_tree(_fasta(T_OR_U), model="JC", replicates=20)


# ------------------------------------------------------------ byte order mark


def test_a_leading_byte_order_mark_is_not_part_of_the_first_header():
    assert parse_fasta("﻿>a\nACGT\n>b\nACGT\n") == {"a": "ACGT", "b": "ACGT"}
    # Controls: text that is not a BOM before the first header is still
    # refused, and a BOM anywhere but the start is still a character.
    with pytest.raises(AlignmentError, match="does not start with a '>'"):
        parse_fasta("x>a\nACGT\n")
    assert parse_fasta(">a\nAC﻿GT\n") == {"a": "AC﻿GT"}


def test_a_bom_alone_is_no_sequences():
    with pytest.raises(AlignmentError, match="No sequences found"):
        parse_fasta("﻿")


def test_a_fasta_file_saved_with_a_bom_is_read_through_the_tool(tmp_path):
    """The file boundary itself: written by Python's `utf-8-sig` codec, as a
    Windows editor writes it, and read by the server's own path reader."""
    rows = {"a": "AC-GT", "b": "ACCGT", "c": "AC-GA", "d": "TCCGT"}
    with_bom = tmp_path / "bom.fasta"
    with_bom.write_text(_fasta(rows), encoding="utf-8-sig")
    assert with_bom.read_bytes().startswith(b"\xef\xbb\xbf>a")
    out = map_positions(aligned=True, column=3, fasta_path=str(with_bom))
    assert list(out["rows"]) == ["a", "b", "c", "d"]
    assert out["rows"]["b"]["residue"] == "C"


# ------------------------------------------------------------ name pattern


@pytest.mark.parametrize("name", ["a\n", "tip_1\n"])
def test_a_name_ending_in_a_newline_is_refused_and_the_same_name_without_passes(
    name,
):
    rows = {"x": "ACGT", "y": "ACGA", "z": "TCGT"}
    with pytest.raises(AlignmentError, match="unsafe in Newick"):
        validate({**rows, name: "TCGA"})
    validate({**rows, name.rstrip("\n"): "TCGA"})


def test_the_unaligned_check_shares_the_name_pattern():
    """`msa.validate_unaligned` imports the same pattern, so the fix reaches
    `align_sequences` too."""
    with pytest.raises(AlignmentError, match="unsafe in Newick"):
        msa.validate_unaligned({"a\n": "ACGT", "b": "ACGA"})
    msa.validate_unaligned({"a": "ACGT", "b": "ACGA"})


# ------------------------------------------------------------ empty input


def test_no_sequences_summarise_to_zeros_not_a_leaked_stopiteration():
    assert summarise({}) == AlignmentStats(
        n_taxa=0,
        n_sites=0,
        moltype="dna",
        n_parsimony_informative=0,
        fraction_gaps=0.0,
        duplicate_sequences=[],
    )
    assert parsimony_informative({}) == 0
    # Positive control: one row is still measured.
    assert summarise({"a": "AC-G"}).n_sites == 4


def test_no_sequences_are_refused_as_signal_free():
    with pytest.raises(AlignmentError, match="no phylogenetic signal"):
        require_phylogenetic_signal({})


# ------------------------------------------------------------ control bytes

CONTROL = {chr(i) for i in range(32)}


def test_cogent3_reads_a_control_byte_as_another_state():
    """The premise, asserted against cogent3: a tab is not refused by it but
    stored as the alphabet's tenth state. If cogent3 ever refuses it itself,
    this fails and the check below is belt and braces, not the only guard."""
    stored = to_cogent3({k: "AC\tGT" for k in "abcd"}, "dna").to_dict()
    assert stored["a"] == "ACSGT"


@pytest.mark.parametrize("moltype", ["dna", "protein"])
def test_every_control_character_is_unrecognised_and_the_alphabet_is_not(moltype):
    assert unrecognised_characters(CONTROL, moltype) == CONTROL
    assert unrecognised_characters(set("ACGT-?Nacgt"), moltype) == set()


def test_a_tab_inside_a_sequence_line_is_refused_not_read_as_s():
    rows = {"a": "ACGT\tACGT", "b": "ACGTAACGT", "c": "TCGTAACGT", "d": "TCGTCACGT"}
    with pytest.raises(
        AlignmentError, match=r"Unrecognised characters for dna: \['\\t'\]"
    ):
        validate(rows)
    validate({**rows, "a": "ACGTGACGT"})


def test_the_tools_refuse_a_tab_inside_a_sequence_before_any_engine_call():
    """Through the tools: `infer_tree` refuses at `validate`, and
    `map_positions` (which counts residues, so a tab was one) refuses at its
    own character check. Positive control: the same alignment with the tab
    replaced by a base maps."""
    rows = {"a": "AC\tGT", "b": "ACCGT", "c": "AC-GA", "d": "TCCGT"}
    with pytest.raises(AlignmentError, match="Unrecognised characters"):
        infer_tree(_fasta(rows), model="JC", replicates=20)
    with pytest.raises(AlignmentError, match="Unrecognised characters"):
        map_positions(aligned=True, column=3, fasta=_fasta(rows))
    out = map_positions(aligned=True, column=3, fasta=_fasta({**rows, "a": "ACGGT"}))
    assert out["rows"]["a"]["residue"] == "G"


# ------------------------------------------------------------ the cache


def test_the_character_cache_stays_bounded_and_keeps_answering_correctly():
    """Each distinct character a caller sends used to add a cache entry that
    was never released; the whole of Unicode is about a million of them per
    molecule type, retained by a long-running server."""
    alignment._accepts.cache_clear()
    foreign = {chr(c) for c in range(0x4E00, 0x4E00 + 3000)}
    assert unrecognised_characters(foreign, "dna") == foreign
    info = alignment._accepts.cache_info()
    assert info.maxsize is not None
    assert info.currsize <= info.maxsize < len(foreign)
    # Positive control: answers are unchanged after eviction.
    assert unrecognised_characters(set("ACGTN-?acgtnU"), "dna") == set()
    assert unrecognised_characters({"*", "A"}, "protein") == {"*"}


# ------------------------------------------------------------ one coercion


def test_both_readers_coerce_through_one_guard_including_a_type_without_one():
    """Review of #159: `_accepts` guarded a falsy `coerce_to`, and
    `_as_engine_reads`, added beside it, called `coerce_to` unguarded. cogent3
    has such types today: its own `text` and `bytes` molecule types carry
    `coerce_to = None`. Driven against the real `text` type, not a patched
    one, both readers now take the same path. Positive control in the same
    test: the two declared types do coerce, so DNA `u` is still read as `T`."""
    from cogent3 import get_moltype

    assert get_moltype("text").coerce_to is None
    assert all(get_moltype(m).coerce_to is not None for m in alignment.MOLTYPES)

    rows = {"a": "acgU", "b": "ACGT"}
    assert alignment._as_engine_reads(rows, "text") == rows
    assert alignment._accepts("text", "u") is True
    assert alignment._as_engine_reads(rows, "dna") == {"a": "ACGT", "b": "ACGT"}
    assert alignment._accepts("dna", "u") is True
