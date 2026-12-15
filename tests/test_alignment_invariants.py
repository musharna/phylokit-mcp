"""Invariants of `alignment.py`, table-driven.

hypothesis is not a locked dependency here (see `test_fuzz_properties.py`), so
the tables are fixed: hand-picked edge rows, plus alignments drawn from a
seeded `random.Random`, the same on every run. Each invariant is one a caller
relies on without checking: the FASTA reader returns what was written, the
signal count does not depend on row order, column order, case or naming, the
duplicate groups partition the taxa, the refusal for no signal is exactly a
signal count of zero, the size limits sit where `capabilities` says, and the
character check accepts exactly the characters cogent3 stores as written.
"""

from __future__ import annotations

import random

import pytest

from phylokit_mcp.alignment import (
    MAX_SITES,
    MAX_TAXA,
    MIN_TAXA,
    MOLTYPES,
    AlignmentError,
    duplicate_groups,
    parse_fasta,
    parsimony_informative,
    require_phylogenetic_signal,
    summarise,
    to_cogent3,
    unrecognised_characters,
    validate,
)

DNA_CHARS = "ACGTUacgtuN-?RY"
PROTEIN_CHARS = "ACDEFGHIKLMNPQRSTVWYacdXBZ-?"


def _random_alignments(chars: str, n: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        n_taxa = rng.randint(MIN_TAXA, 9)
        n_sites = rng.randint(1, 30)
        # Draw from a few templates so that duplicates and shared states are
        # common, not the vanishing case uniform draws would make them.
        templates = ["".join(rng.choice(chars) for _ in range(n_sites)) for _ in "ab"]
        rows = {}
        for i in range(n_taxa):
            row = list(rng.choice(templates))
            for _ in range(rng.randint(0, 3)):
                row[rng.randrange(n_sites)] = rng.choice(chars)
            rows[f"t{i}"] = "".join(row)
        out.append(rows)
    return out


EDGE_DNA = [
    {"a": "A", "b": "A", "c": "C", "d": "C"},
    {"a": "AAAA", "b": "AAAA", "c": "AAAA", "d": "AAAA"},
    {"a": "----", "b": "NNNN", "c": "????", "d": "RYRY"},
    {"a": "TTCC", "b": "uuGG", "c": "CCtt", "d": "GGUU"},
    {"a": "acgt", "b": "ACGT", "c": "AcGt", "d": "tgca", "e": "TGCA"},
]
DNA_TABLE = EDGE_DNA + _random_alignments(DNA_CHARS, 60, seed=11)
PROTEIN_TABLE = _random_alignments(PROTEIN_CHARS, 40, seed=12)
TABLE = [(s, "dna") for s in DNA_TABLE] + [(s, "protein") for s in PROTEIN_TABLE]
IDS = [f"{m}-{i}" for i, (_, m) in enumerate(TABLE)]


def _columns_reversed(seqs: dict[str, str]) -> dict[str, str]:
    return {nm: s[::-1] for nm, s in seqs.items()}


def _rows_reversed(seqs: dict[str, str]) -> dict[str, str]:
    return dict(reversed(list(seqs.items())))


def _swapcase(seqs: dict[str, str]) -> dict[str, str]:
    return {nm: s.swapcase() for nm, s in seqs.items()}


# ------------------------------------------------------------ parse_fasta


@pytest.mark.parametrize(
    "layout",
    ["plain", "wrapped", "crlf", "blank_lines", "descriptions", "bom", "indented"],
)
@pytest.mark.parametrize("seqs", DNA_TABLE[:20])
def test_fasta_written_any_common_way_reads_back_unchanged_and_in_order(seqs, layout):
    def record(nm: str, s: str) -> str:
        if layout == "wrapped":
            body = "\n".join(s[i : i + 7] for i in range(0, len(s), 7))
        else:
            body = s
        header = f">{nm} some description" if layout == "descriptions" else f">{nm}"
        if layout == "indented":
            return f"  {header}  \n  {body}\t\n"
        return f"{header}\n{body}\n"

    text = "".join(record(nm, s) for nm, s in seqs.items())
    if layout == "crlf":
        text = text.replace("\n", "\r\n")
    elif layout == "blank_lines":
        text = "\n\n" + text.replace("\n>", "\n\n\n>") + "\n\n"
    elif layout == "bom":
        text = "﻿" + text
    parsed = parse_fasta(text)
    assert parsed == seqs
    assert list(parsed) == list(seqs)


# ------------------------------------------------------------ parsimony_informative


@pytest.mark.parametrize(("seqs", "moltype"), TABLE, ids=IDS)
def test_the_signal_count_is_bounded_and_ignores_order_case_and_names(seqs, moltype):
    n = parsimony_informative(seqs, moltype)
    n_sites = len(next(iter(seqs.values())))
    assert 0 <= n <= n_sites
    assert parsimony_informative(_rows_reversed(seqs), moltype) == n
    assert parsimony_informative(_columns_reversed(seqs), moltype) == n
    assert parsimony_informative(_swapcase(seqs), moltype) == n
    renamed = {f"x{i}": s for i, s in enumerate(seqs.values())}
    assert parsimony_informative(renamed, moltype) == n
    # Columns are counted independently: the alignment twice over has twice
    # the signal, and a constant column adds none.
    doubled = {nm: s + s for nm, s in seqs.items()}
    assert parsimony_informative(doubled, moltype) == 2 * n
    constant = {nm: s + "A" for nm, s in seqs.items()}
    assert parsimony_informative(constant, moltype) == n


@pytest.mark.parametrize("seqs", DNA_TABLE)
def test_dna_signal_does_not_see_the_difference_between_t_and_u(seqs):
    as_u = {nm: s.replace("T", "U").replace("t", "u") for nm, s in seqs.items()}
    as_t = {nm: s.replace("U", "T").replace("u", "t") for nm, s in seqs.items()}
    n = parsimony_informative(seqs, "dna")
    assert parsimony_informative(as_u, "dna") == n
    assert parsimony_informative(as_t, "dna") == n
    assert duplicate_groups(as_u, "dna") == duplicate_groups(seqs, "dna")


def test_the_signal_count_matches_a_column_by_column_count():
    """Ground truth written out by hand, so the invariants above are not
    satisfied by a function that returns 0 for everything."""
    seqs = {
        "a": "AAAACt-N",
        "b": "AACCCT-N",
        "c": "ACGGGU-N",
        "d": "ACGTGt-N",
    }
    # cols: AAAA const | AACC inf | ACGG single-pair | ACGT none |
    #       CCGG inf | tTUt const once U is read as T | gaps | ambiguity
    assert parsimony_informative(seqs, "dna") == 2


# ------------------------------------------------------------ duplicate_groups


@pytest.mark.parametrize(("seqs", "moltype"), TABLE, ids=IDS)
def test_duplicate_groups_are_a_sorted_partition_of_equal_rows(seqs, moltype):
    groups = duplicate_groups(seqs, moltype)
    members = [nm for g in groups for nm in g]
    assert len(members) == len(set(members))
    assert set(members) <= set(seqs)
    assert all(len(g) >= 2 and g == sorted(g) for g in groups)
    assert [g[0] for g in groups] == sorted(g[0] for g in groups)
    # Members of a group are equal as cogent3 stores them; a taxon outside
    # every group equals no other.
    # `to_dict`, not `get_seq`: the latter drops gaps and missing data.
    stored = to_cogent3(seqs, moltype).to_dict()
    for g in groups:
        assert len({stored[nm] for nm in g}) == 1
    singles = [nm for nm in seqs if nm not in members]
    assert len({stored[nm] for nm in singles}) == len(singles)
    assert not {stored[nm] for nm in singles} & {stored[g[0]] for g in groups}
    assert duplicate_groups(_rows_reversed(seqs), moltype) == groups


def test_unvalidated_rows_are_measured_without_a_codec_error():
    """`summarise` also describes rows nothing has validated (a Python
    caller's), so a lone surrogate, which has no UTF-8 form, is carried
    through the engine-reading step unchanged rather than raised as the
    codec's error. Positive control: it is still compared as itself."""
    rows = {"a": "\ud800ACGT", "b": "\ud800acgt", "c": "\udcffACGT", "d": "AACGT"}
    assert duplicate_groups(rows) == [["a", "b"]]
    assert summarise(rows).n_parsimony_informative == 0


# ------------------------------------------------------------ summarise


@pytest.mark.parametrize(("seqs", "moltype"), TABLE, ids=IDS)
def test_summarise_is_the_sum_of_its_parts(seqs, moltype):
    stats = summarise(seqs, moltype)
    assert stats.n_taxa == len(seqs)
    assert stats.n_sites == len(next(iter(seqs.values())))
    assert stats.moltype == moltype
    assert stats.n_parsimony_informative == parsimony_informative(seqs, moltype)
    assert stats.duplicate_sequences == duplicate_groups(seqs, moltype)
    assert 0.0 <= stats.fraction_gaps <= 1.0
    missing = sum(s.count("-") + s.count("?") for s in seqs.values())
    assert stats.fraction_gaps == round(missing / (stats.n_taxa * stats.n_sites), 4)


# ------------------------------------------------------------ the signal refusal


@pytest.mark.parametrize(("seqs", "moltype"), TABLE, ids=IDS)
def test_the_no_signal_refusal_is_exactly_a_signal_count_of_zero(seqs, moltype):
    if parsimony_informative(seqs, moltype) == 0:
        with pytest.raises(AlignmentError, match="no phylogenetic signal"):
            require_phylogenetic_signal(seqs, moltype)
    else:
        require_phylogenetic_signal(seqs, moltype)


def test_the_table_exercises_both_sides_of_the_signal_refusal():
    counts = [parsimony_informative(s, m) for s, m in TABLE]
    assert sum(c == 0 for c in counts) >= 5
    assert sum(c > 0 for c in counts) >= 20
    assert sum(bool(duplicate_groups(s, m)) for s, m in TABLE) >= 10


# ------------------------------------------------------------ validate's limits


def _rows(n_taxa: int, n_sites: int) -> dict[str, str]:
    return {f"t{i}": "ACGT"[i % 4] * n_sites for i in range(n_taxa)}


@pytest.mark.parametrize(
    ("n_taxa", "n_sites", "refusal"),
    [
        (MIN_TAXA - 1, 10, "Need at least"),
        (MIN_TAXA, 10, None),
        (MAX_TAXA, 10, None),
        (MAX_TAXA + 1, 10, "caps at"),
        (MIN_TAXA, 0, "zero sites"),
        (MIN_TAXA, 1, None),
        (MIN_TAXA, MAX_SITES, None),
        (MIN_TAXA, MAX_SITES + 1, "caps at"),
    ],
)
def test_validate_limits_sit_exactly_at_the_published_bounds(n_taxa, n_sites, refusal):
    if refusal is None:
        validate(_rows(n_taxa, n_sites))
    else:
        with pytest.raises(AlignmentError, match=refusal):
            validate(_rows(n_taxa, n_sites))


@pytest.mark.parametrize(
    "name",
    ["a b", "a,b", "a:b", "a;b", "a(b", "a)b", "a'b", "a[b]", "é", "a\tb", "", "a\n"],
)
def test_a_name_outside_the_newick_safe_set_is_refused_and_a_safe_one_passes(name):
    rows = _rows(MIN_TAXA, 4)
    with pytest.raises(AlignmentError, match="unsafe in Newick"):
        validate({**rows, name: "ACGT"})
    validate({**rows, "A.b-c_9": "ACGT"})


# ------------------------------------------------------------ the character check


@pytest.mark.parametrize("moltype", MOLTYPES)
def test_the_character_check_accepts_exactly_what_cogent3_stores_as_written(
    moltype,
):
    """`unrecognised_characters` exists so the caller's data reaches the engine
    as written, or is refused by name. Driven against cogent3 itself, for every
    ASCII character: an accepted one is stored as itself (upper-cased; U as T
    in DNA); a refused one is either refused by cogent3 too or stored as some
    other state. Every non-ASCII character is refused (scanned in full when
    the fix was made; a sample here)."""
    accepted = []
    for ch in map(chr, range(128)):
        rows = {f"t{i}": "AAA" + ch for i in range(MIN_TAXA)}
        try:
            stored = to_cogent3(rows, moltype).to_dict()["t0"][3:]
        except AlignmentError:
            stored = None
        written = ch.upper()
        if moltype == "dna" and written == "U":
            written = "T"
        if unrecognised_characters({ch}, moltype):
            assert stored != written, repr(ch)
        else:
            assert stored == written, repr(ch)
            accepted.append(ch)
    # Positive control: the alphabet itself, in both cases, is accepted.
    assert set("ACGTNacgtn-?") <= set(accepted)
    sample = {chr(c) for c in range(0x80, 0x11000, 97)} | {"\ufeff", "\u00e9"}
    assert unrecognised_characters(sample, moltype) == sample
