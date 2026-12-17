"""msa.py against its own contract: what it promises about MAFFT's lifetime,
its failures and its output, each checked against the real binary.

Four defects were found by a review of this module, each pinned here by a test
that failed on the code before its fix:

- The 600 s cap killed only `mafft`, which is a shell script. The aligner stage
  it was running (`disttbfast`, `tbfast`, ...) kept going with no parent, and
  MAFFT's own scratch directory in $TMPDIR, which holds a copy of the caller's
  sequences, was never removed.
- A `mafft` on PATH that could not be started (its interpreter missing, a file
  that is not a program) raised the OS's own error, which crashed
  `capabilities` instead of being reported in `aligner_error`; output that is
  not UTF-8 did the same through the codec.
- MAFFT 7.505 truncates names longer than 245 characters, so input the tree
  tools accept was reported as a MAFFT crash ("names or order were not
  preserved").
- A name with a trailing newline passed the Newick-safe name check, because
  `re.match` lets `$` match before a final newline.

The stand-ins on PATH reach states a working MAFFT never enters; each test that
uses one also drives the real binary.
"""

from __future__ import annotations

import os
import random
import shutil
import stat
import tempfile
import time
from pathlib import Path

import pytest

from phylokit_mcp import msa
from phylokit_mcp.alignment import AlignmentError, parse_fasta
from phylokit_mcp.server import align_sequences, capabilities


def _stand_in(d: Path, body: str, shebang: str = "#!/bin/sh") -> str:
    d.mkdir(parents=True, exist_ok=True)
    exe = d / "mafft"
    exe.write_text(f"{shebang}\n{body}")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return str(d)


def _alive(pid: int) -> bool:
    """Running, as opposed to gone or a zombie awaiting its reaper."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state != "Z"


def _wait_until_dead(pids: list[int], deadline_s: float) -> list[int]:
    """Poll until every pid is dead or the deadline passes; return survivors."""
    end = time.monotonic() + deadline_s
    while True:
        alive = [p for p in pids if _alive(p)]
        if not alive or time.monotonic() > end:
            return alive
        time.sleep(0.05)


def _stage(log: Path) -> str:
    """A shell line for a stand-in's aligner stage: it records its pid, would
    run for 20 s, then records that it finished.

    Its output is detached from MAFFT's pipes, as a stage writing to its
    scratch files is, so killing only the `mafft` script does not hold the
    call open until the stage ends: the stage is seen still running. If the
    call is held open instead (nothing killed at all), the stage reaches its
    end and leaves `finished`. Either way the test fails; only killing the
    whole group passes it.
    """
    return (
        f'/bin/sh -c \'echo $$ > "{log}/stage"; /bin/sleep 20; '
        f'echo done > "{log}/finished"\' > /dev/null 2>&1\n'
    )


@pytest.fixture
def private_tmpdir(monkeypatch, tmp_path):
    """$TMPDIR, and Python's cached copy of it, pointed at an empty directory,
    so anything left behind by an alignment is visible as an entry in it."""
    base = tmp_path / "tmpdir"
    base.mkdir()
    monkeypatch.setenv("TMPDIR", str(base))
    monkeypatch.setattr(tempfile, "tempdir", str(base))
    return base


# --------------------------------------------------------------------------
# 1. The timeout ends MAFFT's whole process tree and leaves no scratch
# --------------------------------------------------------------------------


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_the_timeout_kills_the_aligner_stage_not_only_the_mafft_script(
    monkeypatch, tmp_path, private_tmpdir
):
    """Real MAFFT is a shell script that runs each stage as a child and keeps
    its scratch in `mktemp -d` under $TMPDIR. The stand-in does the same, with
    a stage that would run for 20 s."""
    log = tmp_path / "log"
    log.mkdir()
    body = (
        f"scratch=$({shutil.which('mktemp')} -d -t mafft.XXXXXXXXXX)\n"
        f'echo "$scratch" > "{log}/scratch"\n' + _stage(log)
    )
    seqs = {"a": "ACGTACGTAC", "b": "ACGTACTAC"}
    stage: list[int] = []
    try:
        with monkeypatch.context() as m:
            m.setenv("PATH", _stand_in(tmp_path / "slow", body))
            m.setattr(msa, "TIMEOUT_SECONDS", 1)
            with pytest.raises(AlignmentError, match="did not finish within 1 s"):
                msa.align(seqs)
        stage = [int((log / "stage").read_text())]
        assert _wait_until_dead(stage, 10) == [], "the aligner stage outlived the cap"
        assert not (log / "finished").exists(), "the stage ran to its end"
        assert not Path((log / "scratch").read_text().strip()).exists()
        assert list(private_tmpdir.iterdir()) == [], "the call left files behind"
    finally:
        for pid in stage:
            if _alive(pid):
                os.kill(pid, 9)

    # Positive control: the real binary on the same input finishes, under the
    # shipped cap, and leaves nothing behind either.
    aligned = msa.align(seqs)
    assert {nm: r.replace("-", "") for nm, r in aligned.items()} == seqs
    assert list(private_tmpdir.iterdir()) == []


def test_a_real_mafft_cut_off_by_the_cap_leaves_no_scratch(monkeypatch, private_tmpdir):
    """The real binary, stopped mid-run. Before the fix its `mafft.XXXXXXXXXX`
    directory, with a copy of every input sequence in it, stayed in $TMPDIR
    for good after each timeout."""
    rng = random.Random(0)
    anc = "".join(rng.choice("ACGT") for _ in range(8000))
    big = {
        f"s{i}": "".join(c if rng.random() > 0.3 else rng.choice("ACGT") for c in anc)
        for i in range(150)
    }
    with monkeypatch.context() as m:
        m.setattr(msa, "TIMEOUT_SECONDS", 0.5)
        with pytest.raises(AlignmentError, match="did not finish within 0.5 s"):
            msa.align(big)
    assert list(private_tmpdir.iterdir()) == []

    # Positive control: a small input finishes and is still checked as before.
    small = {"a": "ACGTACGTAC", "b": "ACGTACTAC"}
    assert {k: v.replace("-", "") for k, v in msa.align(small).items()} == small
    assert list(private_tmpdir.iterdir()) == []


# --------------------------------------------------------------------------
# 2. A MAFFT that cannot be started, or prints bytes that are not text
# --------------------------------------------------------------------------


def test_a_mafft_that_cannot_be_started_is_reported_not_raised(monkeypatch, tmp_path):
    """`shutil.which` finds an executable file; whether it runs is another
    question. A script whose interpreter is gone made Popen raise
    FileNotFoundError naming the script, which exists, and `capabilities`, the
    tool a caller runs to find out what is wrong, crashed on it."""
    real_path = os.environ["PATH"]
    broken = _stand_in(tmp_path / "broken", "", shebang="#!/nonexistent/sh")
    monkeypatch.setenv("PATH", broken)

    caps = capabilities()
    assert caps["aligner_version"] is None
    assert caps["aligner_error"].startswith(f"`{broken}/mafft` could not be started: ")
    assert caps["engine_version"]
    with pytest.raises(msa.MafftFailedError, match="could not be started"):
        msa.align({"a": "ACGTACGTAC", "b": "ACGTACTAC"})

    # Positive control: the real binary is read, and aligns, as before.
    monkeypatch.setenv("PATH", real_path)
    caps = capabilities()
    assert caps["aligner_version"].startswith("v") and caps["aligner_error"] is None
    assert msa.align({"a": "ACGTACGTAC", "b": "ACGTACTAC"})["b"].count("-") == 1


def test_output_that_is_not_utf8_is_read_not_a_codec_crash(monkeypatch, tmp_path):
    real_path = os.environ["PATH"]
    monkeypatch.setenv(
        "PATH", _stand_in(tmp_path / "bytes", "printf '\\377v7.0\\n' >&2\n")
    )
    assert msa.mafft_version() == "�v7.0"
    assert capabilities()["aligner_error"] is None

    # The same bytes in a row of an alignment: a named failure, not a codec one.
    monkeypatch.setenv(
        "PATH",
        _stand_in(tmp_path / "bytes2", "printf '>s0\\nAC\\377T\\n>s1\\nACG\\n'\n"),
    )
    with pytest.raises(msa.MafftFailedError, match="'a'.*altered or dropped"):
        msa.align({"a": "ACGT", "b": "ACG"})

    monkeypatch.setenv("PATH", real_path)
    assert msa.mafft_version().startswith("v")


# --------------------------------------------------------------------------
# 3. Names MAFFT would rewrite never reach it
# --------------------------------------------------------------------------


@pytest.mark.parametrize("length", [245, 246, 300, 2000])
def test_names_of_any_length_come_back_unchanged(length):
    seqs = {"x" * length: "ACGTACGTAC", "y" * length: "ACGTACTAC", "z": "ACGTTAC"}
    aligned = msa.align(seqs)
    assert list(aligned) == list(seqs)
    assert {nm: r.replace("-", "") for nm, r in aligned.items()} == seqs
    assert len({len(r) for r in aligned.values()}) == 1


def test_a_long_name_survives_align_sequences_end_to_end():
    name = "taxon_" + "a" * 300
    fasta = f">{name}\nACGTACGTAC\n>b\nACGTACTAC\n"
    rows = parse_fasta(align_sequences(fasta)["fasta"])
    assert list(rows) == [name, "b"]
    assert rows[name] == "ACGTACGTAC"


def test_mafft_is_given_stand_in_names_and_the_callers_names_are_restored(
    monkeypatch, tmp_path
):
    """What MAFFT is handed: numbered records in input order, never a caller's
    name, so nothing it does to a name can reach the result."""
    log = tmp_path / "log"
    log.mkdir()
    real = shutil.which("mafft")
    assert real
    shim = _stand_in(
        tmp_path / "shim",
        f'for a in "$@"; do last="$a"; done\ncp "$last" "{log}/input"\n'
        f'exec "{real}" "$@"\n',
    )
    monkeypatch.setenv("PATH", shim + os.pathsep + os.environ["PATH"])
    seqs = {"zeta": "ACGTACGTAC", "alpha": "ACGTACTAC", "mid": "ACGTTAC"}
    aligned = msa.align(seqs)
    assert (log / "input").read_text() == (
        ">s0\nACGTACGTAC\n>s1\nACGTACTAC\n>s2\nACGTTAC\n"
    )
    assert list(aligned) == ["zeta", "alpha", "mid"]
    assert {nm: r.replace("-", "") for nm, r in aligned.items()} == seqs


# --------------------------------------------------------------------------
# 4. The name check covers the whole name
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["a\n", "a\r\n", "\na", "a b", "a\t"])
def test_a_name_with_a_line_break_or_space_is_refused(name):
    with pytest.raises(AlignmentError) as exc:
        msa.validate_unaligned({name: "ACGT", "b": "ACGA"})
    assert str(exc.value) == (
        f"Sequence name {name!r} contains characters that are unsafe in Newick "
        "(the tree format uses ,:;() as syntax). Use letters, digits, "
        "underscore, dot or hyphen."
    )
    # Positive control: the same name without the whitespace passes.
    assert (
        msa.validate_unaligned({name.strip().replace(" ", "_"): "ACGT", "b": "ACGA"})
        is None
    )


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_an_interrupted_call_also_ends_the_aligner_stage(monkeypatch, tmp_path):
    """Not only the cap: any exception that leaves the wait (a signal, a
    cancelled call) takes MAFFT's process group with it."""
    import signal

    class Cancelled(BaseException):
        pass

    def cancel(signum, frame):
        raise Cancelled

    log = tmp_path / "log"
    log.mkdir()
    body = _stage(log)
    monkeypatch.setenv("PATH", _stand_in(tmp_path / "slow", body))
    previous = signal.signal(signal.SIGALRM, cancel)
    stage: list[int] = []
    try:
        signal.setitimer(signal.ITIMER_REAL, 1.0)
        with pytest.raises(Cancelled):
            msa.align({"a": "ACGTACGTAC", "b": "ACGTACTAC"})
        stage = [int((log / "stage").read_text())]
        assert _wait_until_dead(stage, 10) == []
        assert not (log / "finished").exists(), "the stage ran to its end"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        for pid in stage:
            if _alive(pid):
                os.kill(pid, 9)


# --------------------------------------------------------------------------
# Invariants, table-driven (hypothesis is not a dev dependency of this repo)
# --------------------------------------------------------------------------

_RNG = random.Random(7)
_ANC = "".join(_RNG.choice("ACGT") for _ in range(400))
_PROT = "".join(_RNG.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(150))

# (id, sequences, molecule type): every row is input validate_unaligned accepts.
ACCEPTED = [
    ("two_minimal", {"a": "A", "b": "C"}, "dna"),
    ("upper", {"a": "ACGTACGTAC", "b": "ACGTACTAC", "c": "ACGGTACTAC"}, "dna"),
    ("lower", {"a": "acgtacgtac", "b": "acgtactac"}, "dna"),
    ("mixed_case", {"a": "ACgtACGTac", "b": "acGTacTAC"}, "dna"),
    ("iupac", {"a": "ACGTRYKMSWBDHVN", "b": "ACGTRYKMSWBDHN"}, "dna"),
    ("rna_u", {"a": "ACGUACGUAC", "b": "ACGUACGAC"}, "dna"),
    ("all_n", {"a": "NNNN", "b": "NNN"}, "dna"),
    ("duplicates", {"a": _ANC[:60], "b": _ANC[:60], "c": _ANC[:60]}, "dna"),
    ("one_residue_vs_long", {"a": "G", "b": _ANC}, "dna"),
    (
        "indels",
        {
            "a": _ANC,
            "b": _ANC[:100] + _ANC[130:],
            "c": _ANC[:300] + "GATTACA" + _ANC[300:],
        },
        "dna",
    ),
    ("name_charset", {"A.b-c_9": "ACGTACGT", "0": "ACGTAGT", "-x": "ACGAGT"}, "dna"),
    ("long_names", {"n" * 400: "ACGTACGTAC", "m" * 400: "ACGTACTAC"}, "dna"),
    ("s_labels_as_names", {"s1": "ACGTACGTAC", "s0": "ACGTACTAC"}, "dna"),
    ("protein", {"a": _PROT, "b": _PROT[:40] + _PROT[55:], "c": _PROT[5:]}, "protein"),
    ("protein_odd", {"a": "ACDUXBZ", "b": "ACDXBZ"}, "protein"),
    ("protein_lower", {"a": "mkvlaag", "b": "mkvaag"}, "protein"),
    ("dna_as_protein", {"a": "ACGTACGTAC", "b": "ACGTACTAC"}, "protein"),
    (
        "at_taxon_cap",
        {f"t{i}": _ANC[i % 7 : 40 + i % 5] for i in range(msa.MAX_TAXA)},
        "dna",
    ),
]


@pytest.mark.parametrize(
    ("seqs", "moltype"),
    [(s, m) for _, s, m in ACCEPTED],
    ids=[i for i, _, _ in ACCEPTED],
)
def test_accepted_input_comes_back_as_an_alignment_of_itself(seqs, moltype):
    """What validate_unaligned accepts, align returns: same names in the same
    order, rows of one length, each row the input with only '-' added, and the
    same answer twice (single-threaded, so not scheduling-dependent)."""
    assert msa.validate_unaligned(seqs, moltype) is None
    aligned = msa.align(seqs, moltype)
    assert list(aligned) == list(seqs)
    (width,) = {len(r) for r in aligned.values()}
    assert width >= max(len(s) for s in seqs.values())
    for nm, row in aligned.items():
        assert row.replace("-", "") == seqs[nm]
        assert set(row) - set(seqs[nm]) <= {"-"}
    assert msa.align(seqs, moltype) == aligned


# (id, sequences, molecule type, the refusal's opening words)
REFUSED = [
    ("none", {}, "dna", "Need at least 2 sequences to align, got 0."),
    ("one", {"a": "ACGT"}, "dna", "Need at least 2 sequences to align, got 1."),
    (
        "over_cap",
        {f"t{i}": "ACGT" for i in range(msa.MAX_TAXA + 1)},
        "dna",
        "Got 201 sequences",
    ),
    ("bad_moltype", {"a": "ACGT", "b": "ACG"}, "rna", "Unknown sequence_type 'rna'"),
    ("comma_name", {"a,b": "ACGT", "c": "ACG"}, "dna", "Sequence name 'a,b'"),
    ("unicode_name", {"é": "ACGT", "c": "ACG"}, "dna", "Sequence name 'é'"),
    ("fullwidth_digit_name", {"１": "ACGT", "c": "ACG"}, "dna", "Sequence name '１'"),
    ("empty_row", {"a": "ACGT", "b": ""}, "dna", "Sequence 'b' is empty."),
    (
        "over_sites",
        {"a": "A" * (msa.MAX_SITES + 1), "b": "A"},
        "dna",
        "Sequence 'a' is 100001",
    ),
    (
        "dash",
        {"a": "AC-GT", "b": "ACG"},
        "dna",
        "Input contains gap or missing-data characters ['-']",
    ),
    (
        "dot",
        {"a": "AC.GT", "b": "ACG"},
        "dna",
        "Input contains gap or missing-data characters ['.']",
    ),
    (
        "question",
        {"a": "AC?GT", "b": "ACG"},
        "protein",
        "Input contains gap or missing-data characters ['?']",
    ),
    # M, K and V are IUPAC nucleotide codes; L is not.
    (
        "protein_in_dna",
        {"a": "MKVL", "b": "MKV"},
        "dna",
        "Unrecognised characters for dna: ['L']",
    ),
    (
        "stop",
        {"a": "MKV*", "b": "MKV"},
        "protein",
        "Unrecognised characters for protein: ['*']",
    ),
    (
        "space_inside",
        {"a": "AC GT", "b": "ACG"},
        "dna",
        "Unrecognised characters for dna: [' ']",
    ),
    (
        "unicode_residue",
        {"a": "ACGTé", "b": "ACG"},
        "dna",
        "Unrecognised characters for dna: ['é']",
    ),
    (
        "surrogate",
        {"a": "ACG\udcff", "b": "ACG"},
        "dna",
        "Unrecognised characters for dna: ['\\udcff']",
    ),
]


@pytest.mark.parametrize(
    ("seqs", "moltype", "opening"),
    [(s, m, o) for _, s, m, o in REFUSED],
    ids=[i for i, *_ in REFUSED],
)
def test_refused_input_is_an_alignment_error_and_never_reaches_mafft(
    seqs, moltype, opening, monkeypatch, tmp_path
):
    """A refusal is an AlignmentError (the server's refusal type) with its
    reason first, and it is made before MAFFT is started: a stand-in that
    records being run is never run."""
    ran = tmp_path / "ran"
    real_path = os.environ["PATH"]
    monkeypatch.setenv("PATH", _stand_in(tmp_path / "rec", f'echo x > "{ran}"\n'))
    with pytest.raises(AlignmentError) as exc:
        msa.align(seqs, moltype)
    assert type(exc.value) is AlignmentError
    assert str(exc.value).startswith(opening)
    assert not ran.exists()
    # Positive control: the stand-in does record a run, and the real binary
    # aligns a well-formed pair under the same molecule type.
    with pytest.raises(msa.MafftFailedError):
        msa.align({"a": "ACGT", "b": "ACG"})
    assert ran.exists()
    monkeypatch.setenv("PATH", real_path)
    good = "protein" if moltype == "protein" else "dna"
    assert msa.align({"a": "ACGTA", "b": "ACGA"}, good)["b"].count("-") == 1


@pytest.mark.parametrize("moltype", ["dna", "protein"])
def test_the_options_are_fixed_and_name_the_molecule_type(moltype):
    args = msa.mafft_args(moltype)
    assert args[:-1] == ["--auto", "--thread", "1", "--preservecase", "--inputorder"]
    assert args[-1] == {"dna": "--nuc", "protein": "--amino"}[moltype]
    assert args == msa.mafft_args(moltype) and args is not msa.mafft_args(moltype)
