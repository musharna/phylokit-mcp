"""Multiple sequence alignment, by handing unaligned sequences to MAFFT.

IQ-TREE arrives as a wheel (piqtree). MAFFT does not: it is a system binary, so
it is located on PATH at call time and its absence is a refusal that names the
fix, not an import error at startup — the five tree tools must keep working on
a machine that has no aligner.

Sequences reach MAFFT through a file in a private temporary directory and the
command is an argument list. Nothing the caller supplies is ever part of a
command line.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

from .alignment import (
    _NAME_OK,
    MAX_SITES,
    MAX_TAXA,
    MOLTYPES,
    AlignmentError,
    parse_fasta,
    stop_codon_hint,
    unrecognised_characters,
)

# MAFFT needs two sequences to have anything to align. This is deliberately
# lower than alignment.MIN_TAXA (4): a pairwise alignment is a legitimate
# result, it just cannot go on to `infer_tree`, and the tool says so.
MIN_SEQUENCES = 2
# The server is synchronous, so an alignment that does not finish is a hung
# server. The cap is reported as a refusal rather than left to the client.
TIMEOUT_SECONDS = 600
# `mafft --version` is instant on a working install; this bounds a broken one.
VERSION_TIMEOUT_SECONDS: float = 30
# Gap and missing-data symbols. MAFFT strips '-' from its input silently, which
# would make "the output, degapped, equals the input" false for a reason the
# caller never sees, so they are refused up front instead.
_GAP_CHARS = set("-.?")

_MOLTYPE_FLAG = {"dna": "--nuc", "protein": "--amino"}

# `{tool}` is the tool the caller called: `map_positions` aligns unaligned
# input through `align` too, and its refusal must not name another tool.
_INSTALL_HINT = (
    "{tool} needs the MAFFT binary on PATH and it was not found. "
    "Install it with `apt install mafft`, `brew install mafft` or "
    "`conda install -c bioconda mafft`, then restart the server. The tree tools "
    "do not need it and keep working without it."
)


class MafftUnavailableError(ValueError):
    """MAFFT is not installed. A refusal: the message is the instruction."""


class MafftFailedError(RuntimeError):
    """MAFFT ran and did not produce a usable alignment. A crash, not a refusal."""


def find_mafft() -> str | None:
    return shutil.which("mafft")


def _run(
    cmd: list[str],
    timeout: float,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run `cmd` in a process group of its own, and end the whole group on any
    exit that is not its own.

    `mafft` is a shell script, and the aligner proper runs as its child.
    `subprocess.run(timeout=...)` kills only the process it started, so on a
    timeout the script died and the aligner stage ran on without a parent.
    SIGKILL also stops the script's own cleanup of its scratch directory, so
    `align` has MAFFT create that directory inside its private one.

    A program that cannot be started, or whose output is not UTF-8, is the
    same fault as one that crashes, so both are a `MafftFailedError` rather
    than the OS's or the codec's own error, which `capabilities` cannot report.
    """
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            cwd=cwd,
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        raise MafftFailedError(f"`{cmd[0]}` could not be started: {exc}") from exc
    with proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except BaseException:
            # The leader is not reaped until communicate() below, so its pid
            # still names this group. ProcessLookupError means no member is
            # left; PermissionError is reportedly what macOS returns when only
            # zombies are (not verified here: Linux only). Neither leaves
            # anything to kill, and either would otherwise replace the
            # exception being handled.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def mafft_version() -> str | None:
    """MAFFT's own version string, or None when it is not installed."""
    exe = find_mafft()
    if exe is None:
        return None
    # `mafft --version` writes to STDERR, and exits 0 on some builds and 1 on
    # others, so neither the stream nor the status is assumed.
    try:
        done = _run([exe, "--version"], VERSION_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise MafftFailedError(
            f"`{exe} --version` did not answer within {VERSION_TIMEOUT_SECONDS} s."
        ) from exc
    text = (done.stderr + done.stdout).strip()
    if not text:
        raise MafftFailedError(
            f"`{exe} --version` printed nothing (exit {done.returncode})."
        )
    return text.splitlines()[0]


def validate_unaligned(seqs: dict[str, str], moltype: str = "dna") -> None:
    """Reject input MAFFT would accept and answer meaninglessly.

    MAFFT exits 0 on a single sequence and returns it unchanged, so the count
    check has to live here: the engine will not make it.
    """
    if moltype not in MOLTYPES:
        raise AlignmentError(
            f"Unknown sequence_type {moltype!r}. Valid: {list(MOLTYPES)}."
        )
    if len(seqs) < MIN_SEQUENCES:
        raise AlignmentError(
            f"Need at least {MIN_SEQUENCES} sequences to align, got {len(seqs)}."
        )
    if len(seqs) > MAX_TAXA:
        raise AlignmentError(
            f"Got {len(seqs)} sequences; this server caps at {MAX_TAXA}."
        )
    for nm, s in seqs.items():
        # fullmatch: the whole name, a final newline included, must be
        # allowed characters.
        if not _NAME_OK.fullmatch(nm):
            raise AlignmentError(
                f"Sequence name {nm!r} contains characters that are unsafe in Newick "
                "(the tree format uses ,:;() as syntax). Use letters, digits, "
                "underscore, dot or hyphen."
            )
        if not s:
            raise AlignmentError(f"Sequence {nm!r} is empty.")
        if len(s) > MAX_SITES:
            raise AlignmentError(
                f"Sequence {nm!r} is {len(s)} residues; this server caps at "
                f"{MAX_SITES}."
            )

    present = {c for s in seqs.values() for c in s}
    gaps = present & _GAP_CHARS
    if gaps:
        raise AlignmentError(
            f"Input contains gap or missing-data characters {sorted(gaps)}. "
            "align_sequences takes UNALIGNED sequences; remove the gaps first. "
            "If the sequences are already aligned, pass them to infer_tree as "
            "they are."
        )
    # The same alphabet infer_tree accepts, not a second copy of it: MAFFT
    # happily aligns `*` (stop) or `J`, and the output then carried
    # ready_for_infer_tree=True into a call that could not parse it.
    bad = unrecognised_characters(present, moltype)
    if bad:
        hint = (
            " If these are protein sequences, pass sequence_type='protein': the "
            "molecule type is declared, never guessed."
            if moltype == "dna"
            else ""
        )
        raise AlignmentError(
            f"Unrecognised characters for {moltype}: {sorted(bad)[:8]}.{hint}"
            f"{stop_codon_hint(bad)}"
        )


def mafft_args(moltype: str) -> list[str]:
    """The options, without the executable or the input path.

    `--thread 1` for the same reason engine.py pins OMP_NUM_THREADS: a result
    that depends on scheduling is not reproducible. The molecule flag is passed
    explicitly so MAFFT never sniffs it. `--preservecase` and `--inputorder`
    keep the output comparable to the input, which `align` then checks.
    """
    return [
        "--auto",
        "--thread",
        "1",
        "--preservecase",
        "--inputorder",
        _MOLTYPE_FLAG[moltype],
    ]


def align(
    seqs: dict[str, str], moltype: str = "dna", *, tool: str = "align_sequences"
) -> dict[str, str]:
    """Align with MAFFT and verify the result is an alignment OF THE INPUT.

    `tool` is the MCP tool on whose behalf this runs, named in the refusal
    when MAFFT is not installed.
    """
    validate_unaligned(seqs, moltype)
    exe = find_mafft()
    if exe is None:
        raise MafftUnavailableError(_INSTALL_HINT.format(tool=tool))

    # MAFFT never sees a caller's name. It truncates long ones (7.505 keeps
    # 245 characters), which made valid input fail the name check below as a
    # MAFFT crash. Records go in numbered, in order, and the names are put
    # back by position once the order is confirmed.
    names = list(seqs)
    labels = [f"s{i}" for i in range(len(names))]
    with tempfile.TemporaryDirectory(prefix="phylokit-mafft-") as tmp:
        infile = Path(tmp) / "input.fasta"
        infile.write_text(
            "".join(f">{lb}\n{seqs[nm]}\n" for lb, nm in zip(labels, names))
        )
        cmd = [exe, *mafft_args(moltype), str(infile)]
        # MAFFT's own scratch directory (`mktemp -d` under $TMPDIR, holding a
        # copy of every sequence) goes inside this one, so it is removed with
        # it even when the cap kills MAFFT before its own cleanup runs. An
        # operator's MAFFT_TMPDIR, if set, still takes precedence in MAFFT.
        env = {**os.environ, "TMPDIR": tmp}
        try:
            done = _run(cmd, TIMEOUT_SECONDS, cwd=tmp, env=env)
        except subprocess.TimeoutExpired as exc:
            raise AlignmentError(
                f"MAFFT did not finish within {TIMEOUT_SECONDS} s on "
                f"{len(seqs)} sequences. This server is synchronous; align an "
                "input this large outside it."
            ) from exc

    if done.returncode != 0:
        raise MafftFailedError(
            f"MAFFT exited {done.returncode}. Command: {cmd}. "
            f"stderr:\n{done.stderr[-4000:]}"
        )
    try:
        out = parse_fasta(done.stdout)
    except AlignmentError as exc:
        raise MafftFailedError(
            f"MAFFT exited 0 but its output is not FASTA ({exc}). "
            f"stderr:\n{done.stderr[-4000:]}"
        ) from exc

    # MAFFT drops characters it does not recognise without saying so. An
    # alignment that is no longer of the caller's sequences would go on to
    # produce a confident tree of something else, so it is checked, not trusted.
    if list(out) != labels:
        raise MafftFailedError(
            f"MAFFT returned records named {list(out)[:6]} for the {len(labels)} "
            f"it was given as {labels[:6]} (input names {names[:6]}); names or "
            "order were not preserved."
        )
    aligned = {nm: out[lb] for nm, lb in zip(names, labels)}
    for nm, row in aligned.items():
        if row.replace("-", "") != seqs[nm]:
            raise MafftFailedError(
                f"MAFFT's row for {nm!r}, with gaps removed, is not the input "
                "sequence: residues were altered or dropped."
            )
    if len({len(r) for r in aligned.values()}) != 1:
        raise MafftFailedError("MAFFT returned rows of unequal length.")
    return aligned
