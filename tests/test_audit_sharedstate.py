"""Hidden shared state: what one call, one server or one test leaves for the next.

The server is one long-lived process serving many calls, so anything kept at
module level outlives the call that put it there: the engine lock, the roots
policy, the character cache, the heartbeat interval read from the environment,
and the process state piqtree swaps for the length of an engine call (cwd and
file descriptors 1 and 2). A file a failed call leaves on disk is shared state
too: the next call meets it.

Each test drives the real thing where the state lives outside Python (a fresh
interpreter for import-time environment handling, the kernel's file-size limit
for a failed write, /proc for descriptors) and asserts exact values. Each also
asserts the legitimate path in the same function.

Tests marked `xfail(strict=True)` reproduce a bug that is present now; they
turn into an XPASS failure when it is fixed, so the marker has to go with the
fix.
"""

from __future__ import annotations

import inspect
import json
import os
import pkgutil
import random
import subprocess
import sys
import tempfile
import textwrap
import threading

import anyio
import numpy as np
import pytest
from mcp import Client

import phylokit_mcp
from phylokit_mcp import alignment, diagnostics, engine, inference, roots, server
from phylokit_mcp.alignment import AlignmentError
from phylokit_mcp.bootstrap import resample_columns
from phylokit_mcp.inputs import PathOutsideRootsError, read_path

from .conftest import TRUE_NEWICK

# The bound on every wait in this file; nothing here comes near it.
QUIET_S = 30.0

RAGGED = ">a\nACGTACGTAA\n>b\nACGTACGT\n>c\nTCGAACGTAA\n>d\nTCGAACGTAA\n"
RAGGED_REASON = "Sequences are not all the same length"

# Every edge 20 substitutions per site: IQ-TREE refuses the simulation inside
# the engine call, so the call fails after piqtree has swapped cwd and fds.
LONG_BRANCHES = "((A:20,B:20):20,(C:20,D:20):20);"


def _child(code: str, env: dict[str, str] | None = None) -> str:
    """Run `code` in a fresh interpreter on this checkout; return its stdout."""
    full = dict(os.environ if env is None else env)
    full["PYTHONDONTWRITEBYTECODE"] = "1"
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
        env=full,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.fixture
def global_rngs():
    """The tests below seed the global RNGs to compare them; put them back."""
    np_state, py_state = np.random.get_state(), random.getstate()
    yield
    np.random.set_state(np_state)
    random.setstate(py_state)


# --- engine.py: the thread pin is environment state ------------------------


def test_the_thread_pin_fills_an_unset_variable_and_leaves_a_set_one_alone():
    """engine.py pins threads with `os.environ.setdefault` at import.

    In a fresh interpreter (the pin runs once per process, so this process's
    own import says nothing): with OMP_NUM_THREADS unset the import sets both
    variables to "1" and reports the threads pinned; with it set to "4" the
    import keeps "4", reports them NOT pinned, and the warning a tool attaches
    says so. Overwriting a user's explicit setting, or reporting it as pinned,
    would both fail here.
    """
    probe = """
        import json, os
        from phylokit_mcp import diagnostics, engine
        print(json.dumps({
            "omp": os.environ.get("OMP_NUM_THREADS"),
            "mkl": os.environ.get("MKL_NUM_THREADS"),
            "pinned": engine.threads_pinned(),
            "codes": [w["code"] for w in diagnostics.collect(pinned=engine.threads_pinned())],
        }))
    """
    base = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
    }
    unset = json.loads(_child(probe, base))
    assert unset == {"omp": "1", "mkl": "1", "pinned": True, "codes": []}

    preset = json.loads(_child(probe, {**base, "OMP_NUM_THREADS": "4"}))
    assert preset == {
        "omp": "4",
        "mkl": "1",
        "pinned": False,
        "codes": ["threads_not_pinned"],
    }


# --- process state an engine call borrows ----------------------------------


def _process_state() -> dict:
    """Everything piqtree's wrapper touches, or a tool call could leave behind."""
    tmp = tempfile.gettempdir()
    return {
        "cwd": os.getcwd(),
        "fd1": os.readlink("/proc/self/fd/1"),
        "fd2": os.readlink("/proc/self/fd/2"),
        "fds": sorted(os.listdir("/proc/self/fd")),
        "environ": dict(os.environ),
        "piqtree_dirs": sorted(n for n in os.listdir(tmp) if n.startswith("piqtree_")),
        "numpy_rng": repr(np.random.get_state()[1][:4]) + str(np.random.get_state()[2]),
        "python_rng": random.getstate(),
    }


def test_an_engine_call_gives_back_cwd_fds_env_and_rngs_even_when_it_fails(
    tmp_path, monkeypatch, global_rngs
):
    """piqtree chdirs into a temporary directory and points fds 1 and 2 at
    /dev/null for the length of an engine call. Each later call depends on it
    putting all of it back, on success AND when IQ-TREE raises inside the call.

    Compared before and after, exactly: the working directory, where fds 1 and
    2 point (read from /proc), the set of open descriptors, the environment,
    leftover `piqtree_*` temporary directories, and the global numpy and Python
    RNG states (the bootstrap must use its own seeded generator, not these).
    The positive control is the successful simulation itself.

    piqtree is imported first, outside the comparison: the import sets
    KMP_WARNINGS and keeps a descriptor open, once per process. That is the
    import, not a call leaking; the first call and every call after it must
    leave the state exactly as they found it.
    """
    engine.piqtree()
    monkeypatch.chdir(tmp_path)
    np.random.seed(12345)
    random.seed(12345)
    before = _process_state()

    ok = server.simulate_alignment(newick=TRUE_NEWICK, model="JC", length=50, seed=3)
    assert ok["alignment"]["n_taxa"] == 7 and ok["alignment"]["n_sites"] == 50
    assert ok["fasta"].count(">") == 7
    assert _process_state() == before

    with pytest.raises(ValueError) as refused:
        server.simulate_alignment(newick=LONG_BRANCHES, model="JC", length=50, seed=3)
    assert str(refused.value).startswith(
        "IQ-TREE will not simulate along this tree: Extremely long mean branch length"
    )
    assert _process_state() == before


def test_bootstrap_resampling_ignores_and_leaves_the_global_numpy_rng(global_rngs):
    """`resample_columns` draws from the generator it is given, never from
    `np.random`'s global one: the same seed gives the same columns whatever the
    global state is, and the global state is not advanced."""
    seqs = {"a": "ACGTACGTAC", "b": "TTGTACGAAC", "c": "ACGAACGTCC", "d": "GCGTTCGTAC"}

    np.random.seed(0)
    state = np.random.get_state()
    first = resample_columns(seqs, np.random.default_rng(7))
    after = np.random.get_state()
    assert after[1].tolist() == state[1].tolist() and after[2] == state[2]

    np.random.seed(999)
    second = resample_columns(seqs, np.random.default_rng(7))
    assert first == second
    # Positive control: another seed does draw other columns, so the equality
    # above is not a resampler that ignores its generator.
    assert resample_columns(seqs, np.random.default_rng(8)) != first
    assert sorted(first) == ["a", "b", "c", "d"]
    assert {len(row) for row in first.values()} == {10}


# --- server.py: one lock per process, and what build_server touches --------


def test_the_engine_lock_is_shared_by_every_server_and_freed_by_a_refusal():
    """piqtree's cwd/fd swap is process-wide, so the lock must be too: a call on
    a SECOND server waits while the lock is held, and completes once it is
    released. A refusal releases it as well: the next call is not blocked."""
    first, second = server.build_server(), server.build_server()
    lock = server._ENGINE_LOCK
    pair = {"newick_a": TRUE_NEWICK, "newick_b": TRUE_NEWICK}
    expected = dict(server.compare_trees(**pair))
    box: dict = {}

    def call() -> None:
        box["result"] = anyio.run(second.call_tool, "compare_trees", pair)

    assert lock.acquire(blocking=False), "the engine lock is already held"
    worker = threading.Thread(target=call, daemon=True)
    try:
        worker.start()
        worker.join(0.5)
        # Cannot fail while the lock is shared; an unshared one lets this
        # in-process compare_trees through in milliseconds.
        assert worker.is_alive() and "result" not in box
    finally:
        lock.release()
    worker.join(QUIET_S)
    assert not worker.is_alive()
    assert not box["result"].is_error
    assert box["result"].structured_content == expected

    async def refuse_then_compare():
        async with Client(first, mode="legacy") as client:
            refused = await client.call_tool("infer_tree", {"fasta": RAGGED})
            assert not lock.locked()
            compared = await client.call_tool("compare_trees", pair)
            return refused, compared

    refused, compared = anyio.run(refuse_then_compare)
    assert refused.is_error and RAGGED_REASON in refused.content[0].text
    assert not compared.is_error and compared.structured_content == expected
    assert not lock.locked()


EXPECTED_INFER_TREE_PARAMS = [
    "fasta",
    "model",
    "replicates",
    "seed",
    "sequence_type",
    "fasta_path",
    "support_method",
]


def test_build_server_leaves_the_module_tools_as_they_were_and_servers_apart():
    """Registration wraps each tool; the wrapper must not write back into the
    module-level function it wraps (the unit tests import those directly), and
    two servers must not share a tool table.

    After two builds: `infer_tree`'s own signature and annotations have no
    `ctx`; calling it directly still raises the AlignmentError itself (the
    ToolError conversion is the wrapper's); a tool added to one server is
    absent from the other, and both list the same seven tools.
    """
    first, second = server.build_server(), server.build_server()

    params = list(inspect.signature(server.infer_tree).parameters)
    assert params == EXPECTED_INFER_TREE_PARAMS
    assert "ctx" not in server.infer_tree.__annotations__
    with pytest.raises(AlignmentError) as direct:
        server.infer_tree(fasta=RAGGED)
    assert type(direct.value) is AlignmentError
    assert str(direct.value).startswith(RAGGED_REASON)

    @first.tool()
    def only_on_first() -> str:
        return "first"

    async def names(mcp) -> list[str]:
        return sorted(t.name for t in await mcp.list_tools())

    seven = sorted(
        [
            "align_sequences",
            "capabilities",
            "compare_trees",
            "infer_tree",
            "map_positions",
            "select_substitution_model",
            "simulate_alignment",
        ]
    )
    assert anyio.run(names, second) == seven
    assert anyio.run(names, first) == sorted([*seven, "only_on_first"])


def _heartbeat_xfail(raw: str, seen: str):
    return pytest.param(
        raw,
        marks=pytest.mark.xfail(
            strict=True,
            reason=(
                f"PHYLOKIT_HEARTBEAT_S={raw} is accepted at import, then every "
                f"tool call from a client fails ({seen}) while the work runs on, "
                "detached, holding the engine lock"
            ),
        ),
    )


@pytest.mark.parametrize(
    "raw",
    [
        _heartbeat_xfail("nan", "'Invalid value NaN (not a number)'"),
        _heartbeat_xfail("inf", "OverflowError, 'Error executing tool'"),
    ],
)
def test_a_heartbeat_interval_from_the_environment_cannot_break_every_call(
    raw, monkeypatch
):
    """`HEARTBEAT_S` is read from PHYLOKIT_HEARTBEAT_S once, at import, and
    kept for the life of the process. `float()` takes "nan" and "inf", which
    pass the `<= 0` check and reach `Thread.join(timeout)`, which raises
    before the first beat. Any call that arrives from a client has a request
    behind its Context, progress token or not, so every call takes that path:
    the work has already started on its helper thread (holding the engine
    lock), and the client gets an error in place of the result.

    A fresh interpreter shows the value is accepted as is. Then a real SDK
    client calls `compare_trees` with no progress callback: at a 30 s interval
    it gets the comparison (the positive control); at the environment's value
    it must too.
    """
    seen = _child(
        "from phylokit_mcp import server; print(repr(server.HEARTBEAT_S))",
        {**os.environ, "PHYLOKIT_HEARTBEAT_S": raw},
    )
    interval = float(raw)
    assert seen.strip() == repr(interval)

    pair = {"newick_a": TRUE_NEWICK, "newick_b": TRUE_NEWICK}
    expected = dict(server.compare_trees(**pair))

    async def compare():
        async with Client(server.build_server(), mode="legacy") as client:
            return await client.call_tool("compare_trees", pair)

    monkeypatch.setattr(server, "HEARTBEAT_S", QUIET_S)
    control = anyio.run(compare)
    assert not control.is_error and control.structured_content == expected

    monkeypatch.setattr(server, "HEARTBEAT_S", interval)
    try:
        got = anyio.run(compare)
    finally:
        # Let a detached helper thread finish before the next test runs.
        for t in threading.enumerate():
            if t.name == "phylokit-compare_trees":
                t.join(QUIET_S)
        assert not server._ENGINE_LOCK.locked()
    assert not got.is_error, got.content[0].text
    assert got.structured_content == expected


# --- roots.py: module-level policy ----------------------------------------


@pytest.fixture
def no_roots(monkeypatch):
    monkeypatch.delenv(roots.ENV, raising=False)
    monkeypatch.setattr(roots, "_env_snapshot", None)
    roots.set_roots(None)
    yield
    roots.set_roots(None)


def test_set_roots_keeps_its_own_copy_of_the_list(tmp_path, no_roots):
    """The policy is module state; the caller's list is not. Appending to the
    list after `set_roots` must not widen the roots, and the list
    `configured_roots` hands out must not be the policy either."""
    allowed, other = tmp_path / "allowed", tmp_path / "other"
    allowed.mkdir()
    other.mkdir()
    (allowed / "in.txt").write_text("inside\n")
    (other / "out.txt").write_text("outside\n")

    given = [str(allowed)]
    roots.set_roots(given)
    given.append(str(other))
    handed = roots.configured_roots()
    assert handed == [os.path.realpath(allowed)]
    handed.append(str(other))
    assert roots.configured_roots() == [os.path.realpath(allowed)]

    assert read_path(str(allowed / "in.txt"), "fasta_path") == "inside\n"
    with pytest.raises(PathOutsideRootsError) as refused:
        read_path(str(other / "out.txt"), "fasta_path")
    assert "outside the configured roots" in str(refused.value)

    roots.set_roots(None)
    assert roots.configured_roots() is None
    assert read_path(str(other / "out.txt"), "fasta_path") == "outside\n"


# --- module-level mutable values -------------------------------------------


def _mutable_defaults(fn) -> list[str]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return []
    return [
        name
        for name, p in sig.parameters.items()
        if isinstance(p.default, (list, dict, set, bytearray))
    ]


def _package_functions():
    for info in pkgutil.iter_modules(phylokit_mcp.__path__):
        mod = __import__(f"phylokit_mcp.{info.name}", fromlist=["_"])
        for name, obj in vars(mod).items():
            if getattr(obj, "__module__", None) != mod.__name__:
                continue
            if inspect.isfunction(obj):
                yield f"{mod.__name__}.{name}", obj
            elif inspect.isclass(obj):
                for mname, meth in vars(obj).items():
                    if inspect.isfunction(meth):
                        yield f"{mod.__name__}.{name}.{mname}", meth


def test_no_function_in_the_package_has_a_mutable_default():
    """A list or dict default is one object shared by every call that omits
    the argument. None in the whole package; the checker itself is shown to
    find one first, and to have walked the tool functions."""

    def planted(x=[], *, y={}):  # noqa: B006 - the positive control
        return x, y

    assert _mutable_defaults(planted) == ["x", "y"]

    found = dict(_package_functions())
    assert "phylokit_mcp.server.infer_tree" in found
    assert "phylokit_mcp.bootstrap.BootstrapResult.as_dict" in found
    offenders = {
        name: bad for name, fn in found.items() if (bad := _mutable_defaults(fn))
    }
    assert offenders == {}


def test_a_result_shares_no_mutable_object_with_module_state_or_the_next_call():
    """A caller that edits a result must not edit the next caller's result.

    `capabilities` lists the criteria and limits from module constants and
    `reproducibility` builds from a module-level table: mutate every
    container in one answer, ask again, and the second answer equals what the
    first was. `inference.CRITERIA` is unchanged too.
    """
    criteria = list(inference.CRITERIA)
    first = server.capabilities()
    pristine = json.loads(json.dumps(first))
    first["criteria"].append("nonsense")
    first["limits"]["max_taxa"] = 0
    first["support_thresholds"]["supported"] = 0.0
    assert server.capabilities() == pristine
    assert list(inference.CRITERIA) == criteria
    assert pristine["limits"]["max_taxa"] == alignment.MAX_TAXA

    rep = engine.reproducibility("bootstrap")
    clean = dict(rep)
    rep["note"] = "edited"
    rep["max_support_drift_within_process"] = 9.0
    assert engine.reproducibility("bootstrap") == clean
    assert clean["max_support_drift_within_process"] == engine.SUPPORT_DRIFT

    warned = diagnostics.collect(pinned=False)
    warned[0]["message"] = "edited"
    assert diagnostics.collect(pinned=False)[0]["message"].startswith(
        "OMP_NUM_THREADS is not 1."
    )
    assert diagnostics.collect(pinned=True) == []


# --- alignment._accepts: a cache keyed on what callers send ----------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "alignment._accepts (functools.cache, no maxsize) keeps one entry per "
        "distinct character any caller ever sent, for the life of the process"
    ),
)
def test_rejected_characters_do_not_pile_up_in_a_process_wide_cache():
    """`_accepts` is `functools.cache`d on (moltype, character). The accepted
    alphabet is a few dozen characters, but every REJECTED character a client
    sends is remembered too, and nothing is ever evicted: about 270 bytes per
    character (54 MB measured for 200,000), so the whole of Unicode, sent a
    few calls at a time, pins about 300 MB per molecule type in a server that
    has refused every one of those calls.

    Driven through `align_sequences`, the inline argument a client controls:
    the refusal names the characters exactly (the positive control, with the
    DNA alphabet still accepted afterwards), and then the cache must not have
    grown by one entry per rejected character.
    """
    # CJK Extension B: no other test sends these, so nothing is cached yet.
    junk = [chr(c) for c in range(0x20000, 0x20000 + 20_000)]
    fasta = f">a\n{''.join(junk[:10_000])}\n>b\n{''.join(junk[10_000:])}\n"
    before = alignment._accepts.cache_info().currsize

    with pytest.raises(AlignmentError) as refused:
        server.align_sequences(fasta=fasta)
    assert str(refused.value) == (
        f"Unrecognised characters for dna: {sorted(junk)[:8]}. If these are "
        "protein sequences, pass sequence_type='protein': the molecule type is "
        "declared, never guessed."
    )
    assert alignment.unrecognised_characters(set("ACGTNacgtn"), "dna") == set()

    grown = alignment._accepts.cache_info().currsize - before
    assert grown <= 1024, f"{grown} cache entries kept for one refused call"


# --- inputs.write_new_file: a failed write leaves a file for the next call --

_WRITE_UNDER_A_FILE_SIZE_LIMIT = """
    import json, os, resource, signal, sys
    from phylokit_mcp.inputs import InputFileError, read_path, write_new_file
    from phylokit_mcp.roots import set_roots

    folder, with_roots = sys.argv[1], sys.argv[2] == "roots"
    if with_roots:
        set_roots([folder])
    # The kernel's own limit, set after every import: a write past it fails
    # with EFBIG (SIGXFSZ ignored), as a full disk fails with ENOSPC.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    hard = resource.getrlimit(resource.RLIMIT_FSIZE)[1]
    resource.setrlimit(resource.RLIMIT_FSIZE, (1000, hard))

    def attempt(path, text):
        try:
            return ["written", write_new_file(path, text, "out_path")]
        except InputFileError as exc:
            return ["refused", str(exc)]

    small = os.path.join(folder, "small.fasta")
    big = os.path.join(folder, "big.fasta")
    out = {
        "small": attempt(small, ">a\\nACGT\\n"),
        "small_back": read_path(small, "fasta_path"),
        "big": attempt(big, ">a\\n" + "A" * 3000 + "\\n"),
        "big_left": os.path.getsize(big) if os.path.exists(big) else None,
        "big_again": attempt(big, ">a\\nACGT\\n"),
    }
    print(json.dumps(out))
"""


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(
            "plain",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "write_new_file leaves the truncated file behind when the "
                    "write fails, so the retry is refused as 'already exists'"
                ),
            ),
        ),
        pytest.param(
            "roots",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "_write_new_file_inside leaves the truncated file behind when "
                    "the write fails, so the retry is refused as 'already exists'"
                ),
            ),
        ),
    ],
)
def test_a_write_that_fails_leaves_nothing_for_the_next_call(tmp_path, mode):
    """`write_new_file` creates the file (O_EXCL, never overwriting), then
    writes. When the write fails (disk full, quota, file-size limit), the
    refusal says "cannot write", but the file it created stays, holding
    whatever part of the alignment fit. The next call with the same path is
    refused as "already exists", and the truncated file reads back as FASTA
    to any tool given it as `fasta_path`.

    In a child process under RLIMIT_FSIZE=1000: a small write succeeds and
    reads back exactly (the positive control); a 3 kB write is refused with
    the kernel's reason; then nothing may be left at its path, and the retry
    with a small alignment must succeed.
    """
    folder = tmp_path / "out"
    folder.mkdir()
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(_WRITE_UNDER_A_FILE_SIZE_LIMIT),
            str(folder),
            mode,
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=False,
    )
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout)
    real = os.path.realpath(folder)

    assert seen["small"] == ["written", os.path.join(real, "small.fasta")]
    assert seen["small_back"] == ">a\nACGT\n"
    big = str(folder / "big.fasta")
    assert seen["big"] == [
        "refused",
        f"out_path: cannot write {big}: [Errno 27] File too large.",
    ]

    assert seen["big_left"] is None, (
        f"a {seen['big_left']}-byte partial file was left at {big}"
    )
    assert seen["big_again"] == ["written", os.path.join(real, "big.fasta")]
