"""`engine`'s invariants, table-driven over the inputs each function can meet.

hypothesis is not a dev dependency (CI installs it for
`test_fuzz_properties.py` alone), so the properties here run over explicit
tables instead: every boundary of the seed range in every integer type numpy
has, the non-integers a JSON or Python caller can send, every measured support
method and the near misses of each. Each table holds accepted and refused rows
together, so a function that refused everything, or accepted everything, fails.

The expected answers come from oracles written here, not from the module's own
constants: the seed range is restated, and checked against the real engine and
numpy, which are what set it.
"""

from __future__ import annotations

import decimal
import fractions
import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from cogent3 import make_tree

from phylokit_mcp import engine

# Restated, not imported: IQ-TREE takes the seed as a C int, numpy's generator
# needs it non-negative. The two tests at the bottom ask both.
LOW, HIGH = 0, 2**31 - 1
INTEGER_TYPES = (
    int,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
)
BOUNDARIES = (
    -(2**63),
    -(2**31) - 1,
    -(2**31),
    -1,
    0,
    1,
    7,
    255,
    256,
    2**15,
    2**16,
    HIGH - 1,
    HIGH,
    HIGH + 1,
    2**32,
    2**63 - 1,
    2**63,
    2**64 - 1,
    10**30,
)
NOT_INTEGERS = (
    True,
    False,
    np.bool_(True),
    np.bool_(False),
    0.0,
    1.0,
    float(HIGH),
    float("nan"),
    float("inf"),
    np.float64(1.0),
    np.float32(1.0),
    complex(1),
    fractions.Fraction(1),
    decimal.Decimal(1),
    "1",
    "",
    "\u0661",  # ARABIC-INDIC DIGIT ONE: int() takes it, the check must not
    b"1",
    None,
    [1],
    (1,),
    {1},
    {"seed": 1},
    np.array(1),
    np.array([1]),
    object(),
)


def _name(value):
    """A test name without a backslash or an address (tests/test_mutmut_copy.py says why)."""
    return "object()" if type(value) is object else ascii(value).replace("\\", "/")


def _integer_rows():
    """Every boundary in every integer type that can hold it."""
    rows = []
    for kind in INTEGER_TYPES:
        for value in BOUNDARIES:
            if kind is not int:
                info = np.iinfo(kind)
                if not info.min <= value <= info.max:
                    continue
            rows.append(kind(value))
    return rows


INTEGER_ROWS = _integer_rows()


def _message(seed):
    return (
        f"seed must be an integer between {LOW} and {HIGH} "
        f"(IQ-TREE takes a 32-bit signed seed), got {seed!r}."
    )


def test_the_tables_hold_both_sides_of_every_check():
    """A guard on the tables themselves: each has rows the checks accept and
    rows they refuse, in more than one integer type on each side of each end
    of the range."""
    inside = [v for v in INTEGER_ROWS if LOW <= int(v) <= HIGH]
    outside = [v for v in INTEGER_ROWS if not LOW <= int(v) <= HIGH]
    assert {type(v) for v in inside} == set(INTEGER_TYPES)
    assert {type(v) for v in outside if int(v) < LOW} >= {int, np.int8, np.int64}
    assert {type(v) for v in outside if int(v) > HIGH} >= {int, np.int64, np.uint32}
    assert len(NOT_INTEGERS) > 20


@pytest.mark.parametrize("value", INTEGER_ROWS, ids=repr)
def test_is_integer_takes_every_integer_type(value):
    assert engine.is_integer(value) is True


@pytest.mark.parametrize("value", NOT_INTEGERS, ids=_name)
def test_is_integer_refuses_bools_and_every_non_integer(value):
    """bool is an int subclass and numpy's bool_ an integer-like scalar; both
    would be taken as 0 or 1 by a bare isinstance(value, int). A float that
    holds an integer is still a float, which piqtree's binding refuses."""
    assert engine.is_integer(value) is False
    assert engine.is_integer(1) is True  # positive control


@pytest.mark.parametrize("value", INTEGER_ROWS, ids=repr)
def test_validate_seed_accepts_exactly_the_range_in_any_integer_type(value):
    """Accepted iff LOW <= value <= HIGH, whatever its integer type; refused
    otherwise as a ValueError (the type the server turns into text) whose
    message names the range and the value given."""
    if LOW <= int(value) <= HIGH:
        assert engine.validate_seed(value) is None
        return
    with pytest.raises(ValueError) as caught:
        engine.validate_seed(value)
    assert type(caught.value) is ValueError
    assert str(caught.value) == _message(value)
    assert engine.validate_seed(HIGH) is None  # positive control, same test


@pytest.mark.parametrize("value", NOT_INTEGERS, ids=_name)
def test_validate_seed_refuses_every_non_integer_before_comparing(value):
    """A string, None or a list used to reach the range comparison and raise a
    bare TypeError; NaN compares False both ways. Each is the same ValueError
    as an out-of-range integer."""
    with pytest.raises(ValueError) as caught:
        engine.validate_seed(value)
    assert type(caught.value) is ValueError
    assert str(caught.value) == _message(value)
    assert engine.validate_seed(LOW) is None  # positive control, same test


MEASURED = {"bootstrap": 0.05, "ufboot": None}
KEYS = {
    "deterministic_across_processes",
    "bit_exact_on_repeat_within_process",
    "max_support_drift_within_process",
    "max_support_drift_across_processes",
    "bootstrap_resampling_exact",
    "threads_pinned",
    "note",
}


@pytest.mark.parametrize("method", sorted(MEASURED))
def test_reproducibility_claims_hold_for_every_measured_method(method, monkeypatch):
    """Per method: the same key set; nothing claimed bit-exact; one drift
    bound, the same within and across processes; exact resampling only for
    the nonparametric bootstrap, which draws its own columns; the threads
    field following the environment at call time; a note that ends in the
    advice to compare with a tolerance."""
    out = engine.reproducibility(method)
    assert set(out) == KEYS
    assert out["deterministic_across_processes"] is False
    assert out["bit_exact_on_repeat_within_process"] is False
    assert out["max_support_drift_within_process"] == MEASURED[method]
    assert out["max_support_drift_across_processes"] == MEASURED[method]
    assert out["bootstrap_resampling_exact"] is (method == "bootstrap")
    assert out["note"].startswith("Not bit-exact, in any setting: ")
    assert out["note"].endswith("never by string equality.")
    if MEASURED[method] is not None:
        assert f"up to about {MEASURED[method]:.2f}." in out["note"]
    else:
        assert "no fixed bound" in out["note"]

    for env, pinned in (("1", True), ("4", False)):
        monkeypatch.setenv("OMP_NUM_THREADS", env)
        assert engine.reproducibility(method)["threads_pinned"] is pinned


def test_reproducibility_returns_a_fresh_dict_each_call():
    """The result goes into every tool response; a caller that edits its copy
    must not change what the next call reports."""
    first = engine.reproducibility("bootstrap")
    first["note"] = "edited"
    first["max_support_drift_within_process"] = 1.0
    second = engine.reproducibility("bootstrap")
    assert second is not first
    assert second["note"].startswith("Not bit-exact")
    assert second["max_support_drift_within_process"] == 0.05


def test_the_two_methods_say_different_things():
    """The notes and the bounds are per method, not one text for both."""
    boot, uf = engine.reproducibility("bootstrap"), engine.reproducibility("ufboot")
    assert boot["note"] != uf["note"]
    assert {k for k in KEYS if boot[k] != uf[k]} == {
        "note",
        "max_support_drift_within_process",
        "max_support_drift_across_processes",
        "bootstrap_resampling_exact",
    }


@pytest.mark.parametrize(
    "method",
    [
        "Bootstrap",
        "BOOTSTRAP",
        "bootstrap ",
        " ufboot",
        "uf_boot",
        "UFBoot2",
        "alrt",
        "",
        "bootstrap\u200b",  # zero-width space
        "\uff42ootstrap",  # FULLWIDTH LATIN SMALL LETTER B
        b"bootstrap",
        None,
        0,
        1.5,
        ("bootstrap",),
        ["bootstrap"],
        {"bootstrap"},
        {"bootstrap": 0.05},
        np.array(["bootstrap"]),
    ],
    ids=_name,
)
def test_reproducibility_refuses_every_unmeasured_method_by_name(method):
    """Near misses are not normalised into a measured method -- a claim is
    only made for a method that was measured -- and none of them, hashable or
    not, escapes as anything but the module's ValueError."""
    with pytest.raises(ValueError) as caught:
        engine.reproducibility(method)
    assert type(caught.value) is ValueError
    assert str(caught.value) == (
        f"no measured support drift for support_method {method!r}"
    )
    assert engine.reproducibility("ufboot")["bootstrap_resampling_exact"] is False


def test_a_str_subclass_equal_to_a_method_is_that_method():
    """numpy's str_ is a str: the lookup is by value, not by exact type."""
    assert engine.reproducibility(np.str_("bootstrap")) == engine.reproducibility(
        "bootstrap"
    )


def _fresh_process(env_overrides: dict[str, str | None]) -> list[str]:
    """Import `engine` in a new interpreter and report, one per line: the two
    thread variables, whether piqtree was loaded by the import, threads_pinned,
    and whether piqtree is loaded after engine.piqtree()."""
    env = {**os.environ}
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    code = (
        "import os, sys\n"
        "from phylokit_mcp import engine\n"
        "print(os.environ.get('OMP_NUM_THREADS'))\n"
        "print(os.environ.get('MKL_NUM_THREADS'))\n"
        "print('piqtree' in sys.modules)\n"
        "print(engine.threads_pinned())\n"
        "engine.piqtree()\n"
        "print('piqtree' in sys.modules)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    return done.stdout.split()


def test_importing_engine_pins_the_threads_and_defers_piqtree():
    """In a fresh process with neither variable set, importing `engine` sets
    both to "1" and does NOT load piqtree -- the import is deferred to the
    first `engine.piqtree()` call, so it cannot run before the pin."""
    assert _fresh_process({"OMP_NUM_THREADS": None, "MKL_NUM_THREADS": None}) == [
        "1",
        "1",
        "False",
        "True",
        "True",
    ]


def test_importing_engine_keeps_a_value_the_caller_set():
    """The pin is a default, not an override: a caller's own value is kept,
    and reported as unpinned. Positive control in the previous test."""
    assert _fresh_process({"OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "2"}) == [
        "3",
        "2",
        "False",
        "False",
        "True",
    ]


def test_concurrent_first_calls_to_piqtree_get_one_module(monkeypatch):
    """The cache is a check-then-set on a module global. Threads that all find
    it empty must still all get the one piqtree module, and leave it cached."""
    real = engine.piqtree()
    monkeypatch.setattr(engine, "_piqtree", None)
    n = 16
    barrier = threading.Barrier(n)
    got: list[object] = []
    lock = threading.Lock()

    def call():
        barrier.wait()
        module = engine.piqtree()
        with lock:
            got.append(module)

    threads = [threading.Thread(target=call) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(got) == n
    assert all(m is real for m in got)
    assert engine._piqtree is real


TINY_TREE = "((a:0.1,b:0.1):0.1,c:0.1,d:0.1);"


def test_the_upper_seed_bound_is_the_engines():
    """The real engine takes HIGH and refuses HIGH + 1 with pybind's TypeError
    (a C int), which is why `validate_seed` must refuse it first."""
    pt = engine.piqtree()
    tree = make_tree(TINY_TREE)
    aln = pt.simulate_alignment(tree, "JC", length=10, rand_seed=HIGH)
    assert aln.num_seqs == 4
    assert len(aln) == 10
    with pytest.raises(TypeError, match="incompatible function arguments"):
        pt.simulate_alignment(tree, "JC", length=10, rand_seed=HIGH + 1)
    assert engine.SEED_MAX == HIGH


def test_the_lower_seed_bound_is_numpys():
    """IQ-TREE takes a negative seed; numpy's generator, which draws the
    nonparametric bootstrap's columns, does not. Hence LOW = 0."""
    np.random.default_rng(LOW)
    with pytest.raises(ValueError, match="negative"):
        np.random.default_rng(LOW - 1)
    assert engine.SEED_MIN == LOW
