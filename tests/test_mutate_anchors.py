"""`bash docs/mutate.sh` reproduces docs/MUTATION-CHECKS.md only while every
line it patches is still in the source.

The script patches each mutant in by exact text. When a refactor rewrites that
text, the mutant prints `SKIP ... anchor not found` and the gate still ends
"green after restore.", so the documented reproduction quietly checks fewer
mutants than the page records. By 2026-12-11 two of the 23 had gone that way:
mutant 9 after the advisory's line became the support method's own
(`< WEAK_SUPPORT` to `< line`), and mutant 12 after the alphabet check moved
to `unrecognised_characters`. Nothing runs the script routinely, so this reads
it instead: every anchor must be in its file exactly once (the script patches
the first occurrence, so a second copy would make which one is mutated depend
on file order).
"""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# This reads the source as text. Under mutmut that text is mutmut's rewrite,
# where each function appears once as the original and again in every mutant,
# so every anchor is found many times and the check fails in mutmut's stats
# pass, which then checks no mutant at all. mutmut sets this variable for that
# pass and for every mutant; mutmut never mutates docs/mutate.sh, so nothing
# this test observes is lost.
pytestmark = pytest.mark.skipif(
    "MUTANT_UNDER_TEST" in os.environ,
    reason="under mutmut the source text is mutmut's rewrite",
)
SCRIPT = (ROOT / "docs" / "mutate.sh").read_text()

# Under mutmut, src/ is mutmut's rewritten copy: each function is kept once
# as the original and once per mutant, so every anchor is there many times
# and this test fails in the stats pass, which then stops the whole run
# ("failed to collect stats"). The copy is not the source the script patches.
# mutmut sets this variable for its stats pass and for every mutant.
pytestmark = pytest.mark.skipif(
    "MUTANT_UNDER_TEST" in os.environ,
    reason="mutmut's src/ copy repeats every anchor once per mutant",
)


def _mutants(script: str) -> list[tuple[str, str, str]]:
    """(name, source path, anchor) for each `run_mutant` call in the script."""
    out = []
    for call in re.finditer(r"^run_mutant ((?:.*\\\n)*.*)$", script, re.MULTILINE):
        name, path, anchor, _to, _tests = shlex.split(
            call.group(1).replace("\\\n", " ")
        )
        out.append((name, path.replace("$SRC", "src/phylokit_mcp"), anchor))
    return out


def _not_once(script: str) -> list[str]:
    """Names of the mutants whose anchor is not in their file exactly once."""
    return [
        name
        for name, path, anchor in _mutants(script)
        if (ROOT / path).read_text().count(anchor) != 1
    ]


def test_every_mutant_the_script_applies_finds_its_anchor_once():
    numbers = [int(name.split()[0]) for name, _, _ in _mutants(SCRIPT)]
    assert numbers == list(range(1, 24)), (
        "docs/mutate.sh should run the 23 numbered mutants of MUTATION-CHECKS.md"
    )
    assert _not_once(SCRIPT) == []

    # The check can fail, and names the mutant: an anchor the source does not
    # contain, and one it contains more than once.
    gone = SCRIPT.replace('"if len(lengths) != 1:"', '"if len(lengths) > 1:"', 1)
    assert _not_once(gone) == ["6 ragged alignment accepted"]
    twice = SCRIPT.replace('"if len(lengths) != 1:"', '"if "', 1)
    assert _not_once(twice) == ["6 ragged alignment accepted"]
