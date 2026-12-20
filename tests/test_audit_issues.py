"""Issue #51 (nightly surviving mutants), read survivor by survivor.

The 2026-12-15 nightly left 47 mutants alive. Each was regenerated at this
commit with mutmut 3.8.1 (the nightly's version) and its diff read. Only two
groups of them change what a caller can observe; the tests here kill those.
The rest are equivalent, and the PR that added this file lists each with the
reason.

1. `inference._require_finite_parameters` (9 survivors) and its one call in
   `inference.model_moltype` (2): a mutant that deletes the check outright
   (`re.findall` over `str(None)`, or over a pattern that never matches)
   survived. The only test of the check,
   `test_hostile_tool_arguments.py::test_a_non_finite_model_parameter_is_refused_and_the_server_lives_on`,
   drives a server SUBPROCESS, because on the unfixed code the call aborts the
   process. mutmut's trampoline and its test-to-function map stay in the test
   process, so it never sees that test call the function. The check is pure
   Python before the engine, so it can be driven in-process, where a mutant
   that lets NaN through returns 'dna' instead of raising.
2. `server.simulate_alignment` (1): the refusal of unusable branch lengths
   names the first four. No test had five, so `[:5]` survived.

Not mutants that matter: `_require_finite_parameters__mutmut_12/13` sit in
`except ValueError`, which no input reaches, because every brace item is
float-parsed before it and one it cannot read refused: the substitution
model's own by `inference._fixed_rates` (`GTR{}`, `GTR{1,,1,1,1}`), the rest by
piqtree's `make_model`. The positive control below shows that.
"""

from __future__ import annotations

import pytest

from phylokit_mcp.inference import model_moltype, require_model_for
from phylokit_mcp.server import simulate_alignment


def _non_finite(model: str, item: str) -> str:
    # Written out, not imported: a test that built the message from the source
    # would agree with any wording the source took.
    return (
        f"Model {model!r} has a parameter {item!r} that is not a finite "
        "number. Fixed rates, frequencies and shape parameters must be finite, "
        "e.g. 'GTR+G{0.5}'."
    )


# (model as the caller writes it, the item as piqtree hands it on, and the same
# model with that item made finite). The item is piqtree's spelling, not the
# caller's: `HKY{1e999}` reaches the check as 'inf', `GTR{NaN,...}` as 'nan'.
NON_FINITE = [
    ("GTR{nan,1,1,1,1}", "nan", "GTR{1,1,1,1,1}"),
    ("GTR{NaN,1,1,1,1}", "nan", "GTR{1,1,1,1,1}"),
    ("GTR+F{nan,0.2,0.3,0.4}", "nan", "GTR+F{0.1,0.2,0.3,0.4}"),
    ("GTR+R2{nan,0.5,1,1}", "nan", "GTR+R2{0.5,0.5,1,1}"),
    ("GTR+G{nan}", "nan", "GTR+G{0.5}"),
    ("HKY{1e999}", "inf", "HKY{2}"),
    ("GTR{1,1,1,1,-inf}", "-inf", "GTR{1,1,1,1,1}"),
    # The second brace group: a check that read only the first would pass it.
    ("GTR+I{0.2}+G{nan}", "nan", "GTR+I{0.2}+G{0.5}"),
    ("GTR{1,1,1,1,1}+G{inf}", "inf", "GTR{1,1,1,1,1}+G{0.5}"),
    # A protein model goes through the same check.
    ("LG+G{nan}", "nan", "LG+G{0.5}"),
]


@pytest.mark.parametrize(("model", "item", "finite"), NON_FINITE)
def test_model_moltype_refuses_a_non_finite_parameter_in_process(model, item, finite):
    """Kills `_require_finite_parameters__mutmut_5/6/15-21` and
    `model_moltype__mutmut_3/4`. Each NaN or infinite value is refused here,
    with the message naming the model as the caller wrote it and the value
    piqtree read; `require_model_for`, the route `infer_tree` takes, refuses
    it the same way. The same model with that value finite is classified."""
    expected_kind = "protein" if model.startswith("LG") else "dna"

    with pytest.raises(ValueError) as exc:
        model_moltype(model)
    assert type(exc.value) is ValueError
    assert str(exc.value) == _non_finite(model, item)

    with pytest.raises(ValueError) as exc:
        require_model_for(model, expected_kind)
    assert type(exc.value) is ValueError
    assert str(exc.value) == _non_finite(model, item)

    # Positive control: the finite twin passes the same check and is classified.
    assert model_moltype(finite) == expected_kind
    assert require_model_for(finite, expected_kind) is None


def test_an_unreadable_parameter_never_reaches_the_finite_check():
    """Why `_require_finite_parameters__mutmut_12/13` are equivalent: an item
    `float` cannot read in the substitution model's braces is refused by
    `_fixed_rates` first, naming the model (piqtree's own refusal was
    "could not convert string to float: ''", which named neither the model nor
    the argument), so the `except ValueError` branch has no input. If that
    ever lets one through, this fails and those two mutants need a test."""
    for model in ("GTR{}", "GTR{1,,1,1,1}"):
        with pytest.raises(ValueError) as exc:
            model_moltype(model)
        assert type(exc.value) is ValueError
        assert str(exc.value) == (
            f"Model {model!r} fixes a rate '' that is not a number. Fixed rates "
            "are numbers separated by commas, e.g. 'HKY{2}' or 'GTR{1,2,1,1,2}'."
        )
    # Positive control: a value float reads with an underscore is read, and
    # reaches the engine as the number piqtree normalised it to.
    assert model_moltype("GTR{1_0,1,1,1,1}") == "dna"


def test_simulate_alignment_names_only_the_first_four_unusable_lengths():
    """Kills `simulate_alignment__mutmut_48` (`unusable[:4]` -> `[:5]`). Five
    unusable lengths are counted in full and four are named, in the tree's
    postorder; the same tree with usable lengths simulates."""
    bad = (
        "(((A:-0.1,B:-0.2):-0.3,(C:-0.4,D:-0.5):0.05):0.05,(E:0.05,F:0.05):0.05,G:0.1);"
    )
    with pytest.raises(ValueError) as exc:
        simulate_alignment(bad, length=20, seed=1)
    assert type(exc.value) is ValueError
    assert str(exc.value) == (
        "5 branch length(s) are not finite and non-negative "
        "([-0.1, -0.2, -0.3, -0.4]). IQ-TREE simulates a negative or NaN length "
        "as 0 and cannot read an infinite one, so the tree returned as the true "
        "tree would not be the tree simulated."
    )

    good = bad.replace("-", "")
    r = simulate_alignment(good, length=20, seed=1)
    assert r["true_newick"] == good
    assert r["alignment"]["n_taxa"] == 7
    assert r["alignment"]["n_sites"] == 20
