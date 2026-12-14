"""`tree_log_likelihood()` called directly: the number it reads off a tree.

13 of its 18 mutants survived the nightly mutation run (#51). Its only caller
is `infer_tree`, and no test read the `log_likelihood` that `infer_tree`
reports, so every mutant that loses the value survived; the five killed were
the ones that raise. `tests/test_infer_tree_exact.py` (#134) now compares
`infer_tree`'s whole result and kills 11 of the 13. The other two are this
function's paths for a tree that carries no likelihood: `getattr` without its
None default (an object with no `params` raises), and the None check turned
off (`float(None)` for a tree without "lnL"). Neither can run through
`infer_tree`: piqtree 0.8.3 sets `params["lnL"]` on every tree it returns, or
raises ParseIqTreeError. So each way a likelihood can be missing is fed to
the function here directly, beside a tree that has one. A missing likelihood
used to come back as None, which `infer_tree` reported as `log_likelihood:
null` beside a fitted tree; it is now refused, and the refusal shows what the
tree did carry.

The value is also checked where it comes from. On the real engine's trees, the
ML search's and UFBoot2's, it is exactly piqtree's `params["lnL"]`, and
cogent3, scoring the same tree at the same branch lengths under JC69, gets
the same number: what is reported is the log-likelihood of the tree reported,
not merely whatever piqtree files under that key.
"""

from __future__ import annotations

import numpy as np
import pytest
from cogent3 import make_tree
from cogent3.evolve.models import get_model

from phylokit_mcp.alignment import parse_fasta, to_cogent3
from phylokit_mcp.bootstrap import ufboot_tree
from phylokit_mcp.inference import build_ml_tree, tree_log_likelihood

NEWICK = "((A:0.1,B:0.2):0.05,(C:0.3,D:0.4):0.15,E:0.25);"

# What piqtree 0.8.3 puts on a JC tree beside the log-likelihood
# (`piqtree.iqtree._tree._process_tree_yaml`): the model and its motif
# probabilities. A scripted tree carries the same keys, so the likelihood has
# to be picked out from among them.
MODEL_PARAMS = {"model": "JC", "mprobs": {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}}

# A log-likelihood as IQ-TREE prints it, to ten decimals, so that rounding it
# anywhere short of that changes it.
LNL = -64.9937804134


def _tree(params: dict | None):
    tree = make_tree(NEWICK)
    tree.params = params
    return tree


def test_the_likelihood_on_a_tree_is_returned_exactly_as_a_float():
    """The value piqtree stored comes back unchanged, every digit of it. Stored
    as a numpy float it comes back as a plain one, the type
    `TreeResult.log_likelihood` declares. 0.0, the log-likelihood of data with
    probability 1, is a value like any other, not a missing one."""
    for stored, expected in ((LNL, LNL), (np.float64(LNL), LNL), (0.0, 0.0)):
        value = tree_log_likelihood(_tree({**MODEL_PARAMS, "lnL": stored}))
        assert value == expected
        assert type(value) is float


def _refusal(params: dict) -> str:
    return (
        f"IQ-TREE returned a tree with no log-likelihood (params: {params!r}); "
        "the engine's output format has changed."
    )


def test_a_tree_carrying_no_likelihood_is_refused_beside_one_that_does():
    """Refused, whichever way the likelihood is missing: no `params` attribute
    at all, `params` None, `params` empty (a tree read from Newick), `params`
    without "lnL", or "lnL" stored as None. piqtree 0.8.3 never returns such a
    tree (it raises ParseIqTreeError when IQ-TREE's output has no likelihood),
    so only a direct call reaches these paths. The positive control, in the
    same test, is the same tree and keys with the likelihood added: a function
    that refused everything fails it."""
    assert make_tree(NEWICK).params == {}
    for tree, shown in (
        (object(), {}),
        (_tree(None), {}),
        (make_tree(NEWICK), {}),
        (_tree(dict(MODEL_PARAMS)), MODEL_PARAMS),
        (_tree({**MODEL_PARAMS, "lnL": None}), {**MODEL_PARAMS, "lnL": None}),
    ):
        with pytest.raises(RuntimeError) as exc:
            tree_log_likelihood(tree)
        assert str(exc.value) == _refusal(shown)

    assert tree_log_likelihood(_tree({**MODEL_PARAMS, "lnL": LNL})) == LNL


@pytest.fixture(scope="module")
def hard(fasta_hard) -> dict[str, str]:
    return parse_fasta(fasta_hard)


def _jc69_log_likelihood(tree, rows: dict[str, str]) -> float:
    """The JC69 log-likelihood of `rows` on `tree`, at the tree's own branch
    lengths, computed by cogent3 rather than IQ-TREE. JC69's only parameters
    are the branch lengths, so nothing is optimised here."""
    lf = get_model("JC69").make_likelihood_function(tree)
    lf.set_alignment(to_cogent3(rows, "dna"))
    return float(lf.get_log_likelihood())


def _ml_search(rows: dict[str, str]):
    return build_ml_tree(rows, "JC", seed=7)


def _ufboot_search(rows: dict[str, str]):
    tree, _ = ufboot_tree(rows, "JC", seed=7)
    return tree


@pytest.mark.parametrize(
    "search", [_ml_search, _ufboot_search], ids=["ml-search", "ufboot-search"]
)
def test_the_engine_likelihood_is_the_log_likelihood_of_the_tree_returned(hard, search):
    """Real engine, on each tree `infer_tree` reads a likelihood from: the ML
    search's, and UFBoot2's, which is the ML tree of its own run. The value is
    piqtree's, exactly, and it is the log-likelihood of that tree: cogent3,
    scoring the same tree at the same branch lengths, agrees to 1e-6 (measured
    2026-12-09: under 1e-9). The control is the same tree with tips A and G
    swapped, about 28 log units away, so the comparison tells the tree from
    another one."""
    tree = search(hard)
    value = tree_log_likelihood(tree)
    assert type(value) is float
    assert value == tree.params["lnL"] < 0
    assert _jc69_log_likelihood(tree, hard) == pytest.approx(value, abs=1e-6)

    swapped = tree.deepcopy()
    for tip in swapped.tips():
        tip.name = {"A": "G", "G": "A"}.get(tip.name, tip.name)
    assert abs(_jc69_log_likelihood(swapped, hard) - value) > 1
