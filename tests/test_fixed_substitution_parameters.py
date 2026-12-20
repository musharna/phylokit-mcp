"""Fixed substitution rates and state frequencies, read as IQ-TREE reads them.

`model_moltype` refused non-finite values only. IQ-TREE reads a DNA model's
fixed rates by its rate groups (model/modeldna.cpp: n free rates take n values,
or n + 1 to fix the reference rate too, none below 0) and fixed frequencies one
per state (model/modelmarkov.cpp: none below 0, a sum above 1e-5). Values
outside those rules reached IQ-TREE, whose refusal came back as a masked crash.
Values inside them that leave the bases in classes which never exchange
(GTR{0,0,0,0,0}, GTR{1e15,1,1,1,1}) could not be fitted: the likelihood
underflowed, and GTR{0,0,0,0,0,0} and JC{0} aborted the process.

And +ASC: ModelFinder names an ascertainment-corrected model best on an
alignment of variable sites, and piqtree's own parser refuses the component.

Every rule is checked against the real engine here: what `model_moltype`
refuses, IQ-TREE refuses or cannot fit, and what it accepts, IQ-TREE runs.
Models that abort the process are checked at `model_moltype` only.
"""

from __future__ import annotations

import pytest
from piqtree.exceptions import IqTreeError, ParseIqTreeError

from phylokit_mcp import engine, inference, server
from phylokit_mcp.alignment import parse_fasta
from phylokit_mcp.inference import build_ml_tree, model_moltype
from phylokit_mcp.newick import parse_newick

from .conftest import TRUE_NEWICK

# IQ-TREE's free-rate count per model, from its rate groups (`getDNAModelInfo`).
FREE_RATES = {
    **dict.fromkeys(("JC", "JC69", "F81"), 0),
    **dict.fromkeys(("K2P", "K80", "HKY", "HKY85"), 1),
    **dict.fromkeys(("K3P", "K81", "K81u", "TN", "TN93", "TNe"), 2),
    **dict.fromkeys(("TPM2", "TPM2u", "TPM3", "TPM3u"), 2),
    **dict.fromkeys(("TIM", "TIMe", "TIM2", "TIM2e", "TIM3", "TIM3e"), 3),
    **dict.fromkeys(("TVM", "TVMe"), 4),
    **dict.fromkeys(("SYM", "GTR"), 5),
}


def _with(name: str, count: int) -> str:
    return f"{name}{{{','.join(['1.5'] * count)}}}" if count else name


def _simulate(model: str):
    """The engine itself, with no check of this package's in front."""
    return engine.piqtree().simulate_alignment(
        tree=parse_newick(TRUE_NEWICK), model=model, length=20, rand_seed=1
    )


@pytest.mark.parametrize(("name", "n"), sorted(FREE_RATES.items()))
def test_each_model_takes_the_rate_count_iqtree_reads(name, n):
    # Positive control: n values, and n + 1, are accepted, and IQ-TREE runs them.
    for count in (n, n + 1):
        model = _with(name, count)
        assert model_moltype(model) == "dna", model
        out = server.simulate_alignment(TRUE_NEWICK, model=model, length=20)
        assert out["model"] == model
        assert len(parse_fasta(out["fasta"])) == 7
    # One fewer, or one more than n + 1, is refused here, naming the model, and
    # IQ-TREE itself refuses it (so the table is IQ-TREE's, not a belief).
    for count in ([n - 1] if n > 1 else []) + [n + 2]:
        model = _with(name, count)
        with pytest.raises(ValueError) as exc:
            model_moltype(model)
        assert f"{model!r} fixes {count} rate(s)" in str(exc.value)
        with pytest.raises(IqTreeError):
            _simulate(model)


def test_the_table_is_the_one_the_check_reads():
    assert {
        name: int(max(groups)) for name, groups in inference._DNA_RATE_GROUPS.items()
    } == FREE_RATES


@pytest.mark.parametrize(
    "model",
    [
        "GTR{0,0,0,0,0}",  # only G-T, the reference rate, left at 1
        "GTR{0,0,0,0,0,0}",  # aborted the process (SIGABRT)
        "JC{0}",  # aborted the process (SIGABRT)
        "GTR{0,1,0,0,0,0}",
        "K2P{100000001}",  # transitions over 1e8 times the transversions
        "GTR{1e14,1,1,1,1}",  # aborted the process (SIGABRT)
        "GTR{1,1e-12,1e-12,1e-12,1e-12}",
    ],
)
def test_rates_that_leave_the_bases_unlinked_are_refused(model):
    with pytest.raises(ValueError) as exc:
        model_moltype(model)
    assert f"Model {model!r} fixes exchange rates (" in str(exc.value)
    assert "never exchange" in str(exc.value)


@pytest.mark.parametrize(
    "model",
    [
        "GTR{0,1,1,1,1}",  # one zero rate: every base still linked
        "HKY{0}",  # no transitions: transversions link all four
        "K2P{100000000}",  # exactly MAX_RATE_SPREAD
        "K2P{1e-12}",
        "GTR{1e-300,1,1,1,1}",
        "GTR{1e10,1e10,1,1,1e10,1e10}",  # the slow pairs are not needed
    ],
)
def test_rates_that_link_every_base_are_accepted_and_fitted(model, easy_alignment):
    """Positive control on the real engine, the spread's edge included."""
    assert model_moltype(model) == "dna"
    tree = build_ml_tree(parse_fasta(easy_alignment["fasta"]), model, seed=1)
    assert inference.tree_log_likelihood(tree) < 0


def test_the_spread_is_two_orders_under_the_first_measured_failure():
    assert inference.MAX_RATE_SPREAD == 1e8


F20 = ",".join(["0.05"] * 20)


@pytest.mark.parametrize(
    ("model", "kind"),
    [
        ("HKY+F{0.1,0.2,0.3,0.4}", "dna"),
        ("HKY+F{0.5,0.5,0.5,0.5}", "dna"),  # IQ-TREE normalises the sum
        (f"LG+F{{{F20}}}", "protein"),
    ],
)
def test_frequencies_iqtree_reads_are_accepted(model, kind):
    assert model_moltype(model) == kind
    assert len(_simulate(model).names) == 7


@pytest.mark.parametrize(
    "model",
    [
        f"HKY+F{{{F20}}}",  # 20 frequencies for a 4-state model
        "LG+F{0.25,0.25,0.25,0.25}",  # 4 for a 20-state model
        "GTR+F{0,0,0,0}",
        "HKY+F{1e-6,0,0,0}",
        "HKY+F{-0.1,0.4,0.4,0.3}",
    ],
)
def test_frequencies_iqtree_cannot_read_are_refused(model):
    with pytest.raises(ValueError) as exc:
        model_moltype(model)
    assert f"Model {model!r} fixes " in str(exc.value)
    with pytest.raises(IqTreeError):
        _simulate(model)


def _snp_and_full() -> tuple[dict[str, str], dict[str, str]]:
    """A simulated alignment, and its variable sites alone."""
    tree = "(((A:0.2,B:0.2):0.1,(C:0.2,D:0.2):0.1):0.1,(E:0.2,F:0.2):0.1,G:0.3);"
    full = parse_fasta(
        server.simulate_alignment(tree, model="JC", length=200, seed=5)["fasta"]
    )
    keep = [i for i in range(200) if len({s[i] for s in full.values()}) > 1]
    return {n: "".join(s[i] for i in keep) for n, s in full.items()}, full


def test_ascertainment_correction_reaches_the_engine():
    snp, _ = _snp_and_full()
    plain = build_ml_tree(snp, "HKY", seed=1)
    corrected = build_ml_tree(snp, "HKY+ASC", seed=1)
    # +ASC is fitted, not dropped: IQ-TREE reports it, and conditioning on
    # variable sites raises the likelihood of an alignment of only those.
    assert corrected.params["model"] == "HKY+ASC"
    assert inference.tree_log_likelihood(corrected) > inference.tree_log_likelihood(
        plain
    )
    # In any position after the substitution model, as ModelFinder writes it.
    assert build_ml_tree(snp, "GTR+F+ASC+G4", seed=1).params["model"] == (
        "GTR+F+G4+ASC"
    )


def test_ascertainment_correction_survives_the_lnl_lookup_retry(monkeypatch):
    """`engine.build_tree` searches again when piqtree's lnL lookup fails; the
    retry builds the model from what it is handed, +ASC included."""
    snp, _ = _snp_and_full()
    pt = engine.piqtree()
    real = pt.build_tree
    calls = []

    def lookup_fails(*args, **kwargs):
        calls.append(str(args[1]))
        real(*args, **kwargs)  # the real call, so its model must be usable
        raise ParseIqTreeError(engine.LNL_NOT_FOUND)

    monkeypatch.setattr(pt, "build_tree", lookup_fails)
    tree = build_ml_tree(snp, "HKY+ASC", seed=1)
    assert calls == ["HKY+ASC"]
    assert tree.params["model"] == "HKY+ASC"


def test_ascertainment_correction_on_invariant_sites_is_refused_naming_the_model():
    snp, full = _snp_and_full()
    # Positive control: the same call on the variable sites alone.
    assert build_ml_tree(snp, "JC+ASC", seed=1).params["model"] == "JC+ASC"
    with pytest.raises(ValueError) as exc:
        build_ml_tree(full, "JC+ASC", seed=1)
    message = str(exc.value)
    assert message.startswith("Model 'JC+ASC' has +ASC")
    assert "Invalid use of +ASC because of" in message
    assert "invariant sites in the alignment" in message
    # A column that varies only by a gap is invariant to IQ-TREE.
    gapped = {n: s + ("-" if n == "A" else "C") for n, s in snp.items()}
    with pytest.raises(ValueError, match="because of 1 invariant sites"):
        build_ml_tree(gapped, "JC+ASC", seed=1)


def test_infer_tree_refuses_ascertainment_on_invariant_sites_naming_the_model():
    snp, full = _snp_and_full()
    fasta = "".join(f">{n}\n{s}\n" for n, s in full.items())
    with pytest.raises(ValueError, match=r"Model 'HKY\+ASC' has \+ASC"):
        server.infer_tree(fasta, model="HKY+ASC", replicates=20)
    # Positive control: and so is `infer_tree` on the variable sites alone.
    ok = server.infer_tree(
        "".join(f">{n}\n{s}\n" for n, s in snp.items()),
        model="HKY+ASC",
        replicates=20,
    )
    assert ok["model"] == "HKY+ASC"


def test_ascertainment_correction_given_twice_is_refused():
    assert model_moltype("HKY+ASC") == "dna"
    with pytest.raises(ValueError, match=r"'HKY\+ASC\+ASC' contains \+ASC more"):
        model_moltype("HKY+ASC+ASC")
