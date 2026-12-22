"""Tree building and model selection.

Model selection returns the runners-up, not just the winner. IQ-TREE's
`model_finder` reports a single best model per criterion, and a caller handed one
name will state it as a finding. Measured on the test suite's 300-site alignment
simulated under JC (piqtree 0.8.3, simulation seed 42, ModelFinder seed 1), the
AIC winner is TPM2u (one model with TPM2, see `same_model_warnings`) — a model
the data were not generated under — and JC trails it by only 0.7 AIC units. A
winner without its margin is a claim the numbers do not support.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

from .engine import build_tree, engine_model, piqtree, uninterrupted

# Conventional readings of an information-criterion gap. Burnham & Anderson
# (2002) treat models within ~2 of the best as essentially indistinguishable.
DELTA_INDISTINGUISHABLE = 2.0
# The decimals a delta is reported to, and compared with that line at. Two
# models exactly 2 apart come out of the float subtraction as 2.0000000000002,
# so the reply printed a delta of 2.0 and left the model out of the ties. The
# rest of the rounding is under the optimiser's own noise
# (SAME_MODEL_LNL_TOLERANCE).
DELTA_DECIMALS = 3
CRITERIA = ("AIC", "AICc", "BIC")


@dataclass(frozen=True)
class ModelScore:
    name: str
    log_likelihood: float
    n_free_parameters: int
    aic: float
    aicc: float | None
    bic: float
    delta: float

    def as_dict(self) -> dict:
        return {
            "model": self.name,
            "log_likelihood": round(self.log_likelihood, 4),
            "n_free_parameters": self.n_free_parameters,
            "aic": round(self.aic, 3),
            "aicc": None if self.aicc is None else round(self.aicc, 3),
            "bic": round(self.bic, 3),
            "delta": round(self.delta, DELTA_DECIMALS),
        }


def _information_criteria(
    lnl: float, k: int, n_sites: int
) -> tuple[float, float | None, float]:
    aic = 2 * k - 2 * lnl
    bic = k * math.log(n_sites) - 2 * lnl
    # AICc is undefined once the parameter count reaches the sample size; a
    # negative or infinite correction term is worse than declining to report it.
    aicc = aic + (2 * k * (k + 1)) / (n_sites - k - 1) if n_sites - k - 1 > 0 else None
    return aic, aicc, bic


def _stats_by_name(model_stats: dict) -> dict[str, object]:
    """One entry per model name.

    piqtree 0.8.3's `ModelFinderResult.model_stats` holds every model under its
    string name, then adds the best AIC, AICc and BIC models again under `Model`
    object keys, which do not compare equal to those strings. Iterated as is,
    the best model appeared up to three times and was listed as
    indistinguishable from itself. The extra keys carry the same statistics as
    the string key; two entries under one name that DISAGREE would be a
    different, unexplained state, so that is refused rather than resolved.
    """
    by_name: dict[str, object] = {}
    for key, stat in model_stats.items():
        name = str(key)
        if name not in by_name:
            by_name[name] = stat
            continue
        seen = by_name[name]
        fields = ("lnL", "nfp")
        if [getattr(seen, f, None) for f in fields] != [
            getattr(stat, f, None) for f in fields
        ]:
            raise RuntimeError(
                f"model_finder reported {name!r} twice with different "
                f"statistics: {seen!r} and {stat!r}."
            )
    return by_name


def _unscorable(name: str, stat: object, lnl: object, k: object) -> RuntimeError:
    """The refusal for a model ModelFinder reported without lnL or nfp.

    Every model ModelFinder scores carries both (piqtree's `ModelResultValue`
    requires them). An entry without one is the engine's output changing shape,
    and it is refused. It used to be skipped: the model vanished from the
    ranking, even one the caller had named, and the others were ranked as if it
    had lost. Built only on failure: the check itself stays inline in each loop,
    which `benchmarks/perf` counts per call.
    """
    missing = " or ".join(f for f, v in (("lnL", lnl), ("nfp", k)) if v is None)
    return RuntimeError(
        f"model_finder's statistics for {name!r} have no {missing} "
        f"({stat!r}), so the model cannot be scored. Leaving it out would rank "
        "the other models as if it had lost; the engine's output format has "
        "changed."
    )


def rank_models(
    model_stats: dict, n_sites: int, criterion: str = "AIC"
) -> list[ModelScore]:
    """Every candidate model scored and ranked, best first, with delta to best."""
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}, got {criterion!r}")

    scored: list[ModelScore] = []
    for name, stat in _stats_by_name(model_stats).items():
        lnl = getattr(stat, "lnL", None)
        k = getattr(stat, "nfp", None)
        if lnl is None or k is None:
            raise _unscorable(name, stat, lnl, k)
        aic, aicc, bic = _information_criteria(float(lnl), int(k), n_sites)
        scored.append(ModelScore(name, float(lnl), int(k), aic, aicc, bic, delta=0.0))

    # Where AICc is undefined (n-k-1 <= 0) the model is ranked as IQ-TREE ranks
    # it: AIC + 2k(k+1)/max(n-k-1, 1) (main/phylotesting.cpp,
    # `computeInformationScores`), the largest correction it can have. Its AIC
    # alone dropped the correction from exactly the models AICc penalises
    # most: on 12 taxa x 30 sites, GTR+F+ASC (29 parameters) won where
    # ModelFinder chose JC+ASC. The reported `aicc` stays None.
    def key(m: ModelScore) -> float:
        k = m.n_free_parameters
        value = {
            "AIC": m.aic,
            "AICc": m.aicc if m.aicc is not None else m.aic + 2 * k * (k + 1),
            "BIC": m.bic,
        }
        return value[criterion]

    scored.sort(key=key)
    if not scored:
        return []
    best = key(scored[0])
    return [
        ModelScore(
            m.name,
            m.log_likelihood,
            m.n_free_parameters,
            m.aic,
            m.aicc,
            m.bic,
            key(m) - best,
        )
        for m in scored
    ]


# Textbook names IQ-TREE does not use, and the IQ-TREE model each one means.
# HKY85 and F81 estimate base frequencies; IQ-TREE's bare "HKY" and "F81" are
# scored by model_finder with EQUAL frequencies (measured: bare F81 has the
# log-likelihood and parameter count of JC), so HKY85 is "HKY+F". Bare "F81" is
# an IQ-TREE name in its own right and is not rewritten; the same-likelihood
# warning (`same_model_warnings`) is what flags it.
TEXTBOOK_NAMES = {"JC69": "JC", "K80": "K2P", "HKY85": "HKY+F"}


def restrict_models(
    model_stats: dict, models: list[str]
) -> tuple[dict, dict[str, str], list[dict]]:
    """`model_stats` cut down to the named models.

    Returns the subset, the textbook names that were resolved to IQ-TREE names,
    and warnings for requested models that are the same model under two names
    (`same_model_warnings`). An unknown name is refused
    with the names that were compared, never dropped: a silently shorter set
    would rank the survivors as if the missing model had lost.
    """
    if not models:
        raise ValueError("models is empty; omit it to rank every model.")
    by_name = _stats_by_name(model_stats)
    resolved = {
        m: TEXTBOOK_NAMES[m] for m in models if m not in by_name and m in TEXTBOOK_NAMES
    }
    wanted = [resolved.get(m, m) for m in models]
    unknown = [m for m, w in zip(models, wanted) if w not in by_name]
    if unknown:
        bases = sorted({n.split("+")[0] for n in by_name})
        raise ValueError(
            f"model_finder did not score {unknown}. Use IQ-TREE names with their "
            f"suffixes, e.g. 'HKY+F', 'F81+F', 'K2P', 'JC', 'GTR+F+G4'. Base names "
            f"it scored: {bases}."
        )
    subset = {w: by_name[w] for w in dict.fromkeys(wanted)}
    return subset, resolved, same_model_warnings(subset)


# Two names for one model differ in log-likelihood only by the optimiser's
# convergence: measured 2026-11-10 on the suite's seed-42 alignment, F81 and JC
# 1e-6 apart, TPM2 and TPM2u 1.4e-5. An exact comparison called those two
# models. Under 1e-3 the AIC gap is under 0.002, which the reply prints
# (delta, 3 decimals) as no gap at all.
SAME_MODEL_LNL_TOLERANCE = 1e-3


def same_model_warnings(stats: dict, shown: list[str] | None = None) -> list[dict]:
    """One warning per pair of names that are one model in these statistics.

    One model means the same parameter count and log-likelihoods within
    SAME_MODEL_LNL_TOLERANCE. ModelFinder scores a bare unequal-frequency name
    with equal frequencies, so it ranks each such model twice: measured on
    JC-simulated data, F81 = JC, HKY = K2P, TN = TNe, GTR = SYM, TPM2u = TPM2,
    TPM3u = TPM3, TIM = TIMe, TVM = TVMe, each also with +I and +G4. Each name
    is paired with the first earlier name it matches. With `shown`, only pairs
    with at least one of those names are reported: the default ranking scores
    every model, and the caller sees `top_n` of them.
    """
    warnings: list[dict] = []
    # The first name seen for each parameter count, with its log-likelihood.
    firsts: dict[int, list[tuple[str, float]]] = {}
    for name, stat in stats.items():
        lnl = getattr(stat, "lnL", None)
        k = getattr(stat, "nfp", None)
        if lnl is None or k is None:
            raise _unscorable(name, stat, lnl, k)
        twin = None
        for first, first_lnl in firsts.get(k, []):
            if abs(first_lnl - lnl) <= SAME_MODEL_LNL_TOLERANCE:
                twin = first
                break
        if twin is None:
            firsts.setdefault(k, []).append((name, float(lnl)))
            continue
        if shown is not None and twin not in shown and name not in shown:
            continue
        warnings.append(
            {
                "code": "same_model_two_names",
                "message": (
                    f"{twin!r} and {name!r} have the same log-likelihood and "
                    "parameter count: they are one model here. ModelFinder scores "
                    "a bare 'F81', 'HKY', 'TN' or 'GTR' with equal base frequencies "
                    "(F81 = JC, HKY = K2P, TN = TNe, GTR = SYM); the textbook F81 "
                    "and HKY85 are 'F81+F' and 'HKY+F'."
                ),
                "models": [twin, name],
            }
        )
    return warnings


# IQ-TREE's name for each molecule type this server takes, as its `-st` option.
_IQTREE_SEQUENCE_TYPE = {"dna": "DNA", "protein": "AA"}


def sequence_type_option(moltype: str) -> str:
    """The IQ-TREE option that states the declared molecule type.

    piqtree hands IQ-TREE the names and the sequence strings and nothing else,
    so without this IQ-TREE detects the type from the characters. A protein
    alignment of A, C, G and T only was read as DNA: model selection ranked
    nucleotide models for it, and a protein model failed with "File not found
    LG". The type is declared, never inferred, all the way to the engine.
    """
    return f"-st {_IQTREE_SEQUENCE_TYPE[moltype]}"


def model_finder_stats(aln, seed: int) -> dict:
    """ModelFinder's per-model statistics, keyed by IQ-TREE's model names.

    piqtree 0.8.3's `model_finder` builds a ModelFinderResult whose constructor
    parses the three best-model names with `make_model`, and that parser does
    not know every name ModelFinder reports. On the agent benchmark's q23 and
    q26 alignments the AIC winner is bare "K3Pu", and the whole call failed
    with "Unknown substitution model: 'K3Pu'", every statistic lost with it.
    The statistics are all in IQ-TREE's raw output, so they are read from it
    here, with piqtree's own call and parser for each value. This uses
    piqtree's private `_model_finder` module; `tests/test_models.py` checks
    that it returns exactly what the public call returns where that call works.
    """
    piqtree()  # the engine module, imported under engine.py's thread pin
    # PyYAML is piqtree's dependency, and this parses piqtree's output exactly
    # as its own model_finder does; it goes if that private module changes.
    import yaml  # type: ignore[import-untyped]
    from piqtree.iqtree import _model_finder as mf
    from piqtree.util import process_rand_seed_nonzero

    names = aln.names
    raw = yaml.safe_load(
        uninterrupted(
            mf.iq_model_finder,
            names,
            [str(s) for s in aln.iter_seqs(names)],
            process_rand_seed_nonzero(seed),
            "",
            "",
            "",
            1,
            # The molecule type `to_cogent3` built the alignment with.
            sequence_type_option(aln.moltype.label),
        )
    )
    return {
        key: mf.ModelResultValue.from_string(val)
        for key, val in raw.items()
        if not key.startswith(("best_", "initTree")) and isinstance(val, str)
    }


def select_model(
    seqs: dict[str, str],
    criterion: str = "AIC",
    seed: int = 1,
    top_n: int = 5,
    moltype: str = "dna",
    models: list[str] | None = None,
) -> dict:
    """Rank substitution models, and say how much the winner actually won by.

    With `models`, the ranking, deltas, ties and per-criterion winners are all
    computed within that set, from the same model_finder run.
    """
    from .alignment import to_cogent3

    # Checked here, before ModelFinder: `models` was first read by
    # `restrict_models` after every model had been fitted, where a non-string
    # name was a bare TypeError and a bare string was split into characters.
    if models is not None:
        if isinstance(models, (str, bytes)) or not isinstance(models, Iterable):
            raise ValueError(
                f"models must be a list of model names (strings), got {models!r}."
            )
        models = list(models)
        not_names = [m for m in models if not isinstance(m, str)]
        if not_names:
            raise ValueError(
                "models must be a list of model names (strings); these are "
                f"not: {not_names!r}."
            )
        if not models:
            raise ValueError("models is empty; omit it to rank every model.")
    n_sites = len(next(iter(seqs.values())))
    stats = model_finder_stats(to_cogent3(seqs, moltype), seed)
    resolved: dict[str, str] = {}
    warnings: list[dict] = []
    if models is not None:
        stats, resolved, warnings = restrict_models(stats, models)
    ranked = rank_models(stats, n_sites, criterion)
    if not ranked:
        raise RuntimeError("model_finder returned no scoreable models.")

    ties = [
        m
        for m in ranked[1:]
        if round(m.delta, DELTA_DECIMALS) <= DELTA_INDISTINGUISHABLE
    ]
    best_by = {c: rank_models(stats, n_sites, c)[0].name for c in CRITERIA}
    # A named set is returned whole: it was asked for model by model.
    shown = ranked if models is not None else ranked[: max(1, top_n)]
    out = {
        "criterion": criterion,
        "best_model": ranked[0].name,
        "n_models_compared": len(ranked),
        "ranking": [m.as_dict() for m in shown],
        "indistinguishable_from_best": [m.name for m in ties],
        "best_by_criterion": best_by,
        "criteria_agree": len(set(best_by.values())) == 1,
        "seed": seed,
    }
    if models is not None:
        out["restricted_to"] = list(stats)
        out["resolved_names"] = resolved
    else:
        # The same advisory as a named set gets: without it the default ranking
        # could name F81 the winner over JC, at delta 0, as if they differed.
        warnings = same_model_warnings(stats, shown=[m.name for m in shown])
    out["model_warnings"] = warnings
    return out


# piqtree's own classification of a substitution model, mapped onto this
# server's sequence_type vocabulary.
_MODEL_KIND_TO_MOLTYPE = {"nucleotide": "dna", "protein": "protein"}


# IQ-TREE's lowest gamma shape (MIN_GAMMA_SHAPE, utils/tools.h): a fixed shape
# below it is fitted as this value.
MIN_GAMMA_SHAPE = 0.02
# Above this a fixed shape is refused. IQ-TREE's chi-square quantile (AS 91)
# iterates on exp(lnGamma(shape) + ...), whose rounding error grows with the
# shape; measured on piqtree 0.8.3: G4 at 2.7e15-7.2e15 and G16 at 1e15 ran
# over 60 s, 1e20 ran 605 s, all under the server's one engine lock. Every
# sampled shape up to 1e12, G2 to G32, ran in the usual time; this is two
# orders under that. IQ-TREE itself never estimates a shape above 1000.
MAX_FIXED_GAMMA_SHAPE = 1e10


def _require_finite_parameters(model: str, parsed) -> None:
    """Refuse a model whose fixed parameters IQ-TREE would not use as given.

    piqtree's parser reads each `{...}` value with Python's `float`, which
    accepts "nan" and "inf", and passes them on. IQ-TREE then aborts the whole
    process on a NaN rate or state frequency (SIGABRT, measured on piqtree
    0.8.3): every later call, and every other client, loses the server. The
    values are read from the string piqtree hands the engine, `str(parsed)`,
    where every brace group is a comma-separated list of floats.

    Finite is not enough for the rate-heterogeneity values, which IQ-TREE
    substitutes without a word (model/rategamma.cpp): a gamma shape of 0 or
    less is estimated instead of fixed, so `JC+G{-1}` was fitted as `JC+G`
    and reported as `JC+G{-1}`; a shape under MIN_GAMMA_SHAPE is fitted as
    MIN_GAMMA_SHAPE; one above MAX_FIXED_GAMMA_SHAPE can hold the engine for
    many minutes; and a negative free-rate weight is fitted as a negative
    share of the sites. A category count below 1 (`JC+G0`, `JC+R-1`) it does
    refuse, but only once the run has started, which read as a crash. These are
    read from piqtree's parsed rate model, whose attributes hold the values
    `str(parsed)` writes.
    """
    for group in re.findall(r"\{([^{}]*)\}", str(parsed)):
        for item in group.split(","):
            try:
                finite = math.isfinite(float(item))
            except ValueError:
                finite = False
            if not finite:
                raise ValueError(
                    f"Model {model!r} has a parameter {item!r} that is "
                    "not a finite number. Fixed rates, frequencies and shape "
                    "parameters must be finite, e.g. 'GTR+G{0.5}'."
                )
    # Plain attributes, not piqtree's properties: no call into the engine's
    # API, which `benchmarks/perf` counts. Each is None where the model has no
    # rate model or leaves its values to be estimated.
    rate_model = getattr(getattr(parsed, "rate_type", None), "rate_model", None)
    categories = getattr(rate_model, "rate_categories", None)
    if categories is not None and categories < 1:
        raise ValueError(
            f"Model {model!r} asks for {categories} rate categories. IQ-TREE "
            "needs at least 1; write '+G' or '+R' with no number for its "
            "default of 4."
        )
    shape = getattr(rate_model, "alpha", None)
    if shape is not None and not MIN_GAMMA_SHAPE <= shape <= MAX_FIXED_GAMMA_SHAPE:
        raise ValueError(
            f"Model {model!r} fixes the gamma shape at {shape!r}, outside the "
            f"{MIN_GAMMA_SHAPE:g} to {MAX_FIXED_GAMMA_SHAPE:g} that IQ-TREE fits "
            "as given: it estimates a shape of 0 or less instead of fixing it, "
            f"fits a smaller one as {MIN_GAMMA_SHAPE:g}, and can run for many "
            "minutes on a larger one. Write '+G' with no value to estimate the "
            "shape."
        )
    weights = getattr(rate_model, "weights", None)
    rates = getattr(rate_model, "rates", None)
    if weights is not None and rates is not None and min(weights + rates) < 0:
        raise ValueError(
            f"Model {model!r} fixes a free-rate weight or rate below 0 (weights "
            f"{weights!r}, rates {rates!r}). IQ-TREE fits a negative weight as "
            "a negative share of the sites and reports its likelihood, and "
            "refuses a negative rate only once the run has started. Free-rate "
            "weights and rates must be 0 or more."
        )


# IQ-TREE's rate groups for each reversible DNA model (model/modeldna.cpp,
# `getDNAModelInfo`), keyed by piqtree's name for the model: one digit per base
# pair, in the order of `_BASE_PAIRS`. Groups 1 to n are the model's free
# rates, fixed in order by the values in its braces; group 0 is the reference
# rate, 1 unless one value more is given (`ModelDNA::readRates`).
_DNA_RATE_GROUPS = {
    **dict.fromkeys(("JC", "JC69", "F81"), "000000"),
    **dict.fromkeys(("K2P", "K80", "HKY", "HKY85"), "010010"),
    **dict.fromkeys(("K3P", "K81", "K81u"), "012210"),
    **dict.fromkeys(("TN", "TN93", "TNe"), "010020"),
    **dict.fromkeys(("TPM2", "TPM2u"), "121020"),
    **dict.fromkeys(("TPM3", "TPM3u"), "120120"),
    **dict.fromkeys(("TIM", "TIMe"), "012230"),
    **dict.fromkeys(("TIM2", "TIM2e"), "121030"),
    **dict.fromkeys(("TIM3", "TIM3e"), "120130"),
    **dict.fromkeys(("TVM", "TVMe"), "412310"),
    **dict.fromkeys(("SYM", "GTR"), "123450"),
}
_BASE_PAIRS = ("AC", "AG", "AT", "CG", "CT", "GT")
# A rate under 1/MAX_RATE_SPREAD of the fastest does not link its two bases.
# IQ-TREE cannot fit a model whose rates leave the bases in classes that do
# not exchange. Measured on piqtree 0.8.3, on simulated alignments of 60-1000
# sites: GTR{0,0,0,0,0}, and K2P{k} and GTR{k,1,1,1,1} at k = 1e12, 1e13 and
# 1e15, failed with "Numerical underflow" on all three tried, and
# GTR{1e14,1,1,1,1}, GTR{0,0,0,0,0,0} and JC{0} aborted the process
# (SIGABRT). At k = 1e10, K2P failed on three of five alignments (branch
# lengths 0.01-0.8); every k up to 1e9 fitted on all five. The bound is two
# orders under the first failure, as MAX_FIXED_GAMMA_SHAPE is.
MAX_RATE_SPREAD = 1e8
# The state count IQ-TREE reads fixed frequencies for, per molecule type.
_N_STATES = {"dna": 4, "protein": 20}
# IQ-TREE refuses fixed frequencies summing to this or less
# (`ModelMarkov::readStateFreq`).
_MIN_FREQUENCY_SUM = 1e-5


def _fixed_rates(model: str) -> list[float] | None:
    """The values in the substitution model's own braces, or None if it has none.

    Read here, before piqtree's parser: piqtree reads them with a bare
    `float()`, so 'HKY{1,x}' and 'GTR{}' were refused as "could not convert
    string to float: 'x'", naming neither the model nor the argument. Split as
    piqtree splits them (at the first '+', then at ','); a missing closing
    brace is left to piqtree, whose message names the model.
    """
    head = model.split("+", 1)[0]
    start = head.find("{")
    if start == -1 or not head.endswith("}"):
        return None
    values = []
    for item in head[start + 1 : -1].split(","):
        try:
            values.append(float(item.strip()))
        except ValueError:
            raise ValueError(
                f"Model {model!r} fixes a rate {item.strip()!r} that is not a "
                "number. Fixed rates are numbers separated by commas, e.g. "
                "'HKY{2}' or 'GTR{1,2,1,1,2}'."
            ) from None
    return values


def _require_usable_rates(model: str, parsed, values: list[float] | None) -> None:
    """Refuse fixed exchange rates IQ-TREE cannot read, or cannot fit.

    Read as `ModelDNA::readRates` reads them: a model with n free rates takes
    n values, or n + 1 to fix the reference rate too, and none below 0. Fewer
    ('GTR{1,2}') or a negative one ('HKY{-2}') reached IQ-TREE, whose refusal
    came back as a crash. Then the rate matrix those values make must link
    every base to every other through rates within MAX_RATE_SPREAD of the
    fastest: 'GTR{0,0,0,0,0}' (only G-T, the reference rate, left at 1) and
    'GTR{1e15,1,1,1,1}' could not be fitted, and 'GTR{0,0,0,0,0,0}' aborted
    the process. Models IQ-TREE reads another way (UNREST, the Lie Markov
    models) have no entry in `_DNA_RATE_GROUPS` and are not checked here.
    """
    if values is None:
        return
    # A plain attribute, not piqtree's `base_model` property: no call into the
    # engine's API, which `benchmarks/perf` counts. Only a parameterised DNA
    # model has it, and only those have values to read.
    name = str(getattr(getattr(parsed.submod_type, "dna_model", None), "value", ""))
    groups = _DNA_RATE_GROUPS.get(name)
    if groups is None:
        return
    n = int(max(groups))
    if len(values) not in (n, n + 1):
        example = f"{name}{{{','.join(['1'] * n)}}}" if n else name
        raise ValueError(
            f"Model {model!r} fixes {len(values)} rate(s); {name} has {n} free "
            f"rate(s), so it takes {n}, or {n + 1} to fix its reference rate "
            f"(otherwise 1) too, e.g. {example!r}."
        )
    negative = [v for v in values if v < 0]
    if negative:
        raise ValueError(
            f"Model {model!r} fixes a rate below 0 ({negative[0]!r}). IQ-TREE "
            "refuses a negative rate only once the run has started. Exchange "
            "rates must be 0 or more."
        )
    by_group = {str(i + 1): v for i, v in enumerate(values[:n])}
    by_group["0"] = values[n] if len(values) > n else 1.0
    rates = [by_group[g] for g in groups]
    fastest = max(rates)
    linked = {b: {b} for b in "ACGT"}
    for pair, rate in zip(_BASE_PAIRS, rates):
        if rate > 0 and rate * MAX_RATE_SPREAD >= fastest:
            joined = linked[pair[0]] | linked[pair[1]]
            for b in joined:
                linked[b] = joined
    classes = sorted({"".join(sorted(c)) for c in linked.values()})
    if len(classes) > 1:
        shown = ", ".join(f"{p[0]}-{p[1]} {r:g}" for p, r in zip(_BASE_PAIRS, rates))
        raise ValueError(
            f"Model {model!r} fixes exchange rates ({shown}) under which "
            f"{' and '.join(classes)} never exchange: every rate between them "
            f"is 0 or under 1/{MAX_RATE_SPREAD:g} of the fastest. IQ-TREE "
            "cannot fit such a model (its likelihood underflows, or the "
            "process aborts). Fix rates that link every base to every other, "
            "e.g. 'GTR{0,1,1,1,1}', or leave them to be estimated."
        )


def _require_usable_frequencies(model: str, parsed, moltype: str) -> None:
    """Refuse fixed state frequencies IQ-TREE cannot read.

    Read as `ModelMarkov::readStateFreq` reads them: one per state of the
    model's molecule type, none below 0, and a sum above 1e-5 (they are then
    normalised to sum to 1). Otherwise IQ-TREE's refusal came back as a crash.
    """
    frequencies = getattr(getattr(parsed, "freq_type", None), "frequencies", None)
    if frequencies is None:
        return
    n_states = _N_STATES[moltype]
    if len(frequencies) != n_states:
        raise ValueError(
            f"Model {model!r} fixes {len(frequencies)} state frequencies; a "
            f"{moltype} model takes {n_states}, one per state."
        )
    if min(frequencies) < 0 or sum(frequencies) <= _MIN_FREQUENCY_SUM:
        raise ValueError(
            f"Model {model!r} fixes state frequencies {list(frequencies)!r}; "
            "each must be 0 or more and their sum above 0. IQ-TREE refuses "
            "these only once the run has started."
        )


def model_moltype(model: str) -> str:
    """The molecule type a substitution model is defined over, per piqtree.

    Parsed with piqtree's `make_model`, the same parser the engine call uses
    (through `engine_model`, which keeps +ASC), so a name it does not know is
    refused here with its message rather than later. Its fixed values are then
    read as IQ-TREE reads them. Every tool that passes a model to the engine
    (`infer_tree` through `require_model_for`, `simulate_alignment` directly)
    calls this first.
    """
    rates = _fixed_rates(model)
    parsed = engine_model(model)
    _require_finite_parameters(model, parsed)
    kind = parsed.submod_type.model_type()
    try:
        moltype = _MODEL_KIND_TO_MOLTYPE[kind]
    except KeyError:
        raise ValueError(
            f"Model {model!r} is a {kind} model; this server supports "
            f"{sorted(_MODEL_KIND_TO_MOLTYPE.values())} only."
        ) from None
    _require_usable_rates(model, parsed, rates)
    _require_usable_frequencies(model, parsed, moltype)
    return moltype


def require_model_for(model: str, moltype: str) -> None:
    """Refuse a model defined over the other molecule type, before the engine.

    IQ-TREE's own answer to `LG` on DNA, or `GTR` on protein, is "File not found
    LG" -- a RuntimeError the server could only report as a crash, for what is a
    mismatch in the caller's arguments.
    """
    wanted = model_moltype(model)
    if wanted != moltype:
        raise ValueError(
            f"Model {model!r} is a {wanted} model but sequence_type is "
            f"{moltype!r}. Use a {moltype} model"
            + (" such as 'GTR+G' or 'HKY'" if moltype == "dna" else " such as 'LG+G'")
            + f", or pass sequence_type={wanted!r} if the data are {wanted}."
        )


def build_ml_tree(
    seqs: dict[str, str], model: str, seed: int = 1, moltype: str = "dna"
):
    from .alignment import to_cogent3

    return build_tree(
        piqtree(),
        to_cogent3(seqs, moltype),
        model,
        rand_seed=seed,
        other_options=sequence_type_option(moltype),
    )


def tree_log_likelihood(tree) -> float:
    """The log-likelihood IQ-TREE reported for `tree`.

    piqtree sets `params["lnL"]` on every tree it returns. A tree without one is
    the engine's output changing shape, and it is refused: a missing value was
    reported as `log_likelihood: null` beside a tree that had been fitted.
    """
    params = getattr(tree, "params", None) or {}
    lnl = params.get("lnL")
    if lnl is None:
        raise RuntimeError(
            "IQ-TREE returned a tree with no log-likelihood (params: "
            f"{params!r}); the engine's output format has changed."
        )
    return float(lnl)
