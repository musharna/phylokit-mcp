"""model_moltype: piqtree's classification of a model, and its refusal of a kind
this server does not support.

piqtree 0.8.3 classifies every model it parses as "nucleotide" or "protein",
so the refusal of any other kind is reached by no real model name, and its
message could be `None` or crash on `sorted(None)` unseen (#51 sweep, mutants
3 and 4). It is a guard for the day piqtree classifies a model as something
else (codon, binary, morphology): the parser is replaced here by one that
returns such a kind, beside real names through the real parser.
"""

from __future__ import annotations

import piqtree.model
import pytest

from phylokit_mcp.inference import model_moltype


class _Kind:
    def __init__(self, kind: str) -> None:
        self._kind = kind

    def model_type(self) -> str:
        return self._kind


class _Parsed:
    def __init__(self, kind: str) -> None:
        self.submod_type = _Kind(kind)


def test_real_models_are_classified_by_piqtrees_own_parser():
    assert model_moltype("GTR+F+G4") == "dna"
    assert model_moltype("JC") == "dna"
    assert model_moltype("LG+G") == "protein"
    assert model_moltype("WAG") == "protein"
    # A name the parser does not know is refused with the parser's message.
    with pytest.raises(ValueError, match="Unknown substitution model"):
        model_moltype("HKY99")


def test_a_kind_other_than_nucleotide_or_protein_is_refused_by_name(monkeypatch):
    seen: list[str] = []

    def parse(name: str) -> _Parsed:
        seen.append(name)
        return _Parsed({"GY": "codon", "HKY": "nucleotide"}[name])

    monkeypatch.setattr(piqtree.model, "make_model", parse)
    # Positive control: the stand-in parser's nucleotide answer is accepted.
    assert model_moltype("HKY") == "dna"
    with pytest.raises(ValueError) as exc:
        model_moltype("GY")
    assert str(exc.value) == (
        "Model 'GY' is a codon model; this server supports ['dna', 'protein'] only."
    )
    assert exc.value.__cause__ is None
    assert exc.value.__suppress_context__ is True
    assert seen == ["HKY", "GY"]
