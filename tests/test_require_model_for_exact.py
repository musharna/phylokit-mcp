"""require_model_for: a model over the other molecule type is refused, and the
refusal names a model of the RIGHT type to use instead.

No test read the refusal for a DNA model on protein data, so its suggestion
could name the DNA models, or be cased or padded differently, unseen (#51
sweep, mutants 8, 15, 16 and 17). Each direction is compared whole here,
beside each model accepted for its own molecule type.
"""

from __future__ import annotations

import pytest

from phylokit_mcp.inference import require_model_for


def test_a_dna_model_on_protein_suggests_a_protein_model():
    assert require_model_for("LG+G", "protein") is None
    with pytest.raises(ValueError) as exc:
        require_model_for("GTR+G", "protein")
    assert str(exc.value) == (
        "Model 'GTR+G' is a dna model but sequence_type is 'protein'. Use a "
        "protein model such as 'LG+G', or pass sequence_type='dna' if the data "
        "are dna."
    )


def test_a_protein_model_on_dna_suggests_a_dna_model():
    assert require_model_for("GTR+G", "dna") is None
    with pytest.raises(ValueError) as exc:
        require_model_for("LG", "dna")
    assert str(exc.value) == (
        "Model 'LG' is a protein model but sequence_type is 'dna'. Use a dna "
        "model such as 'GTR+G' or 'HKY', or pass sequence_type='protein' if the "
        "data are protein."
    )


def test_each_suggested_model_is_accepted_for_the_type_it_is_suggested_for():
    """The refusal's advice is itself checked: following it works."""
    for model in ("GTR+G", "HKY"):
        assert require_model_for(model, "dna") is None
    assert require_model_for("LG+G", "protein") is None
