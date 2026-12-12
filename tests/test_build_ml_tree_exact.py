"""build_ml_tree sends its seed (default 1), model and molecule type to the engine.

Every caller of `build_ml_tree` passes its seed, so its own default of 1 went
unobserved, and no tree could show it either: the same seed does not
reproduce a tree bit-exactly (engine.py, SUPPORT_DRIFT), so a tree cannot tell
seed 1 from seed 2 (#51 sweep, mutant 1). The engine call is recorded here and
still made, so each tree returned is the engine's own.
"""

from __future__ import annotations

import piqtree

from phylokit_mcp.inference import build_ml_tree

DNA = {
    "A": "ACGTACGTACGTAAGTACGTACCTACGTAC",
    "B": "ACGTACGTACGTAAGTACGTACCTACGTAA",
    "C": "ACGTTCGTACGAACGTACGAACGTACGTTC",
    "D": "ACGTTCGTACGAACGTACGAACGTACGTTA",
    "E": "TCGTTCGAACGAACGTTCGAACGTAGGTTC",
}

# test_protein.py's rows: two clades, and residues no DNA alphabet has.
PROTEIN = {
    "a": "MKVLEAIGKTLSDAWKMKVLEAIGKTLSDAWK",
    "b": "MKVLEAIGKTLSDAYKMKVLEAIGKTLSDAWK",
    "c": "MRVLEAVGKTLSDAWKMRVLEAVGKTLSDAWK",
    "d": "MRVLEAVGRTLSDAWKMRVLEAVGKTLSDAWK",
}


def test_the_default_seed_is_1_and_the_declared_moltype_reaches_the_engine(
    monkeypatch,
):
    real = piqtree.build_tree
    calls: list[tuple] = []

    def record(aln, model, **kwargs):
        calls.append((aln.moltype.label, aln.names, model, kwargs))
        return real(aln, model, **kwargs)

    monkeypatch.setattr(piqtree, "build_tree", record)
    default = build_ml_tree(DNA, "JC")
    explicit = build_ml_tree(DNA, "K2P", seed=7, moltype="dna")
    protein = build_ml_tree(PROTEIN, "LG", seed=3, moltype="protein")
    assert calls == [
        ("dna", tuple(DNA), "JC", {"rand_seed": 1, "other_options": "-st DNA"}),
        ("dna", tuple(DNA), "K2P", {"rand_seed": 7, "other_options": "-st DNA"}),
        (
            "protein",
            tuple(PROTEIN),
            "LG",
            {"rand_seed": 3, "other_options": "-st AA"},
        ),
    ]
    for tree, rows in ((default, DNA), (explicit, DNA), (protein, PROTEIN)):
        assert set(tree.get_tip_names()) == set(rows)
        assert tree.params["lnL"] < 0
