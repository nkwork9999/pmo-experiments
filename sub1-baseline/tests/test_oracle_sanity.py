"""Guard against silently broken pretrained PyTDC oracles.

scikit-learn 1.5 and newer cannot correctly load the GSK3B/JNK3 pickle files
used by PyTDC 1.1.15 and can silently return only 0.0.  A run with that failure
mode is scientifically unusable, so every experiment environment must pass
these probes first.
"""

import pytest
from tdc import Oracle


PROBES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1CCC[C@H]1c1cccnc1",
    "COc1ccc2nc(S(N)(=O)=O)sc2c1",
    "Clc1ccccc1C1=NCC(=O)Nc2ccc(Cl)cc21",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
]


@pytest.mark.parametrize("name", ["qed", "drd2", "gsk3b", "jnk3"])
def test_oracle_returns_nonzero_for_some_probe(name: str) -> None:
    oracle = Oracle(name=name)
    scores = [float(oracle(smiles)) for smiles in PROBES]
    assert any(score > 0.0 for score in scores), (
        f"{name} returned 0.0 for every probe. The pretrained model may be "
        "incompatible with the installed scikit-learn; verify version 1.2.2."
    )
