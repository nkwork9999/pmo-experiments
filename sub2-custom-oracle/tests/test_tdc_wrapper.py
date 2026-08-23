import pytest

tdc = pytest.importorskip("tdc")

from src.oracle import TDCOracle


def test_tdc_qed_wrapper_preserves_score():
    raw = tdc.Oracle(name="qed")
    wrapped = TDCOracle(name="qed", budget=3)
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    assert wrapped(smiles) == pytest.approx(float(raw(smiles)), abs=1e-12)
