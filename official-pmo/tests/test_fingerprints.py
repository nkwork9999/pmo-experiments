import numpy as np

from main.mol_libra_g.fingerprints import (
    FINGERPRINT_NAMES,
    FingerprintBank,
    FingerprintConfig,
)


def test_all_six_fingerprints_are_deterministic_and_finite():
    bank = FingerprintBank(FingerprintConfig(size=128, cache_size=20))
    smiles = ["CCO", "c1ccccc1"]
    for name in FINGERPRINT_NAMES:
        first = bank.transform(name, smiles)
        second = bank.transform(name, smiles)
        assert first.shape[0] == 2
        assert np.array_equal(first, second)
        assert np.isfinite(first).all()
        assert (first >= 0).all()


def test_boc_counts_characters():
    bank = FingerprintBank(FingerprintConfig(size=128, cache_size=20))
    value = bank.transform("boc", ["CCO"])[0]
    assert value[ord("C")] == 2
    assert value[ord("O")] == 1


def test_transform_can_return_more_unique_rows_than_cache_capacity():
    bank = FingerprintBank(FingerprintConfig(size=128, cache_size=2))
    smiles = ["C", "CC", "CCC", "CCCC", "CC"]

    values = bank.transform("boc", smiles)

    assert values.shape == (5, 128)
    assert np.array_equal(values[1], values[4])
    assert values[0, ord("C")] == 1
    assert values[3, ord("C")] == 4
    assert bank.cache_info()["boc"] == 2
