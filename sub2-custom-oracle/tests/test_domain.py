import numpy as np
import pytest

from src.domain import applicability_penalty, fingerprint_matrix

LIMITS = {"min_similarity": 0.3, "max_mol_weight": 600.0, "max_logp": 6.0}
TRAINING = ["CCO", "CCCO", "CCCCO", "c1ccccc1O", "CC(=O)O"]


@pytest.fixture
def training_fps():
    return fingerprint_matrix(TRAINING)


def test_training_molecule_is_not_penalised(training_fps):
    assert applicability_penalty("CCO", training_fps, LIMITS) == pytest.approx(1.0)


def test_heavy_hydrophobic_molecule_is_rejected(training_fps):
    monster = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCc1ccc(-c2ccc(-c3ccccc3)cc2)cc1"
    assert applicability_penalty(monster, training_fps, LIMITS) == 0.0


def test_invalid_smiles_is_rejected(training_fps):
    assert applicability_penalty("not a molecule", training_fps, LIMITS) == 0.0


def test_penalty_is_between_zero_and_one(training_fps):
    value = applicability_penalty("CCCCCCO", training_fps, LIMITS)
    assert 0.0 <= value <= 1.0
