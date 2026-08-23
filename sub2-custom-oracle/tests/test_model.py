from src.model import train_model


def test_model_reports_sample_count_and_split():
    smiles = ["CCO", "CCC", "CCCC", "c1ccccc1", "CCN", "CCOC", "CC(=O)O", "CCCCC"]
    targets = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    _, metrics = train_model(smiles, targets, seed=0)
    assert metrics["n_samples"] == 8
    assert metrics["split"] == "scaffold"
    assert "r2_mean" in metrics
