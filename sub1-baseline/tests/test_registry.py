import pytest

from pmo_benchmark.methods import available, get_method
from pmo_benchmark.oracle import BudgetedOracle


def test_available_lists_known_methods():
    names = available()
    assert "screening" in names
    assert "graph_ga" in names
    assert "smiles_ga" in names
    assert "gpbo" in names
    assert "sp_ga" in names


def test_get_method_raises_for_unknown_name():
    with pytest.raises(KeyError):
        get_method("no_such_method")


def test_screening_exhausts_the_budget(tmp_path):
    run = get_method("screening")
    with BudgetedOracle(lambda smiles: 0.5, 20, tmp_path / "trace.csv") as oracle:
        run(oracle, seed=0)
    assert oracle.n_calls == 20
