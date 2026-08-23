import csv

import pytest

from src.oracle import BudgetExhausted, FunctionOracle


def test_cache_canonicalization_invalid_and_trace(tmp_path):
    oracle = FunctionOracle(lambda s: len(s), budget=2)
    assert oracle("CCO") == oracle("OCC")
    assert oracle.n_calls == 1
    assert oracle("not a smiles") == 0.0
    assert oracle.n_calls == 1
    assert oracle(["CC", "CC"]) == [2.0, 2.0]
    assert oracle.n_calls == 2
    path = tmp_path / "trace.csv"
    oracle.write_trace(path)
    rows = list(csv.DictReader(path.open()))
    assert [int(row["call_idx"]) for row in rows] == [1, 2]


def test_budget_boundary_allows_cache_and_invalid_but_not_new_valid():
    oracle = FunctionOracle(lambda _: 1.5, budget=1)
    assert oracle("CC") == 1.5
    assert oracle("CC") == 1.5
    assert oracle("invalid") == 0.0
    with pytest.raises(BudgetExhausted):
        oracle("CCC")
    assert oracle.n_calls == 1


def test_zero_budget():
    oracle = FunctionOracle(lambda _: 1.0, budget=0)
    assert oracle("invalid") == 0.0
    with pytest.raises(BudgetExhausted):
        oracle("CC")


def test_list_stops_exactly_at_boundary():
    oracle = FunctionOracle(lambda _: 1.0, budget=2)
    with pytest.raises(BudgetExhausted):
        oracle(["C", "CC", "CCC"])
    assert oracle.n_calls == 2
