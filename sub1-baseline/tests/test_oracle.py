from pathlib import Path

from pmo_benchmark.oracle import BudgetedOracle


def test_invalid_and_duplicate_do_not_consume_calls(tmp_path: Path) -> None:
    with BudgetedOracle(lambda _: 0.5, 2, tmp_path / "trace.csv") as oracle:
        assert oracle("not a smiles") == 0.0
        assert oracle("CCO") == 0.5
        assert oracle("OCC") == 0.5
        assert oracle.n_calls == 1


def test_batch_respects_budget_and_cache(tmp_path: Path) -> None:
    def evaluator(items: list[str]) -> list[float]:
        return [0.25] * len(items)

    with BudgetedOracle(evaluator, 2, tmp_path / "trace.csv") as oracle:
        assert oracle.score_many(["CCO", "OCC", "CC", "CCC"]) == [0.25, 0.25, 0.25, 0.0]
        assert oracle.n_calls == 2
