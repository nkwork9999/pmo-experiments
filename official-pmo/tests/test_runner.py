from pathlib import Path

import yaml

from run_23_oracles import ORACLES, _is_complete


def test_official_task_count() -> None:
    assert len(ORACLES) == 23
    assert len(set(ORACLES)) == 23


def test_complete_result_requires_exact_budget_and_call_sequence(
    tmp_path: Path,
) -> None:
    result = tmp_path / "result.yaml"
    result.write_text(
        yaml.safe_dump(
            {
                "CC": [0.1, 1],
                "CCC": [0.2, 2],
                "CCCC": [0.3, 3],
            }
        )
    )
    assert _is_complete(result, 3)
    assert not _is_complete(result, 2)
    assert not _is_complete(result, 4)


def test_missing_or_malformed_result_is_incomplete(tmp_path: Path) -> None:
    result = tmp_path / "result.yaml"
    assert not _is_complete(result, 3)
    result.write_text("not: [valid")
    assert not _is_complete(result, 3)
