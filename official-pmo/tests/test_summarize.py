import json

from summarize_mollibra_repro import reconstructed_progress_wall


def test_reconstructed_progress_wall_sums_resume_segments(tmp_path):
    path = tmp_path / "progress.jsonl"
    rows = [
        {"wall_seconds": 10.0},
        {"wall_seconds": 20.0},
        {"wall_seconds": 5.0},
        {"wall_seconds": 12.0},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    assert reconstructed_progress_wall(path) == 32.0


def test_reconstructed_progress_wall_handles_missing_file(tmp_path):
    assert reconstructed_progress_wall(tmp_path / "missing.jsonl") is None
