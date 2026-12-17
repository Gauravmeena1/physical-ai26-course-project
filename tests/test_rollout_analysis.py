import json

import pytest

from rollout.analyze_rollout import CFG, analyze, save, wilson
from rollout.report import report


def test_final_and_rejection(tmp_path):
    folder = tmp_path / "final/100000"
    folder.mkdir(parents=True)
    head = {
        "type": "header",
        "version": 1,
        "episode_length_s": 40,
        "num_envs": 1,
        "seed": 42,
        "checkpoint": "test",
        "eval_file": CFG["eval_file"],
        "eval_sha256": CFG["eval_sha256"],
    }
    factors = {
        "object_position": {"fork": [7, 3, 0], "knife": [6.9, 3.15, 0]},
        "lighting": {"rect_light": [5010, 4321]},
    }
    rows = [
        {
            "type": "episode",
            "episode": i,
            "status": "failed" if i % 2 else "succeeded",
            "instruction": "fork",
            "factors": factors,
        }
        for i in range(50)
    ]
    save(folder / "manifest.json", {"checkpoint": "test", "seed": 42})
    log = folder / "original_rollout.jsonl"

    def write(items):
        log.write_text("\n".join(map(json.dumps, [head, *items])))

    write(rows)
    (folder / "console.log").write_text(
        "[Evaluation] Final success rate: 0.500 [25/50]"
    )
    summary = analyze(folder, "final", "test")
    assert summary["capture_gaps"] and summary["rate"] == 0.5
    assert wilson(0, 50)[0] == 0 and wilson(50, 50)[1] == 1
    (folder / "console.log").unlink()
    report(tmp_path)
    assert (tmp_path / "analysis/comparison.png").exists()
    for bad in (
        rows[:-1],
        rows[:-1] + [rows[0]],
        rows[:-1] + [dict(rows[-1], status="aborted")],
    ):
        write(bad)
        with pytest.raises(ValueError):
            analyze(folder, "final", "test")
    log.write_text("{")
    with pytest.raises(ValueError):
        analyze(folder, "final", "test")
