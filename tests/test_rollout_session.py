import json
import time
from unittest.mock import MagicMock

import pytest

from rollout import session_supervisor as s
from rollout.run_eval import check_model, command


def test_commands(tmp_path):
    cmd = command(tmp_path, "final", 60000)
    assert "--seed=42" in cmd and "--eval_rounds=50" in cmd
    assert "--image_stride=30" not in cmd
    assert "--image_stride=30" in command(tmp_path, "smoke", 100000)
    with pytest.raises(ValueError):
        check_model(tmp_path)


@pytest.mark.parametrize("fault", ["stale", "crash", "ok", "backup"])
def test_supervisor(fault, monkeypatch, tmp_path):
    monkeypatch.setenv("RESULT_TOKEN", "mock")
    monkeypatch.setenv("RESULT_REPO", "tester/cutlery-rollout-results")
    start = time.time()
    auth = {
        "provisioned_at": start,
        "deadline": start + 1800,
        "organization_id": "org",
        "instance_id": "vm",
        "session_id": "test",
        "mode": "smoke",
        "instance_started_at": start,
        "hourly": 0.63,
        "compute_budget": 1,
        "persistent_dir": str(tmp_path),
        "guard_client": "client",
    }
    calls = []

    def output(cmd, **kwargs):
        if cmd[0] == "git":
            return "local"
        calls.append(cmd[1])
        return json.dumps(
            dict(
                auth,
                instance_id="wrong" if fault == "stale" else "vm",
                status="armed" if cmd[1] == "verify" else "accepted",
            )
        )

    def run(*args, **kwargs):
        if fault == "backup":
            raise RuntimeError

    def schedule(*args):
        if fault == "crash":
            raise RuntimeError

    monkeypatch.setattr(s.subprocess, "check_output", output)
    monkeypatch.setattr(s.subprocess, "run", run)
    upload = MagicMock()
    upload.__enter__.return_value = upload
    upload.returncode = 1 if fault == "backup" else 0
    upload.poll.return_value = upload.returncode
    monkeypatch.setattr(s.subprocess, "Popen", lambda *args, **kwargs: upload)
    monkeypatch.setattr(s, "preflight", lambda _: None)
    monkeypatch.setattr(s, "schedule", schedule)
    if fault == "ok":
        s.supervise("smoke", auth)
    else:
        with pytest.raises(RuntimeError):
            s.supervise("smoke", auth)
    assert calls == (["verify"] if fault == "stale" else ["verify", "complete"])


def test_stalled_process(tmp_path, monkeypatch):
    import sys

    from rollout import run_eval

    monkeypatch.setattr(run_eval, "check_model", lambda _: None)
    monkeypatch.setattr(run_eval, "digest", lambda _: "hash")
    monkeypatch.setattr(
        run_eval,
        "command",
        lambda *_: [sys.executable, "-c", "import time; time.sleep(60)"],
    )
    start = time.time()
    with pytest.raises(TimeoutError):
        run_eval.run(tmp_path, "smoke", 100000, start + 0.25, lambda: None)
    assert time.time() - start < 6


def test_screen_winner_and_comparison():
    calls = []

    def execute(stage, step):
        calls.append((stage, step))
        return int(step in (80000, 90000))

    s.schedule("full", execute, lambda *_: True)
    assert calls[-3:] == [("final", 90000), ("final", 100000), ("illustrative", 90000)]


def test_smoke_respects_both_caps():
    start = int(time.time())
    auth = {
        "mode": "smoke",
        "provisioned_at": start,
        "deadline": start + 9999,
        "hourly": 0.93,
        "compute_budget": 1.2,
    }
    assert s.deadline(auth) == start + 4500
    auth["compute_budget"] = 0.465
    assert s.deadline(auth) == start + 1800


def test_stale_heartbeat_interrupts_worker(tmp_path, monkeypatch):
    import sys

    from rollout import run_eval

    monkeypatch.setattr(run_eval, "check_model", lambda _: None)
    monkeypatch.setattr(run_eval, "digest", lambda _: "hash")
    monkeypatch.setattr(
        run_eval,
        "command",
        lambda *_: [sys.executable, "-c", "import time; time.sleep(60)"],
    )

    def stale():
        raise RuntimeError("stale heartbeat")

    with pytest.raises(RuntimeError, match="stale heartbeat"):
        run_eval.run(tmp_path, "smoke", 100000, time.time() + 60, lambda: None, stale)
