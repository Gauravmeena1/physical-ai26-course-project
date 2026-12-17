import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from .analyze_rollout import CFG, digest, records, save
from .run_eval import check_model, command, model, run
from .select_checkpoint import candidates, estimate, winner


def preflight(full):
    if digest(Path(CFG["eval_file"])) != CFG["eval_sha256"]:
        raise ValueError("evaluator changed")
    for step in range(10000 if full else 100000, 100001, 10000):
        check_model(model(step))


def schedule(mode, execute, fits):
    execute("smoke", 100000)
    if mode == "smoke":
        return
    best = 100000
    if mode == "full":
        scores = {}
        for step in CFG["stage_1_steps"]:
            if not fits(105 - 5 * len(scores), 9 - len(scores)):
                break
            scores[step] = execute("stage_1", step)
        if len(scores) == 5:
            refined = {}
            for step in candidates(scores):
                if not fits(80 - 10 * len(refined), 4 - len(refined)):
                    break
                refined[step] = execute("stage_2", step)
            if len(refined) == 3:
                best = winner(refined)
    if not fits(50, 1):
        raise TimeoutError("insufficient budget for 50 trials")
    execute("final", best)
    if best != 100000:
        if fits(50, 1):
            execute("final", 100000)
        if fits(3, 1):
            execute("illustrative", best)


def preview(mode):
    print(
        "No GPU. Deadline from provisioning, at most 180 min including 5 min cleanup."
    )
    print(
        "Later step wins ties. Stage 2 uses top two and midpoint toward better neighbor. All zero skips refinement."
    )
    print(
        "3 smoke, 53 baseline, 108 screened, 158 with comparison. Optional 3 illustrative."
    )
    for stage, steps in {
        "smoke": [100000],
        "stage_1": CFG["stage_1_steps"],
        "stage_2": [80000, 100000, 90000],
        "final": [100000],
    }.items():
        if (
            mode == "smoke"
            and stage != "smoke"
            or mode == "baseline"
            and stage.startswith("stage")
        ):
            continue
        for step in steps:
            print(
                "Example",
                shlex.join(
                    command(Path("SESSION") / stage / f"{step:06}", stage, step)
                ),
            )


def deadline(auth):
    start = auth["provisioned_at"]
    smoke = auth["mode"] == "smoke"
    if not (
        0 < start <= time.time() and auth["hourly"] > 0 and auth["compute_budget"] > 0
    ):
        raise ValueError("invalid authorization")
    return min(
        auth["deadline"],
        start + (75 if smoke else CFG["max_minutes"]) * 60,
        start
        + 3600
        * (min(auth["compute_budget"], 1.20) if smoke else auth["compute_budget"])
        / auth["hourly"],
    )


def supervise(mode, auth):
    sid = auth["session_id"]
    if not os.environ.get("RESULT_TOKEN") or not re.fullmatch(
        r"[\w.-]+/cutlery-rollout-results", os.getenv("RESULT_REPO", "")
    ):
        raise ValueError("missing private backup configuration")
    if not re.fullmatch("[a-zA-Z0-9_-]+", sid) or auth["mode"] != mode:
        raise ValueError("wrong session")
    end = deadline(auth)
    cutoff = end - CFG["cleanup_s"]
    root = Path(auth["persistent_dir"]).resolve() / ("act_v1_" + sid)

    def guard(action):
        # External, operator-provided client authenticates to a one-session service.
        result = subprocess.check_output(
            [auth["guard_client"], action, sid],
            timeout=20,
            env={k: v for k, v in os.environ.items() if k != "RESULT_TOKEN"},
        )
        response = json.loads(result)
        for key in (
            "organization_id",
            "instance_id",
            "instance_started_at",
            "session_id",
            "deadline",
        ):
            if not auth[key] or response[key] != auth[key]:
                raise RuntimeError("watchdog identity mismatch")
        if (
            response["status"] != ("armed" if action == "verify" else "accepted")
            or response["deadline"] > end
        ):
            raise RuntimeError("watchdog not confirmed")

    if cutoff <= time.time():
        raise TimeoutError("expired evaluation window")
    guard("verify")
    durations = [0, 0, 1]
    next_check = time.monotonic() + 15

    def health():
        nonlocal next_check
        if time.monotonic() >= next_check:
            guard("verify")
            next_check = time.monotonic() + 15

    def backup(limit=cutoff):
        if time.time() >= limit:
            raise TimeoutError("backup cutoff")
        before = time.monotonic()
        cmd = [sys.executable, "-m", "rollout.backup_results", str(root)]
        if limit == cutoff:
            # Monitor the external heartbeat even during a blocked upload.
            with subprocess.Popen(cmd) as proc:
                try:
                    while proc.poll() is None:
                        health()
                        if time.time() >= limit or time.monotonic() - before >= 120:
                            raise TimeoutError("backup cutoff")
                        time.sleep(0.25)
                    if proc.returncode:
                        raise subprocess.CalledProcessError(proc.returncode, cmd)
                finally:
                    if proc.poll() is None:
                        proc.kill()
        else:
            # Attempt a last bounded transfer even after a lost heartbeat.
            subprocess.run(
                cmd, check=True, timeout=max(0.01, min(120, limit - time.time()))
            )
        durations[2] = max(durations[2], time.monotonic() - before)

    def fits(n, k):
        return time.time() + estimate(n, k, *durations, CFG["contingency"]) <= cutoff

    paired = {}

    def execute(stage, step):
        guard("verify")
        if time.time() >= cutoff:
            raise TimeoutError("cutoff")
        score, startup, episode = run(root, stage, step, cutoff, backup, health)
        durations[0] = max(durations[0], episode)
        durations[1] = max(durations[1], startup)
        conditions = [
            (r["factors"], r["instruction"])
            for r in records(root / stage / f"{step:06}" / "original_rollout.jsonl")[1:]
        ]
        if paired.setdefault(stage, conditions) != conditions:
            raise ValueError("unmatched starting factors")
        return score

    created = False
    state = "incomplete"
    try:
        root.mkdir()
        created = True
        save(
            root / "session_manifest.json",
            {
                "config": CFG,
                "mode": mode,
                "start": auth["provisioned_at"],
                "deadline": end,
                "git": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "source": {
                    str(p): digest(p)
                    for p in [*Path("rollout").glob("*.py"), Path("scripts/rollout.py")]
                },
            },
        )
        preflight(mode == "full")
        backup()
        schedule(mode, execute, fits)
        state = "complete"
    finally:
        try:
            if created:
                save(
                    root / "session_status.json",
                    {
                        "state": state,
                        "elapsed_s": time.time() - auth["provisioned_at"],
                        "estimated_compute": (time.time() - auth["provisioned_at"])
                        * auth["hourly"]
                        / 3600,
                    },
                )
                # Leave three minutes for control-plane stop and 20s for the callback.
                if time.time() < end - 200:
                    backup(end - 200)
        finally:
            guard("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["preflight", "smoke", "full", "baseline"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        preview(args.mode)
    elif args.mode == "preflight":
        preflight(True)
        print("Evaluation file and local checkpoint prerequisites verified")
    else:
        supervise(args.mode, json.loads(Path(os.environ["ROLLOUT_AUTH"]).read_text()))
