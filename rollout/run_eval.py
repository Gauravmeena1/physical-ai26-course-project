import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .analyze_rollout import CFG, analyze, digest, save

FILES = (
    "model.safetensors",
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)


def model(step):
    root = Path(CFG["model_dir"])
    return root if step == 100000 else root / f"checkpoints/{step:06}"


def check_model(path):
    for file in FILES:
        if not (path / file).is_file() or not (path / file).stat().st_size:
            raise ValueError(f"missing {path / file}")
    cfg = json.loads((path / "config.json").read_text())
    if (
        cfg["type"] != "act"
        or cfg["chunk_size"] != 100
        or cfg["n_action_steps"] != 100
        or cfg["temporal_ensemble_coeff"] is not None
    ):
        raise ValueError("unexpected ACT settings")


def command(folder, stage, step):
    spec = CFG["stages"][stage]
    cmd = [
        sys.executable,
        "-u",
        "scripts/rollout.py",
        "--task=" + CFG["eval_file"],
        "--policy_type=lerobot-act",
        f"--policy_checkpoint_path={model(step)}",
        "--device=cuda",
        "--enable_cameras",
        f"--eval_rounds={spec['episodes']}",
        "--num_envs=1",
        f"--seed={spec['seed']}",
        "--headless",
        f"--trajectory_dir={folder}/trajectories",
        f"--trajectory_stride={CFG['trajectory_stride']}",
    ]
    if stage in ("smoke", "illustrative"):
        cmd.append(f"--image_stride={CFG['image_stride']}")
    return cmd


def run(root, stage, step, cutoff, backup, health=None):
    folder = root / stage / f"{step:06}"
    folder.mkdir(parents=True)
    check_model(model(step))
    cmd = command(folder, stage, step)
    (folder / "command.txt").write_text(shlex.join(cmd))
    manifest = dict(
        stage=stage,
        step=step,
        checkpoint=str(model(step)),
        weights=digest(model(step) / FILES[0]),
        stride=CFG["trajectory_stride"],
        horizon=100,
        **CFG["stages"][stage],
    )
    save(folder / "manifest.json", manifest)
    if time.time() >= cutoff:
        raise TimeoutError("evaluation cutoff")
    start = time.monotonic()
    logfile = None
    startup = None
    done = 0
    # Read a regular file so a silent simulator cannot block the deadline check.
    with (
        (folder / "console.log").open("w+") as log,
        (folder / "console.log").open(errors="replace") as reader,
    ):
        proc = subprocess.Popen(
            env={
                k: v
                for k, v in os.environ.items()
                if k not in {"RESULT_TOKEN", "ROLLOUT_AUTH"}
            },
            args=cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                code = proc.poll()
                if health is not None:
                    health()
                for line in reader:
                    if "[rollout] per-episode log: " in line:
                        logfile = Path(line.split("per-episode log: ", 1)[1].strip())
                        if (
                            logfile.resolve().parent
                            != Path("outputs/rollout").resolve()
                        ):
                            raise ValueError("unexpected log path")
                    if "[Evaluation] Evaluating episodes" in line and startup is None:
                        startup = time.monotonic() - start
                    if "[Evaluation] round done:" in line:
                        done += 1
                        shutil.copyfile(logfile, folder / "original_rollout.jsonl")
                        save(
                            root / "session_status.json",
                            {"stage": stage, "step": step, "completed": done},
                        )
                        if (
                            stage in ("smoke", "illustrative")
                            or done % CFG["backup_interval"] == 0
                        ):
                            backup()
                if code is not None:
                    break
                if time.time() >= cutoff:
                    raise TimeoutError("evaluation cutoff")
                time.sleep(0.25)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
            if logfile and logfile.is_file():
                shutil.copyfile(logfile, folder / "original_rollout.jsonl")
    if time.time() >= cutoff:
        raise TimeoutError("evaluation cutoff")
    if code or startup is None or done != manifest["episodes"]:
        raise RuntimeError("incomplete simulator run")
    elapsed = time.monotonic() - start
    result = analyze(folder, stage, model(step))
    first = (
        json.loads((folder / "trajectories/index.jsonl").read_text().splitlines()[0])
        if not result["capture_gaps"]
        else {}
    )
    manifest.update(
        startup_s=startup, episode_s=(elapsed - startup) / done, dt=first.get("dt")
    )
    save(folder / "manifest.json", manifest)
    backup()
    return result["successes"], startup, manifest["episode_s"]
