"""Offline validation. Only official episode records contribute to scores."""

import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

CFG = json.loads(Path(__file__).with_name("config.json").read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def wilson(k, n):
    z = 1.95996398454
    mid = k + z * z / 2
    margin = z * math.sqrt(k * (1 - k / n) + z * z / 4)
    return [
        0 if not k else (mid - margin) / (n + z * z),
        1 if k == n else (mid + margin) / (n + z * z),
    ]


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate(folder, stage, checkpoint):
    spec = CFG["stages"][stage]
    head, *rows = records(folder / "original_rollout.jsonl")
    expected = {
        "type": "header",
        "version": 1,
        "seed": spec["seed"],
        "checkpoint": str(checkpoint),
        "num_envs": 1,
        "episode_length_s": 40,
        "eval_file": CFG["eval_file"],
        "eval_sha256": CFG["eval_sha256"],
    }
    for key, value in expected.items():
        if head.get(key) != value:
            raise ValueError(f"invalid header {key}")
    if len(rows) != spec["episodes"]:
        raise ValueError("incomplete episode count")
    result = []
    for i, row in enumerate(rows):
        if (
            row["type"] != "episode"
            or row["episode"] != i
            or row["status"] not in ("succeeded", "failed")
        ):
            raise ValueError(f"incomplete or invalid episode {i}")
        factors = row["factors"]
        pos = factors["object_position"]
        light = factors["lighting"]["rect_light"]
        for v, n in [(light, 2), (pos["fork"], 3), (pos["knife"], 3)]:
            if len(v) != n or not all(math.isfinite(x) for x in v):
                raise ValueError("invalid starting factors")
        if not isinstance(row["instruction"], str) or not row["instruction"].strip():
            raise ValueError("missing instruction")
        result.append(
            {
                "episode": i,
                "success": int(row["status"] == "succeeded"),
                "fork_x": pos["fork"][0],
                "fork_y": pos["fork"][1],
                "knife_x": pos["knife"][0],
                "knife_y": pos["knife"][1],
                "intensity": light[0],
                "temperature": light[1],
                "instruction": row["instruction"],
            }
        )
    k = sum(r["success"] for r in result)
    n = len(rows)
    console = folder / "console.log"
    if not console.exists():
        console = folder / "score.log"
    scores = list(
        re.finditer(
            r"Final success rate: ([0-9.]+)\s+\[([0-9]+)/([0-9]+)\]",
            console.read_text(errors="replace"),
        )
    )
    if len(scores) != 1 or scores[0].groups() != (f"{k / n:.3f}", str(k), str(n)):
        raise ValueError("console result mismatch")
    if console.name == "console.log" and not (folder / "score.log").exists():
        (folder / "score.log").write_text(scores[0].group() + "\n")
    return (
        rows,
        result,
        {"successes": k, "episodes": n, "rate": k / n, "wilson95": wilson(k, n)},
    )


def check_capture(folder, rows, images):
    root = folder / "trajectories"
    gaps = []
    try:
        index = records(root / "index.jsonl")
        pics = (
            json.loads((folder / "screenshots/index.json").read_text())
            if images
            else []
        )
        if len(index) != len(rows) or (images and len(pics) != len(rows)):
            gaps.append("index length")
    except (OSError, ValueError):
        return ["missing or invalid index"]
    for i, row in enumerate(rows):
        try:
            item = index[i]
            path = root / f"episode_{i:03}.npz"
            if (
                item["episode"] != i
                or item["status"] != row["status"]
                or item["error"]
                or digest(path) != item["sha256"]
            ):
                raise ValueError("index mismatch")
            last = item["steps"] - 1
            if (
                item["stride"] not in (1, 2)
                or not 0 <= last < 10000
                or not np.isfinite(item["dt"])
            ):
                raise ValueError("invalid sample metadata")
            steps = np.unique(np.r_[0 : last + 1 : item["stride"], last])
            with np.load(path) as a:
                if (
                    not 0 <= last
                    or item["samples"] != len(steps)
                    or item["dt"] <= 0
                    or not np.array_equal(a["step"], steps)
                    or not np.allclose(a["time_s"], steps * item["dt"])
                ):
                    raise ValueError("timing")
                for key, width in {
                    "joint_pos": 9,
                    "action": 8,
                    "ee_xyz": 3,
                    "fork_xyz": 3,
                    "knife_xyz": 3,
                    "plate_xyz": 3,
                }.items():
                    if (
                        a[key].shape != (len(steps), width)
                        or not np.isfinite(a[key]).all()
                    ):
                        raise ValueError(key)
                for key in ("fork", "knife"):
                    if not np.allclose(
                        a[key + "_xyz"][0],
                        row["factors"]["object_position"][key],
                        atol=1e-5,
                    ):
                        raise ValueError("reset boundary")
                if images and np.max(np.ptp(a["joint_pos"], axis=0)) < 1e-5:
                    raise ValueError("no movement")
            if images:
                pic = pics[i]
                if (
                    pic["episode"] != i
                    or pic["status"] != row["status"]
                    or pic["steps"]
                    != sorted(set(range(0, last + 1, CFG["image_stride"])) | {last})
                ):
                    raise ValueError("image alignment")
                for t in pic["steps"]:
                    for camera in ("front", "wrist"):
                        with Image.open(
                            folder / f"screenshots/episode_{i:03}/{camera}_{t:06}.png"
                        ) as image:
                            image.verify()
        except (ValueError, IndexError, KeyError, OSError, TypeError) as e:
            gaps.append(f"{i} {e}")
    return gaps


def analyze(folder, stage, checkpoint):
    rows, result, summary = validate(folder, stage, checkpoint)
    images = stage in ("smoke", "illustrative")
    summary["capture_gaps"] = check_capture(folder, rows, images)
    save(folder / "summary.json", summary)
    table(folder / "episodes.csv", result)
    if images and summary["capture_gaps"]:
        raise ValueError("capture validation failed")
    return summary
