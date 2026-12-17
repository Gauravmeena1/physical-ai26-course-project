"""Generate report material from a retrieved session, with no simulator imports."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .analyze_rollout import check_capture, save, table, validate


def paths(folder, episode, out):
    with np.load(folder / f"trajectories/episode_{episode:03}.npz") as a:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        plate = a["plate_xyz"][:, :2]
        for ax, relative in zip(axes, [False, True]):
            for obj in ("ee", "knife", "fork", "plate"):
                xy = a[obj + "_xyz"][:, :2] - (plate if relative else 0)
                (line,) = ax.plot(*xy.T, label=obj)
                ax.scatter(*xy[-1], color=line.get_color(), s=18)
            x, y = (0, 0) if relative else plate[-1]
            for offset in (-0.12, 0.12):
                ax.add_patch(
                    Rectangle(
                        (x + offset - 0.05, y - 0.05),
                        0.1,
                        0.1,
                        fill=False,
                        linestyle="--",
                    )
                )
            ax.set(
                aspect="equal",
                xlabel="x (m)",
                ylabel="y (m)",
                title="Plate relative" if relative else "Environment",
            )
        axes[0].legend()
        fig.suptitle(f"Episode {episode} · pre-termination step {a['step'][-1]}")
        fig.tight_layout()
        fig.savefig(out)
        plt.close(fig)


def training(audit):
    if not audit:
        return None
    with audit.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if int(r["episode_index"])
            not in {44, 46, 53, 58, 61, 64, 67, 68, 70, 71, 80, 81, 83}
        ]
    if len(rows) != 74:
        raise ValueError("expected 74 training episodes")
    return np.array(
        [
            [
                float(r[k + "_start_" + axis + "_m"])
                for k in ("fork", "knife")
                for axis in "xy"
            ]
            for r in rows
        ]
    )


def cell(x, y):
    if not (6.6 <= x <= 7.25 and 2.95 <= y <= 3.2):
        return "outside"
    return f"{min(2, int((x - 6.6) * 3 / 0.65))},{min(2, int((y - 2.95) * 12))}"


def diagnostics(folder, out, rows, train, gaps):
    name = folder.parent.name + "_" + folder.name
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    scores = np.array([r["success"] for r in rows])
    n = np.arange(1, len(scores) + 1)
    axes[0].plot(n, scores.cumsum() / n)
    axes[0].set(xlabel="Trial", ylabel="Cumulative success", ylim=(-0.03, 1.03))
    for obj, ax in zip(["fork", "knife"], axes[1:]):
        ax.scatter(
            [r[obj + "_x"] for r in rows],
            [r[obj + "_y"] for r in rows],
            c=scores,
            cmap="RdYlGn",
            vmin=0,
            vmax=1,
        )
        ax.set(title=obj, xlabel="x (m)", ylabel="y (m)")
    fig.suptitle(f"{name} · green success, red failure")
    fig.tight_layout()
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    counts = Counter()
    if train is not None:
        coverage = [Counter(cell(*r[j : j + 2]) for r in train) for j in (0, 2)]
    for r in rows:
        xy = [r[k + "_" + a] for k in ("fork", "knife") for a in "xy"]
        f, k = cell(*xy[:2]), cell(*xy[2:])
        groups = {
            "fork": f,
            "knife": k,
            "joint": f + "/" + k,
            "instruction": r["instruction"],
            "intensity": int(r["intensity"] // 1000),
            "temperature": int(r["temperature"] // 1000),
        }
        if train is not None:
            r["nearest_joint_m"] = float(np.linalg.norm(train - xy, axis=1).min())
            groups["covered"] = all(
                c != "outside" and d[c] >= 3 for c, d in zip([f, k], coverage)
            )
        if not gaps:
            with np.load(folder / f"trajectories/episode_{r['episode']:03}.npz") as a:
                delta = a["knife_xyz"][-1, :2] - a["plate_xyz"][-1, :2]
                r["knife_outside_pretermination"] = bool(
                    np.any(abs(delta - [0.12, 0]) > 0.05)
                )
                if not r["success"]:
                    groups["failed_knife_outside_pretermination"] = r[
                        "knife_outside_pretermination"
                    ]
        for axis, value in groups.items():
            counts[axis, value, r["success"]] += 1
    table(out / f"{name}_detail.csv", rows)
    table(
        out / f"{name}_groups.csv",
        [
            {
                "axis": a,
                "group": v,
                "succeeded": counts[a, v, 1],
                "failed": counts[a, v, 0],
            }
            for a, v in dict.fromkeys((a, v) for a, v, _ in counts)
        ],
    )
    if not gaps:
        for s in set(scores):
            paths(
                folder,
                int(np.where(scores == s)[0][0]),
                out / f"{name}_success_{s}.png",
            )


def report(root, audit=None):
    train = training(audit)
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    with Path("training/results/loss_act_v1.csv").open() as f:
        loss = {int(r["step"]): float(r["train_loss"]) for r in csv.DictReader(f)}
    comparison = []
    finals = {}
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].semilogy(list(loss), list(loss.values()))
    axes[0].set_ylabel("Training loss")
    for stage in ("stage_1", "stage_2", "final"):
        points = []
        for folder in sorted((root / stage).glob("??????")):
            step = int(folder.name)
            meta = json.loads((folder / "manifest.json").read_text())
            raw, rows, result = validate(folder, stage, meta["checkpoint"])
            gaps = check_capture(folder, raw, False)
            diagnostics(folder, out, rows, train, gaps)
            low, high = result.pop("wilson95")
            points.append(
                dict(
                    stage=stage,
                    seed=meta["seed"],
                    step=step,
                    loss=loss[step],
                    **result,
                    low=low,
                    high=high,
                    capture_gaps=str(gaps),
                )
            )
            if stage == "final":
                finals[step] = raw
        if points:
            comparison.extend(points)
            axes[1].errorbar(
                [p["step"] for p in points],
                [p["rate"] for p in points],
                yerr=[
                    [max(0, p["rate"] - p["low"]) for p in points],
                    [max(0, p["high"] - p["rate"]) for p in points],
                ],
                fmt="o",
                capsize=4,
                label=f"{stage}, seed {points[0]['seed']}, n={points[0]['episodes']}",
            )
    if not comparison:
        raise ValueError("no scored runs")
    axes[1].set(
        xlabel="Training steps",
        ylabel="Success with 95% Wilson interval",
        ylim=(-0.05, 1.05),
    )
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "comparison.png")
    plt.close(fig)
    table(out / "comparison.csv", comparison)
    if len(finals) == 2 and 100000 in finals:
        other = min(finals)
        pairs = list(zip(finals[other], finals[100000], strict=True))
        if all(
            (a["factors"], a["instruction"]) == (b["factors"], b["instruction"])
            for a, b in pairs
        ):
            save(
                out / "paired.json",
                {
                    "selected": other,
                    "selected_vs_100k": Counter(
                        a["status"] + "/" + b["status"] for a, b in pairs
                    ),
                },
            )
        else:
            raise ValueError("unmatched final conditions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    report(args.session, args.audit)
