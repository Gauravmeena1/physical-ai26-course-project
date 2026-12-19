#!/usr/bin/env python
"""Build the two ACT v2 training datasets from the round-2 and round-4 recordings.

Run from the repository root, in the general environment (make install-gen):
    python training/prepare_v2_data.py            # download, repair, merge, check
    python training/prepare_v2_data.py --push     # same, then upload both merged datasets to the Hub

1. Downloads the three source datasets at fixed commits into datasets/<repo_id>:
     nirzu97/cutlery-arrange-dataset-final   v1 data, 87 episodes (13 failed, left out by run B)
     nirzu97/cutlery-round-2                 45 recorded, 39 usable
     nirzu97/cutlery-round-4                 44 episodes
2. Repairs round-2. The recording was stopped while data/chunk-000/file-001.parquet was being
   written: that file has no parquet footer, and its 6 episodes never reached meta/episodes.
   The 39 episodes listed in meta/episodes all live in file-000 (data and both videos), which
   are fine. We skip the broken file-001 files and the leftover images/ folder, set the totals
   in meta/info.json to the 39 episodes, and recompute meta/stats.json from their per-episode
   stats (the stored one also counted the 6 lost episodes).
3. Merges with LeRobot's aggregate_datasets, the code behind
   `lerobot-edit-dataset --operation.type merge` (videos are stream-copied, not re-encoded):
     malocs15/cutlery-v2-new83   = round-2 (39) + round-4 (44)               -> run A, all 83
     malocs15/cutlery-v2-all170  = v1 (87) + round-2 (39) + round-4 (44)     -> run B, 157
   v1 comes first in the second one, so its episode indices, and the 13 failed ones, do not
   change; round-2 becomes episodes 87-125 and round-4 episodes 126-169.
4. Checks the result: episode and frame counts, task text, state/action rows of every episode
   against the source, and the first and last camera frames of every episode against the source.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS_DIR = Path("datasets")

SOURCES = {
    "v1": ("nirzu97/cutlery-arrange-dataset-final", "1b549f0890471408f8ae7c507f809eb15f60bb3a", 87, 125715),
    "r2": ("nirzu97/cutlery-round-2", "ffac7f60102e644a1406aace714597f76c83fb8a", 39, 59865),
    "r4": ("nirzu97/cutlery-round-4", "9b9abf27ad47e0d7047a194890c326a88fe9658f", 44, 67540),
}
# Files of round-2 that are broken (file-001: unfinished recording) or not needed (images/: PNG
# frames of the unfinished episode). fnmatch patterns, "*" also matches "/".
R2_SKIP = ["images/*", "data/chunk-000/file-001.parquet", "videos/*/chunk-000/file-001.mp4"]

MERGES = {
    "malocs15/cutlery-v2-new83": ["r2", "r4"],
    "malocs15/cutlery-v2-all170": ["v1", "r2", "r4"],
}

CAMERAS = ["observation.images.front", "observation.images.wrist"]


def root_of(repo_id: str) -> Path:
    return DATASETS_DIR / repo_id


def read_episodes_meta(root: Path) -> pd.DataFrame:
    files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files]).sort_values("episode_index").reset_index(drop=True)


def episode_stats_from_meta(root: Path, features: dict) -> list[dict]:
    """Per-episode stats stored as stats/<feature>/<stat> columns of meta/episodes, as numpy arrays.

    Image and video stats come back from parquet as nested object arrays; they are turned back
    into (3, 1, 1) arrays, as LeRobot's own delete_episodes does.
    """
    eps = read_episodes_meta(root)
    out = []
    for _, row in eps.iterrows():
        stats: dict[str, dict] = {}
        for col in eps.columns:
            if not col.startswith("stats/"):
                continue
            feature, stat = col[len("stats/"):].split("/")
            value = row[col]
            if features[feature]["dtype"] in ("image", "video") and stat != "count":
                flat = []
                for item in value:
                    while isinstance(item, np.ndarray):
                        item = item.flatten()[0]
                    flat.append(item)
                value = np.array(flat, dtype=np.float64).reshape(3, 1, 1)
            else:
                value = np.asarray(value)
            stats.setdefault(feature, {})[stat] = value
        out.append(stats)
    return out


def recompute_stats(root: Path, features: dict) -> dict:
    from lerobot.datasets.compute_stats import aggregate_stats

    stats = aggregate_stats(episode_stats_from_meta(root, features))
    return {k: v for k, v in stats.items() if k in features}


def max_rel_diff(a: dict, b: dict) -> float:
    worst = 0.0
    for feature in a:
        for stat in a[feature]:
            x, y = np.asarray(a[feature][stat], dtype=np.float64), np.asarray(b[feature][stat], dtype=np.float64)
            worst = max(worst, float(np.max(np.abs(x - y) / (np.abs(y) + 1e-8))))
    return worst


def download(key: str) -> None:
    from huggingface_hub import snapshot_download

    repo_id, revision, _, _ = SOURCES[key]
    print(f"[download] {repo_id} @ {revision[:7]}")
    snapshot_download(
        repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=root_of(repo_id),
        ignore_patterns=R2_SKIP if key == "r2" else None,
    )


def check_stats_method() -> None:
    """Recompute round-4's stats from its episodes; they must equal its stored stats.json."""
    from lerobot.datasets.utils import load_info, load_stats

    root = root_of(SOURCES["r4"][0])
    diff = max_rel_diff(recompute_stats(root, load_info(root)["features"]), load_stats(root))
    print(f"[check] round-4 stats recomputed from episodes vs stored: max relative diff {diff:.2e}")
    assert diff < 1e-6, "stats recomputation does not reproduce LeRobot's own stats"


def repair_round2() -> None:
    import pyarrow.parquet as pq
    from lerobot.datasets.utils import load_info, load_stats, write_info, write_stats

    repo_id, _, n_eps, n_frames = SOURCES["r2"]
    root = root_of(repo_id)
    for pattern in ["images", "data/chunk-000/file-001.parquet", "videos/*/chunk-000/file-001.mp4"]:
        for path in root.glob(pattern):
            print(f"[repair] removing {path}")
            shutil.rmtree(path) if path.is_dir() else path.unlink()

    eps = read_episodes_meta(root)
    assert eps["episode_index"].tolist() == list(range(n_eps)), "unexpected episode indices in meta"
    assert int(eps["length"].sum()) == n_frames
    file_cols = ["data/file_index"] + [f"videos/{cam}/file_index" for cam in CAMERAS]
    assert (eps[file_cols] == 0).all().all(), "an episode in meta points outside file-000"
    data = pq.read_table(root / "data/chunk-000/file-000.parquet", columns=["episode_index"])
    assert data.num_rows == n_frames
    assert sorted(set(data.column("episode_index").to_pylist())) == list(range(n_eps))

    info = load_info(root)
    old_stats = load_stats(root)
    info.update({"total_episodes": n_eps, "total_frames": n_frames, "splits": {"train": f"0:{n_eps}"}})
    write_info(info, root)
    new_stats = recompute_stats(root, info["features"])
    write_stats(new_stats, root)
    for key in ["observation.state", "action"]:
        d = np.max(np.abs(new_stats[key]["mean"] - old_stats[key]["mean"]))
        print(f"[repair] {key} mean changed by at most {d:.4f} (stored stats also counted the 6 lost episodes)")
    print(f"[repair] round-2: {n_eps} episodes, {n_frames} frames")


def merge(out_repo: str, parts: list[str]) -> None:
    from lerobot.datasets.aggregate import aggregate_datasets

    out_root = root_of(out_repo)
    if out_root.exists():
        shutil.rmtree(out_root)  # derived data; aggregate skips videos that already exist
    print(f"[merge] {out_repo} <- {[SOURCES[p][0] for p in parts]}")
    aggregate_datasets(
        repo_ids=[SOURCES[p][0] for p in parts],
        aggr_repo_id=out_repo,
        roots=[root_of(SOURCES[p][0]) for p in parts],
        aggr_root=out_root,
    )


def read_data(root: Path, columns: list[str]) -> pd.DataFrame:
    files = sorted((root / "data").glob("*/*.parquet"))
    columns = list(dict.fromkeys(["index", *columns]))
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files]).sort_values("index")


def verify(out_repo: str, parts: list[str]) -> dict:
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out_root = root_of(out_repo)
    merged = LeRobotDataset(out_repo, root=out_root)
    want_eps = sum(SOURCES[p][2] for p in parts)
    want_frames = sum(SOURCES[p][3] for p in parts)
    assert merged.meta.total_episodes == want_eps, (merged.meta.total_episodes, want_eps)
    assert merged.meta.total_frames == want_frames == len(merged), (merged.meta.total_frames, want_frames)

    cols = ["episode_index", "frame_index", "observation.state", "action"]
    m_data = read_data(out_root, cols)
    m_eps = merged.meta.episodes
    offset = 0
    worst_pixel = 0.0
    for p in parts:
        repo_id, _, n_eps, _ = SOURCES[p]
        src = LeRobotDataset(repo_id, root=root_of(repo_id))
        s_data = read_data(root_of(repo_id), cols)
        for e in range(n_eps):
            me, se = m_eps[offset + e], src.meta.episodes[e]
            assert me["tasks"] == se["tasks"] and me["length"] == se["length"], (p, e)
            a = m_data[m_data["episode_index"] == offset + e]
            b = s_data[s_data["episode_index"] == e]
            assert a["frame_index"].tolist() == b["frame_index"].tolist(), (p, e)
            for c in ["observation.state", "action"]:
                assert np.array_equal(np.stack(a[c].to_numpy()), np.stack(b[c].to_numpy())), (p, e, c)
            for m_idx, s_idx in [
                (me["dataset_from_index"], se["dataset_from_index"]),
                (me["dataset_to_index"] - 1, se["dataset_to_index"] - 1),
            ]:
                fm, fs = merged[m_idx], src[s_idx]
                for cam in CAMERAS:
                    worst_pixel = max(worst_pixel, float(torch.max(torch.abs(fm[cam] - fs[cam]))))
        print(f"[verify] {out_repo}: episodes {offset}-{offset + n_eps - 1} match {repo_id}")
        offset += n_eps
    assert worst_pixel < 1e-6, f"decoded frames differ from the source (max {worst_pixel})"
    summary = {"repo_id": out_repo, "episodes": want_eps, "frames": want_frames, "sources": [SOURCES[p][:2] for p in parts]}
    print(f"[verify] {out_repo}: OK, {want_eps} episodes, {want_frames} frames, frames identical to the source")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--push", action="store_true", help="upload both merged datasets to the Hugging Face Hub")
    parser.add_argument("--private", action="store_true", help="with --push: make the uploaded datasets private")
    args = parser.parse_args()

    for key in SOURCES:
        download(key)
    check_stats_method()
    repair_round2()
    summaries = []
    for out_repo, parts in MERGES.items():
        merge(out_repo, parts)
        summaries.append(verify(out_repo, parts))
    (DATASETS_DIR / "v2_datasets.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"[done] summary written to {DATASETS_DIR / 'v2_datasets.json'}")

    if args.push:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        for out_repo in MERGES:
            print(f"[push] {out_repo}")
            LeRobotDataset(out_repo, root=root_of(out_repo)).push_to_hub(private=args.private)


if __name__ == "__main__":
    main()
