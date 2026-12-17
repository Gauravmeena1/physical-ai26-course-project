"""Invoke only after authorization, from a bounded subprocess."""

import hashlib
import os
import re
import sys
import time
from pathlib import Path

from .analyze_rollout import digest

ALLOWED = re.compile(
    r"(session_manifest.json|session_status.json|(?:smoke|stage_1|stage_2|final|illustrative)/\d{6}/(?:score.log|command.txt|manifest.json|original_rollout.jsonl|summary.json|episodes.csv|trajectories/(?:index.jsonl|episode_\d{3}.npz)|screenshots/(?:index.json|episode_\d{3}/(?:front|wrist)_\d{6}.png)))".replace(
        ".", r"\."
    )
)


def inventory(root):
    files = {}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if (
            ALLOWED.fullmatch(name)
            and path.is_file()
            and path.resolve() == path.absolute()
        ):
            files[name] = digest(path)
    return files


def synchronize(root, repo, api):
    from huggingface_hub import CommitOperationAdd

    if (
        not re.fullmatch(r"[\w.-]+/cutlery-rollout-results", repo)
        or not api.dataset_info(repo).private
    ):
        raise ValueError("private evidence repository required")
    files = inventory(root)
    # Freeze mutable indexes while the simulator continues the next episode.
    indexes = {
        name: (root / name).read_bytes()
        for name in files
        if name.endswith(("index.json", "index.jsonl"))
    }
    files.update(
        {name: hashlib.sha256(data).hexdigest() for name, data in indexes.items()}
    )
    sums = root / "checksums.sha256"
    sums.write_text("".join(f"{v}  {k}\n" for k, v in sorted(files.items())))
    files[sums.name] = digest(sums)
    marker = root / ".confirmed"
    previous = (
        dict(line.split("  ", 1)[::-1] for line in marker.read_text().splitlines())
        if marker.exists()
        else {}
    )
    if marker.exists():
        previous[sums.name] = digest(marker)
    if previous == files:
        return
    changed = [name for name in files if files[name] != previous.get(name)]
    commit = api.create_commit(
        repo_id=repo,
        repo_type="dataset",
        commit_message=root.name,
        operations=[
            CommitOperationAdd(
                path_in_repo=f"{root.name}/{name}",
                path_or_fileobj=indexes.get(name, str(root / name)),
            )
            for name in changed
        ],
    )
    # Verify immutable remote Git blob IDs or LFS digests in batches.
    paths = [f"{root.name}/{name}" for name in files]
    for offset in range(0, len(paths), 50):
        batch = paths[offset : offset + 50]
        remote = api.get_paths_info(
            repo_id=repo, repo_type="dataset", paths=batch, revision=commit.oid
        )
        if {f.path for f in remote} != set(batch):
            raise ValueError("incomplete backup")
        for f in remote:
            name = f.path.split("/", 1)[1]
            if f.lfs:
                valid = f.lfs.sha256 == files[name]
            else:
                data = indexes[name] if name in indexes else (root / name).read_bytes()
                blob = f"blob {len(data)}".encode() + bytes([0]) + data
                valid = (
                    hashlib.sha1(blob, usedforsecurity=False).hexdigest() == f.blob_id
                    and hashlib.sha256(data).hexdigest() == files[name]
                )
            if not valid:
                raise ValueError("backup mismatch")
    marker.write_bytes(sums.read_bytes())


def retry(fn):
    for attempt in range(3):
        try:
            return fn()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    from huggingface_hub import HfApi

    retry(
        lambda: synchronize(
            Path(sys.argv[1]),
            os.environ["RESULT_REPO"],
            HfApi(token=os.environ["RESULT_TOKEN"]),
        )
    )
