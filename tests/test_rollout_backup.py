import pytest

from rollout import backup_results as b


def test_allowlist_retry(tmp_path, monkeypatch):
    folder = tmp_path / "final/100000"
    folder.mkdir(parents=True)
    for f in (
        "model.safetensors",
        "console.log",
        "score.log",
        "original_rollout.jsonl",
        "secret",
        "a.tmp",
    ):
        (folder / f).write_text("test")
    assert set(b.inventory(tmp_path)) == {
        "final/100000/score.log",
        "final/100000/original_rollout.jsonl",
    }
    calls = []
    monkeypatch.setattr(b.time, "sleep", calls.append)
    with pytest.raises(OSError):
        b.retry(lambda: (_ for _ in ()).throw(OSError()))
    assert calls == [1, 2]


def test_private_verified_incremental(tmp_path):
    import hashlib
    from types import SimpleNamespace as NS

    api = NS(dataset_info=lambda _: NS(private=False))
    repo = "tester/cutlery-rollout-results"
    with pytest.raises(ValueError):
        b.synchronize(tmp_path, repo, api)
    api.dataset_info = lambda _: NS(private=True)
    store = {}

    def commit(**kw):
        for op in kw["operations"]:
            store[op.path_in_repo] = op.path_or_fileobj
        return NS(oid="fake")

    api.create_commit = commit
    api.get_paths_info = lambda **kw: []
    (tmp_path / "session_status.json").write_text("{}")
    with pytest.raises(ValueError):
        b.synchronize(tmp_path, repo, api)
    assert not (tmp_path / ".confirmed").exists()

    def verify(**kw):
        rows = []
        for name in kw["paths"]:
            data = (tmp_path / name.split("/", 1)[1]).read_bytes()
            blob = f"blob {len(data)}".encode() + bytes([0]) + data
            rows.append(NS(path=name, lfs=None, blob_id=hashlib.sha1(blob).hexdigest()))
        return rows

    api.get_paths_info = verify
    b.synchronize(tmp_path, repo, api)
    assert (tmp_path / ".confirmed").exists()
