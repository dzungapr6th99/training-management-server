"""Đẩy video lượt thử lên Hugging Face (`src/services/media_hf.py`): HF giả, kiểm đường dẫn và URL ghi vào index."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from src.services import media_hf

MEDIA = "results/shelfpicking_local_data/v2/dev/franka_x_020000/runs/media/r1"


class FakeApi:
    def __init__(self) -> None:
        self.uploads: list[dict] = []
        self.repos: list[dict] = []

    def create_repo(self, **kw):
        self.repos.append(kw)

    def upload_folder(self, **kw):
        self.uploads.append(kw)
        return SimpleNamespace(oid="abc123")


def _media(root: Path, rows: list[dict]) -> Path:
    folder = root / MEDIA
    folder.mkdir(parents=True)
    (folder / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for r in rows:
        for k in ("video", "thumb"):
            if r.get(k):
                (folder / r[k]).write_bytes(b"x")
    (folder.parents[1] / "r1.json").write_text("{}", encoding="utf-8")  # bản ghi lượt chạy: lượt đã xong
    return folder


def test_push_uploads_public_and_writes_pinned_urls(tmp_path, monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(media_hf, "_hf_api", lambda token=None: api)
    folder = _media(tmp_path, [{"scenario": "E01-dev-0", "video": "E01-dev-0.mp4", "thumb": "E01-dev-0.jpg"},
                               {"scenario": "E01-dev-1", "video": None, "thumb": "E01-dev-1.jpg"}])

    assert media_hf.push(tmp_path, "org/videos") == ["v2/dev/franka_x_020000/r1"]

    assert api.repos == [{"repo_id": "org/videos", "repo_type": "dataset", "private": False, "exist_ok": True}]
    assert api.uploads[0]["path_in_repo"] == "v2/dev/franka_x_020000/r1"
    assert api.uploads[0]["allow_patterns"] == ["*.mp4", "*.jpg"]
    rows = [json.loads(x) for x in (folder / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    base = "https://huggingface.co/datasets/org/videos/resolve/abc123/v2/dev/franka_x_020000/r1"
    assert rows[0]["video_url"] == f"{base}/E01-dev-0.mp4"
    assert rows[0]["thumb_url"] == f"{base}/E01-dev-0.jpg"
    assert "video_url" not in rows[1] and rows[1]["thumb_url"] == f"{base}/E01-dev-1.jpg"


def test_push_skips_folders_already_on_hf(tmp_path, monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(media_hf, "_hf_api", lambda token=None: api)
    _media(tmp_path, [{"scenario": "E01-dev-0", "video": "a.mp4", "video_url": "https://x/a.mp4"}])

    assert media_hf.push(tmp_path, "org/videos") == []
    assert api.uploads == []


def test_run_still_running_is_not_pushed(tmp_path, monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(media_hf, "_hf_api", lambda token=None: api)
    folder = _media(tmp_path, [{"scenario": "E01-dev-0", "video": "a.mp4"}])
    (folder.parents[1] / "r1.json").unlink()  # chưa có bản ghi lượt chạy: lượt đang chạy

    assert media_hf.push(tmp_path, "org/videos") == []
    assert api.uploads == []
