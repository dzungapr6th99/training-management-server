"""Đẩy video lượt thử shelf (mp4 + ảnh tóm tắt) lên một dataset Hugging Face công khai, để máy khác (prod) xem được.

Vì sao: video nằm ở `results/shelfpicking_local_data/<version>/<split>/<label>/runs/media/<run_id>/` trên đĩa của máy
chạy sim. Neon (`result_sync.py`) chỉ mang file kết quả nhỏ; video thì không. Lệnh này đẩy các file video / ảnh lên
dataset HF (công khai, theo quy ước dataset của tổ chức), rồi ghi `video_url` / `thumb_url` vào từng dòng `index.jsonl`.
`index.jsonl` đi qua Neon như file kết quả, nên prod có danh sách kèm đường dẫn HF và phát thẳng từ HF.

Đường dẫn trên HF: `<version>/<split>/<label>/<run_id>/<file>`; URL ghim theo commit nên không đổi khi đẩy thêm.
Chạy lại an toàn: thư mục mà mọi file trong index đã có URL thì bỏ qua.

    python -m src.services.media_hf --data-root F:/grasp-data [--repo <org>/<name>] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.services.hf_sync import _hf_api

TASK = "shelfpicking_local_data"
DEFAULT_REPO = "aia-k5-t005-grasp-transfer/shelf-trial-videos"
MEDIA_EXT = (".mp4", ".jpg")


def media_dirs(root: Path) -> list[Path]:
    """Thư mục media có `index.jsonl`, dưới mọi (phiên bản, split, nhãn, lượt chạy). Chỉ lượt đã có bản ghi `<run_id>.json`
    (lượt đang chạy thì chưa): video của lượt chưa xong không lên HF."""
    return sorted(p.parent for p in (root / "results" / TASK).glob("*/*/*/runs/media/*/index.jsonl")
                  if (p.parents[2] / f"{p.parent.name}.json").is_file())


def _rows(index: Path) -> list[dict]:
    return [json.loads(x) for x in index.read_text(encoding="utf-8").splitlines() if x.strip()]


def pending(folder: Path) -> bool:
    """Còn file được index ghi mà chưa có URL HF."""
    for row in _rows(folder / "index.jsonl"):
        for name, url in (("video", "video_url"), ("thumb", "thumb_url")):
            if row.get(name) and not row.get(url) and (folder / row[name]).is_file():
                return True
    return False


def repo_path(root: Path, folder: Path) -> str:
    """`<version>/<split>/<label>/<run_id>` của một thư mục media."""
    rel = folder.relative_to(root / "results" / TASK).parts  # version, split, label, "runs", "media", run_id
    return "/".join((rel[0], rel[1], rel[2], rel[5]))


def push(root: Path, repo: str, *, token: str | None = None, dry_run: bool = False) -> list[str]:
    """Đẩy các thư mục còn thiếu URL; trả về các đường dẫn đã đẩy."""
    todo = [f for f in media_dirs(root) if pending(f)]
    if dry_run or not todo:
        return [repo_path(root, f) for f in todo]
    api = _hf_api(token)
    api.create_repo(repo_id=repo, repo_type="dataset", private=False, exist_ok=True)
    done = []
    for folder in todo:
        dest = repo_path(root, folder)
        info = api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type="dataset", path_in_repo=dest,
                                 allow_patterns=[f"*{e}" for e in MEDIA_EXT],
                                 commit_message=f"Trial videos {dest}")
        rev = str(getattr(info, "oid", "") or "main")
        base = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{dest}"
        index = folder / "index.jsonl"
        rows = _rows(index)
        for row in rows:
            for name, url in (("video", "video_url"), ("thumb", "thumb_url")):
                if row.get(name) and not row.get(url) and (folder / row[name]).is_file():
                    row[url] = f"{base}/{row[name]}"
        tmp = index.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        os.replace(tmp, index)
        done.append(dest)
        print(f"  {dest}: {sum(1 for r in rows if r.get('video_url'))} video", flush=True)
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--repo", default=DEFAULT_REPO, help="dataset HF (tạo công khai nếu chưa có)")
    ap.add_argument("--dry-run", action="store_true", help="chỉ liệt kê thư mục sẽ đẩy")
    a = ap.parse_args(argv)
    out = push(Path(a.data_root), a.repo, token=os.environ.get("HF_TOKEN") or None, dry_run=a.dry_run)
    print(("sẽ đẩy" if a.dry_run else "đã đẩy") + f" {len(out)} thư mục" + "".join(f"\n  {p}" for p in out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
