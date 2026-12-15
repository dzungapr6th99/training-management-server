"""Phía backend của Google Colab remote worker: nhận job train `target='colab'`, đóng gói dataset / checkpoint / base cho
Colab tải, ghi log, nhận archive kết quả (một lần hoặc theo từng phần) và báo xong job qua `StudioJobs._finish`."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from src.models.colab import ColabError, ColabFinishBody, ColabNotFoundError, ColabUploadComplete
from src.services.studio_db import jload, one
from src.services.studio_jobs import TRAIN_EPISODES_NORM, StudioJobs, now
from src.services.train_stats import stats_json, write_record

_BAD = ("/", "\\", "..")


def _tar_dir(src_dir: Path, arcname: str) -> Path:
    fd, name = tempfile.mkstemp(prefix="colab_bundle_", suffix=".tar.gz")
    os.close(fd)
    path = Path(name)
    try:
        with tarfile.open(path, "w:gz") as tf:
            tf.add(src_dir, arcname=arcname)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def _safe_extract(tar_path: Path, dest: Path) -> None:
    root = dest.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            target = (root / m.name).resolve()
            if not (target == root or str(target).startswith(str(root) + os.sep)):
                raise ColabError(f"Đường dẫn không hợp lệ trong archive: {m.name}")
            if m.issym() or m.islnk():
                raise ColabError(f"Không cho phép symlink trong archive: {m.name}")
        tf.extractall(root)


class ColabWorkerService:
    def __init__(self, jobs: StudioJobs, scripts_dir: Path | None = None):
        self.jobs = jobs
        self.scripts_dir = scripts_dir or Path(__file__).resolve().parents[2] / "scripts"

    # ------------------------------------------------------------------ helpers
    def _root(self) -> Path:
        return self.jobs.paths.require_root()

    def _job(self, job_id: int) -> dict[str, Any]:
        with self.jobs.paths.session() as con:
            job = one(con, "SELECT * FROM job WHERE id=?", (job_id,))
        if not job:
            raise ColabNotFoundError(f"Không tìm thấy job #{job_id}")
        return job

    @staticmethod
    def _run_name(job: dict[str, Any]) -> str:
        run = str(jload(job["params"], {}).get("run") or "")
        if not run or any(b in run for b in _BAD):
            raise ColabError("Tên run không hợp lệ")
        return run

    def _parts_dir(self, job_id: int) -> Path:
        return self._root() / "_colab_uploads" / f"job_{job_id}"

    def _install(self, run_name: str, tar_path: Path) -> None:
        out = self._root() / "outputs" / run_name
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        _safe_extract(tar_path, out)

    # ------------------------------------------------------------------ API
    def worker_script(self) -> Path | None:
        p = self.scripts_dir / "colab_worker.py"
        return p if p.is_file() else None

    def claim(self) -> dict[str, Any] | None:
        """Job train `target='colab'` cũ nhất đang `queued` → `running` (chỉ một worker thắng)."""
        root = self._root()
        self.jobs.job_logs.mkdir(parents=True, exist_ok=True)
        while True:
            with self.jobs.paths.session() as con:
                job = one(
                    con,
                    "SELECT * FROM job WHERE status='queued' AND type='train' "
                    "AND json_extract(params, '$.target') = 'colab' ORDER BY id LIMIT 1",
                )
                if job is None:
                    return None
                jid = job["id"]
                won = con.execute(
                    "UPDATE job SET status='running', started=COALESCE(started, ?), log=? WHERE id=? AND status='queued'",
                    (now(), f"results/job_logs/job_{jid}.log", jid),
                ).rowcount
            if won == 1:
                break
        with open(self.jobs.job_logs / f"job_{jid}.log", "ab") as lf:
            lf.write(f"[colab] {now()} job {jid} claimed by Google Colab worker\n".encode())
        params = jload(job["params"], {})
        phase_plan = None
        ps = params.get("phase_sampling")
        if isinstance(ps, dict) and ps.get("plan_file"):
            plan = root / str(ps["plan_file"])
            if plan.is_file():
                try:
                    phase_plan = json.loads(plan.read_text(encoding="utf-8"))
                except ValueError:
                    phase_plan = None
        claimed = {"id": jid, "name": job["name"], "type": job["type"], "params": params, "phase_plan": phase_plan}
        if params.get("normalization") == TRAIN_EPISODES_NORM:
            # stats chuẩn hóa chỉ từ các episode train: tính ở đây, worker ghi vào meta/stats.json của thư mục riêng
            episodes = params.get("episodes") or []
            try:
                stats = stats_json(root / str(params["dataset_path"]), episodes)
                write_record(self.jobs.train_stats_path(str(params["run"])), str(params.get("dataset")), episodes, stats)
            except (OSError, ValueError, KeyError) as exc:
                error = f"không tính được stats chuẩn hóa từ {len(episodes)} episode train: {exc}"
                with open(self.jobs.job_logs / f"job_{jid}.log", "ab") as lf:
                    lf.write(f"[colab] {error}\n".encode())
                self.jobs._finish(job, 1, "failed", None, {"error": error})
                return self.claim()
            claimed["train_stats"] = stats
        return claimed

    def dataset_bundle(self, dataset_id: str) -> Path:
        if any(b in dataset_id for b in _BAD):
            raise ColabError("dataset_id không hợp lệ")
        d = self._root() / "datasets" / "lerobot" / dataset_id
        if not d.is_dir():
            raise ColabNotFoundError(f"Không tìm thấy dataset '{dataset_id}'")
        return _tar_dir(d, dataset_id)

    def model_bundle(self, model_id: str) -> Path:
        with self.jobs.paths.session() as con:
            m = one(con, "SELECT path FROM model WHERE id=?", (model_id,))
        if not m or not m.get("path"):
            raise ColabNotFoundError(f"Không tìm thấy checkpoint '{model_id}'")
        d = (self._root() / m["path"]).resolve()
        if not d.is_dir():
            raise ColabNotFoundError(f"Thư mục checkpoint không tồn tại: {m['path']}")
        return _tar_dir(d, "pretrained_model")

    def base_bundle(self, name: str) -> Path:
        """Base SmolVLA đã chuyển cho robot (`models/smolvla_base_*`, theo `params.init` của job)."""
        if not name.startswith("smolvla_base") or any(b in name for b in _BAD):
            raise ColabError("tên base không hợp lệ")
        d = self.jobs.paths.models / name
        if not (d / "config.json").is_file():
            raise ColabNotFoundError(f"Không tìm thấy base '{name}'")
        return _tar_dir(d, name)

    def append_log(self, job_id: int, text: str) -> None:
        self._job(job_id)
        self.jobs.job_logs.mkdir(parents=True, exist_ok=True)
        with open(self.jobs.job_logs / f"job_{job_id}.log", "ab") as lf:
            lf.write((text if text.endswith("\n") else text + "\n").encode("utf-8", errors="replace"))

    def install_upload(self, job_id: int, tar_path: Path) -> str:
        run = self._run_name(self._job(job_id))
        self._install(run, tar_path)
        return run

    def part_path(self, job_id: int, index: int, total: int) -> Path:
        """Chỗ ghi phần `index` (route ghi file `.tmp` cạnh nó rồi đổi tên, nên gửi lại cùng phần thì ghi đè)."""
        if not 0 <= index < total:
            raise ColabError("index / total không hợp lệ")
        self._run_name(self._job(job_id))
        d = self._parts_dir(job_id)
        d.mkdir(parents=True, exist_ok=True)
        return d / f"part_{index:05d}"

    def complete_upload(self, job_id: int, body: ColabUploadComplete) -> dict[str, Any]:
        """Ghép các phần theo thứ tự, kiểm kích thước + sha256, giải nén vào `outputs/<run>`, xoá các phần."""
        run = self._run_name(self._job(job_id))
        d = self._parts_dir(job_id)
        parts = [d / f"part_{i:05d}" for i in range(body.total)]
        missing = [i for i, p in enumerate(parts) if not p.is_file()]
        if missing:
            raise ColabError(f"thiếu phần {missing[:20]}")
        fd, name = tempfile.mkstemp(prefix=f"colab_up_{job_id}_", suffix=".tar.gz", dir=d)
        os.close(fd)
        tmp = Path(name)
        try:
            h, size = hashlib.sha256(), 0
            with open(tmp, "wb") as out:
                for p in parts:
                    with open(p, "rb") as fh:
                        while chunk := fh.read(8 * 1024 * 1024):
                            h.update(chunk)
                            size += len(chunk)
                            out.write(chunk)
            if size != body.size or h.hexdigest() != body.sha256:
                raise ColabError("archive ghép lại không khớp kích thước / sha256, gửi lại")
            self._install(run, tmp)
        finally:
            tmp.unlink(missing_ok=True)
        shutil.rmtree(d, ignore_errors=True)
        return {"ok": True, "run": run, "size": size}

    def finish(self, job_id: int, body: ColabFinishBody) -> dict[str, Any]:
        """Báo xong: (tùy chọn) kéo kết quả từ HF nếu chưa có trên máy, rồi `_finish` (tóm tắt, xếp validate, reindex)."""
        job = self._job(job_id)
        root = self._root()
        run = str(jload(job["params"], {}).get("run") or "")
        if body.hf_repo_id and run and body.status == "succeeded":
            out = root / "outputs" / run
            if not out.exists() or not any(out.iterdir()):
                from huggingface_hub import snapshot_download

                tmp_hf = root / f"_tmp_colab_{job_id}"
                if tmp_hf.exists():
                    shutil.rmtree(tmp_hf)
                snapshot_download(repo_id=body.hf_repo_id, repo_type="model", local_dir=str(tmp_hf))
                nested = tmp_hf / "outputs" / run
                src = nested if nested.is_dir() else tmp_hf
                out.parent.mkdir(parents=True, exist_ok=True)
                if out.exists():
                    shutil.rmtree(out)
                shutil.move(str(src), str(out))
                if tmp_hf.exists():
                    shutil.rmtree(tmp_hf)
        extra: dict[str, Any] = {"target": "colab"}
        if body.hf_repo_id:
            extra["hf_repo_id"] = body.hf_repo_id
        if body.error:
            extra["error"] = body.error
        self.jobs._finish(job, body.exit_code, body.status, body.seconds, extra)
        return {"ok": True, "job_id": job_id, "status": body.status}
