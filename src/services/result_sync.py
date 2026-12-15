"""Đồng bộ file kết quả giữa các máy qua Neon (bảng `result_file`).

Vì sao tồn tại: prod chạy trên server khác máy GPU. Kết quả screening shelf và tóm tắt run train được ghi ra đĩa của máy
chạy job, còn các trang của prod đọc đúng những file đó từ đĩa của prod (`ShelfLocalJobs`, chỉ mục). Thay vì đổi mọi chỗ
đọc sang Neon, mỗi máy có `DATABASE_URL` đẩy file kết quả của mình lên Neon và kéo về những file máy khác đã đẩy, vào
đúng đường dẫn cũ dưới `STUDIO_DATA_ROOT`. Code đọc giữ nguyên.

Đồng bộ những gì (đường dẫn tương đối so với data root, kiểm bằng regex, không nhận `..`):
- `results/shelfpicking_local_data/<version>/<split>/<label>/runs/*.json` và `*.jsonl` (lượt chạy và bản ghi trial),
  trừ `*.used.json` (bản đóng băng kịch bản đã dùng: gắn với hàng đợi job của từng máy);
- `results/shelfpicking_local_data/<version>/test/freezes.jsonl` (các lần chốt Final Test);
- `results/*.json`, `results/*.episodes.jsonl`: tóm tắt run train (`train_*.json`) và eval cũ (`*_n50.json`);
- `results/validation/*.json`, `results/deploy_build/*.json`, `results/gate2/*.json` + `*.episodes.jsonl`;
- `results/evalproto/<run>/`: `report.json`, `plan.json`, `suites/*.json`, `perturb/*.json`, `episodes/*.jsonl`;
- `results/shelf/<version>/<split>/*.jsonl` + `*.meta.json` (eval shelf bản cũ, không kèm trace);
- `lineages.json` (tên hiển thị và dòng model bị ẩn, người dùng đặt trên web);
- `results/shelfpicking_local_data/<version>/<split>/<label>/runs/media/<run_id>/index.jsonl`: danh sách video lượt thử
  kèm URL trên Hugging Face (`media_hf.py` đẩy video lên đó), để prod phát video mà không cần file trên đĩa.
Kéo về file nào ngoài lượt chạy shelf và bộ kịch bản thì lập chỉ mục lại.
- `benchmarks/shelfpicking_local_data/<version>/<split>/manifest.json` và `scenes/*.jsonl`: bộ kịch bản không ghi đè
  (`submit_benchmark`), nên chỉ điền chỗ còn thiếu, không bao giờ ghi đè ở cả hai chiều.
Không đồng bộ chính file video, ảnh, trace, log server: nặng, và trang kết quả vẫn hiện số khi thiếu chúng. Phần người dùng tự nhập
trong `studio.db` (robot, model, phân công) đi đường riêng: `user_layer_sync.py`.

Lượt chạy gắn `job_id` của hàng đợi máy nguồn. Máy khác không có job đó, nên trước khi đẩy, trạng thái được chốt vào file
(`status`, `finished`) và `job_id` đổi thành `origin_job_id`. Lượt chưa xong thì chưa đẩy. Mã băm so trên bản đã chốt,
nên file gốc trên máy nguồn không bị coi là khác.

Hai bên cùng có file mà nội dung khác: bản có thời điểm sửa (mtime) mới hơn thắng; file kéo về được đặt mtime bằng mtime
của bản trên Neon để lượt sau không đẩy ngược lại.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import re
import socket
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.services.sql_backend import SqlBackend

log = logging.getLogger(__name__)

TASK = "shelfpicking_local_data"
MAX_FILE_BYTES = 32 << 20
_SEG = r"[A-Za-z0-9][A-Za-z0-9_.\-]*"
_RUN_FILE = re.compile(rf"^results/{TASK}/{_SEG}/{_SEG}/{_SEG}/runs/{_SEG}\.(json|jsonl)$")
_TRAIN_FILE = re.compile(rf"^results/train_{_SEG}\.json$")
_OTHER_FILES = tuple(re.compile(p) for p in (
    rf"^results/{TASK}/{_SEG}/test/freezes\.jsonl$",
    rf"^results/{TASK}/{_SEG}/{_SEG}/{_SEG}/runs/media/{_SEG}/index\.jsonl$",
    rf"^results/{_SEG}\.(json|episodes\.jsonl)$",
    rf"^results/(validation|deploy_build)/{_SEG}\.json$",
    rf"^results/gate2/{_SEG}\.(json|episodes\.jsonl)$",
    rf"^results/evalproto/{_SEG}/(report|plan)\.json$",
    rf"^results/evalproto/{_SEG}/(suites|perturb)/{_SEG}\.json$",
    rf"^results/evalproto/{_SEG}/episodes/{_SEG}\.jsonl$",
    rf"^results/shelf/{_SEG}/{_SEG}/{_SEG}\.(jsonl|meta\.json)$",
    r"^lineages\.json$",
))
_BENCH_FILE = re.compile(rf"^benchmarks/{TASK}/{_SEG}/{_SEG}/(manifest\.json|scenes/{_SEG}\.jsonl)$")
_MTIME_SLACK = 1.0  # giây: chênh ít hơn thì coi như cùng lúc, không tự quyết bên nào thắng

_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS result_file (
  path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, size INTEGER NOT NULL, mtime REAL NOT NULL, data BLOB NOT NULL,
  origin TEXT, updated_at TEXT NOT NULL
);
"""
_PG_SCHEMA = _SQLITE_SCHEMA.replace("BLOB", "BYTEA").replace("mtime REAL", "mtime DOUBLE PRECISION")

# Trạng thái job (bảng `job`) → trạng thái lượt chạy, như `ShelfLocalJobs._with_status`; chỉ trạng thái đã kết thúc.
_FINAL_JOB = {"succeeded": "done", "failed": "failed", "cancelled": "failed", "canceled": "failed",
              "interrupted": "failed"}

JobLookup = Callable[[int], dict[str, Any] | None]


def allowed(rel: str) -> bool:
    if ".." in rel.split("/") or rel.endswith(".used.json"):
        return False
    return bool(_RUN_FILE.match(rel) or _TRAIN_FILE.match(rel) or _BENCH_FILE.match(rel)
                or any(p.match(rel) for p in _OTHER_FILES))


def needs_reindex(rel: str) -> bool:
    """File kéo về có thể đổi bảng chỉ mục (run train, eval, tên dòng model); lượt chạy shelf, video và bộ kịch bản thì không."""
    return not (_RUN_FILE.match(rel) or _BENCH_FILE.match(rel) or "/runs/media/" in rel)


def is_benchmark(rel: str) -> bool:
    return rel.startswith("benchmarks/")


LOCK_FILE = ".result_sync.lock"


class _ProcessLock:
    """Khoá file không chờ giữa các tiến trình cùng data root (nhiều worker uvicorn, lệnh tay): `threading.Lock` chỉ
    chặn trong một tiến trình. Hệ điều hành nhả khoá khi tiến trình chết, nên không còn khoá treo."""

    def __init__(self, path: Path):
        self.path = path
        self._f: Any = None

    def __enter__(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = open(self.path, "a+b")  # noqa: SIM115 - giữ mở suốt lượt
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        self._f = f
        return True

    def __exit__(self, *exc: Any) -> None:
        if self._f is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._f.seek(0)
                msvcrt.locking(self._f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._f.fileno(), fcntl.LOCK_UN)
        finally:
            self._f.close()
            self._f = None


class NotReadyError(Exception):
    """File chưa đẩy được lúc này (lượt chạy chưa xong, chưa biết trạng thái job)."""


@dataclass
class SyncReport:
    pushed: list[str] = field(default_factory=list)
    pulled: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"pushed": self.pushed, "pulled": self.pulled, "skipped": self.skipped, "conflicts": self.conflicts}


class ResultSync:
    def __init__(self, data_root: Path, *, db_path: Path | None = None, database_url: str | None = None,
                 database_url_unpooled: str | None = None, job_lookup: JobLookup | None = None,
                 on_train_pulled: Callable[[], Any] | None = None, origin: str | None = None):
        self.root = Path(data_root)
        self._db = SqlBackend(db_path, sqlite_schema=_SQLITE_SCHEMA, postgres_schema=_PG_SCHEMA,
                              database_url=database_url, database_url_unpooled=database_url_unpooled)
        self.job_lookup = job_lookup
        self.on_train_pulled = on_train_pulled
        self.origin = origin or socket.gethostname()
        self._hash_cache: dict[str, tuple[float, int, str, bytes]] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ file cục bộ
    def _local_files(self) -> Iterator[str]:
        patterns = (f"results/{TASK}/*/*/*/runs/*.json", f"results/{TASK}/*/*/*/runs/*.jsonl",
                    f"benchmarks/{TASK}/*/*/manifest.json", f"benchmarks/{TASK}/*/*/scenes/*.jsonl",
                    f"results/{TASK}/*/test/freezes.jsonl", f"results/{TASK}/*/*/*/runs/media/*/index.jsonl", "results/*.json", "results/*.jsonl",
                    "results/validation/*.json", "results/deploy_build/*.json", "results/gate2/*.json*",
                    "results/evalproto/*/*.json", "results/evalproto/*/*/*.json*", "results/shelf/*/*/*.json*",
                    "lineages.json")
        for pat in patterns:
            for p in self.root.glob(pat):
                rel = p.relative_to(self.root).as_posix()
                if p.is_file() and allowed(rel):
                    yield rel

    def _canonical(self, rel: str, raw: bytes) -> bytes:
        """Nội dung đem đẩy: lượt chạy có `job_id` thì chốt trạng thái từ hàng đợi máy này (NotReadyError khi chưa xong)."""
        if not (_RUN_FILE.match(rel) and rel.endswith(".json")):
            return raw
        try:
            run = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise NotReadyError("không đọc được JSON") from exc
        if not isinstance(run, dict) or run.get("job_id") is None:
            return raw
        job = self.job_lookup(int(run["job_id"])) if self.job_lookup else None
        status = _FINAL_JOB.get(str((job or {}).get("status")))
        if status is None:
            raise NotReadyError(f"job #{run['job_id']} chưa xong hoặc không có trên máy này")
        run = {**run, "status": status, "finished": (job or {}).get("ended") or run.get("finished"),
               "origin_job_id": run["job_id"], "job_id": None}
        return json.dumps(run, ensure_ascii=False, indent=1).encode("utf-8")

    def _local(self, rel: str) -> tuple[float, str, bytes]:
        """(mtime, sha256 của bản chốt, bản chốt). Bỏ qua việc băm lại khi mtime và cỡ file không đổi."""
        p = self.root / rel
        st = p.stat()
        if st.st_size > MAX_FILE_BYTES:
            raise NotReadyError(f"file quá lớn ({st.st_size} byte)")
        hit = self._hash_cache.get(rel)
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            return st.st_mtime, hit[2], hit[3]
        data = self._canonical(rel, p.read_bytes())
        sha = hashlib.sha256(data).hexdigest()
        self._hash_cache[rel] = (st.st_mtime, st.st_size, sha, data)
        return st.st_mtime, sha, data

    # ------------------------------------------------------------------ Neon
    def remote_index(self) -> dict[str, dict[str, Any]]:
        with self._db.session() as con:
            rows = con.execute("SELECT path, sha256, size, mtime, origin, updated_at FROM result_file").fetchall()
        return {r["path"]: dict(r) for r in rows}

    def _push(self, rel: str, sha: str, data: bytes, mtime: float) -> None:
        from datetime import UTC, datetime

        blob = gzip.compress(data, mtime=0)
        with self._db.session() as con:
            con.execute(
                "INSERT INTO result_file (path, sha256, size, mtime, data, origin, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (path) DO UPDATE SET sha256=excluded.sha256, size=excluded.size, mtime=excluded.mtime,"
                " data=excluded.data, origin=excluded.origin, updated_at=excluded.updated_at",
                (rel, sha, len(data), mtime, blob, self.origin, datetime.now(UTC).isoformat(timespec="seconds")))

    def _grown_side(self, rel: str, local: bytes) -> str | None:
        """'local' / 'remote': bản đó là bản kia nối thêm dòng ở cuối; None: khác kiểu khác."""
        with self._db.session() as con:
            row = con.execute("SELECT data FROM result_file WHERE path=?", (rel,)).fetchone()
        if row is None:
            return None
        remote = gzip.decompress(bytes(row["data"]))
        if len(local) > len(remote) and remote.endswith(b"\n") and local.startswith(remote):
            return "local"
        if len(remote) > len(local) and local.endswith(b"\n") and remote.startswith(local):
            return "remote"
        return None

    def _pull(self, rel: str, remote: dict[str, Any]) -> None:
        if not allowed(rel):
            raise NotReadyError("đường dẫn không nằm trong danh sách đồng bộ")
        with self._db.session() as con:
            row = con.execute("SELECT data, sha256, mtime FROM result_file WHERE path=?", (rel,)).fetchone()
        if row is None:
            raise NotReadyError("đã bị xoá trên Neon")
        data = gzip.decompress(bytes(row["data"]))
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise NotReadyError("mã băm không khớp nội dung")
        dest = (self.root / rel).resolve()
        if self.root.resolve() not in dest.parents:
            raise NotReadyError("đường dẫn ra ngoài data root")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".sync-tmp")
        tmp.write_bytes(data)
        os.utime(tmp, (float(row["mtime"]), float(row["mtime"])))
        os.replace(tmp, dest)
        self._hash_cache.pop(rel, None)

    # ------------------------------------------------------------------ một lượt
    def sync(self, *, push: bool = True, pull: bool = True, dry_run: bool = False) -> SyncReport:
        """Một lượt đồng bộ. `dry_run`: chỉ báo sẽ đẩy / kéo gì, không ghi lên Neon hay ra đĩa."""
        with self._lock, _ProcessLock(self.root / LOCK_FILE) as held:
            if not held:  # worker uvicorn khác / lệnh tay đang đồng bộ cùng data root: bỏ lượt này
                return SyncReport(skipped={"*": "một tiến trình khác đang đồng bộ"})
            return self._sync(push=push, pull=pull, dry_run=dry_run)

    def _sync(self, *, push: bool, pull: bool, dry_run: bool = False) -> SyncReport:
        rep = SyncReport()
        if dry_run:
            def do_push(rel: str, *_: Any) -> None:
                rep.pushed.append(rel)

            def do_pull(rel: str, *_: Any) -> None:
                rep.pulled.append(rel)
        else:
            def do_push(rel: str, sha: str, data: bytes, mtime: float) -> None:
                self._push(rel, sha, data, mtime)
                rep.pushed.append(rel)

            def do_pull(rel: str, r: dict[str, Any]) -> None:
                self._pull_one(rel, r, rep)

        remote = self.remote_index()
        local = set(self._local_files())
        for rel in sorted(local):
            try:
                mtime, sha, data = self._local(rel)
            except (OSError, NotReadyError) as exc:
                rep.skipped[rel] = str(exc)
                continue
            r = remote.get(rel)
            if r is not None and r["sha256"] == sha:
                continue
            if r is None:
                if push:
                    do_push(rel, sha, data, mtime)
                continue
            if is_benchmark(rel):
                # Bộ kịch bản không ghi đè. Ngoại lệ duy nhất: eval dựng thêm cảnh thì chỉ nối dòng vào cuối file
                # cảnh, nên bản này là phần đầu của bản kia -> lấy bản dài hơn. Khác kiểu khác: cần người xem.
                grown = self._grown_side(rel, data) if rel.endswith(".jsonl") else None
                if grown == "local":
                    if push:
                        do_push(rel, sha, data, mtime)
                elif grown == "remote":
                    if pull:
                        do_pull(rel, r)
                else:
                    rep.conflicts.append(rel)
            elif mtime > float(r["mtime"]) + _MTIME_SLACK:
                if push:
                    do_push(rel, sha, data, mtime)
            elif float(r["mtime"]) > mtime + _MTIME_SLACK:
                if pull:
                    do_pull(rel, r)
            else:
                rep.conflicts.append(rel)
        if pull:
            for rel, r in sorted(remote.items()):
                if rel not in local:
                    do_pull(rel, r)
        if rep.conflicts:
            log.warning("result sync: %d file khác nội dung mà không rõ bản nào mới hơn: %s", len(rep.conflicts),
                        rep.conflicts[:5])
        if not dry_run and self.on_train_pulled and any(needs_reindex(p) for p in rep.pulled):
            try:
                self.on_train_pulled()
            except Exception as exc:  # chỉ mục chưa sẵn sàng: file đã nằm trên đĩa, lần lập chỉ mục sau sẽ thấy
                log.warning("result sync: không lập chỉ mục lại được: %s", exc)
        return rep

    def _pull_one(self, rel: str, remote: dict[str, Any], rep: SyncReport) -> None:
        try:
            self._pull(rel, remote)
            rep.pulled.append(rel)
        except (OSError, NotReadyError, gzip.BadGzipFile) as exc:
            rep.skipped[rel] = str(exc)

    # ------------------------------------------------------------------ chạy nền
    def start(self, interval_seconds: float) -> None:
        if self._thread is not None or interval_seconds <= 0:
            return

        def loop() -> None:
            while not self._stop.is_set():
                try:
                    rep = self.sync()
                    if rep.pushed or rep.pulled:
                        log.info("result sync: đẩy %d, kéo %d file", len(rep.pushed), len(rep.pulled))
                except Exception as exc:  # Neon tạm không tới được: thử lại ở vòng sau
                    log.warning("result sync lỗi: %s", exc)
                self._stop.wait(interval_seconds)

        self._thread = threading.Thread(target=loop, name="result-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


def job_lookup_for(paths: Any) -> JobLookup:
    """Tra trạng thái job trong DB chỉ mục của máy này; DB chưa có thì None (lượt chạy có job_id sẽ chưa đẩy)."""
    from src.services.studio_db import one

    def lookup(job_id: int) -> dict[str, Any] | None:
        if not paths.has_db():
            return None
        with paths.session() as con:
            return one(con, "SELECT status, ended FROM job WHERE id=?", (job_id,))

    return lookup


def main(argv: list[str] | None = None) -> int:
    """`python -m src.services.result_sync [sync|push|pull|status]`: chạy một lượt bằng cấu hình trong `.env`."""
    from src.config import get_settings
    from src.services.studio_db import StudioPaths

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", nargs="?", default="sync", choices=["sync", "push", "pull", "status"])
    ap.add_argument("--data-root", help="thư mục dữ liệu (mặc định STUDIO_DATA_ROOT của .env)")
    ap.add_argument("--studio-db", help="DB chỉ mục có bảng job của data root đó (tra trạng thái lượt chạy); đổi"
                    " --data-root mà không đưa DB thì lượt chạy gắn job chưa được đẩy")
    ap.add_argument("--dry-run", action="store_true", help="chỉ liệt kê file sẽ đẩy / kéo")
    a = ap.parse_args(argv)
    s = get_settings()
    paths = StudioPaths.from_settings(s)
    root = Path(a.data_root) if a.data_root else paths.data_root
    if a.studio_db:
        paths = StudioPaths(db=Path(a.studio_db), data_root=root)
    elif a.data_root:  # DB của .env ứng với data root khác: số job không cùng hàng đợi, không tra
        paths = StudioPaths(db=None, data_root=root)
    if not s.database_url or root is None:
        print("Cần DATABASE_URL và STUDIO_DATA_ROOT (hoặc --data-root)")
        return 2
    rs = ResultSync(root, database_url=s.database_url, database_url_unpooled=s.database_url_unpooled,
                    job_lookup=job_lookup_for(paths))
    if a.action == "status":
        remote = rs.remote_index()
        print(f"{len(remote)} file trên Neon")
        for rel, r in sorted(remote.items()):
            print(f"  {rel}  {r['size']} B  từ {r['origin']}  {r['updated_at']}")
        return 0
    rep = rs.sync(push=a.action in ("sync", "push"), pull=a.action in ("sync", "pull"), dry_run=a.dry_run)
    print(json.dumps(rep.as_dict(), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
