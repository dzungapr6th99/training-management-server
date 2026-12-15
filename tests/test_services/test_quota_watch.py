"""Đo chi phí trong lúc chạy (src/services/quota_watch.py): đọc tiến độ từ log, dự kiến tổng giờ, dừng job vượt hạn mức."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from src.services.quota_watch import QuotaWatcher, measurable, project, total_units, units_done
from src.services.studio_jobs import StudioJobs

TRAIN_LOG = b"".join(f"INFO step:{s} smpl:1K ep:1 epch:0.1 loss:0.5 grdn:1.0 lr:1e-4 updt_s:0.300 data_s:0.010\n".encode()
                     for s in (10, 20, 50, 100))
EVAL_LOG = b"".join(f"[eval] episode {i} scenario E01-{i} bin 3 target 'can': done SUCCESS fc {{}} [1/1]\n".encode()
                    for i in range(12))


def test_progress_parsing():
    assert units_done("train", TRAIN_LOG) == 100
    assert units_done("train", b"INFO step:2K smpl:1 updt_s:0.3 data_s:0.0\n") == 2000
    assert units_done("shelflocal", EVAL_LOG + b"[sim] not an episode\n") == 12
    assert total_units("train", {"steps": 20000}) == 20000
    assert total_units("shelflocal", {"suites": {"E01": 20, "E02": 20}, "out_suites": {"E02": 5}}) == 45
    assert total_units("shelflocal", {"suites": ["E01"], "per_suite": 20}) is None  # sinh kịch bản: không đo
    assert not measurable("gate2", {}) and not measurable("train", {"runner": "groot", "steps": 10})


def test_projection_waits_for_the_measuring_stretch():
    assert project("train", {"steps": 20000}, TRAIN_LOG[:60], 0.01) is None  # mới 10 bước
    p = project("train", {"steps": 20000}, TRAIN_LOG, 0.05)  # 100 bước trong 3 phút
    assert p.done == 100 and abs(p.projected_h - 10.0) < 1e-9
    assert project("shelflocal", {"suites": {"E01": 160}}, EVAL_LOG, 0.1).projected_h == 0.1 * 160 / 12


class _Jobs:
    def __init__(self, tmp: Path):
        self.db, self.job_logs, self.cancelled = tmp / "studio.db", tmp / "logs", []
        self.job_logs.mkdir()
        con = sqlite3.connect(self.db)
        con.execute("CREATE TABLE job (id INTEGER PRIMARY KEY, type TEXT, status TEXT, params TEXT, gpu INTEGER, "
                    "created TEXT, started TEXT, ended TEXT)")
        con.commit()

        class _P:
            def __init__(self, db):
                self.db = db

            def session(self):
                c = sqlite3.connect(self.db)
                c.row_factory = sqlite3.Row
                return c

        self.paths = _P(self.db)
        self.self_hosted = StudioJobs.self_hosted
        self.gpu_usage = lambda actor, since, own=None, now=None: StudioJobs.gpu_usage(self, actor, since, own, now)

    def add(self, jid, jtype, actor, params, started, log: bytes):
        con = sqlite3.connect(self.db)
        con.execute("INSERT INTO job VALUES (?,?,?,?,1,?,?,NULL)",
                    (jid, jtype, "running", json.dumps({**params, "_trace": {"actor": actor}}), started, started))
        con.commit()
        (self.job_logs / f"job_{jid}.log").write_bytes(log)

    def _append(self, path, data: bytes):
        with open(path, "ab") as f:
            f.write(data)

    def cancel(self, jid):
        self.cancelled.append(jid)
        return "cancelling"


def _watcher(jobs, now="2026-12-05T10:03:00", own=frozenset()):
    return QuotaWatcher(jobs, limited=lambda a: a.endswith("@public"), own_runners=lambda a: set(own), quota_hours=2.0,
                        month_start=lambda: "2026-12-01T00:00:00", clock=lambda: datetime.fromisoformat(now))


def test_stops_lab_job_projected_over_remaining_quota(tmp_path):
    j = _Jobs(tmp_path)
    j.add(1, "train", "u@public", {"steps": 20000, "target": "runner"}, "2026-12-05T10:00:00", TRAIN_LOG)  # ~10 giờ
    assert _watcher(j).tick() == [1] and j.cancelled == [1]
    assert "ước cả job ~10.00 GPU-giờ" in (j.job_logs / "job_1.log").read_text()


def test_keeps_jobs_that_fit_or_are_not_limited_or_self_hosted(tmp_path):
    j = _Jobs(tmp_path)
    j.add(1, "train", "u@public", {"steps": 200, "target": "runner"}, "2026-12-05T10:00:00", TRAIN_LOG)  # ~0,1 giờ: vừa
    j.add(2, "train", "lab@lab.vn", {"steps": 20000}, "2026-12-05T10:00:00", TRAIN_LOG)  # tài khoản lab: không hạn mức
    j.add(3, "train", "u@public", {"steps": 20000, "assigned_runner_id": "r-mine"}, "2026-12-05T10:00:00", TRAIN_LOG)
    j.add(4, "train", "u@public", {"steps": 20000}, "2026-12-05T10:00:00", TRAIN_LOG[:60])  # chưa đủ đoạn đo
    assert _watcher(j, own={"r-mine"}).tick() == [] and j.cancelled == []


def test_one_stop_per_job_per_watcher(tmp_path):
    j = _Jobs(tmp_path)
    j.add(1, "shelflocal", "u@public", {"suites": {"E01": 2000}}, "2026-12-05T10:00:00", EVAL_LOG)
    w = _watcher(j)
    assert w.tick() == [1] and w.tick() == [] and j.cancelled == [1]


# ------------------------------------------------------------------ sinh dữ liệu và shop2 (định dạng log thật của script)
def _shelf_ep(ep: int, saved: int) -> bytes:  # shelf_local_sim.py / shelf_pick_sim.py, chế độ ghi
    return (f"[expert] episode {ep} seed {1000 + ep} bin 2 target 'can': done SUCCESS fc {{}} scope {{}} [1/1] "
            f"saved {saved} (412 frames)\n").encode()


def test_shelf_generation_counts_saved_demos_across_isaac_restarts():
    log = b"".join(_shelf_ep(i, i + 1) for i in range(4))  # lưu 4
    log += b"[pipeline] recording stopped early (exit 1, 4/20 demos); restart 1/3\n"
    log += b"".join(_shelf_ep(i, i + 1) for i in range(3))  # Isaac mới: đếm lại từ 1, thêm 3
    params = {"set": "pool_a", "task_id": "shelfpicking_local_data", "episodes": 20}
    assert units_done("generate", log, params) == 7
    p = project("generate", params, log, 0.7)
    assert p.done == 7 and p.total == 20 and abs(p.projected_h - 2.0) < 1e-9


def test_dual_orca_generation_counts_successful_tries():
    log = (b"[expert] try 0 seed 5: SUCCESS {}\n[expert] try 1 seed 6: fail {}\n"
           + b"".join(f"[expert] try {i} seed {i}: SUCCESS {{}}\n".encode() for i in range(2, 7)))
    params = {"set": "shop_v3", "task_id": "dual_orca_shop", "episodes": 40}
    assert units_done("generate", log, params) == 6
    assert project("generate", params, log, 0.3).projected_h == 0.3 * 40 / 6


def _shop2(label: str, d: int, n: int) -> bytes:  # shop2_sim.py
    return f"[{label}] {d}/{n} seed {100 + d}: {'OK' if d % 2 else 'FAIL'} {{}} \n".encode()


def test_shop2_single_model_and_bundle_jobs():
    single = {"tag": "simtest_shop2_x", "task_id": "shop2", "episodes": 20}
    log = b"".join(_shop2("policy", d, 20) for d in range(1, 6))
    assert project("simtest", single, log, 0.25).projected_h == 0.25 * 20 / 5
    bundle = {"tag": "simtest_shop2_b", "task_id": "shop2", "kinds": ["bt", "bt_vlm", "groot"], "cases": "fr2.json"}
    log = b"".join(_shop2("bt", d, 14) for d in range(1, 15)) + b"".join(_shop2("bt_vlm", d, 14) for d in range(1, 4))
    p = project("simtest", bundle, log, 0.85)
    assert p.done == 17 and p.total == 42  # 3 kind × 14 case
    assert project("simtest", bundle, b"[fr2-job] unpacking\n", 0.1) is None  # chưa có episode nào: chưa đo
    assert not measurable("simtest", {"task_id": "dual_orca_pick", "episodes": 20})  # simtest khác: chưa đọc được
