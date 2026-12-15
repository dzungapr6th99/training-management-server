"""Căn cứ ước lượng thời gian job (`GET /api/estimates`): lấy từ lần chạy trước, kèm số lần chạy."""
import json
import sqlite3

from src.services.studio_repository import _estimates


def _db() -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE dataset (id TEXT, robot_id TEXT)")
    con.execute("CREATE TABLE train_run (model_type TEXT, dataset_id TEXT, steps INT, wall_hours REAL, finished INT)")
    con.execute("CREATE TABLE job (type TEXT, status TEXT, params TEXT, result TEXT, started TEXT, ended TEXT)")
    con.executemany("INSERT INTO dataset VALUES (?,?)", [("so_a", "so101"), ("so_b", "so101")])
    con.executemany("INSERT INTO train_run VALUES (?,?,?,?,?)", [
        ("act", "so_a", 30000, 2.8, 1),     # 0.336 s/bước
        ("act", "so_b", 30000, 2.9, 1),     # 0.348
        ("act", "so_a", 40000, 0.1, 0),     # chưa xong: bỏ
        ("smolvla", "so_a", 20000, 3.0, 1),  # 0.54
    ])
    jobs = [
        ("validate", "succeeded", {}, {}, "2026-11-27T10:00:00", "2026-11-27T10:03:00"),
        ("validate", "succeeded", {}, {}, "2026-11-27T11:00:00", "2026-11-27T11:15:00"),
        ("validate", "failed", {}, {}, "2026-11-27T12:00:00", "2026-11-27T12:30:00"),
        # 20 lượt trong 106 phút; dừng sớm sau 3 lượt trong 15 phút: cả hai ~5 phút / lượt
        ("simtest", "succeeded", {"task_id": "shop"}, {"n_episodes": 20}, "2026-11-25T21:00:00", "2026-11-25T22:46:00"),
        ("simtest", "succeeded", {"task_id": "shop"}, {"n_episodes": 3}, "2026-11-26T11:16:00", "2026-11-26T11:31:00"),
        ("simtest", "succeeded", {"task_id": "shop"}, {"n_episodes": 0}, "2026-11-26T12:00:00", "2026-11-26T12:01:00"),
        ("simtest", "cancelled", {"task_id": "shop"}, {"n_episodes": 1}, "2026-11-26T13:00:00", "2026-11-26T13:01:00"),
    ]
    con.executemany("INSERT INTO job VALUES (?,?,?,?,?,?)",
                    [(t, s, json.dumps(p), json.dumps(r), a, b) for t, s, p, r, a, b in jobs])
    return con


def test_estimates_come_from_finished_runs_with_counts():
    est = _estimates(_db())
    rates = {(r.robot_id, r.model_type): r for r in est.train_step_seconds}
    assert set(rates) == {("so101", "act"), ("so101", "smolvla")}
    act = rates[("so101", "act")]
    assert (act.n, act.low, act.high) == (2, 0.336, 0.348)
    assert rates[("so101", "smolvla")].n == 1
    assert est.validate_minutes is not None
    assert (est.validate_minutes.n, est.validate_minutes.low, est.validate_minutes.high) == (2, 3.0, 15.0)
    [shop] = est.sim_episode_seconds
    assert shop.task_id == "shop" and shop.n == 2
    assert 290 < shop.low <= shop.high < 330  # ~5 phút / lượt, dừng sớm hay chạy đủ đều vậy


def test_no_history_gives_empty_estimates():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE dataset (id TEXT, robot_id TEXT)")
    con.execute("CREATE TABLE train_run (model_type TEXT, dataset_id TEXT, steps INT, wall_hours REAL, finished INT)")
    con.execute("CREATE TABLE job (type TEXT, status TEXT, params TEXT, result TEXT, started TEXT, ended TEXT)")
    est = _estimates(con)
    assert est.train_step_seconds == [] and est.validate_minutes is None and est.sim_episode_seconds == []
