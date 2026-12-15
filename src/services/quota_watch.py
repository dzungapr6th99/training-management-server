"""Đo chi phí job trong lúc chạy và dừng job vượt hạn mức của tài khoản phổ thông (ADR-027).

Không đoán trước: sau khi job chạy đủ một đoạn đo (50 bước huấn luyện, 10 trial đánh giá) trên **đúng máy đang chạy nó**,
tốc độ thật cho ra tổng chi phí dự kiến = thời gian đã chạy × tổng / đã xong. Vượt phần hạn mức còn lại thì hủy job qua cơ
chế hủy sẵn có (worker trên máy chủ dừng tiến trình; runner ở xa nhận lệnh hủy qua heartbeat, ADR-025), kèm một dòng lý do
trong log. Người dùng chỉ mất đoạn đo.

Tiến độ đọc từ log job (`job_logs/job_<id>.log`: worker trên máy chủ ghi trực tiếp, runner ở xa gửi lên). Chỉ loại job đọc
được tiến độ mới chạy được trên máy lab với tài khoản phổ thông (`measurable`): huấn luyện LeRobot, đánh giá kệ hàng,
sinh dữ liệu (kệ hàng, dual ORCA), đánh giá shop2 (một model hay bundle). Loại khác chạy trên runner riêng của họ.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.services.train_preflight import STEP_LINE

log = logging.getLogger(__name__)

# Đoạn đo tối thiểu trước khi quyết (đơn vị của từng loại job: bước, trial, demo đã lưu, episode)
MIN_UNITS = {"train": 50, "shelflocal": 10, "generate": 5, "simtest": 5}
EPISODE_LINE = re.compile(rb"^\[eval\] episode \d+ ", re.MULTILINE)
# Sinh dữ liệu kệ hàng (shelf_local_sim / shelf_pick_sim chế độ ghi): "... saved K (n frames)" sau mỗi episode; K về 0 khi
# pipeline khởi động lại Isaac nên cộng dồn qua các lần khởi động.
SAVED_LINE = re.compile(rb"\] episode \d+ .*? saved (\d+) \(")
# Sinh dữ liệu dual ORCA (dual_orca_pick_sim / dual_orca_shop_sim): một dòng mỗi lần thử, chỉ lần SUCCESS được lưu.
EXPERT_OK_LINE = re.compile(rb"^\[expert\] try \d+ seed \d+: SUCCESS", re.MULTILINE)
# Đánh giá shop2 (shop2_sim.py): "[nhãn] d/N seed s: OK|FAIL" sau mỗi episode.
SHOP2_LINE = re.compile(rb"^\[[^\]\n]+\] (\d+)/(\d+) seed \d+: (?:OK|FAIL)", re.MULTILINE)
SHELF_TASKS = ("shelfpicking_local_data", "franka_shelf_pick")


def _int_sum(v: Any) -> int:
    if isinstance(v, dict):
        return sum(int(x) for x in v.values() if isinstance(x, (int, float)))
    return 0


def total_units(jtype: str, params: dict[str, Any]) -> int | None:
    """Tổng đơn vị công việc dự kiến của job; None nếu loại job này chưa đo được tiến độ."""
    if jtype == "train" and params.get("runner", "lerobot") == "lerobot":
        steps = params.get("steps")
        return int(steps) if isinstance(steps, (int, float)) and steps > 0 else None
    if jtype == "shelflocal" and isinstance(params.get("suites"), dict):  # lượt đánh giá policy (không phải sinh kịch bản)
        n = _int_sum(params.get("suites")) + _int_sum(params.get("out_suites"))
        return n or None
    if jtype == "generate" and isinstance(params.get("episodes"), int) and params["episodes"] > 0 and params.get("set"):
        return params["episodes"]  # số demo cần lưu
    if jtype == "simtest" and params.get("task_id") == "shop2":
        n = params.get("episodes")
        if isinstance(n, int) and n > 0:
            return n
        if isinstance(params.get("kinds"), list) and params.get("cases"):
            return -len(params["kinds"])  # job bundle: N mỗi kind đọc từ log; số âm = số kind (xem `units`)
    return None


def measurable(jtype: str, params: dict[str, Any]) -> bool:
    return total_units(jtype, params) is not None


def _saved(text: bytes) -> int:
    done = prev = 0
    for m in SAVED_LINE.finditer(text):
        v = int(m.group(1))
        if v < prev:  # Isaac khởi động lại: bộ đếm mới
            done += prev
        prev = v
    return done + prev


def units(jtype: str, params: dict[str, Any], text: bytes) -> tuple[int, int] | None:
    """(đã xong, tổng) của job; None nếu loại job không đo được. Job shop2 bundle: tổng = số kind × N đọc từ log."""
    total = total_units(jtype, params)
    if total is None:
        return None
    if jtype == "simtest" and total < 0:
        lines = SHOP2_LINE.findall(text)
        if not lines:
            return 0, 0
        per_kind = int(lines[-1][1])
        return len(lines), -total * per_kind
    return units_done(jtype, text, params), total


def units_done(jtype: str, text: bytes, params: dict[str, Any] | None = None) -> int:
    """Đơn vị đã xong đọc từ log: bước huấn luyện lớn nhất của LeRobot, số dòng `[eval] episode` của sim kệ hàng, số demo đã
    lưu (sinh dữ liệu), số episode shop2 đã chạy."""
    if jtype == "train":
        last = 0
        for m in STEP_LINE.finditer(text):
            last = max(last, int(float(m.group(1)) * {b"": 1, b"K": 1000, b"M": 1_000_000}[m.group(2)]))
        return last
    if jtype == "shelflocal":
        return len(EPISODE_LINE.findall(text))
    if jtype == "generate":
        task = (params or {}).get("task_id")
        return _saved(text) if task in SHELF_TASKS or SAVED_LINE.search(text) else len(EXPERT_OK_LINE.findall(text))
    if jtype == "simtest":
        return len(SHOP2_LINE.findall(text))
    return 0


@dataclass(frozen=True)
class Projection:
    done: int
    total: int
    elapsed_h: float
    projected_h: float


def project(jtype: str, params: dict[str, Any], text: bytes, elapsed_h: float) -> Projection | None:
    """Tổng giờ dự kiến của job, hoặc None khi chưa đủ đoạn đo (hay loại job không đo được)."""
    u = units(jtype, params, text)
    if u is None:
        return None
    done, total = u
    if total <= 0 or done <= 0 or done < min(MIN_UNITS.get(jtype, 1), total):
        return None
    return Projection(done, total, elapsed_h, elapsed_h * total / done)


class QuotaWatcher:
    """Mỗi `interval_s` giây xem các job GPU đang chạy của tài khoản phổ thông trên máy lab; dừng job dự kiến vượt hạn mức."""

    def __init__(
        self,
        jobs: Any,
        *,
        limited: Callable[[str], bool],
        own_runners: Callable[[str], set[str]],
        quota_hours: float,
        month_start: Callable[[], str],
        clock: Callable[[], datetime] = datetime.now,
        interval_s: float = 30.0,
    ):
        self.jobs, self.limited, self.own_runners = jobs, limited, own_runners
        self.quota_hours, self.month_start, self.clock, self.interval_s = quota_hours, month_start, clock, interval_s
        self._stopped: set[int] = set()
        self._stop = threading.Event()

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.wait(self.interval_s):
                try:
                    self.tick()
                except Exception:  # một vòng lỗi (DB bận) không dừng luồng theo dõi
                    log.exception("quota watch")

        threading.Thread(target=loop, daemon=True, name="quota-watch").start()

    def stop(self) -> None:
        self._stop.set()

    def tick(self) -> list[int]:
        """Một vòng kiểm; trả id các job vừa bị dừng."""
        now = self.clock()
        with self.jobs.paths.session() as con:
            rows = con.execute("SELECT id, type, params, started FROM job WHERE gpu=1 AND status='running'").fetchall()
        stopped: list[int] = []
        for r in rows:
            jid = int(r["id"])
            if jid in self._stopped or not r["started"]:
                continue
            params = json.loads(r["params"] or "{}") or {}
            actor = str((params.get("_trace") or {}).get("actor") or "")
            if not actor or actor == "local" or not self.limited(actor):
                continue
            own = self.own_runners(actor)
            if self.jobs.self_hosted(params, own):
                continue
            try:
                elapsed_h = max(0.0, (now - datetime.fromisoformat(str(r["started"]))).total_seconds() / 3600)
            except ValueError:
                continue
            text = self._log(jid)
            p = project(str(r["type"]), params, text, elapsed_h)
            if p is None:
                continue
            used, _ = self.jobs.gpu_usage(actor, self.month_start(), own, now)  # đã gồm phần job này chạy tới giờ
            remaining_for_job = self.quota_hours - (used - elapsed_h)
            if p.projected_h <= remaining_for_job:
                continue
            msg = (f"[studio] dừng job: sau {p.done}/{p.total} ({p.elapsed_h * 60:.0f} phút) ước cả job ~{p.projected_h:.2f} "
                   f"GPU-giờ, tài khoản còn {max(0.0, remaining_for_job):.2f} GPU-giờ trên máy lab tháng này. "
                   "Chạy trên GPU runner của bạn để không giới hạn.\n")
            self.jobs._append(self._log_path(jid), msg.encode("utf-8"))
            self.jobs.cancel(jid)
            self._stopped.add(jid)
            stopped.append(jid)
        return stopped

    def _log_path(self, jid: int) -> Path:
        return Path(self.jobs.job_logs) / f"job_{jid}.log"

    def _log(self, jid: int) -> bytes:
        try:
            return self._log_path(jid).read_bytes()
        except OSError:
            return b""
