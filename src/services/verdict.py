"""Kết luận một lần kiểm: hàm thuần trên (quy trình kiểm tra, kiểm tra tĩnh, bản ghi từng seed của sim, kiểm tra trên thiết bị).

Không đọc file, không gọi job: cùng đầu vào thì ra cùng kết luận. Nhờ vậy
- màn kiểm gọi lại sau mỗi lượt sim để hiện tiến độ và biết khi nào dừng sớm;
- job sim dùng `sim_progress(...).decided == "fail"` để dừng Isaac;
- trang showcase phát lại bản ghi đã lưu (export), không cần GPU, mà kết luận vẫn là kết luận của app.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.models.check_flow import SimProgress, SimStage, StepVerdict, TestFlow, Verdict
from src.services.studio_indexer import wilson

Gate1Outcome = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class Gate2Evidence:
    """Kết quả kiểm tra trên thiết bị tới lúc gọi. `state`: running = đang chạy; unavailable = không có Jetson / chưa nối; done = xong."""

    state: Literal["running", "unavailable", "done"]
    n: int = 0
    k: int = 0
    p95_ms: float | None = None
    max_p95_ms: float | None = None  # ngưỡng của bundle (ADR-026); None = dùng ngưỡng của quy trình


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def sim_progress(stage: SimStage, records: list[dict]) -> SimProgress:
    """Đếm các seed của quy trình (seed_start .. seed_start + episodes - 1), mỗi seed một lần: seed chạy lại giữ bản ghi
    sau cùng, như `eval_harness.py`.

    `decided`: "fail" khi số lượt hỏng vượt `max_fails` (không thể đạt nữa), "pass" khi đã đủ `min_pass`.
    `stopped_early`: đã chắc "fail" trước khi chạy hết, và quy trình cho dừng sớm.
    """
    seeds = range(stage.seed_start, stage.seed_start + stage.episodes)
    seen: dict[int, bool] = {}
    for r in records:
        s = r.get("seed")
        if s in seeds:
            seen[s] = bool(r.get("success"))
    done = len(seen)
    passed = sum(seen.values())
    failed = done - passed
    decided = "fail" if failed > stage.max_fails else ("pass" if passed >= stage.min_pass else None)
    return SimProgress(
        episodes=stage.episodes, done=done, passed=passed, failed=failed,
        fails_left=max(stage.max_fails - failed, 0), decided=decided,
        stopped_early=decided == "fail" and done < stage.episodes and stage.early_stop,
    )


def judge(tf: TestFlow, gate1: Gate1Outcome | None, sim_records: list[dict] | None = None,
          sim_finished: bool = False, gate2: Gate2Evidence | None = None) -> Verdict:
    """Kết luận tới thời điểm gọi. `gate1=None`: kiểm tra tĩnh chưa xong. `sim_records=None`: sim chưa bắt đầu."""
    steps: list[StepVerdict] = []
    reasons: list[str] = []

    def out(status, headline, sim=None) -> Verdict:
        # bước chưa được nhắc tới là chưa chạy
        have = {s.key for s in steps}
        for key, label in (("gate1", "Kiểm tra tĩnh"), ("sim", "Test sim"), ("gate2", "Kiểm tra trên thiết bị")):
            if key not in have:
                steps.append(StepVerdict(key=key, label=label, status="not_run", summary="Chưa chạy"))
        steps.sort(key=lambda s: ["gate1", "sim", "gate2"].index(s.key))
        return Verdict(status=status, headline=headline, reasons=reasons, steps=steps, sim=sim,
                       test_flow_id=tf.id, test_flow_version=tf.version)

    # 1 · Kiểm tra tĩnh
    if gate1 is None:
        steps.append(StepVerdict(key="gate1", label="Kiểm tra tĩnh", status="running",
                                 summary="Đang so bản nén (ONNX) với bản gốc, khoảng 20 giây"))
        return out("running", "Đang chạy kiểm tra tĩnh")
    if gate1 == "fail":
        steps.append(StepVerdict(key="gate1", label="Kiểm tra tĩnh", status="fail", summary="Không đạt"))
        reasons.append("Kiểm tra tĩnh không đạt: lỗi cấu hình triển khai, xem từng kiểm tra để biết cách sửa")
        return out("not_ready", "Chưa nên thử trên robot")
    steps.append(StepVerdict(key="gate1", label="Kiểm tra tĩnh", status=gate1,
                             summary="Đạt" if gate1 == "pass" else "Đạt, có cảnh báo"))
    if gate1 == "warn":
        reasons.append("Kiểm tra tĩnh có cảnh báo: người duyệt nên đọc trước khi ký")

    # 2 · Test sim
    stage = tf.sim
    if sim_records is None:
        steps.append(StepVerdict(key="sim", label="Test sim", status="running", summary="Đang chờ máy chạy sim"))
        return out("running", "Đang chờ test sim")
    p = sim_progress(stage, sim_records)
    tally = f"{p.passed}/{p.done} đạt · cần ≥ {stage.min_pass}/{stage.episodes}"
    if p.decided == "fail":
        stop = f", dừng sớm sau {p.done}/{stage.episodes} lượt" if p.stopped_early else ""
        steps.append(StepVerdict(key="sim", label="Test sim", status="fail", summary=tally + stop))
        reasons.append(f"Sim: {p.failed} lượt hỏng, quá mức cho phép {stage.max_fails}: không thể đạt "
                       f"{stage.min_pass}/{stage.episodes}{stop}")
        return out("not_ready", "Chưa nên thử trên robot", p)
    if not sim_finished and p.done < stage.episodes:
        steps.append(StepVerdict(key="sim", label="Test sim", status="running",
                                 summary=f"{tally} · còn được hỏng {p.fails_left} lượt"))
        return out("running", f"Đang chạy sim: lượt {p.done + 1}/{stage.episodes}", p)
    if p.done < stage.episodes:  # sim dừng mà thiếu lượt, chưa chắc đạt
        steps.append(StepVerdict(key="sim", label="Test sim", status="warn",
                                 summary=f"{tally} · chỉ chạy được {p.done}/{stage.episodes} lượt"))
        reasons.append(f"Sim chỉ chạy được {p.done}/{stage.episodes} lượt: chạy lại để đủ bằng chứng")
        return out("needs_evidence", "Cần thêm bằng chứng", p)
    lo, hi = wilson(p.passed, p.done)
    steps.append(StepVerdict(key="sim", label="Test sim", status="pass",
                             summary=f"{p.passed}/{p.done} · Wilson 95% [{lo:.2f}; {hi:.2f}]"))

    if not tf.can_be_ready:
        reasons.append(f"Quy trình '{tf.name}' chỉ để thử nhanh: không ra 'sẵn sàng'. Chạy quy trình đầy đủ để có kết luận")
        steps.append(StepVerdict(key="gate2", label="Kiểm tra trên thiết bị", status="not_run", summary="Quy trình này không có bước này"))
        return out("needs_evidence", "Đạt bước thử nhanh, cần thêm bằng chứng", p)

    # 3 · Kiểm tra trên thiết bị
    g = tf.gate2
    if not g.required:
        steps.append(StepVerdict(key="gate2", label="Kiểm tra trên thiết bị", status="not_run", summary="Quy trình này không yêu cầu"))
        return out("ready", "Đủ bằng chứng để thử thật", p)
    if gate2 is None or gate2.state == "running":
        steps.append(StepVerdict(key="gate2", label="Kiểm tra trên thiết bị", status="running", summary="Đang chạy trên Jetson"))
        return out("running", "Đang chạy kiểm tra trên thiết bị (Jetson)", p)
    if gate2.state == "unavailable":
        steps.append(StepVerdict(key="gate2", label="Kiểm tra trên thiết bị", status="unavailable",
                                 summary="Chưa chạy được trên Jetson"))
        reasons.append("Chưa chạy được kiểm tra trên thiết bị: chưa kiểm bản sẽ triển khai trên phần cứng thật")
        return out("needs_evidence", "Cần thêm bằng chứng", p)
    rate = gate2.k / gate2.n if gate2.n else 0.0
    glo, ghi = wilson(gate2.k, gate2.n) if gate2.n else (0.0, 0.0)
    max_p95 = gate2.max_p95_ms if gate2.max_p95_ms is not None else g.max_p95_ms
    p95 = f"p95 {gate2.p95_ms:.0f} ms" if gate2.p95_ms is not None else "không ghi độ trễ"
    summary = f"{gate2.k}/{gate2.n} · Wilson 95% [{glo:.2f}; {ghi:.2f}] · {p95}"
    fails = []
    if gate2.n < g.episodes:
        fails.append(f"Kiểm tra trên thiết bị chỉ chạy {gate2.n}/{g.episodes} lượt")
    if rate < g.min_rate:
        fails.append(f"Kiểm tra trên thiết bị: {_pct(rate)} dưới ngưỡng {_pct(g.min_rate)}")
    if gate2.p95_ms is not None and gate2.p95_ms > max_p95:
        fails.append(f"Kiểm tra trên thiết bị: độ trễ p95 {gate2.p95_ms:.0f} ms vượt {max_p95:.0f} ms")
    if fails and gate2.n >= g.episodes:
        steps.append(StepVerdict(key="gate2", label="Kiểm tra trên thiết bị", status="fail", summary=summary))
        reasons.extend(fails)
        return out("not_ready", "Chưa nên thử trên robot", p)
    warns = list(fails)  # thiếu lượt: chưa đủ để nói hỏng hay đạt
    if glo < g.min_rate:
        warns.append(f"Kiểm tra trên thiết bị: cận dưới Wilson 95% {_pct(glo)} dưới ngưỡng {_pct(g.min_rate)}: cần thêm lượt để chắc")
    if gate2.p95_ms is None:
        warns.append(f"Kiểm tra trên thiết bị: lượt này không ghi độ trễ, chưa kiểm được p95 ≤ {max_p95:.0f} ms")
    if warns:
        steps.append(StepVerdict(key="gate2", label="Kiểm tra trên thiết bị", status="warn", summary=summary))
        reasons.extend(warns)
        return out("needs_evidence", "Cần thêm bằng chứng", p)
    steps.append(StepVerdict(key="gate2", label="Kiểm tra trên thiết bị", status="pass", summary=summary))
    reasons.append("Quyết định thử thật thuộc về người duyệt")
    return out("ready", "Đủ bằng chứng để thử thật", p)
