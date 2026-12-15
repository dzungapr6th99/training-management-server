"""Đọc kết quả cổng 2 từ `<STUDIO_DATA_ROOT>/results/gate2/` và đánh giá theo ngưỡng của PRD.

Mỗi lượt chạy có hai file cùng tên gốc:
- `<run>.json`: mô tả (`schema` = gate2-run-v1): `model_id`, `episodes` (tên file episode), `device`, `ros_distro`,
  `sim_host`, `operator`, `ran_at`, `bundle_version`, `infer_ms` ({median, p95, …} hoặc null nếu lượt đó không đo),
  `react_ms` (cùng dạng, từ lúc nhận quan sát tới khi chunk lệnh sẵn sàng; chỉ có từ robot-agent gộp PR #83), `notes`,
  và (ADR-026, tùy chọn) `control_hz`, `chunk_size`, `exec_steps` chép từ manifest của bundle đã chạy.
- `<run>.episodes.jsonl`: mỗi dòng một episode do script sim ghi (`seed`, `success`, `cube_to_hand_m`, …).

Ngưỡng (PRD): success ≥ 80% trên vật đã thấy đo ở cổng 2 (Evaluation Rubric); độ trễ p95 trên Jetson trong ngưỡng của
bundle (NFR7, ADR-026: 80% × (H − k) / control_hz, H = k thì 100 ms, thiếu thông số thì 200 ms như cũ), lấy `react_ms` khi có (thời gian robot thật sự phải chờ), không thì `infer_ms` (bản ghi cũ: riêng lần chạy model). Không đạt một trong hai → `fail` (FR11: không lên robot). Đạt nhưng chưa chắc (lượt không đo độ trễ, hoặc
cận dưới Wilson 95% dưới ngưỡng) → `warn`, kèm lý do.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from src.models.gate2 import Gate2Run
from src.models.latency import LEGACY_MS, latency_budget
from src.models.training import StudioUnavailableError
from src.services.studio_db import StudioPaths
from src.services.studio_indexer import wilson

SCHEMA = "gate2-run-v1"
MIN_SUCCESS = 0.80  # PRD, Evaluation Rubric: success ≥ 80% trên vật đã thấy, đo ở cổng 2
MAX_P95_MS = LEGACY_MS  # ngưỡng chung cũ của NFR7; nay chỉ dùng khi bản ghi thiếu thông số bundle (ADR-026)


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def verdict(rate: float, lo: float, p95: float | None, kind: str = "suy luận",
            max_p95_ms: float = MAX_P95_MS, basis: str | None = None) -> tuple[str, list[str]]:
    """("pass" | "warn" | "fail", lý do). Hàm thuần để test và để màn pipeline dùng chung một luật.
    `kind`: độ trễ nào đem so ngưỡng ("phản hồi" = react_ms, "suy luận" = infer_ms), chỉ để câu lý do nói đúng.
    `max_p95_ms`: ngưỡng của bundle (`latency_budget`), `basis`: câu giải thích ngưỡng đó, ghi kèm lý do."""
    fails, warns = [], []
    if rate < MIN_SUCCESS:
        fails.append(f"success {_pct(rate)} dưới ngưỡng {_pct(MIN_SUCCESS)}")
    elif lo < MIN_SUCCESS:
        warns.append(f"cận dưới Wilson 95% {_pct(lo)} dưới ngưỡng {_pct(MIN_SUCCESS)}: cần thêm lần thử để chắc")
    if p95 is None:
        warns.append(f"lượt này không ghi độ trễ suy luận trên Jetson: chưa kiểm được p95 ≤ {max_p95_ms:.0f} ms")
    elif p95 > max_p95_ms:
        fails.append(f"độ trễ {kind} p95 {p95:.0f} ms vượt {max_p95_ms:.0f} ms" + (f" ({basis})" if basis else ""))
    if fails:
        return "fail", fails + warns
    return ("warn", warns) if warns else ("pass", [])


class Gate2Results:
    """Hiện thực `Gate2Reader`. Thư mục chưa có hoặc chưa cấu hình data root → không có lượt nào (không lỗi)."""

    def __init__(self, paths: StudioPaths):
        self.paths = paths
        # Lượt đã đọc, theo (kích thước, thời điểm sửa) của file meta và file episode. Màn Workflow và `/api/reviews` hỏi
        # cho từng checkpoint, mỗi lần đọc lại mọi lượt; file episode của một lượt Jetson thật cỡ 7 MB (13/12: 1,4 s
        # chỉ để parse JSON cho 16 checkpoint). File đổi thì đọc lại.
        self._cache: dict[Path, tuple[tuple, Gate2Run | None]] = {}

    @staticmethod
    def _stamp(meta_path: Path) -> tuple | None:
        try:
            st = meta_path.stat()
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ep = meta_path.parent / str(meta.get("episodes")) if isinstance(meta, dict) else None
            est = ep.stat() if ep is not None and ep.is_file() else None
        except (OSError, ValueError):
            return None
        return (st.st_size, st.st_mtime_ns, est.st_size if est else None, est.st_mtime_ns if est else None)

    def _dir(self) -> Path | None:
        try:
            d = self.paths.results / "gate2"
        except StudioUnavailableError:
            return None
        return d if d.is_dir() else None

    def _load(self, meta_path: Path) -> Gate2Run | None:
        stamp = self._stamp(meta_path)
        hit = self._cache.get(meta_path)
        if stamp is not None and hit is not None and hit[0] == stamp:
            return hit[1]
        run = self._read(meta_path)
        if stamp is not None:
            self._cache[meta_path] = (stamp, run)
        return run

    def _read(self, meta_path: Path) -> Gate2Run | None:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict) or meta.get("schema") != SCHEMA or not meta.get("model_id"):
                return None
            ep_path = (meta_path.parent / str(meta["episodes"])).resolve()
            if not ep_path.is_relative_to(meta_path.parent.resolve()):  # file episode phải nằm cùng thư mục
                return None
            episodes = [json.loads(line) for line in ep_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        episodes = [e for e in episodes if isinstance(e, dict) and "success" in e]
        if not episodes:
            return None
        n, k = len(episodes), sum(1 for e in episodes if e["success"] is True)
        lo, hi = wilson(k, n)
        seeds = [e["seed"] for e in episodes if isinstance(e.get("seed"), int)]
        dists = [e["cube_to_hand_m"] for e in episodes if isinstance(e.get("cube_to_hand_m"), int | float)]
        lat = meta.get("infer_ms") if isinstance(meta.get("infer_ms"), dict) else {}
        p95 = lat.get("p95") if isinstance(lat.get("p95"), int | float) else None
        react = meta.get("react_ms") if isinstance(meta.get("react_ms"), dict) else {}
        react_p95 = react.get("p95") if isinstance(react.get("p95"), int | float) else None
        rate = k / n
        budget = latency_budget(meta.get("control_hz"), meta.get("chunk_size"), meta.get("exec_steps"))
        if react_p95 is not None:
            status, reasons = verdict(rate, lo, react_p95, "phản hồi", budget.max_p95_ms, budget.note)
        else:
            status, reasons = verdict(rate, lo, p95, max_p95_ms=budget.max_p95_ms, basis=budget.note)
        return Gate2Run(
            run_id=meta_path.stem,
            model_id=str(meta["model_id"]),
            bundle_version=meta.get("bundle_version"),
            device=str(meta.get("device") or "Jetson (chưa ghi loại)"),
            ros_distro=meta.get("ros_distro"),
            sim_host=meta.get("sim_host"),
            operator=meta.get("operator"),
            ran_at=meta.get("ran_at"),
            n=n,
            k=k,
            rate=round(rate, 4),
            lo=round(lo, 4),
            hi=round(hi, 4),
            seed_first=min(seeds) if seeds else None,
            seed_last=max(seeds) if seeds else None,
            failed_seeds=sorted(e["seed"] for e in episodes if e["success"] is not True and isinstance(e.get("seed"), int)),
            hand_dist_median_m=round(statistics.median(dists), 4) if dists else None,
            infer_ms_median=lat.get("median") if isinstance(lat.get("median"), int | float) else None,
            infer_ms_p95=p95,
            react_ms_p95=react_p95,
            latency_budget_ms=budget.max_p95_ms,
            latency_kind=budget.basis,
            latency_basis=budget.note,
            verdict=status,
            reasons=reasons,
            notes=meta.get("notes"),
        )

    def list_runs(self, model_id: str | None = None) -> list[Gate2Run]:
        """Mới nhất trước (theo `ran_at`)."""
        d = self._dir()
        if d is None:
            return []
        runs = [r for p in sorted(d.glob("*.json")) if (r := self._load(p)) is not None]
        if model_id is not None:
            runs = [r for r in runs if r.model_id == model_id]
        return sorted(runs, key=lambda r: r.ran_at or "", reverse=True)
