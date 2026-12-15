"""Chạy thử trước khi train để chặn job vượt ngân sách GPU-giờ (spec 002, constitution I: ≤ 24 GPU-giờ mỗi checkpoint).

Worker chạy đúng lệnh train của job (cùng model, dataset, `batch_size`) với ít bước, không lưu checkpoint, ra thư mục tạm
`logs/studio/preflight_<job>/` (không phải `outputs/<run>`). Bỏ vài bước khởi động đầu, lấy thời gian mỗi bước từ dòng
log của lerobot (`updt_s` + `data_s`, `--log_freq=1`), rồi ước lượng:

    giờ ≈ giây mỗi bước × steps × hệ số an toàn / 3600

Vượt ngân sách → job `failed` mã 4, không train thật. Đạt → train thật chạy lại từ bước 0 (không nối tiếp lần chạy thử).

Số mặc định (`PreflightConfig`) là đề xuất theo đo sơ bộ RTX 4050 18/11, chốt sau khi đo trên máy thật (spec US4).
Module chỉ có hàm thuần (đổi lệnh, đọc log, tính giờ, câu thông báo); chạy tiến trình ở `studio_jobs.py` (dùng chung
launcher, log và hủy của job). Thiết kế: `specs/002-gpu-budget-preflight/research.md`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

# Dòng log của lerobot: "step:12 smpl:96 ep:1 epch:0.01 loss:0.512 grdn:3.1 lr:1.0e-05 updt_s:0.231 data_s:0.004"
STEP_LINE = re.compile(rb"step:(\d+(?:\.\d+)?)([KM]?)\s.*?updt_s:([0-9.eE+-]+)\s+data_s:([0-9.eE+-]+)")

# Mã thoát ghi vào job (3 là "GPU bận" có sẵn của bản cũ).
OVER_BUDGET_EXIT = 4
PREFLIGHT_TIMEOUT_EXIT = 5


@dataclass(frozen=True)
class PreflightConfig:
    steps: int = 30  # số bước chạy thử
    skip: int = 10  # bỏ các bước khởi động đầu (CUDA, cache dataloader)
    safety: float = 1.3  # bù phần chạy thử không đo: lưu checkpoint, log, GPU chia sẻ, nhiệt độ
    budget_hours: float = 24.0  # constitution I / PRD NFR3
    timeout_s: float = 600.0  # chạy thử quá thời gian này thì dừng (không áp cho train thật)


@dataclass(frozen=True)
class PreflightEstimate:
    step_seconds: float
    hours: float
    method: str  # "log" (từ updt_s + data_s) hoặc "wall" (dự phòng: thời gian cả lần chạy thử / số bước, ước lượng dư)
    measured_steps: int

    def over(self, cfg: PreflightConfig) -> bool:
        """Chặn khi lớn hơn ngân sách; bằng ngân sách thì cho chạy."""
        return self.hours > cfg.budget_hours

    def as_result(self, cfg: PreflightConfig, wall_seconds: float) -> dict:
        """`result.preflight` của job (data-model §2)."""
        return {
            "estimate_hours": round(self.hours, 2),
            "budget_hours": cfg.budget_hours,
            "step_seconds": round(self.step_seconds, 4),
            "method": self.method,
            "measured_steps": self.measured_steps,
            "preflight_steps": cfg.steps,
            "safety": cfg.safety,
            "preflight_seconds": round(wall_seconds, 1),
        }


def needs_preflight(cfg: PreflightConfig | None, steps: int) -> bool:
    """Job không dài hơn lần chạy thử thì chạy thẳng: chạy thử còn lâu hơn chính job."""
    return cfg is not None and steps > cfg.steps


def preflight_command(cmd: list[str], cfg: PreflightConfig, out_dir: Path, job_name: str) -> list[str]:
    """Cùng lệnh train, đổi số bước, log mỗi bước, thư mục ra tạm, không lưu checkpoint.

    `--save_checkpoint=false`: chỉ cần đo thời gian; lưu checkpoint còn tạo symlink `checkpoints/last`, trên Windows chưa
    có quyền tạo symlink thì lerobot lỗi `WinError 1314`. `out_dir` không được tạo sẵn: lerobot từ chối `output_dir` đã có.
    """
    override = {
        "--steps": str(cfg.steps),
        "--log_freq": "1",
        "--save_freq": str(cfg.steps),
        "--save_checkpoint": "false",
        "--output_dir": str(out_dir),
        "--job_name": job_name,
    }
    out = []
    for a in cmd:
        key = a.split("=", 1)[0]
        out.append(f"{key}={override.pop(key)}" if a.startswith("--") and key in override else a)
    out.extend(f"{k}={v}" for k, v in override.items())
    return out


def _step_number(num: bytes, suffix: bytes) -> int:
    return int(float(num) * {b"": 1, b"K": 1000, b"M": 1_000_000}[suffix])


def step_seconds_from_log(log: bytes, skip: int) -> tuple[float, int] | None:
    """Trung bình `updt_s + data_s` của các bước sau `skip`; None khi không có dòng đo được."""
    times = [
        float(m.group(3)) + float(m.group(4))
        for m in STEP_LINE.finditer(log)
        if _step_number(m.group(1), m.group(2)) > skip
    ]
    if not times:
        return None
    return sum(times) / len(times), len(times)


def estimate(log: bytes, cfg: PreflightConfig, steps: int, wall_seconds: float) -> PreflightEstimate:
    measured = step_seconds_from_log(log, cfg.skip)
    if measured is not None:
        per_step, n = measured
        method = "log"
    else:  # log không có updt_s / data_s: dùng cả thời gian chạy thử (gồm khởi động) nên ước lượng dư, nghiêng về chặn
        per_step, n, method = wall_seconds / cfg.steps, cfg.steps, "wall"
    return PreflightEstimate(per_step, per_step * steps * cfg.safety / 3600, method, n)


def max_steps_within_budget(est: PreflightEstimate, cfg: PreflightConfig) -> int:
    """Số bước lớn nhất mà ước lượng vẫn không vượt ngân sách."""
    if est.step_seconds <= 0:
        return 0
    return math.floor(cfg.budget_hours * 3600 / (est.step_seconds * cfg.safety))


def over_budget_message(est: PreflightEstimate, cfg: PreflightConfig, steps: int, batch_size: int) -> str:
    return (
        f"Không chạy huấn luyện: ước lượng ~{est.hours:.1f} GPU-giờ, vượt ngân sách {cfg.budget_hours:g} giờ mỗi "
        f"checkpoint ({est.step_seconds:.3f} s/bước × {steps} bước × hệ số {cfg.safety:g}). Bước nên làm: giảm steps "
        f"xuống ≤ {max_steps_within_budget(est, cfg)} hoặc giảm batch_size (hiện {batch_size}) rồi gửi lại."
    )


def timeout_message(cfg: PreflightConfig) -> str:
    return (
        f"Chạy thử quá {cfg.timeout_s:g} s nên đã dừng; không chạy huấn luyện. Bước nên làm: kiểm log chạy thử (tải dữ "
        "liệu, GPU có bị tiến trình khác chiếm) rồi gửi lại."
    )


def error_message(code: int) -> str:
    return (
        f"Chạy thử lỗi (mã thoát {code}); không chạy huấn luyện. Bước nên làm: đọc log chạy thử trong log job (cấu hình "
        "model / dataset, môi trường train) rồi gửi lại."
    )


def summary_line(est: PreflightEstimate, cfg: PreflightConfig) -> str:
    """Dòng `[studio] preflight: ...` ghi vào log job (contracts/job-result.md)."""
    verdict = "vượt ngân sách" if est.over(cfg) else "đạt"
    return (
        f"[studio] preflight: ~{est.step_seconds:.4f} s/bước ({est.method}, {est.measured_steps} bước) → "
        f"~{est.hours:.2f} GPU-giờ / ngân sách {cfg.budget_hours:g} giờ: {verdict}"
    )
