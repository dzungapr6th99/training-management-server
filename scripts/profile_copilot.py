"""Đo thời gian một lượt copilot với LLM thật: mỗi lần gọi LLM (reason / finalize) và mỗi tool, theo từng câu hỏi.

Chạy: .venv/Scripts/python.exe scripts/profile_copilot.py   (dùng LLM_PROVIDER / MODEL_* trong .env)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from src.agents.nodes import act_node as act_mod  # noqa: E402
from src.agents.nodes import finalize_node, reason_node  # noqa: E402
from src.main import app  # noqa: E402

EVENTS: list[tuple[str, float]] = []


class _Timed:
    def __init__(self, inner, label):
        self._inner, self._label = inner, label

    def with_structured_output(self, *a, **k):
        return _Timed(self._inner.with_structured_output(*a, **k), self._label)

    async def ainvoke(self, *a, **k):
        t = time.perf_counter()
        try:
            return await self._inner.ainvoke(*a, **k)
        finally:
            EVENTS.append((f"LLM {self._label}", time.perf_counter() - t))


for mod, label in ((reason_node, "reason"), (finalize_node, "finalize")):
    orig = mod.get_llm
    mod.get_llm = (lambda o, lb: (lambda task="generate": _Timed(o(task), lb)))(orig, label)

_orig_tool = getattr(act_mod, "_run_tool", None)

PAGE_DS = "[Ngữ cảnh trang]\nTrang đang mở: /datasets (Bộ dữ liệu)\n\n"
QUESTIONS = [
    ("chào", "Chào bạn"),
    ("dataset bị chặn", PAGE_DS + "Tin nhắn mới của User: Dataset nào đang bị chặn, vì sao và sửa thế nào?"),
    ("job lỗi", "[Ngữ cảnh trang]\nTrang đang mở: /jobs/6 (Chi tiết job)\nĐối tượng đang xem: job_id=6\n\n"
                "Tin nhắn mới của User: Vì sao job này lỗi và nên làm gì tiếp?"),
    ("checkpoint", "[Ngữ cảnh Pipeline Modal]\nmodel_id: run-0702/ckpt-22\nstage: 2\n\n"
                   "Tin nhắn mới của User: Vì sao checkpoint này chưa đạt?"),
    # luồng chính trên số minh hoạ (chạy specs/008-shelfpicking-local-data/demo/make_illustrative.py trước)
    ("shelf-local rớt", "[Ngữ cảnh Form Copilot]\nTác vụ: shelfpicking_local_data (Lấy hàng từ kệ, telemetry lỗi) · bước "
                        "Noise Check (Dev)\nCheckpoint: minhhoa_v1/020000 · bộ kịch bản v900 / dev · ngưỡng 0.8\n\n"
                        "Tin nhắn mới của User: Vì sao checkpoint này chưa đạt? Lỗi chính ở suite nào?"),
]


def main() -> None:
    """Tham số: tên câu hỏi cần đo (bỏ trống = mọi câu), lặp lại được, vd. `profile_copilot.py "shelf-local rớt" x3`."""
    args = sys.argv[1:]
    repeat = next((int(a[1:]) for a in args if a.startswith("x") and a[1:].isdigit()), 1)
    names = [a for a in args if not (a.startswith("x") and a[1:].isdigit())]
    chosen = [q for q in QUESTIONS if not names or q[0] in names] * repeat
    with TestClient(app) as client:
        for name, msg in chosen:
            EVENTS.clear()
            raw = msg.split("Tin nhắn mới của User:")[-1].strip()
            t = time.perf_counter()
            r = client.post("/api/v1/chat", json={"message": msg, "raw_input": raw, "copilot_mode": "other"}).json()
            total = time.perf_counter() - t
            llm = sum(d for k, d in EVENTS if k.startswith("LLM"))
            print(f"\n== {name}: tổng {total:.1f}s, LLM {llm:.1f}s, {sum(1 for k, _ in EVENTS if k.startswith('LLM'))} lần gọi")
            for k, d in EVENTS:
                print(f"   {k:<14} {d:5.1f}s")
            print("   tools:", r.get("analysis", "")[:200])
            print("   trả lời:", (r.get("response") or "")[:160].replace("\n", " "))


if __name__ == "__main__":
    main()
