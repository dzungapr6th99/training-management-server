"""Kiểm tra tĩnh · `deploy_build`: bản nén sẽ triển khai (ONNX) có ra cùng hành động với checkpoint gốc không (PRD FR4).

Việc so chạy ở job CPU `deploy_build` (`scripts/deploy_build_check.py`: xuất đúng như `export_bundle.py` rồi chạy ONNX
Runtime và PyTorch trên cùng mẫu, ngưỡng rtol / atol của bước xuất), khoảng 20 giây cho ACT. Kiểm tra tĩnh chạy ở mỗi lần mở
màn nên không xuất lại: nó đọc kết quả đã lưu ở `results/deploy_build/<model>.json` và chỉ tin kết quả khi file trọng
số của checkpoint chưa đổi (kích thước + thời điểm sửa).

Phạm vi, nói thẳng trên màn: so trên CPU fp32 với vài mẫu đầu vào tổng hợp. Nó bắt lỗi ở bước xuất (đồ thị sai, thiếu
chuẩn hóa, giá trị không hữu hạn); nó không đo Jetson chạy TensorRT / fp16 ra sao, việc đó là của kiểm tra trên thiết bị.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.models.review import Gate1Check, ModelMeta

NAME = "deploy_build"
LABEL = "Bản nén so với bản gốc"
SCHEMA = 1
SAFE = re.compile(r"[^A-Za-z0-9_.-]+")
UNSUPPORTED = {
    "item_code": "Model này có 4 số mã món trong state; backend Jetson chưa thêm mã món nên chưa có bản triển khai",
    "model_type": "Bước xuất bản triển khai chỉ hỗ trợ ACT và SmolVLA",
}
RERUN = "Chạy lại kiểm bản nén: một lần kiểm từ trang Kiểm checkpoint tự chạy nó (khoảng 20 giây, CPU)"


def result_path(data_root: Path, model_id: str) -> Path:
    return data_root / "results" / NAME / f"{SAFE.sub('_', model_id).strip('_')}.json"


def _skip(reason: str, next_step: str | None = RERUN) -> Gate1Check:
    return Gate1Check(name=NAME, label=LABEL, status="skip", reason=reason, next_step=next_step,
                      summary=reason)


def needs_run(check: Gate1Check) -> bool:
    """Chưa có kết quả dùng được (chưa chạy / checkpoint đã đổi): job `deploy_build` sẽ cho kết quả."""
    return check.name == NAME and check.status == "skip" and check.next_step == RERUN


def check_deploy_build(model: ModelMeta, data_root: Path | None) -> Gate1Check:
    if data_root is None:
        return _skip("Chưa cấu hình STUDIO_HOME nên không đọc được checkpoint", "Đặt STUDIO_HOME rồi khởi động lại")
    if not model.path:
        return _skip("Chỉ mục không ghi đường dẫn checkpoint của model", "Lập chỉ mục lại (POST /api/reindex)")
    weights = data_root / model.path / "model.safetensors"
    if not weights.is_file():
        return _skip(f"Không thấy {model.path}/model.safetensors trên máy này", "Kiểm ở máy có checkpoint")
    try:
        r = json.loads(result_path(data_root, model.id).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _skip("Chưa so bản nén với bản gốc cho checkpoint này")
    except (OSError, ValueError):
        return _skip("Kết quả so bản nén đọc không được")
    st = weights.stat()
    w = r.get("weights") or {}
    if r.get("schema") != SCHEMA or w.get("size") != st.st_size or w.get("mtime") != int(st.st_mtime):
        return _skip("Kết quả so bản nén là của bản checkpoint cũ (file trọng số đã đổi)")

    tol = f"ngưỡng rtol {r.get('rtol', 1e-3):g}, atol {r.get('atol', 1e-4):g}"
    samples = r.get("samples") or []
    lines = [f"Mẫu {s['seed']}: sai lệch lớn nhất {s['max_abs_error']:.2e}"
             + ("" if s.get("within_tolerance") else " · vượt ngưỡng") for s in samples]
    scope = ("So trên CPU fp32 với mẫu đầu vào tổng hợp; Jetson chạy TensorRT / fp16 ra sao là việc của kiểm tra trên thiết bị")
    status = r.get("status")
    if status == "pass":
        worst = max((s["max_abs_error"] for s in samples), default=0.0)
        summary = f"ONNX ra cùng hành động với PyTorch: sai lệch lớn nhất {worst:.1e} trên {len(samples)} mẫu"
        return Gate1Check(name=NAME, label=LABEL, status="pass", reason=f"{summary} ({tol})", summary=summary,
                          details=[], matched=[*lines, f"{r.get('runtime', 'onnxruntime')} · {tol}", scope])
    if status == "unsupported":
        why = UNSUPPORTED.get(str(r.get("unsupported")), str(r.get("reason") or "bước xuất chưa hỗ trợ model này"))
        return Gate1Check(name=NAME, label=LABEL, status="warn", reason=f"Chưa có bản triển khai để so: {why}",
                          summary="Chưa có bản triển khai để so", details=[why],
                          next_step="Kiểm được sau khi backend Jetson hỗ trợ loại model này; tới lúc đó chỉ dùng kết quả sim")
    reason = str(r.get("reason") or "bước xuất lỗi")
    return Gate1Check(name=NAME, label=LABEL, status="fail", reason=f"Bản nén không khớp bản gốc: {reason}",
                      summary="Bản nén không ra cùng hành động với bản gốc", details=[*lines, reason, tol],
                      next_step="Xem log job kiểm bản nén; sửa bước xuất (export_bundle.py) hoặc checkpoint rồi kiểm lại")
