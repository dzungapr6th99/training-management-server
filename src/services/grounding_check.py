"""Kiểm tra tĩnh · `instruction_grounding`: model có đọc được câu lệnh không (món nào đang được gọi).

Bài kệ hàng gọi một món bằng câu lệnh ("pick the coffee can from the bin in row 2, column 2"), cùng một ảnh có thể gọi
món khác. Model không đọc được câu lệnh thì vẫn gắp, nhưng là gắp món nó quen, và lỗi hiện ra ở chỗ khác (hết giờ trong
ô, trượt món), nên các vòng đánh giá chỉ thấy triệu chứng. Mục này hỏi thẳng nguyên nhân, chỉ từ file nhỏ và vài tensor,
không chạy model:

1. `config.json` · `turbovla.text.sub_sentence_present`: TurboVLA mặc định tách câu lệnh thành cụm ở dấu "." (kiểu
   "cat . dog ."). Câu lệnh của lab không có dấu chấm, nên mỗi token chỉ nhìn chính nó: BERT (đóng băng) không ghép được
   "coffee can" với "row 2". Đo 08/12: đổi món trong câu lệnh chỉ làm hành động dự đoán đổi 0,003 rad, so với 0,1 rad
   chuyển động thật.
2. Trọng số cổng nối `fusion_layers.<i>.gamma_v` (ảnh nhận thông tin từ câu lệnh, kiểu layer scale): cổng gần 0 thì phần
   sinh hành động không nhận được gì từ câu lệnh. Đo trên các checkpoint của lab (13/12): mọi bản train theo cách cũ có
   cổng lớn nhất ≤ 0,002; bản dạy riêng việc nối câu lệnh với ảnh (grounded 020000) có cổng nhỏ nhất 0,035. Phép thử đọc
   ngược trên 140 cặp cảnh (cùng ảnh, gọi hai món) cho kết quả tương ứng: bản cũ đoán đúng món 52% (ngang đoán bừa), bản
   sau giai đoạn 1 đúng 98%; phép thử cặp 29–35/58 so với 57/58.

Chỉ áp dụng cho TurboVLA mà `config.json` ghi từ hai câu lệnh khác nhau trở lên (tác vụ một câu lệnh thì không cần đọc).
Model khác không có mục này, để không đổi kết luận kiểm tra tĩnh của chúng.
"""
from __future__ import annotations

from pathlib import Path

from src.models.review import Gate1Check

NAME = "instruction_grounding"
LABEL = "Đọc câu lệnh"
GATE_CLOSED = 0.01  # cổng lớn nhất dưới mức này: coi như đóng (bản cũ ≤ 0,002)
GATE_OPEN = 0.02  # cổng nhỏ nhất từ mức này: coi như mở (bản grounded ≥ 0,035)
FIX_SUB_SENTENCE = ("Huấn luyện lại với câu lệnh đọc nguyên câu (`turbovla.text.sub_sentence_present: false`, mặc định "
                    "của turbovla_policy.py từ 08/12)")
FIX_GROUNDING = ("Huấn luyện hai giai đoạn: (1) chỉ train các lớp nối câu lệnh với ảnh, cổng nối mở sẵn 0,1, kèm một đầu "
                 "đoán vị trí món yếu (không thấy câu lệnh) để việc nối buộc xảy ra trong các lớp nối, vài nghìn bước; "
                 "(2) train hành động từ checkpoint đó, giữ cố định đầu đoán vị trí")


def applies(config: dict | None) -> bool:
    if not isinstance(config, dict) or str(config.get("type", "")).lower() != "turbovla":
        return False
    tasks = config.get("tasks")
    return isinstance(tasks, list) and len({str(t) for t in tasks}) >= 2


def read_config(path: Path) -> dict | None:
    import json

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _num(x: float) -> str:
    """Hai chữ số có nghĩa, dấu phẩy thập phân: 0,0019 · 0,00018 · 0,035 (cổng của bản cũ nhỏ cỡ 1e-4, ba số lẻ thành 0,000)."""
    if x < 1e-4:
        return "< 0,0001"
    return f"{x:.2g}".replace(".", ",")


def check_grounding(config: dict, gates: dict[str, float] | None) -> Gate1Check:
    """Kết luận từ cấu hình và cổng nối (None = chưa đọc xong trọng số)."""
    text = (config.get("turbovla") or {}).get("text") or {}
    split = bool(text.get("sub_sentence_present"))
    gv = [v for k, v in (gates or {}).items() if k.endswith("gamma_v")]
    n_tasks = len({str(t) for t in config.get("tasks") or []})
    scope = (f"Đọc từ config.json và trọng số cổng nối, không chạy model; {n_tasks} câu lệnh khác nhau trong dữ liệu "
             "huấn luyện")
    found: list[str] = []
    fixes: list[str] = []
    if split:
        found.append("Câu lệnh bị cắt thành cụm theo dấu chấm mà câu lệnh không có dấu chấm: mỗi từ chỉ nhìn chính nó, "
                     "nên tên món không ghép được với vị trí")
        fixes.append(FIX_SUB_SENTENCE)
    if gv and max(gv) < GATE_CLOSED:
        found.append(f"Cổng nối ảnh ← câu lệnh gần như đóng (lớn nhất {_num(max(gv))} trên {len(gv)} lớp): phần sinh hành "
                     "động hầu như không nhận được món nào đang được gọi")
        fixes.append(FIX_GROUNDING)
    if found:
        return Gate1Check(name=NAME, label=LABEL, status="fail",
                          reason="Model không đọc được câu lệnh: " + "; ".join(found),
                          summary="Model không đọc được món nào đang được gọi", details=[*found, scope],
                          next_step="; rồi ".join(fixes) + ". Sau đó kiểm lại mục này trước khi chạy đánh giá")
    if not gv:
        return Gate1Check(name=NAME, label=LABEL, status="skip", reason="Đang đọc trọng số cổng nối",
                          summary="Đang đọc trọng số cổng nối", next_step="Mở lại sau ít phút")
    if min(gv) >= GATE_OPEN:
        summary = f"Câu lệnh đọc nguyên câu, cổng nối mở ở cả {len(gv)} lớp (nhỏ nhất {_num(min(gv))})"
        return Gate1Check(name=NAME, label=LABEL, status="pass", reason=summary, summary=summary, details=[],
                          matched=[summary, scope])
    return Gate1Check(name=NAME, label=LABEL, status="warn",
                      reason=f"Cổng nối mở yếu (nhỏ nhất {_num(min(gv))}, lớn nhất {_num(max(gv))}): chưa chắc model "
                             "đọc được câu lệnh",
                      summary="Chưa chắc model đọc được câu lệnh", details=[scope],
                      next_step="Chạy phép thử cặp (cùng ảnh, gọi hai món) trước khi tốn giờ đánh giá; nếu trượt: "
                                + FIX_GROUNDING)
