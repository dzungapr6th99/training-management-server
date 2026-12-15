"""Quy định của một gói eval (`grasp-eval/1`) và bộ kiểm. CHỈ dùng thư viện chuẩn: backend kiểm gói tải lên bằng file này,
và `apps/Training-Management-Server/scripts/eval_package.py` kiểm trước khi đóng gói bằng đúng file này.

Gói là một thư mục (tải lên dưới dạng zip):

    eval.json          schema, name, task, policy {profile, version}, environment, script, capture {from_start, post_fail_s},
                       criteria {main, secondary}
    results.jsonl      mỗi dòng một ca: case, seed, target, success, valid; ca lỗi có thêm phần phân tích lỗi và video
    captures/*.mp4     video của từng ca lỗi
    script/*           script đã chạy ra kết quả (để xem lại; server không bao giờ chạy nó)

Luật capture: mỗi ca hợp lệ mà không đạt phải có một video riêng, quay từ đầu ca (giây 0 của video = lúc ca bắt đầu, tốc độ
thật) đến ít nhất POST_FAIL_S giây sau lúc lỗi (`fail_t_s`). Luật phân tích: lớp lỗi `fc`, bước lỗi `fail_step`, nguyên nhân
`cause`, thời điểm `fail_t_s`.

Tiêu chí: `main` hỏng thì ca không đạt và dừng ngay; `secondary` hỏng thì ghi vào `secondary` của ca ([{fc, fail_step, cause,
t_s}]) và ca chạy tiếp, vẫn có thể đạt. Lỗi phụ cũng phải nằm trong video, đến POST_FAIL_S giây sau nó.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

SCHEMA = "grasp-eval/1"
POST_FAIL_S = 5.0
TOLERANCE_S = 0.2  # một vài khung hình làm tròn ở cuối video
LONG_S = 2.0  # dài hơn mức cần quá chừng này thì cảnh báo
ENVIRONMENTS = {"sim": "policy và sim trên cùng máy", "sim_jetson": "sim trên máy này, model trên Jetson"}
FAILURE_CLASSES = {
    "FC01": "gắp nhầm món", "FC02": "gắp trượt", "FC03": "không chạm tới món", "FC04": "va vào kệ / quầy",
    "FC05": "làm rơi món", "FC06": "làm xê dịch món khác", "FC07": "đặt xuống hỏng (đổ / rơi)",
    "FC08": "hết giờ / đứng yên",
}
STEPS = {"reach": "tiếp cận", "grasp": "gắp", "lift": "nhấc", "carry": "mang", "place": "đặt xuống",
         "release": "thả tay", "unknown": "chưa xác định"}
CRITERIA = {  # tiêu chí → (tên, các lớp lỗi làm hỏng nó)
    "item": ("Đúng món", ("FC01",)), "grasp": ("Gắp được ngay lần đầu", ("FC02",)), "hold": ("Không làm rơi", ("FC05",)),
    "neighbors": ("Không xê dịch món khác", ("FC06",)), "collision": ("Không va kệ / quầy", ("FC04",)),
    "place": ("Đặt đứng trên quầy", ("FC07",)), "finish": ("Giao xong trong thời gian", ("FC03", "FC08")),
}
BROWSER_CODECS = {"avc1", "avc3", "av01", "vp09"}  # trình duyệt phát được; mp4v (MPEG-4 phần 2) thì không
MAX_ERRORS = 50


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    doc: dict = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)
    criteria_ok: bool = False


def classes_of(doc: dict, role: str) -> set[str]:
    """Các lớp lỗi thuộc tiêu chí chính (`main`) hoặc phụ (`secondary`) của eval."""
    return {fc for c in doc["criteria"][role] for fc in CRITERIA[c][1]}


def failed(row: dict) -> bool:
    """Ca lỗi = hợp lệ mà không đạt. Ca không hợp lệ (mất kết nối, sim hỏng) không phải lỗi của policy."""
    return bool(row.get("valid")) and not row.get("success")


def has_failure(row: dict) -> bool:
    """Ca phải có video: không đạt, hoặc đạt nhưng có lỗi tiêu chí phụ."""
    return bool(row.get("valid")) and (not row.get("success") or bool(row.get("secondary")))


# ---------------------------------------------------------------------------------------------------------------- mp4
def _boxes(f, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        head = f.read(16)
        if len(head) < 8:
            return
        size, kind = struct.unpack(">I4s", head[:8])
        body = pos + 8
        if size == 1 and len(head) == 16:
            size, body = struct.unpack(">Q", head[8:])[0], pos + 16
        elif size == 0:
            size = end - pos
        if size < body - pos or pos + size > end:
            return
        yield kind.decode("latin-1"), body, pos + size
        pos += size


def _child(f, span, name):
    return next(((s, e) for k, s, e in _boxes(f, *span) if k == name), None)


def video_info(path: Path) -> tuple[float, str]:
    """(độ dài giây, codec) của rãnh video trong file mp4. ValueError khi không đọc được."""
    size = path.stat().st_size
    with path.open("rb") as f:
        moov = _child(f, (0, size), "moov")
        if moov is None:
            raise ValueError("không phải file mp4 hoàn chỉnh (thiếu moov)")
        for kind, s, e in _boxes(f, *moov):
            if kind != "trak" or (mdia := _child(f, (s, e), "mdia")) is None:
                continue
            hdlr, mdhd = _child(f, mdia, "hdlr"), _child(f, mdia, "mdhd")
            if hdlr is None or mdhd is None:
                continue
            f.seek(hdlr[0] + 8)
            if f.read(4) != b"vide":
                continue
            f.seek(mdhd[0])
            head = f.read(32)
            long = head[:1] == b"\x01"
            if len(head) < (32 if long else 20):
                raise ValueError("header video hỏng")
            scale, length = struct.unpack(">IQ" if long else ">II", head[20:32] if long else head[12:20])
            span = mdia
            for name in ("minf", "stbl", "stsd"):
                span = _child(f, span, name) if span else None
            if span is None or not scale or not length:
                raise ValueError("không đọc được độ dài video")
            f.seek(span[0] + 12)
            return length / scale, f.read(4).decode("latin-1")
    raise ValueError("file mp4 không có hình")


# ---------------------------------------------------------------------------------------------------------------- kiểm
def _bad_number(text: str):
    raise ValueError(f"giá trị {text} không hợp lệ")


def load_json(text: str):
    return json.loads(text, parse_constant=_bad_number)


def _text(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def inside(folder: Path, rel, top: str, suffixes: tuple[str, ...] | None = None) -> Path | None:
    """`rel` là đường dẫn tương đối, nằm ngay trong thư mục con `top` của gói."""
    if not _text(rel) or "\\" in rel or ":" in rel:
        return None
    p = PurePosixPath(rel)
    if p.is_absolute() or len(p.parts) != 2 or p.parts[0] != top or ".." in p.parts:
        return None
    if suffixes and p.suffix.lower() not in suffixes:
        return None
    return folder.joinpath(*p.parts)


def _check_doc(folder: Path, doc, rep: Report) -> None:
    if not isinstance(doc, dict):
        rep.errors.append("eval.json phải là một object")
        return
    rep.doc = doc
    if doc.get("schema") != SCHEMA:
        rep.errors.append(f"eval.json: schema phải là '{SCHEMA}'")
    for key in ("name", "task"):
        if not _text(doc.get(key)):
            rep.errors.append(f"eval.json: thiếu {key}")
    policy = doc.get("policy")
    if not isinstance(policy, dict) or not _text(policy.get("profile")) or not _text(policy.get("version")):
        rep.errors.append("eval.json: policy cần profile và version (model nào, bản nào)")
    if doc.get("environment") not in ENVIRONMENTS:
        rep.errors.append(f"eval.json: environment phải là {' hoặc '.join(ENVIRONMENTS)}")
    script = inside(folder, doc.get("script"), "script")
    if script is None or not script.is_file():
        rep.errors.append("eval.json: script phải trỏ tới file script đã chạy, nằm trong script/ của gói")
    cap = doc.get("capture")
    if not isinstance(cap, dict) or cap.get("from_start") is not True:
        rep.errors.append("eval.json: capture.from_start phải là true (video quay từ đầu ca)")
    elif not _number(cap.get("post_fail_s")) or cap["post_fail_s"] < POST_FAIL_S:
        rep.errors.append(f"eval.json: capture.post_fail_s phải ≥ {POST_FAIL_S:g}")
    crit = doc.get("criteria")
    roles = [crit.get(r) for r in ("main", "secondary")] if isinstance(crit, dict) else [None]
    if not all(isinstance(r, list) and all(isinstance(c, str) and c in CRITERIA for c in r) for r in roles):
        rep.errors.append(f"eval.json: criteria cần main và secondary, mỗi mục là danh sách lấy từ {', '.join(CRITERIA)}")
    elif not roles[0]:
        rep.errors.append("eval.json: criteria.main phải có ít nhất một tiêu chí chính")
    elif len(set(roles[0] + roles[1])) != len(roles[0] + roles[1]):
        rep.errors.append("eval.json: một tiêu chí chỉ được là chính hoặc phụ, và chỉ ghi một lần")
    else:
        rep.criteria_ok = True


def _check_analysis(item: dict, role: str, time_key: str, where: str, rep: Report) -> float | None:
    """Phân tích của một lỗi (lớp, bước, nguyên nhân, thời điểm); trả thời điểm lỗi nếu đọc được."""
    if not isinstance(item.get("fc"), str) or item["fc"] not in FAILURE_CLASSES:
        rep.errors.append(f"{where}: fc phải là một lớp lỗi {', '.join(FAILURE_CLASSES)}")
    elif rep.criteria_ok and item["fc"] not in classes_of(rep.doc, role):
        name = "chính" if role == "main" else "phụ"
        rep.errors.append(f"{where}: {item['fc']} không thuộc tiêu chí {name} nào khai trong eval.json")
    step = item.get("fail_step")
    if not isinstance(step, str) or step not in STEPS:
        rep.errors.append(f"{where}: fail_step phải là một bước {', '.join(STEPS)}")
    elif step == "unknown":
        rep.warnings.append(f"{where}: chưa xác định bước lỗi")
    if not _text(item.get("cause")):
        rep.errors.append(f"{where}: thiếu cause (nguyên nhân lỗi)")
    t = item.get(time_key)
    if not _number(t) or t < 0:
        rep.errors.append(f"{where}: {time_key} phải là số giây từ đầu ca đến lúc lỗi")
        return None
    return t


def _check_failures(folder: Path, row: dict, where: str, videos: dict[str, str], rep: Report) -> None:
    times = [_check_analysis(row, "main", "fail_t_s", where, rep)] if failed(row) else []
    times += [_check_analysis(e, "secondary", "t_s", f"{where}, lỗi phụ {n}", rep)
              for n, e in enumerate(row.get("secondary") or [], 1)]
    rel = row.get("video")
    path = inside(folder, rel, "captures", (".mp4",))
    if path is None or not path.is_file():
        rep.errors.append(f"{where}: ca có lỗi phải có video captures/<tên>.mp4 trong gói")
        return
    if rel.lower() in videos:
        rep.errors.append(f"{where}: dùng chung video với ca {videos[rel.lower()]}; mỗi ca một video")
        return
    videos[rel.lower()] = row["case"]
    try:
        length, codec = video_info(path)
    except (ValueError, OSError, struct.error) as exc:
        rep.errors.append(f"{where}: {rel}: {exc}")
        return
    row["video_s"] = round(length, 2)
    if codec not in BROWSER_CODECS:
        rep.errors.append(f"{where}: video mã hóa '{codec}', trình duyệt không phát được; dùng H.264")
    if None in times:
        return
    need = max(times) + POST_FAIL_S
    if length < need - TOLERANCE_S:
        rep.errors.append(f"{where}: video dài {length:.1f} s, cần ≥ {need:.1f} s "
                          f"(từ đầu ca đến {POST_FAIL_S:g} s sau lỗi ở giây {max(times):.1f})")
    elif failed(row) and length > need + LONG_S:
        rep.warnings.append(f"{where}: video dài hơn mức cần {length - need:.1f} s")


def _check_row(folder: Path, row, where: str, seen: set[str], videos: dict[str, str], rep: Report) -> bool:
    if not isinstance(row, dict) or not _text(row.get("case")):
        rep.errors.append(f"{where}: mỗi dòng là một object có case (id ca)")
        return False
    where = f"{where} ({row['case']})"
    if row["case"] in seen:
        rep.errors.append(f"{where}: trùng case")
        return False
    seen.add(row["case"])
    if type(row.get("success")) is not bool or type(row.get("valid")) is not bool:
        rep.errors.append(f"{where}: success và valid phải là true / false")
        return False
    if type(row.get("seed")) is not int:
        rep.errors.append(f"{where}: seed phải là số nguyên")
    if not _text(row.get("target")):
        rep.errors.append(f"{where}: thiếu target (món được yêu cầu)")
    for key in ("side", "suite", "task", "reason"):
        if row.get(key) is not None and not isinstance(row[key], str):
            rep.errors.append(f"{where}: {key} phải là chuỗi")
    if row["success"] and not row["valid"]:
        rep.errors.append(f"{where}: ca không hợp lệ không thể tính là đạt")
    if row["success"] and row.get("fc"):
        rep.errors.append(f"{where}: ca đạt mà lại có lớp lỗi {row['fc']}")
    if not row["valid"] and not _text(row.get("reason")):
        rep.errors.append(f"{where}: ca không hợp lệ phải ghi reason")
    extra = row.get("secondary")
    if extra is not None and not (isinstance(extra, list) and all(isinstance(e, dict) for e in extra)):
        rep.errors.append(f"{where}: secondary phải là danh sách lỗi phụ")
    elif has_failure(row):
        _check_failures(folder, row, where, videos, rep)
    return True


def check_folder(folder: Path) -> Report:
    """Kiểm cả gói; gom mọi lỗi (tối đa MAX_ERRORS) để sửa một lần. `rows` có thêm `video_s` đo từ file."""
    rep = Report()
    texts = {}
    for name in ("eval.json", "results.jsonl"):
        try:
            texts[name] = (folder / name).read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            rep.errors.append(f"thiếu {name} ở gốc gói")
        except UnicodeDecodeError:
            rep.errors.append(f"{name} phải là UTF-8")
    if "eval.json" in texts:
        try:
            _check_doc(folder, load_json(texts["eval.json"]), rep)
        except ValueError as exc:
            rep.errors.append(f"eval.json không phải JSON hợp lệ: {exc}")
    seen, videos = set(), {}
    for n, line in enumerate(texts.get("results.jsonl", "").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = load_json(line)
        except ValueError as exc:
            rep.errors.append(f"results.jsonl dòng {n}: JSON hỏng: {exc}")
            continue
        if _check_row(folder, row, f"dòng {n}", seen, videos, rep):
            rep.rows.append(row)
    if "results.jsonl" in texts and not rep.rows and not rep.errors:
        rep.errors.append("results.jsonl không có ca nào")
    extra = sorted(p.name for p in (folder / "captures").glob("*") if f"captures/{p.name}".lower() not in videos)
    if extra and not rep.errors:
        rep.warnings.append(f"{len(extra)} file trong captures/ không gắn với ca nào: {', '.join(extra[:5])}")
    if len(rep.errors) > MAX_ERRORS:
        rep.errors = rep.errors[:MAX_ERRORS] + [f"... và {len(rep.errors) - MAX_ERRORS} lỗi nữa"]
    return rep
