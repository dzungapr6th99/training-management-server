"""Tool của tác vụ shelfpicking_local_data (spec 008) cho LLM agent: đọc kết quả đánh giá để đề xuất khoảng lọc DR,
chạy lại đánh giá và train có bộ lọc theo yêu cầu người dùng.

`shelf_local_eval_summary` chỉ đọc (mọi con số agent nói ra lấy từ đây, PRD). `rerun_shelf_local_eval` và
`train_shelf_local` chạy job GPU nên nằm trong RISKY_TOOL_NAMES: graph dừng ở human_review, người dùng duyệt mới chạy.
Agent không duyệt checkpoint và không gửi gì tới robot thật (NFR1, FR7). Dịch vụ được tiêm từ `src/main.py` khi
composition root; không có (vd. trong test) thì tool báo rõ thay vì đoán.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from src.models.shelf_local import (
    FilterPreviewRequest,
    ImproveRangesRequest,
    ShelfLocalExtendRequest,
    ShelfLocalScreeningRequest,
    ShelfLocalService,
    ShelfLocalTrainJobRequest,
    TrainFilter,
)
from src.services.shelf_local import NOMINAL, SCOPE_GROUP, SUITE_NAMES

GROUPS = ("visual", "spatial", "physical")  # bộ lọc không có nhóm kích thước (sim chưa áp dụng)
# Nghĩa của mã để agent giải thích bằng lời (tên suite như `apps/ai-frontend/src/lib/shelfSuites.ts`, lớp lỗi như
# `src/models/flow.py`), không chỉ đọc lại mã.
FC_LABELS = {
    "FC01": "gắp nhầm món (Wrong Item)",
    "FC02": "hụt kẹp: đóng kẹp ở kệ nhưng không giữ được món cần lấy (Missed Grasp)",
    "FC03": "không kéo ra được: đã giữ món trong ô nhưng không đưa ra khỏi kệ (Extraction Failure)",
    "FC04": "va chạm kệ (Shelf Collision)",
    "FC05": "rơi món (Dropped Item)",
    "FC06": "làm xô / lật món khác (Collateral Disturbance)",
    "FC07": "đặt hỏng: thả trên thùng nhưng món không nằm yên trong thùng (Placement Failure)",
    "FC08": "hết giờ (Timeout)",
}
_svc: ShelfLocalService | None = None


def set_shelf_local_tools(svc: ShelfLocalService | None) -> None:
    """Tiêm dịch vụ shelf-local từ composition root (`src/main.py`) hoặc test fixture."""
    global _svc
    _svc = svc


def _require() -> ShelfLocalService:
    if _svc is None:
        raise RuntimeError("tác vụ shelfpicking_local_data chưa bật trên máy chủ này (dịch vụ shelf-local chưa được tiêm)")
    return _svc


def _version(svc: ShelfLocalService, version: str | None, model_id: str | None = None, *, real_only: bool = False) -> str:
    """Kịch bản dev: theo `version` nếu có; không thì bộ mới nhất mà checkpoint đã có lượt chạy (kể cả bộ số minh hoạ,
    vì checkpoint chấm trên bộ cũ hoặc bộ minh hoạ không có kết quả ở bộ mới nhất); chưa chạy lần nào thì bộ dev thật
    mới nhất (để screening).

    `real_only` (tool chạy job GPU): bỏ qua bộ số minh hoạ khi tự chọn; `version` nêu rõ là bộ minh hoạ thì báo lỗi, vì
    screening / extend của service không tự từ chối bộ đó."""
    benches = svc.list_benchmarks()
    illustrative = {b.version for b in benches if getattr(b, "illustrative", False)}
    if version:
        # Model hay truyền tên split ("dev") hay chữ "latest" vào `version`: tên không có trong danh sách bộ thì coi như bỏ
        # trống, thay vì đọc một bộ không tồn tại rồi báo "chưa có lượt screening" (benchmark 05/12, hero-07).
        if version in {b.version for b in benches}:
            if real_only and version in illustrative:
                raise ValueError(f"bộ {version} là số minh hoạ: không chạy đánh giá trên bộ này")
            return version
    if model_id and hasattr(svc, "list_runs"):
        runs = [r for r in svc.list_runs(None, "dev", model_id)  # mới nhất trước
                if not (real_only and r.version in illustrative)]
        if runs:
            return runs[0].version
    dev = [b.version for b in benches if b.split == "dev" and b.version not in illustrative]
    if not dev:
        raise LookupError("chưa có kịch bản dev của tác vụ shelfpicking_local_data")
    return dev[-1]


def _ranges(raw: Any) -> dict[str, list[float]] | None:
    """Khoảng 4 nhóm từ tool_args của LLM: {"visual": [lo, hi], ...}; nhóm thiếu lấy 30–70 (khoảng mặc định: validation
    ngoài khoảng 15–25 / 75–85 với vùng đệm 5)."""
    if not raw:
        return None
    if isinstance(raw, str):
        raw = json.loads(raw)
    out = {g: [30.0, 70.0] for g in GROUPS}
    for g, v in dict(raw).items():
        if g in out and isinstance(v, (list, tuple)) and len(v) == 2:
            out[g] = [float(v[0]), float(v[1])]
    return out


def _brief(s: dict[str, Any]) -> str:
    """"E04 món bị che khuất 4/20": suite kèm tên và k/n để agent nêu đúng, không phải tự ghép."""
    return f"{s['suite']} {s['name'] or ''} {s['k']}/{s['n']}".replace("  ", " ")


def _why(trials: list[Any], picked: set[str], suggested: dict[str, list[float]],
         train: dict[str, list[float]] | None) -> dict[str, Any]:
    """Căn cứ của khoảng đề xuất, theo nhóm: các kịch bản lỗi được chọn nằm ở suite nào, giá trị của chúng trải từ đâu
    tới đâu (khác cảnh chuẩn 50), khoảng lúc train và khoảng đề xuất. Nhóm mà kịch bản lỗi không đổi thì giữ quanh cảnh
    chuẩn (40–60) để dồn dữ liệu vào nhóm gây lỗi."""
    chosen = [t for t in trials if t.scenario in picked]
    by_suite: dict[str, int] = {}
    values: dict[str, list[float]] = {g: [] for g in GROUPS}
    for t in chosen:
        by_suite[t.suite] = by_suite.get(t.suite, 0) + 1
        for key, v in (t.scope or {}).items():
            g = SCOPE_GROUP.get(key)
            if g in values and isinstance(v, (int, float)) and float(v) != NOMINAL:
                values[g].append(float(v))
    groups = {}
    for g in GROUPS:
        vs = values[g]
        groups[g] = {"failed_values": [min(vs), max(vs)] if vs else None, "train": (train or {}).get(g),
                     "suggested": suggested.get(g),
                     "note": "kịch bản lỗi trải trong khoảng này" if vs else
                             "kịch bản lỗi không đổi nhóm này: giữ quanh cảnh chuẩn để dồn dữ liệu vào nhóm gây lỗi"}
    return {"failed_by_suite": by_suite, "groups": groups}


@tool
def shelf_local_eval_summary(model_id: str, version: str | None = None, focus_fc: str | None = None,
                             threshold: float | None = 0.8) -> str:
    """Đọc kết quả Noise Check (Dev) của một checkpoint tác vụ "Lấy hàng từ kệ, telemetry lỗi" (read-only).

    Trả về: từng suite (tên, k/n, kết luận strong/weak/needs_more, lớp lỗi chính kèm nghĩa, trượt trong hay ngoài khoảng
    huấn luyện), khoảng huấn luyện (bộ lọc DR lúc train), số lần mắc từng lớp lỗi FC01–FC08 kèm nghĩa (`fc_labels`),
    chỉ số nghiệp vụ, dataset của checkpoint, và khoảng lọc DR đề xuất (`suggested_ranges`) tính từ các kịch bản thất bại
    của lớp lỗi `focus_fc`. Không đặt `focus_fc` thì tự nhắm lớp lỗi chính của các suite Không đạt (`focus_auto`).
    `illustrative=true` nghĩa là số minh hoạ, không phải model thật. Dùng trước khi giải thích vì sao checkpoint chưa đạt,
    đề xuất đổi khoảng lọc hoặc chạy lại.

    Args:
        model_id: Mã checkpoint, ví dụ `full_v1r/008000`.
        version: Kịch bản dev (`v2`...); bỏ trống = bản mới nhất.
        focus_fc: Chỉ tính khoảng đề xuất từ kịch bản mắc lớp lỗi này (`FC01`–`FC08`); bỏ trống = lớp lỗi chính của các
            suite Không đạt (không có suite Không đạt thì mọi kịch bản lỗi); `ALL` = mọi kịch bản lỗi.
        threshold: Ngưỡng success (tỉ lệ), mặc định 0.8.
    """
    svc = _require()
    ver = _version(svc, version, model_id)
    threshold = threshold or 0.8
    focus_fc = (focus_fc or "").strip().upper()
    res = svc.results(ver, "dev", model_id, threshold)
    suites = []
    for s in res.suites:
        if not s.n:
            continue
        row = {"suite": s.suite, "name": SUITE_NAMES.get(s.suite), "k": s.k, "n": s.n, "state": s.state,
               "top_fc": s.top_fc, "suggested_extra": s.suggested_extra}
        if s.state in ("weak", "needs_more") and getattr(s, "weak_in", None):
            row["weak_in"] = s.weak_in  # id = trượt trong khoảng huấn luyện, ood = ngoài khoảng, both = cả hai
        suites.append(row)
    out: dict[str, Any] = {"model_id": model_id, "version": ver, "threshold": threshold,
                           "train_ranges": res.key.get("train_ranges"), "suites": suites,
                           "metrics": res.metrics.model_dump() if res.metrics else None}
    # Chỉ ghi nhóm có suite: danh sách rỗng ("needs_more": []) bị model chép thành câu thừa "cần thêm trial: []".
    # Số suite Đạt thì luôn ghi: hỏi "suite nào đạt" mà không có khoá này, model đoán từ k/n (benchmark 05/12 gọi E07
    # 14/20 `needs_more` là đạt).
    out["state_labels"] = {"strong": "Đạt", "weak": "Không đạt", "needs_more": "Cảnh báo: đạt theo tỉ lệ đo nhưng khoảng Wilson còn chạm ngưỡng, chạy thêm để chắc"}
    out["strong_count"] = sum(1 for s in suites if s["state"] == "strong")
    for key, states in (("strong", ("strong",)), ("weak", ("weak",)), ("needs_more", ("needs_more", "incomplete"))):
        briefs = [_brief(s) for s in suites if s["state"] in states]
        if briefs:
            out[key] = briefs
    if getattr(res, "illustrative", False):
        out["illustrative"] = True  # số minh hoạ (không phải model thật): agent phải nói rõ khi nêu số
    if not suites:
        out["note"] = "checkpoint chưa có lượt screening trên bộ này"
        return json.dumps(out, ensure_ascii=False)
    fails = svc.failures(ver, model_id)
    focus_auto = False
    if focus_fc == "ALL":
        focus_fc = ""
    elif not focus_fc:
        # Khoảng lọc tính từ MỌI kịch bản lỗi là giao của nhiều vùng khó khác nhau, không nhắm lỗi nào: mặc định nhắm lớp
        # lỗi hay gặp nhất trong các suite Không đạt.
        tops = [s["top_fc"] for s in suites if s["state"] == "weak" and s["top_fc"]]
        if tops:
            focus_fc, focus_auto = max(sorted(set(tops)), key=tops.count), True
    picked = [t.scenario for t in fails.trials if not focus_fc or focus_fc in (t.fc or [])]
    out.update({"failed": fails.failed, "total": fails.total, "fc_counts": fails.fc_counts,
                "fc_labels": {k: FC_LABELS[k] for k in fails.fc_counts if k in FC_LABELS}})
    if picked:
        sug = svc.improve_ranges(ImproveRangesRequest(version=ver, model_id=model_id, scenario_ids=picked[:500]))
        out.update({"suggested_ranges": sug.ranges, "suggested_from": len(picked), "focus_fc": focus_fc or None,
                    "focus_auto": focus_auto, "dataset_id": sug.dataset_id,
                    "suggested_why": _why(fails.trials, set(picked), sug.ranges, res.key.get("train_ranges"))})
        if not sug.dataset_id:
            out["dataset_note"] = ("Chưa biết dataset của checkpoint này: muốn train lại thì nói rõ điều đó và nhờ user "
                                   "chọn / nêu dataset shelf_local_* thật; không tự đặt tên dataset.")
    return json.dumps(out, ensure_ascii=False)


@tool
def rerun_shelf_local_eval(model_id: str, suites: list[str] | None = None, trials_per_suite: int | None = 5,
                           version: str | None = None, threshold: float | None = 0.8) -> str:
    """[RISKY — cần human approval] Chạy lại đánh giá Noise Check (Dev) cho checkpoint tác vụ telemetry lỗi (job GPU).

    Checkpoint đã có screening → chạy thêm (gộp Σk/Σn với kết quả cũ) cho các suite chọn; chưa có → screening.
    Bỏ trống `suites` = các suite đang "chưa kết luận" (nếu có), không thì mọi suite.

    Args:
        model_id: Mã checkpoint, ví dụ `full_v1r/008000`.
        suites: Danh sách suite (`E01`, `E02`, `E04`, `E07`, `E08`, `E09`, `C1`, `C2`).
        trials_per_suite: Số trial mỗi suite (mặc định 5; screening đầy đủ là 20).
        version: Kịch bản dev; bỏ trống = bản mới nhất.
        threshold: Ngưỡng success (tỉ lệ), mặc định 0.8.
    """
    svc = _require()
    ver = _version(svc, version, model_id, real_only=True)  # job GPU: không chạy trên bộ số minh hoạ
    n = max(1, min(int(trials_per_suite or 5), 100))
    threshold = threshold or 0.8
    res = svc.results(ver, "dev", model_id, threshold)
    done = [s for s in res.suites if s.n]
    if not done:
        out = svc.submit_screening(ShelfLocalScreeningRequest(version=ver, model_id=model_id, threshold=threshold,
                                                              trials_per_suite=n, suites=list(suites or [])))
        kind = "screening"
    else:
        pick = list(suites or []) or [s.suite for s in done if s.state in ("needs_more", "incomplete")] \
            or [s.suite for s in done]
        out = svc.submit_extend(ShelfLocalExtendRequest(version=ver, model_id=model_id, threshold=threshold,
                                                        suites={s: n for s in pick}))
        kind = "extend"
    return json.dumps({"job_id": out.id, "kind": kind, "version": ver, "model_id": model_id, "result": out.result},
                      ensure_ascii=False)


@tool
def train_shelf_local(dataset_id: str, run_name: str, model_type: str | None = "smolvla", steps: int | None = 8000,
                      batch_size: int | None = 8, init_model_id: str | None = None, ranges: dict | None = None,
                      demos: int | None = None, seed: int | None = 0, lr: float | None = None,
                      save_freq: int | None = 2000) -> str:
    """[RISKY — cần human approval] Train (hoặc train tiếp từ checkpoint) trên dataset đã sinh, có lọc episode theo
    khoảng domain randomization (job GPU). Không sinh dữ liệu mới.

    Args:
        dataset_id: Dataset đã sinh có giá trị DR từng episode (ví dụ `shelf_local_full_v1`).
        run_name: Tên lượt train (3–60 ký tự chữ/số/`_`/`-`).
        model_type: `"smolvla"` (mặc định; ACT không dùng câu lệnh nên không hợp task này) hoặc `"turbovla"`.
        steps: Số bước (mặc định 8000).
        batch_size: Batch (mặc định 8).
        init_model_id: Checkpoint cha để train tiếp, hoặc None.
        ranges: Khoảng lọc {"visual": [lo, hi], "spatial": [...], "physical": [...]} trong 15–85;
            None = train cả dataset.
        demos: Số episode lấy ngẫu nhiên trong các episode khớp; None = lấy hết.
        seed: Seed lấy mẫu.
        lr: Learning rate; None = mặc định của model.
        save_freq: Lưu checkpoint mỗi N bước (mặc định 2000).
    """
    svc = _require()
    rng = _ranges(ranges)
    if "*" in dataset_id or not dataset_id.startswith("shelf_local_"):
        raise ValueError(f"dataset_id '{dataset_id}' không hợp lệ: cần tên dataset thật shelf_local_* (lấy từ shelf_local_eval_summary)")
    req = ShelfLocalTrainJobRequest(dataset_id=dataset_id, model_type=model_type or "smolvla", steps=steps or 8000,
                                    batch_size=batch_size or 8, run_name=run_name, init_model_id=init_model_id or None,
                                    lr=lr, save_freq=save_freq,
                                    filter=TrainFilter(ranges=rng, demos=demos, seed=seed or 0) if rng else None)
    jid = svc.submit_train_job(req)
    return json.dumps({"job_id": jid, "run_name": run_name, "dataset_id": dataset_id, "model_type": model_type,
                       "init_model_id": init_model_id, "ranges": rng}, ensure_ascii=False)


def precheck_train_shelf_local(args: dict[str, Any]) -> str | None:
    """Kiểm tham số TRƯỚC khi đưa thẻ phê duyệt cho người dùng (chỉ đọc): dataset phải là tên thật, và lọc được theo
    khoảng đã đề xuất. Trả câu lỗi (graph ghi `TOOL_ERROR` để agent hỏi lại) hoặc None nếu hợp lệ / không kiểm được."""
    ds = str(args.get("dataset_id") or "").strip()
    if not ds or "*" in ds or not ds.startswith("shelf_local_"):
        return (f"dataset_id '{ds}' không hợp lệ: cần tên dataset shelf_local_* thật (từ shelf_local_eval_summary, user "
                "hoặc ngữ cảnh). Chưa biết thì hỏi user chọn dataset, không tự đặt tên.")
    rng = _ranges(args.get("ranges"))
    if _svc is None or not rng:
        return None
    try:
        prev = _svc.filter_preview(FilterPreviewRequest(dataset_id=ds, ranges=rng, demos=args.get("demos")))
    except Exception:  # noqa: BLE001 — không kiểm được thì để bước chạy thật báo lỗi
        return None
    if not prev.has_dr:
        return (f"dataset '{ds}' không có trên máy chủ hoặc không lưu giá trị DR từng episode nên không lọc được. Hỏi user "
                "chọn dataset shelf_local_* có sẵn, không tự đặt tên.")
    if prev.available == 0:
        return f"dataset '{ds}' không còn episode nào trong khoảng lọc đã chọn: nới khoảng hoặc chọn dataset khác."
    return None


def precheck_rerun_shelf_local_eval(args: dict[str, Any]) -> str | None:
    """Kiểm TRƯỚC thẻ phê duyệt (chỉ đọc): `version` nêu rõ là bộ số minh hoạ thì không xin duyệt một job sẽ bị từ chối."""
    if _svc is None or not args.get("version"):
        return None
    try:
        _version(_svc, args.get("version"), args.get("model_id"), real_only=True)
    except ValueError as exc:
        return str(exc)
    except Exception:  # noqa: BLE001 — không kiểm được thì để bước chạy thật báo lỗi
        return None
    return None
