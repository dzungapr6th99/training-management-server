"""Đánh giá shelf picking trên kịch bản cố định (benchmark): kết luận từng suite, tóm tắt một lượt, nhãn ID / OOD.

Hàm thuần trên (manifest, bản ghi từng kịch bản, ngưỡng): không chạy sim, không gọi job. Kết luận từng suite theo đề xuất của
Đạt (30/11), năm trạng thái, Wilson 95%:
- unsupported: sim chưa dựng được suite (không tính là Không đạt);
- incomplete: chưa đủ số kịch bản dự kiến (lỗi sim, job dừng giữa chừng): thiếu dữ liệu không thành Đạt / Không đạt;
- pass: cận dưới ≥ ngưỡng; fail: cận trên < ngưỡng; inconclusive: khoảng chứa ngưỡng.

Số đo mỗi kịch bản (góp ý của Lâm) lấy nguyên từ bản ghi của sim (`score()` trong shelf_pick_sim.py).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from src.services.studio_indexer import wilson

FAULT_SUITES = ("F01", "F02", "F03", "F04")
BASELINE_SUITES = ("B01", "B02")
ALL_SUITES = ("E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "C1", "C2", "C3", *FAULT_SUITES, *BASELINE_SUITES)
PERTURBED_SUITES = ("E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "C1", "C2", "C3", *FAULT_SUITES, *BASELINE_SUITES)
FAILURE_TYPES = (
    "grasp_missed",
    "dropped",
    "wrong_item",
    "neighbor_dragged",
    "timeout",
    "unreachable",
    "release_failed",
    "other",
)
# Khóa giá trị trong kịch bản -> nhóm của phạm vi huấn luyện (vị trí / độ chật tách thành hai tham số của sim).
SCOPE_GROUP = {"visual": "visual", "physical": "physical", "spatial_jitter": "spatial", "spatial_behind": "spatial"}
NOMINAL = 50.0


def suite_state(k: int, n: int, planned: int, threshold: float, supported: bool = True) -> dict[str, Any]:
    """Kết luận một suite. `threshold` theo tỉ lệ (0–1)."""
    lo, hi = wilson(k, n)
    out = {"k": k, "n": n, "planned": planned, "rate": (k / n) if n else None, "lo": lo, "hi": hi}
    if not supported:
        return {**out, "state": "unsupported"}
    if n < planned or not n:
        return {**out, "state": "incomplete"}
    if lo >= threshold:
        return {**out, "state": "pass"}
    if hi < threshold:
        return {**out, "state": "fail"}
    return {**out, "state": "inconclusive"}


def scenario_label(scenario: dict[str, Any], ranges: dict[str, list[float]] | None) -> str:
    """ID khi mọi giá trị được đổi của kịch bản nằm trong khoảng train của model, OOD khi có giá trị ngoài. Kịch bản của
    split test luôn là "test" (vùng khóa). Không biết khoảng train của model: "unknown"."""
    if scenario.get("split") == "test":
        return "test"
    if not ranges:
        return "unknown"
    for key, group in SCOPE_GROUP.items():
        v = (scenario.get("scope") or {}).get(key)
        if v is None or v == NOMINAL:
            continue
        lo, hi = ranges.get(group, (NOMINAL, NOMINAL))
        if not lo <= v <= hi:
            return "ood"
    return "id"


def eval_success(r: dict[str, Any]) -> bool:
    """Một định nghĩa thành công cho đánh giá (spec 009 FR-S04): bản ghi có `fc_version` dùng `success` của luật chấm;
    bản ghi cũ không có thì dùng `first_attempt_success` như trước. Luật lưu demo của sim không đổi (FR-S05)."""
    if r.get("fc_version"):
        return bool(r.get("success"))
    return bool(r.get("first_attempt_success"))


def _measures(rows: list[dict[str, Any]]) -> dict[str, Any]:
    times = [r["time_to_place_s"] for r in rows if eval_success(r) and r.get("time_to_place_s")]
    return {
        "handoffs": sum(1 for r in rows if r.get("handoff")),
        "wrong_item": sum(1 for r in rows if r.get("wrong_item")),
        "dropped": sum(1 for r in rows if r.get("dropped")),
        "dragged": sum(1 for r in rows if r.get("dragged")),
        "time_to_place_median_s": round(median(times), 2) if times else None,
        # Failure classes (shelf_pick_sim.py, failure_classes). Not exclusive: one episode can count in several.
        # Records written before these fields existed give None, not 0, so old runs do not read as "no failures".
        "missed_grasp": _count(rows, "missed_grasp"),  # FC02
        "extraction_failure": _count(rows, "extraction_failure"),  # FC03
        "tilted": _count(rows, "tilted"),  # FC06, tilt part (the position part is `dragged`)
        "placement_failure": _count(rows, "placement_failure"),  # FC07
    }


def _count(rows: list[dict[str, Any]], key: str) -> int | None:
    """Episodes where `key` is set (true or a non-empty list); None when no record carries the field."""
    if not any(key in r for r in rows):
        return None
    return sum(1 for r in rows if r.get(key))


def summarize(manifest: dict[str, Any], records: list[dict[str, Any]], threshold: float,
              ranges: dict[str, list[float]] | None = None,
              gpu_cost_per_hour: float | None = None) -> dict[str, Any]:
    """Tóm tắt một lượt trên một split của manifest: mỗi suite (kết luận, số đo, ID / OOD), và suite chưa hỗ trợ.

    Kịch bản dự kiến = kịch bản khả thi (expert không từ chối) của split; kịch bản chạy lại giữ bản ghi sau cùng."""
    split = manifest.get("split")
    planned: dict[str, list[dict[str, Any]]] = {}
    for sc in manifest.get("scenarios", []):
        if sc.get("split") == split and sc.get("feasible"):
            planned.setdefault(sc["suite"], []).append(sc)
    by_id: dict[Any, dict[str, Any]] = {}
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        if r.get("scenario"):
            by_id[r["scenario"]] = r
            if r.get("suite"):
                by_id[(r["suite"], r["scenario"])] = r
        if r.get("suite"):
            by_suite.setdefault(r["suite"], []).append(r)
    suites = []
    for suite in ALL_SUITES:
        if suite in FAULT_SUITES:
            f_rows = by_suite.get(suite, [])
            if not f_rows or "E01" not in planned:
                suites.append({"suite": suite, **suite_state(0, 0, 0, threshold, supported=False)})
                continue
            scs = planned["E01"]
            rows = [
                by_id[(suite, f"{suite}:{sc['id']}")] if (suite, f"{suite}:{sc['id']}") in by_id else by_id[(suite, sc["id"])]
                for sc in scs
                if (suite, f"{suite}:{sc['id']}") in by_id or (suite, sc["id"]) in by_id
            ]
            k = sum(1 for r in rows if eval_success(r))
            suites.append({"suite": suite, **suite_state(k, len(rows), len(scs), threshold), **_measures(rows), "by_label": {}})
            continue
        if suite in manifest.get("unsupported", []) or suite not in planned:
            suites.append({"suite": suite, **suite_state(0, 0, 0, threshold, supported=False)})
            continue
        scs = planned[suite]
        rows = [by_id[sc["id"]] for sc in scs if sc["id"] in by_id]
        k = sum(1 for r in rows if eval_success(r))
        labels: dict[str, list[int]] = {}
        for sc in scs:
            r = by_id.get(sc["id"])
            if r is None:
                continue
            lab = scenario_label(sc, ranges)
            kn = labels.setdefault(lab, [0, 0])
            kn[0] += int(bool(eval_success(r)))
            kn[1] += 1
        suites.append({"suite": suite, **suite_state(k, len(rows), len(scs), threshold), **_measures(rows),
                       "by_label": {lab: {"k": kn[0], "n": kn[1]} for lab, kn in labels.items()}})
    supported = [s for s in suites if s["state"] != "unsupported"]
    nominal = next((s for s in suites if s["suite"] == "E01"), None)
    pert_k = sum(s["k"] for s in supported if s["suite"] in PERTURBED_SUITES)
    pert_n = sum(s["n"] for s in supported if s["suite"] in PERTURBED_SUITES)
    perturbed_rate = round(pert_k / pert_n, 4) if pert_n else None
    nominal_rate = nominal["rate"] if nominal else None
    robustness_delta = (
        round(nominal_rate - perturbed_rate, 4)
        if nominal_rate is not None and perturbed_rate is not None
        else None
    )
    all_rows = list(by_id.values()) if by_id else records
    total_k = sum(s["k"] for s in supported)
    total_n = sum(s["n"] for s in supported)
    overall_lo, overall_hi = wilson(total_k, total_n)
    infers = [float(r["infer_ms_mean"]) for r in all_rows if r.get("infer_ms_mean") is not None]
    p95s = [float(r["infer_ms_p95"]) for r in all_rows if r.get("infer_ms_p95") is not None]
    vrams = [float(r["vram_peak_gib"]) for r in all_rows if r.get("vram_peak_gib") is not None]
    walls = [float(r["wall_s"]) for r in all_rows if r.get("wall_s") is not None]
    gpu_s = round(sum(walls) / total_k, 2) if walls and total_k > 0 else None
    cost_usd = round(gpu_s * (gpu_cost_per_hour / 3600.0), 4) if gpu_s is not None and gpu_cost_per_hour else None
    return {
        "split": split,
        "threshold": threshold,
        "suites": suites,
        "passed": sum(1 for s in supported if s["state"] == "pass"),
        "supported": len(supported),
        "nominal_rate": nominal_rate,
        "perturbed_rate": perturbed_rate,
        "robustness_delta": robustness_delta,
        "overall_rate": (total_k / total_n) if total_n else None,
        "overall_lo": overall_lo,
        "overall_hi": overall_hi,
        "infer_ms_mean": round(mean(infers), 1) if infers else None,
        "infer_ms_p95": round(max(p95s), 1) if p95s else None,
        "vram_peak_gib": round(max(vrams), 3) if vrams else None,
        "gpu_s_per_success": gpu_s,
        "cost_per_success_usd": cost_usd,
        "outcome": outcome(suites),
    }


def run_config_hash(benchmark: str, split: str, model_id: str | None, manifest_bytes: bytes | None = None) -> str:
    """Mã cấu hình ngắn (12 ký tự hex) giúp tái lập lượt chạy."""
    h = hashlib.sha256()
    h.update(f"{benchmark}:{split}:{model_id or 'expert'}".encode())
    if manifest_bytes:
        h.update(hashlib.sha256(manifest_bytes).digest())
    return h.hexdigest()[:12]


def outcome(suites: list[dict[str, Any]]) -> str:
    """Kết luận chung (trang Kết quả): fail nếu có suite Không đạt; inconclusive nếu còn suite Chưa kết luận / thiếu
    trial; pass_partial nếu mọi suite hỗ trợ đạt mà còn suite chưa hỗ trợ; pass nếu đạt hết."""
    states = [s["state"] for s in suites]
    if "fail" in states:
        return "fail"
    if "inconclusive" in states or "incomplete" in states:
        return "inconclusive"
    if "unsupported" in states:
        return "pass_partial"
    return "pass"


# ------------------------------------------------------------------------------------------------ file trên đĩa
def benchmark_dir(root: Path, version: str) -> Path:
    return root / "benchmarks" / "franka_shelf_pick" / version


def results_dir(root: Path, version: str, split: str) -> Path:
    return root / "results" / "shelf" / version / split


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # dòng đang ghi dở
    return out


def list_benchmarks(root: Path) -> list[dict[str, Any]]:
    base = root / "benchmarks" / "franka_shelf_pick"
    out = []
    for d in sorted(p for p in base.glob("*") if p.is_dir()) if base.is_dir() else []:
        entry: dict[str, Any] = {"version": d.name, "retired": (d / "retired.json").is_file(), "splits": {}}
        for split in ("dev", "test"):
            f = d / f"{split}.json"
            if not f.is_file():
                continue
            try:
                m = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                continue
            counts: dict[str, int] = {}
            for sc in m.get("scenarios", []):
                if sc.get("feasible"):
                    counts[sc["suite"]] = counts.get(sc["suite"], 0) + 1
            entry["splits"][split] = {"scenarios": len(m.get("scenarios", [])), "feasible_by_suite": counts,
                                      "unsupported": m.get("unsupported", []), "map": m.get("map")}
        out.append(entry)
    return out


# ----------------------------------------------------------------------- So sánh (Pareto) & Cải thiện (Dataroom)
def _pareto_flags(rows: list[dict[str, Any]], cost_key: str) -> set[str]:
    """Các model_id không bị model khác trội hơn (cận dưới Wilson cao hơn và chi phí thấp hơn)."""
    candidates = [r for r in rows if not r.get("is_baseline") and r.get("overall_lo") is not None and r.get(cost_key) is not None]
    front: set[str] = set()
    for a in candidates:
        dominated = any(
            b["label"] != a["label"]
            and b["overall_lo"] >= a["overall_lo"]
            and b[cost_key] <= a[cost_key]
            and (b["overall_lo"] > a["overall_lo"] or b[cost_key] < a[cost_key])
            for b in candidates
        )
        if not dominated:
            front.add(a["label"])
    return front


def compare_runs(rows: list[dict[str, Any]], priority: str = "success") -> dict[str, Any]:
    """So sánh nhiều lượt dev trên cùng benchmark: biên Pareto và đề xuất minh bạch theo ưu tiên.

    Expert (`is_baseline=True`) làm mốc tham chiếu, không nằm trên biên Pareto và không được đề xuất. Lượt có kết luận
    Không đạt (`outcome == "fail"`) vẫn hiện trên biểu đồ nhưng không được đề xuất: không còn ứng viên thì không đề xuất.
    """
    pareto_speed = _pareto_flags(rows, "infer_ms_mean")
    pareto_vram = _pareto_flags(rows, "vram_peak_gib")
    enriched = []
    for r in rows:
        enriched.append({
            **r,
            "pareto_speed": r["label"] in pareto_speed,
            "pareto_vram": r["label"] in pareto_vram,
        })
    candidates = [r for r in enriched if not r.get("is_baseline") and r.get("outcome") != "fail"]
    recommended: str | None = None
    rule = ""
    if not candidates and any(not r.get("is_baseline") for r in enriched):
        rule = "Chưa đề xuất: mọi checkpoint trên bộ thử này đều Không đạt Noise Check."
    if candidates:
        if priority == "speed":
            pool = [r for r in candidates if r.get("infer_ms_mean") is not None] or candidates
            best = max(pool, key=lambda r: (r["pareto_speed"], -(r.get("infer_ms_mean") or 1e9), r.get("overall_lo") or 0.0))
            recommended = best["label"]
            rule = "Ưu tiên tốc độ: chọn ứng viên trên biên Pareto có ms/lần suy luận thấp nhất."
        elif priority == "memory":
            pool = [r for r in candidates if r.get("vram_peak_gib") is not None] or candidates
            best = max(pool, key=lambda r: (r["pareto_vram"], -(r.get("vram_peak_gib") or 1e9), r.get("overall_lo") or 0.0))
            recommended = best["label"]
            rule = "Ưu tiên bộ nhớ: chọn ứng viên trên biên Pareto có VRAM đỉnh thấp nhất."
        elif priority == "cost":
            pool = [r for r in candidates if r.get("gpu_s_per_success") is not None] or candidates
            best = min(pool, key=lambda r: (r.get("gpu_s_per_success") or 1e9, -(r.get("overall_lo") or 0.0)))
            recommended = best["label"]
            rule = "Ưu tiên chi phí: chọn ứng viên có GPU-giây mỗi lượt thành công thấp nhất."
        else:
            best = max(candidates, key=lambda r: (r.get("passed", 0), r.get("overall_lo") or 0.0, -(r.get("robustness_delta") or 1.0)))
            recommended = best["label"]
            rule = "Ưu tiên độ tin cậy: chọn ứng viên đạt nhiều suite nhất, phá hòa bằng cận dưới Wilson 95%."
    return {"rows": enriched, "priority": priority, "recommended": recommended, "rule": rule}


def _classify_failure(rec: dict[str, Any]) -> str:
    if eval_success(rec):
        return "other"
    if rec.get("wrong_item"):
        return "wrong_item"
    if rec.get("dropped"):
        return "dropped"
    if rec.get("dragged"):
        return "neighbor_dragged"
    reason = (rec.get("reason") or "").lower()
    if "timed out" in reason or "timeout" in reason:
        return "timeout"
    if "unreachable" in reason or rec.get("stage") == "refused":
        return "unreachable"
    if "missed" in reason or "seal" in reason:
        return "grasp_missed"
    if "lost" in reason:
        return "dropped"
    if "release" in reason or "tote" in reason:
        return "release_failed"
    return "other"


def _segment_trace(trace_steps: list[dict[str, Any]] | None, rec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tách sự kiện và pha từ kênh trạng thái (khe kẹp, lệnh kẹp, đầu kẹp, vật đang kẹp)."""
    if not trace_steps:
        return [], []
    events: list[dict[str, Any]] = []
    closed_at: int | None = None
    held_at: int | None = None
    withdraw_at: int | None = None
    lost_at: int | None = None
    prev_held = None
    for s in trace_steps:
        t = int(s.get("t", 0))
        cmd = float(s.get("tool_cmd", 0.0))
        held = s.get("held")
        tip_x = float(s.get("tip_x", 0.0))
        if closed_at is None and cmd < 0.02:
            closed_at = t
            events.append({"t": t, "kind": "gripper_close", "detail": "Đóng kẹp"})
        if held is not None and held_at is None:
            held_at = t
            events.append({"t": t, "kind": "grasp_acquired", "detail": f"Kẹp được {held}"})
        if held_at is not None and withdraw_at is None and tip_x < 0.35:
            withdraw_at = t
            events.append({"t": t, "kind": "withdraw_start", "detail": "Rút tay ra khỏi ô kệ"})
        if prev_held is not None and held is None and lost_at is None:
            lost_at = t
            events.append({"t": t, "kind": "dropped", "detail": f"Rơi {prev_held}"})
        prev_held = held
    t0 = int(trace_steps[0].get("t", 0))
    t_end = int(trace_steps[-1].get("t", t0))
    phases: list[dict[str, Any]] = []
    if closed_at is not None:
        phases.append({"name": "approach", "start_t": t0, "end_t": closed_at})
        phases.append({"name": "grasp", "start_t": closed_at, "end_t": withdraw_at or t_end})
    else:
        phases.append({"name": "approach", "start_t": t0, "end_t": t_end})
    if withdraw_at is not None:
        phases.append({"name": "withdraw", "start_t": withdraw_at, "end_t": t_end})
    if rec.get("stage") == "placed":
        events.append({"t": t_end, "kind": "release", "detail": "Thả vào khay đích"})
    return events, phases


def _rule_explanation(failure_type: str, rec: dict[str, Any]) -> str:
    reason = rec.get("reason")
    if failure_type == "wrong_item":
        return f"Gắp nhầm vật ({', '.join(rec.get('wrong_item') or [])}) thay vì {rec.get('target') or 'vật đích'}."
    if failure_type == "dropped":
        return f"Làm rơi vật ({', '.join(rec.get('dropped') or [])}) khi rút hoặc mang ra khay."
    if failure_type == "neighbor_dragged":
        return f"Kéo lệch vật bên cạnh ({', '.join(rec.get('dragged') or [])}, lệch tối đa {rec.get('max_neighbor_shift_cm') or '?'} cm)."
    if failure_type == "timeout":
        return "Hết thời gian trong ô kệ trước khi đưa vật ra khay."
    if failure_type == "unreachable":
        return f"Không tới được điểm đặt hoặc đường mang ({reason or rec.get('stage') or 'refused'})."
    if failure_type == "grasp_missed":
        return f"Đóng kẹp hụt vật đích ({reason or 'không giữ được vật'})."
    if failure_type == "release_failed":
        return f"Lỗi ở pha thả vật ({reason or rec.get('stage') or ''})."
    return reason or f"Thất bại ở pha {rec.get('stage') or 'chưa rõ'}."


def annotate_record(rec: dict[str, Any], scenario: dict[str, Any] | None = None,
                    trace_steps: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Gắn nhãn một rollout thất bại bằng luật xác định (chạy offline không cần LLM)."""
    ftype = _classify_failure(rec)
    events, phases = _segment_trace(trace_steps, rec)
    return {
        "scenario": rec.get("scenario") or "",
        "suite": rec.get("suite") or (scenario or {}).get("suite") or "",
        "target": rec.get("target") or (scenario or {}).get("target"),
        "stage": rec.get("stage") or "",
        "failure_type": ftype,
        "explanation": _rule_explanation(ftype, rec),
        "mode": "rule",
        "scope": rec.get("scope") or (scenario or {}).get("scope") or {},
        "events": events,
        "phases": phases,
        "has_trace": bool(trace_steps),
    }


def summarize_failures(annotations: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for a in annotations:
        ft = a["failure_type"]
        counts[ft] = counts.get(ft, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _clamp_train_range(lo: float, hi: float) -> tuple[float, float]:
    """Kẹp khoảng [lo, hi] vào đúng vùng train hợp lệ (tránh Final Test [0,10)/(90,100], rộng >=10, chừa >=10 OOD)."""
    from src.services.shelf_scope import MIN_OOD, MIN_TRAIN_WIDTH, TEST_HI, TEST_LO

    lo = max(TEST_LO, min(TEST_HI, lo))
    hi = max(lo, min(TEST_HI, hi))
    if hi - lo < MIN_TRAIN_WIDTH:
        mid = (lo + hi) / 2.0
        lo = max(TEST_LO, mid - MIN_TRAIN_WIDTH / 2.0)
        hi = min(TEST_HI, lo + MIN_TRAIN_WIDTH)
        lo = max(TEST_LO, hi - MIN_TRAIN_WIDTH)
    max_width = (TEST_HI - TEST_LO) - MIN_OOD - 0.2
    if hi - lo > max_width:
        mid = (lo + hi) / 2.0
        lo = max(TEST_LO, mid - max_width / 2.0)
        hi = min(TEST_HI, lo + max_width)
        lo = max(TEST_LO, hi - max_width)
    return (round(lo, 1), round(hi, 1))


def curate_ranges(manifest: dict[str, Any], scenario_ids: list[str], pad: float = 10.0) -> dict[str, tuple[float, float]]:
    """Từ các kịch bản lỗi đã tuyển chọn, tính khoảng train [lo, hi] hợp lệ trên trục 10–90 cho 4 nhóm."""
    by_id = {sc["id"]: sc for sc in manifest.get("scenarios", []) if sc.get("id")}
    buckets: dict[str, list[float]] = {"visual": [], "spatial": [], "geometry": [], "physical": []}
    for sid in scenario_ids:
        sc = by_id.get(sid)
        if not sc:
            continue
        scope = sc.get("scope") or {}
        for key, group in SCOPE_GROUP.items():
            v = scope.get(key)
            if isinstance(v, (int, float)) and v != NOMINAL:
                buckets[group].append(float(v))
    out: dict[str, tuple[float, float]] = {}
    for g, vals in buckets.items():
        if vals:
            out[g] = _clamp_train_range(min(vals) - pad, max(vals) + pad)
        else:
            out[g] = (40.0, 60.0)
    return out
