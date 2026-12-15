"""Tác vụ shelfpicking_local_data (spec 008): tóm tắt lượt, gộp lượt theo số đếm, gợi ý sau screening, nhãn ID / OOD.

Hàm thuần trên bản ghi trial (dòng `--results-json` của `shelf_local_sim.py`): không chạy sim, không đọc file. Luật:
- gộp các lượt cùng khóa (tác vụ, nhãn checkpoint, phiên bản kịch bản, split, phiên bản sim, ngưỡng) bằng Σk / Σn, mỗi
  kịch bản giữ bản ghi sau cùng; Wilson 95% tính trên tổng (không bao giờ lấy trung bình tỉ lệ giữa các lượt);
- nhóm gợi ý: strong / Đạt (cận dưới ≥ ngưỡng), needs_more / Cảnh báo (khoảng chứa ngưỡng, tỉ lệ đo ≥ ngưỡng: đạt
  nhưng cần lưu ý), weak / Không đạt (cận trên < ngưỡng, hoặc khoảng chứa ngưỡng mà tỉ lệ đo < ngưỡng), incomplete
  (thiếu trial so với số đã yêu cầu);
- lớp lỗi FC01–FC08 cộng trên trial có đo lớp đó (`measured_n`); trial không đo không tính là "không mắc".
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from src.services.studio_indexer import wilson

TASK = "shelfpicking_local_data"
FC_KEYS = ("FC01", "FC02", "FC03", "FC04", "FC05", "FC06", "FC07", "FC08")
# Fault injection (như F01–F04 của dev, `shelf_eval.py`): chạy lại kịch bản cảnh chuẩn E01 qua PerturbProxy giữa sim và
# policy server (F01 trễ điều khiển, F02 mờ + nhiễu camera, F03 nhiễu khớp + hành động, F04 câu lệnh rỗng). Mã kịch bản
# thêm tiền tố "F0x:" để không đè trial E01 khi gộp. Chỉ chạy với checkpoint (expert không đi qua policy server).
FAULT_SUITES = ("F01", "F02", "F03", "F04")
BASELINE_SUITES = ("B01", "B02")  # đối chứng cổ điển trên E01: B01 = classic_bt, B02 = hybrid_bt
FAULT_BASE = "E01"
# Bài test tư thế vật (shelf_local_pose.py của sim): chạy lại kịch bản E01, sim đổi tư thế sau khi đặt cảnh; mã kịch bản
# `P0x:<mã E01>`. P01 tư thế vật đích (dev: nghiêng có điểm tựa 10–30°, xoay trong giới hạn kẹp; test: nằm, lộn ngược,
# đổ, xoay quá cỡ kẹp), P02 lộn xộn (chỉ test). Dữ liệu train không có tư thế này: chỉ cảnh báo, không vào Đạt / Không đạt,
# phễu hay chỉ số nghiệp vụ (bảng riêng `pose_suites`). Không nằm trong SUITE_ORDER (không dùng slot seed).
POSE_SUITES = ("P01", "P02")
POSE_TEST_ONLY = ("P02",)
# Tên đọc được của từng suite: người dùng không thấy mã E04, C1… (agent và tóm tắt bằng chứng dùng chung).
SUITE_NAMES = {
    "E01": "cảnh chuẩn", "E02": "vị trí, hướng vật", "E03": "kệ chật", "E04": "món bị che khuất",
    "E05": "kích thước ô kệ", "E06": "kích thước vật", "E07": "ánh sáng, bề ngoài vật", "E08": "khối lượng, ma sát",
    "E09": "làm theo câu lệnh", "C1": "vị trí + kệ chật", "C2": "ánh sáng + che khuất", "C3": "kích thước kệ + vật",
    "F01": "lỗi: trễ điều khiển", "F02": "lỗi: camera mờ, nhiễu", "F03": "lỗi: nhiễu khớp + hành động",
    "F04": "lỗi: câu lệnh rỗng", "P01": "tư thế vật đích (nghiêng, xoay, nằm, lộn)", "P02": "lộn xộn (chỉ Final Test)",
}


def suite_label(code: str) -> str:
    """E04 → "Món bị che khuất"; mã lạ thì giữ nguyên."""
    name = SUITE_NAMES.get(code)
    return name[0].upper() + name[1:] if name else code


SUITE_ORDER = ("E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "C1", "C2", "C3", *FAULT_SUITES, *BASELINE_SUITES)
SUITE_GROUPS = {"E01": (), "E02": ("spatial",), "E03": ("spatial",), "E04": ("spatial",), "E05": ("geometry",),
                "E06": ("geometry",), "E07": ("visual",), "E08": ("physical",), "E09": (), "C1": ("spatial",),
                "C2": ("visual", "spatial"), "C3": ("geometry",), **{f: () for f in FAULT_SUITES}, **{b: () for b in BASELINE_SUITES}}
SLOT_CAP = 2000
SLOT_STRIDE = 2000
VERSION_STRIDE = 30_000
CAP_TRIALS = 100
NOMINAL = 50.0
# Khóa giá trị trong kịch bản → nhóm của phạm vi huấn luyện (vị trí / độ chật tách thành hai tham số của sim).
SCOPE_GROUP = {"visual": "visual", "physical": "physical", "spatial_jitter": "spatial", "spatial_behind": "spatial",
               "geometry": "geometry"}
KEY_FIELDS = ("task", "label", "version", "split", "sim_version", "threshold")
# Trial generation/classification changed independently of FC scoring.
# Keep the standalone simulator constant in sync (covered without importing Isaac).
TRIAL_RULE_VERSION = "id-domain-v2"
# How the simulator runs a policy trial (sim2: the policy starts from the expert's park, chunks blend). Part of the
# evaluation protocol like TRIAL_RULE_VERSION: kept in run history only, never shown as a label. Keep the standalone
# simulator constant in sync.
SIM_REVISION = "sim2"
LEGACY_SIM_REVISION = "sim1"
DEFAULT_MIN_DR_DELTA = 5.0
MAX_DR_DRAWS = 256


# ------------------------------------------------------------------------------------------------ kịch bản
def seed_base(split: str, version: str) -> int:
    """Seed đầu của (split, phiên bản): dev 1 000 000, test 2 000 000, mỗi phiên bản cách 30 000 (12 suite × 2 000 slot
    = 24 000 seed nằm gọn trong một bước, data-model.md). Cùng luật với `seed_base` của `shelf_local_sim.py`."""
    n = int(str(version).lstrip("v"))
    if n < 1:
        raise ValueError(f"phiên bản không hợp lệ: {version}")
    return (1_000_000 if split == "dev" else 2_000_000) + VERSION_STRIDE * (n - 1)


def slot_seed(base: int, suite: str, k: int) -> int:
    if not 0 <= k < SLOT_CAP:
        raise ValueError(f"slot {k} ngoài 0–{SLOT_CAP - 1}")
    return base + SLOT_STRIDE * SUITE_ORDER.index(suite) + k


# ------------------------------------------------------------------------------------------------ một lượt
def _fc_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out = {}
    for key in FC_KEYS:
        measured = [r for r in rows if (r.get("fc") or {}).get(key) is not None]
        out[key] = {"count": sum(1 for r in measured if r["fc"][key]), "measured_n": len(measured)}
    return out


def _rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "lo": lo, "hi": hi}


def summarize_run(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Bảng tổng một lượt: kịch bản expert từ chối không vào n mà vào `refused` (FR-006)."""
    rows = [t for t in trials if t.get("stage") != "refused"]
    k = sum(1 for t in rows if t.get("success"))
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for t in rows:
        by_suite.setdefault(t.get("suite") or "-", []).append(t)
    return {**_rate(k, len(rows)), "fc": _fc_counts(rows), "refused": len(trials) - len(rows),
            "by_suite": {s: {**_rate(sum(1 for t in xs if t.get("success")), len(xs)), "fc": _fc_counts(xs)}
                         for s, xs in by_suite.items()}}


# ------------------------------------------------------------------------------------------------ gợi ý
def classify_suite(k: int, n: int, planned: int, threshold: float) -> str:
    lo, hi = wilson(k, n)
    if not n or n < planned:
        return "incomplete"
    if lo >= threshold:
        return "strong"
    if hi < threshold or k / n < threshold:  # 12/12: khoảng chạm ngưỡng mà tỉ lệ đo dưới ngưỡng thì Không đạt
        return "weak"
    return "needs_more"  # Cảnh báo: đạt theo tỉ lệ đo, khoảng Wilson còn chạm ngưỡng


def suggested_extra(k: int, n: int, threshold: float, slots_left: int, cap: int = CAP_TRIALS) -> int | None:
    """Số trial thêm nhỏ nhất (bước 10) để Wilson của (k + p̂·m, n + m) tách khỏi ngưỡng nếu tỉ lệ giữ như hiện tại;
    None khi không tìm được trong trần (tỉ lệ sát ngưỡng) hoặc không còn kịch bản."""
    if not n:
        return None
    p = k / n
    m = 10
    while n + m <= cap and m <= slots_left:
        lo, hi = wilson(k + p * m, n + m)  # số thành công kỳ vọng, không làm tròn
        if lo >= threshold or hi < threshold:
            return m
        m += 10
    return None


def top_fc(fc: dict[str, dict[str, int]]) -> str | None:
    best = max(FC_KEYS, key=lambda key: fc.get(key, {}).get("count", 0))
    return best if fc.get(best, {}).get("count", 0) > 0 else None


# ------------------------------------------------------------------------------------------------ ID / OOD
def label_scenario(scope: dict[str, Any] | None, ranges: dict[str, list[float]] | None, split: str = "dev",
                   gap: dict[str, float] | None = None) -> str:
    """"id" khi mọi giá trị được đổi (khác 50) nằm trong khoảng huấn luyện, "ood" khi có giá trị ngoài, "unknown" khi
    không biết khoảng, "test" cho split test (vùng khóa). Có `gap` (spec 009): "gap" khi giá trị nằm trong khoảng đệm
    sát biên — không tính vào cả id lẫn ood, và không bao giờ được xếp lịch chạy."""
    if split == "test":
        return "test"
    if not ranges:
        return "unknown"
    if gap and any(float(v) for v in gap.values()):
        return {"in": "id", "gap": "gap", "ood": "ood"}[scene_class(scope, ranges, gap)]
    for key, group in SCOPE_GROUP.items():
        v = (scope or {}).get(key)
        if v is None or v == NOMINAL:
            continue
        lo, hi = ranges.get(group, (NOMINAL, NOMINAL))
        if not lo <= v <= hi:
            return "ood"
    return "id"


DEFAULT_GAP = 5.0  # khoảng đệm train–validation mặc định, đơn vị trục 0–100 (spec 009 US1)
_CLASS_RANK = {"in": 0, "gap": 1, "ood": 2}


def scene_class(scope: dict[str, Any] | None, ranges: dict[str, list[float]], gap: dict[str, float] | None) -> str:
    """Lớp của một kịch bản dev so với khoảng huấn luyện + khoảng đệm (data-model "ScenarioValidationClass"): mỗi giá trị
    được đổi (khác 50), ánh xạ về nhóm, là `in` khi lo ≤ v ≤ hi, `gap` khi lo−gap ≤ v < lo hoặc hi < v ≤ hi+gap, còn lại
    `ood`; lớp của kịch bản là lớp xa nhất. Không có giá trị nào → `in`.

    Đệm sát vùng Final Test: giá trị trong [10, 10+gap) hoặc (90−gap, 90] luôn là `gap`, kể cả khi nằm trong khoảng
    train của checkpoint cũ. Validation dùng để chọn model nên không được sát vùng test."""
    worst = "in"
    for key, group in SCOPE_GROUP.items():
        v = (scope or {}).get(key)
        if v is None or v == NOMINAL:
            continue
        lo, hi = (float(x) for x in ranges.get(group, (NOMINAL, NOMINAL)))
        g = float((gap or {}).get(group, 0.0))
        v = float(v)
        if g and (v < TEST_LO + g or v > TEST_HI - g):
            return "gap"  # sát vùng Final Test: không bao giờ là validation, dù nhóm khác ra sao
        c = "in" if lo <= v <= hi else "gap" if (lo - g <= v < lo or hi < v <= hi + g) else "ood"
        if _CLASS_RANK[c] > _CLASS_RANK[worst]:
            worst = c
    return worst


def default_gap(ranges: dict[str, Any] | None, gap: dict[str, float] | None) -> dict[str, float]:
    """Khoảng đệm mỗi nhóm có lọc: giá trị gửi lên, thiếu thì `DEFAULT_GAP`."""
    return {g: float((gap or {}).get(g, DEFAULT_GAP)) for g in (ranges or {})}


def _sides(scope: dict[str, Any] | None, ranges: dict[str, list[float]]) -> dict[str, str]:
    out = {}
    for key, group in SCOPE_GROUP.items():
        v = (scope or {}).get(key)
        if v is None or v == NOMINAL or group not in ranges:
            continue
        lo, hi = ranges[group]
        if v < lo:
            out[group] = "low"
        elif v > hi:
            out[group] = "high"
    return out


def weak_in(by_label: dict[str, dict[str, Any]], threshold: float, ranges_known: bool) -> str | None:
    if not ranges_known:
        return "unknown"
    bad = [lab for lab in ("id", "ood") if by_label.get(lab, {}).get("n") and by_label[lab]["k"] / by_label[lab]["n"] < threshold]
    return "both" if len(bad) == 2 else (bad[0] if bad else None)


# ------------------------------------------------------------------------------------------------ gộp
def merge_key(run: dict[str, Any]) -> dict[str, Any]:
    return {f: run.get(f) for f in KEY_FIELDS}


SCORING_VERSIONS = ("fc-v1", "fc-v2")  # cũ → mới; lượt khác phiên bản chấm không bao giờ gộp chung (spec 009)


def scoring_version(trial: dict[str, Any] | None) -> str:
    return str((trial or {}).get("fc_version") or "fc-v1")


def run_scoring_version(trials: list[dict[str, Any]]) -> str | None:
    """Phiên bản chấm của một lượt: của bản ghi trial đầu tiên; None khi lượt chưa có trial."""
    rows = [t for t in trials if t.get("scenario")]
    return scoring_version(rows[0]) if rows else None


def _version_rank(v: str | None) -> int:
    return SCORING_VERSIONS.index(v) if v in SCORING_VERSIONS else -1


def compare_keys(a: dict[str, Any], b: dict[str, Any]) -> dict[str, list[Any]]:
    return {f: [a.get(f), b.get(f)] for f in KEY_FIELDS if a.get(f) != b.get(f)}


def pool(runs: list[dict[str, Any]], trials_by_run: dict[str, list[dict[str, Any]]], key: dict[str, Any],
         train_ranges: dict[str, list[float]] | None = None, slots_left: dict[str, int] | None = None,
         suites: tuple[str, ...] = SUITE_ORDER, gpu_cost_per_hour: float | None = None,
         gap: dict[str, float] | None = None, exclude_seeds: set[int] | None = None,
         legacy_final: bool = False) -> dict[str, Any]:
    """Kết quả gộp mọi lượt cùng `key` (FR-018–021). Lượt khác khóa nằm ở `excluded_runs` kèm trường khác nhau.

    spec 009: lượt chấm theo luật cũ hơn bản mới nhất không gộp; `gap` = khoảng đệm của checkpoint (nhãn "gap" không
    tính vào id / ood); trial `tote: "not run"` (dừng ở bàn giao) không vào n của tỉ lệ thành công. Trạng thái suite chỉ
    dùng `scene_part` "id": dev trong khoảng train, Final Test trong [10 + gap, 90 - gap]. Trial ngoài khoảng vào
    `out_suites` cùng luật nhãn, chỉ để cảnh báo."""
    threshold = float(key["threshold"])
    included, excluded = [], []
    for run in sorted(runs, key=lambda r: r.get("started") or ""):
        diff = compare_keys(merge_key(run), key)
        (excluded if diff else included).append((run, diff))
    # phiên bản chấm: chỉ gộp các lượt chấm theo luật mới nhất đang có; lượt luật cũ ra excluded_runs kèm lý do
    versions = {r["run_id"]: run_scoring_version(trials_by_run.get(r["run_id"], [])) for r, _ in included}
    newest = max((v for v in versions.values() if v), key=_version_rank, default="fc-v1")
    reasons: dict[str, str] = {}
    keep = []
    for run, diff in included:
        v = versions[run["run_id"]]
        if v is not None and v != newest:
            excluded.append((run, {"scoring_version": [v, newest]}))
            reasons[run["run_id"]] = "khác phiên bản chấm"
        else:
            keep.append((run, diff))
    included = keep
    latest: dict[str, dict[str, Any]] = {}  # kịch bản → bản ghi sau cùng
    legacy: set[str] = set()  # kịch bản mà bản ghi sau cùng thuộc lượt ghi trước spec 009
    for run, _ in included:
        # Lượt ghi trước spec 009 không có khóa `out_suites`: `suites` của nó là số dự kiến của MỌI trial (trong lẫn ngoài
        # khoảng). Tách theo khoảng thì trial ngoài khoảng của lượt đó rơi khỏi cả hai bảng (không lượt nào dự kiến chúng
        # trong `out_suites`) và suite treo ở "incomplete" mãi (dự kiến 20, chỉ còn số trial trong khoảng): tính như cũ.
        old = "out_suites" not in run
        for t in trials_by_run.get(run["run_id"], []):
            if t.get("stage") != "refused" and t.get("scenario"):
                latest[t["scenario"]] = t
                (legacy.add if old else legacy.discard)(t["scenario"])
    pose_latest = {sid: t for sid, t in latest.items() if t.get("suite") in POSE_SUITES}
    latest = {sid: t for sid, t in latest.items() if t.get("suite") not in POSE_SUITES}
    part_fn = legacy_final_part if legacy_final else scene_part
    part = {sid: "id" if sid in legacy else part_fn(t, train_ranges, gap) for sid, t in latest.items()}
    newest_run = included[-1][0]["run_id"] if included else None

    def table(which: str, runs_key: str, list_missing: bool) -> list[dict[str, Any]]:
        contrib: dict[str, list[dict[str, Any]]] = {}
        planned: dict[str, int] = {}
        for run, _ in included:
            rows = [t for t in trials_by_run.get(run["run_id"], []) if t.get("stage") != "refused"
                    and t.get("scenario") and part.get(t["scenario"]) == which]
            for suite, m in (run.get(runs_key) or {}).items():
                got = [t for t in rows if t.get("suite") == suite]
                # Lượt không có trial của kịch bản này chỉ tính vào số dự kiến khi nó còn có thể ra trial: là lượt mới nhất
                # và chưa báo lỗi, hoặc job của nó đang chờ / đang chạy (nhiều lượt extend có thể xếp hàng cùng lúc). Lượt
                # cũ khác không có trial là lượt đã dừng giữa chừng (vd. policy server dừng sau khi nạp model, file vẫn ghi
                # `running`): tính vào thì kịch bản bị treo ở "incomplete" mãi.
                active = run.get("job_status") in ("queued", "running")
                if got or active or (run.get("status") != "failed" and run["run_id"] == newest_run):
                    planned[suite] = planned.get(suite, 0) + int(m)
                    contrib.setdefault(suite, []).append({
                        "run_id": run["run_id"], "kind": run.get("kind"), "n": len(got),
                        "k": sum(1 for t in got if t.get("success")), "finished": run.get("finished")})
        out = []
        for suite in suites:
            rows = [t for sid, t in latest.items() if t.get("suite") == suite and part[sid] == which and _tote_run(t)]
            if suite not in planned:
                if list_missing:
                    out.append({"suite": suite, "state": "unsupported" if not rows else "incomplete", "k": 0, "n": 0,
                                "rate": None, "lo": 0.0, "hi": 1.0, "fc": _fc_counts([]), "top_fc": None,
                                "weakest": False, "suggested_extra": None, "rounds": 0, "runs": [], "by_label": {},
                                "weak_in": None, "weak_side": {}, "slots_left": (slots_left or {}).get(suite, 0),
                                "cap_left": CAP_TRIALS})
                continue
            k, n = sum(1 for t in rows if t.get("success")), len(rows)
            state = classify_suite(k, n, planned[suite], threshold)
            labels: dict[str, list[int]] = {}
            sides: dict[str, set[str]] = {}
            for t in rows:
                lab = label_scenario(t.get("scope"), train_ranges, t.get("split", key.get("split", "dev")), gap)
                kn = labels.setdefault(lab, [0, 0])
                kn[0] += int(bool(t.get("success")))
                kn[1] += 1
                if lab == "ood" and not t.get("success") and train_ranges:
                    for g, side in _sides(t.get("scope"), train_ranges).items():
                        sides.setdefault(g, set()).add(side)
            by_label = {lab: _rate(kn[0], kn[1]) for lab, kn in labels.items()}
            fc = _fc_counts(rows)
            left = (slots_left or {}).get(suite, 0)
            out.append({
                "suite": suite, "state": state, **_rate(k, n), "fc": fc, "top_fc": top_fc(fc), "weakest": False,
                "suggested_extra": suggested_extra(k, n, threshold, left) if state == "needs_more" else None,
                "rounds": len(contrib.get(suite, [])), "runs": contrib.get(suite, []), "by_label": by_label,
                "weak_in": weak_in(by_label, threshold, bool(train_ranges)) if state in ("weak", "needs_more") else None,
                "weak_side": {g: ("both" if len(v) > 1 else next(iter(v))) for g, v in sides.items()},
                "slots_left": left, "cap_left": max(0, CAP_TRIALS - n), "progress": progress(rows)})
        return out

    out_suites = table("id", "suites", True)
    outside = table("out", "out_suites", False)
    with_data = [s for s in out_suites if s["n"]]
    weakest = min(with_data, key=lambda s: (s["hi"], s["rate"] or 0.0), default=None)
    if weakest is not None and weakest["state"] in ("weak", "needs_more"):
        weakest["weakest"] = True
    groups = {g: [s["suite"] for s in out_suites if s["state"] == g]
              for g in ("strong", "weak", "needs_more", "incomplete", "unsupported")}
    every = list(latest.values())  # gồm cả trial dừng ở bàn giao (cho phễu / bàn giao)
    all_rows = [t for t in every if _tote_run(t)]
    id_rows = [t for t in all_rows if part[t["scenario"]] == "id"]
    extra = {"handover": handover_rate(every), "funnel": funnel_v2(every), "side_effect_rates": side_effect_rates(every),
             "in_vs_ood": in_vs_ood(all_rows, train_ranges, gap, exclude_seeds), "timing": timing_summary(every),
             "grasp_offset_mm": grasp_offset_mm(every), "controller_after_good_handover": controller_after_handover(every)}
    return {"key": {**key, "train_ranges": train_ranges, "gap": gap}, "suites": out_suites, "out_suites": outside,
            "out_outcome": out_outcome(outside), "pose_suites": pose_summary(list(pose_latest.values())), **extra,
            "weakest": weakest["suite"] if weakest is not None and weakest["weakest"] else None,
            "groups": groups, "fc_total": _fc_counts(id_rows),
            "excluded_runs": [{"run_id": r["run_id"], "mismatch": d,
                               **({"reason": reasons[r["run_id"]]} if r["run_id"] in reasons else {})}
                              for r, d in excluded],
            "scoring_version": newest,
            "metrics": business_metrics(out_suites, id_rows, gpu_cost_per_hour), "progress": progress(all_rows)}


def out_outcome(out_suites: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Tóm tắt phần ngoài khoảng (dev OOD / test vùng giữ lại): chỉ cảnh báo, không bao giờ chặn duyệt. None khi chưa
    chạy phần này."""
    ran = [s for s in out_suites if s.get("n")]
    if not ran:
        return None
    weak = [s["suite"] for s in ran if s["state"] == "weak"]
    open_ = [s["suite"] for s in ran if s["state"] in ("needs_more", "incomplete")]
    return {"state": "weak" if weak else "needs_more" if open_ else "strong", "weak": weak, "open": open_,
            "k": sum(s["k"] for s in ran), "n": sum(s["n"] for s in ran)}


def safe_failure(t: dict[str, Any]) -> bool:
    """Lượt không làm hại gì: lấy được, hoặc không lấy được nhưng không xô vật bên cạnh, không lấy nhầm, không làm rơi
    vật nào ra khỏi ô (dừng / bàn giao cho người)."""
    return bool(t.get("success")) or not (t.get("dragged") or t.get("wrong_item") or t.get("dropped"))


def pose_summary(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bài test tư thế vật P01 / P02, chỉ cảnh báo: mỗi suite tỉ lệ lấy được trên các lượt còn kẹp được về hình học
    (`pose_stress.feasible`), tỉ lệ thất bại an toàn trên mọi lượt, và theo kiểu tư thế (nghiêng, nằm, ...)."""
    out = []
    for suite in POSE_SUITES:
        rows = [t for t in trials if t.get("suite") == suite and t.get("stage") != "refused" and _tote_run(t)]
        if not rows:
            continue
        feas = [t for t in rows if (t.get("pose_stress") or {}).get("feasible")]
        kinds: dict[str, list[dict[str, Any]]] = {}
        for t in rows:
            kinds.setdefault(str((t.get("pose_stress") or {}).get("kind") or "?"), []).append(t)
        out.append({"suite": suite, "n": len(rows),
                    "feasible": _rate(sum(1 for t in feas if t.get("success")), len(feas)),
                    "infeasible_n": len(rows) - len(feas),
                    "safe": _rate(sum(1 for t in rows if safe_failure(t)), len(rows)),
                    "success_all": _rate(sum(1 for t in rows if t.get("success")), len(rows)),
                    "by_kind": [{"kind": k, "n": len(xs), "success": sum(1 for t in xs if t.get("success")),
                                 "feasible_n": sum(1 for t in xs if (t.get("pose_stress") or {}).get("feasible")),
                                 "safe": sum(1 for t in xs if safe_failure(t))} for k, xs in sorted(kinds.items())]})
    return out


# ------------------------------------------------------------------------------------------------ train lại (US7)
GROUPS = ("visual", "spatial", "geometry", "physical")
WIDEN = 10.0
TEST_LO, TEST_HI, MIN_OOD = 10.0, 90.0, 10.0


def _widen(lo: float, hi: float, side: str) -> tuple[float, float, bool]:
    """Nới 10 đơn vị về phía yếu, chặn để còn ≥ 10 đơn vị vùng kiểm tổng quát và không chạm vùng khóa (luật Chuẩn bị)."""
    want_lo = lo - WIDEN if side in ("low", "both") else lo
    want_hi = hi + WIDEN if side in ("high", "both") else hi
    lo_b, hi_b = TEST_LO + DEFAULT_GAP, TEST_HI - DEFAULT_GAP  # khoảng train luôn cách vùng Final Test một khoảng đệm
    new_lo, new_hi = max(lo_b, want_lo), min(hi_b, want_hi)
    while (new_lo - lo_b) + (hi_b - new_hi) < MIN_OOD:  # giữ vùng kiểm tổng quát
        if new_hi > hi:
            new_hi -= 1.0
        elif new_lo < lo:
            new_lo += 1.0
        else:
            break
    return new_lo, new_hi, (new_lo, new_hi) != (want_lo, want_hi)


def propose_retrain(result: dict[str, Any], ranges_old: dict[str, list[float]] | None, demos_old: int) -> dict[str, Any]:
    """Đề xuất phạm vi train lại từ kết quả gộp dev (research R13): nhóm có suite yếu ngoài khoảng nới về phía yếu; suite
    yếu trong khoảng → thêm demo (×1,5, làm tròn 50). Không biết khoảng cũ → không nới, chỉ cảnh báo."""
    warnings: list[str] = []
    if not ranges_old:
        warnings.append("không biết khoảng huấn luyện của checkpoint: không nới khoảng, chỉ đề xuất thêm demo")
    ranges = {g: [float(v) for v in (ranges_old or {}).get(g, (NOMINAL - 25, NOMINAL + 25))] for g in GROUPS}
    sides: dict[str, set[str]] = {}
    reasons: dict[str, list[str]] = {}
    more_demos = []
    for s in result.get("suites", []):
        if s.get("state") not in ("weak", "needs_more") or not s.get("n"):
            continue
        kn = s.get("by_label") or {}
        note = f"{s['suite']} {s['k']}/{s['n']}" + (
            f" (trong khoảng {kn['id']['k']}/{kn['id']['n']}" if kn.get("id") else "") + (
            f", ngoài khoảng {kn['ood']['k']}/{kn['ood']['n']})" if kn.get("ood") else (")" if kn.get("id") else ""))
        if s.get("weak_in") in ("id", "both"):
            more_demos.append(note)
        if ranges_old and s.get("weak_in") in ("ood", "both"):
            for g, side in (s.get("weak_side") or {}).items():
                if g in SUITE_GROUPS.get(s["suite"], ()) or not SUITE_GROUPS.get(s["suite"]):
                    sides.setdefault(g, set()).add(side)
                    reasons.setdefault(g, []).append(note)
    changes = []
    new = {g: list(v) for g, v in ranges.items()}
    for g, ss in sides.items():
        side = "both" if "both" in ss or len(ss) > 1 else next(iter(ss))
        lo, hi = ranges[g]
        nlo, nhi, clamped = _widen(lo, hi, side)
        if (nlo, nhi) != (lo, hi):
            new[g] = [nlo, nhi]
            changes.append({"group": g, "side": side, "old": [lo, hi], "new": [nlo, nhi], "clamped": clamped,
                            "reason": "yếu ngoài khoảng: " + "; ".join(reasons[g]), "suites": [r.split()[0] for r in reasons[g]]})
        elif clamped:
            warnings.append(f"{g}: không nới thêm được (giữ vùng kiểm tổng quát ≥ {MIN_OOD:g})")
    demos = int(-(-demos_old * 1.5 // 50) * 50) if more_demos else demos_old
    if more_demos:
        warnings.append("thêm demo vì yếu trong khoảng: " + "; ".join(more_demos))
    return {"ranges_old": ranges_old, "ranges_new": new, "changes": changes, "demos": max(demos, 10),
            "warnings": warnings}


# ------------------------------------------------------------------------------------------------ so sánh (US8)
def change(base: dict[str, Any], cand: dict[str, Any]) -> str:
    """Thay đổi tỉ lệ của một suite giữa hai checkpoint (research R15): 'better' / 'worse' khi hai khoảng Wilson 95% không
    chồng nhau (rõ), 'slightly_better' / 'slightly_worse' khi tỉ lệ đổi nhưng khoảng còn chồng (chưa chắc), 'same'."""
    if cand["lo"] > base["hi"]:
        return "better"
    if cand["hi"] < base["lo"]:
        return "worse"
    d = (cand["rate"] or 0.0) - (base["rate"] or 0.0)
    return "slightly_better" if d > 0 else "slightly_worse" if d < 0 else "same"


def _side(s: dict[str, Any]) -> dict[str, Any]:
    return {"k": s["k"], "n": s["n"], "rate": s["rate"], "lo": s["lo"], "hi": s["hi"], "state": s["state"],
            "top_fc": s.get("top_fc")}


def regression(base_res: dict[str, Any], cand_res: dict[str, Any]) -> list[dict[str, Any]]:
    """Bảng điểm checkpoint mới so với checkpoint cũ trên cùng kịch bản (FR-032): mỗi suite có số hai bên, chênh tỉ lệ
    thành công theo điểm phần trăm (`delta_pp`, vd. +15 / −10) và mức chắc chắn của thay đổi. Chỉ báo số; không kết luận
    thay người dùng."""
    b = {s["suite"]: s for s in base_res["suites"] if s["n"]}
    c = {s["suite"]: s for s in cand_res["suites"] if s["n"]}
    rows = []
    for suite in SUITE_ORDER:
        if suite not in b and suite not in c:
            continue
        both = suite in b and suite in c
        rows.append({"suite": suite, "base": _side(b[suite]) if suite in b else None,
                     "cand": _side(c[suite]) if suite in c else None,
                     "delta_pp": round(100 * (c[suite]["rate"] - b[suite]["rate"]), 1) if both else None,
                     "change": change(b[suite], c[suite]) if both else "missing"})
    return rows


# ------------------------------------------------------------------------------------------------ kho dữ liệu (US9)
POOL_BAND = (10.0, 90.0)  # kho chỉ phủ dải phát triển; 0–10 và 90–100 là phần giữ riêng cho kiểm tra cuối
VAL_RATIO = 0.2


def in_ranges(scope: dict[str, Any] | None, ranges: dict[str, Any]) -> bool:
    """Episode nằm trong khoảng huấn luyện khi mọi giá trị đo được (khác None) của nó nằm trong khoảng của nhóm đó."""
    for group, value in (scope or {}).items():
        if value is None or group not in ranges:
            continue
        lo, hi = (float(x) for x in ranges[group])
        if not lo <= float(value) <= hi:
            return False
    return True


def select_from_pool(episodes: list[dict[str, Any]], ranges: dict[str, Any], demos: int, seed: int,
                     val_ratio: float = VAL_RATIO) -> dict[str, Any]:
    """Lọc kho theo khoảng, xáo trộn bằng `seed`, lấy `demos` episode rồi chia train / validation (FR-038). Ném
    ValueError khi kho không đủ episode khớp khoảng."""
    eligible = sorted((e for e in episodes if in_ranges(e.get("scope"), ranges)), key=lambda e: e["file"])
    if demos > len(eligible):
        raise ValueError(f"kho chỉ có {len(eligible)} episode trong khoảng đã chọn; chọn tối đa {len(eligible)} demo")
    pick = random.Random(seed).sample(eligible, demos)
    n_val = max(1, round(demos * val_ratio)) if val_ratio > 0 else 0  # 0: chỉ dataset train (validation = screening)
    return {"available": len(eligible), "demos": demos, "seed": seed, "val_ratio": val_ratio,
            "train_files": sorted(e["file"] for e in pick[n_val:]), "val_files": sorted(e["file"] for e in pick[:n_val])}


# ------------------------------------------------------------------------------------------------ kho validation (US9)
VAL_TARGET = 20  # kịch bản validation mỗi suite mặc định


def scene_in_ranges(scope: dict[str, Any] | None, ranges: dict[str, Any] | None) -> bool:
    """Kịch bản dev nằm trong khoảng huấn luyện: mọi giá trị đo được, ánh xạ về nhóm (SCOPE_GROUP), nằm trong khoảng."""
    if not ranges:
        return True
    for key, value in (scope or {}).items():
        group = SCOPE_GROUP.get(key)
        if value is None or group not in ranges:
            continue
        lo, hi = (float(x) for x in ranges[group])
        if not lo <= float(value) <= hi:
            return False
    return True


def seed_overlaps(scene: dict[str, Any], exclude_seeds: set[int] | None) -> bool:
    """Kịch bản có seed nằm trong dữ liệu train của checkpoint (FR-003a). `exclude_seeds` None = backend không đọc được
    danh sách seed từ metadata dataset: không loại gì."""
    return bool(exclude_seeds) and scene.get("seed") is not None and int(scene["seed"]) in exclude_seeds


def final_id_ranges(ranges: dict[str, Any], gap: dict[str, float] | None) -> dict[str, list[float]]:
    """Final Test reference support: [10 + gap, 90 - gap] for each configured group."""
    return {group: [TEST_LO + float((gap or {}).get(group, DEFAULT_GAP)),
                    TEST_HI - float((gap or {}).get(group, DEFAULT_GAP))] for group in ranges}


def legacy_final_part(scene: dict[str, Any], ranges: dict[str, Any] | None,
                      gap: dict[str, float] | None = None) -> str | None:
    """Read historical Final results using their original train-range definition."""
    if scene.get("split", "dev") != "test":
        return scene_part(scene, ranges, gap)
    if not ranges or not scene.get("part") or scene_in_ranges(scene.get("scope"), ranges):
        return "id"
    for key, group in SCOPE_GROUP.items():
        value = (scene.get("scope") or {}).get(key)
        if value is None or group not in ranges:
            continue
        lo, hi = ranges[group]
        if not (lo <= value <= hi or value < TEST_LO or value > TEST_HI):
            return None
    return "out"


def scene_part(scene: dict[str, Any], ranges: dict[str, Any] | None, gap: dict[str, float] | None = None) -> str | None:
    """Classify actual trial values, independently of the requested part.

    Dev ID uses the training ranges. Final Test ID uses the complete development support
    [10 + gap, 90 - gap], including the internal train/validation gap. Values below 10 or
    above 90 form the separate held-out part; the margins beside that region are excluded.
    Final Test records without ``part`` retain their legacy classification.
    """
    scope, split = scene.get("scope"), scene.get("split", "dev")
    if not ranges or (split == "test" and not scene.get("part")):
        return "id"
    if split == "test":
        support = final_id_ranges(ranges, gap)
        heldout = False
        for key, group in SCOPE_GROUP.items():
            value = (scope or {}).get(key)
            if value is None or group not in support:
                continue
            value = float(value)
            lo, hi = support[group]
            if lo <= value <= hi:
                continue
            if value < TEST_LO or value > TEST_HI:
                heldout = True
            else:
                return None
        return "out" if heldout else "id"
    if scene_in_ranges(scope, ranges) and not (gap and scene_class(scope, ranges, gap) == "gap"):
        return "id"
    return "out" if scene_class(scope, ranges, gap) == "ood" else None


def plan_trials(scenes_by_suite: dict[str, list[dict[str, Any]]], used: set[str], ranges: dict[str, Any] | None,
                want: dict[str, int], gap: dict[str, float] | None = None,
                exclude_seeds: set[int] | None = None) -> dict[str, Any]:
    """Kho validation cố định (FR-039): mỗi suite lấy tối đa `want` kịch bản khả thi, chưa dùng, trong khoảng huấn luyện;
    thiếu thì lấy hết và ghi `short`. `skip` = kịch bản đã dùng + ngoài khoảng + trong khoảng đệm + trùng seed train
    (đưa cho script eval bỏ qua)."""
    take, short, skip = {}, {}, set(used)
    overlap = 0
    for suite, m in want.items():
        feasible = [x for x in scenes_by_suite.get(suite, []) if x.get("feasible")]
        outside = {x["id"] for x in feasible if not scene_in_ranges(x.get("scope"), ranges)}
        if ranges and gap:  # khoảng đệm: không bao giờ chạy (spec 009 FR-002)
            outside |= {x["id"] for x in feasible if scene_class(x.get("scope"), ranges, gap) == "gap"}
        dup = {x["id"] for x in feasible if seed_overlaps(x, exclude_seeds)}
        overlap += len(dup - skip - outside)
        skip |= outside | dup
        free = [x for x in feasible if x["id"] not in skip]
        take[suite] = min(int(m), len(free))
        if len(free) < int(m):
            short[suite] = len(free)
    return {"take": {s: n for s, n in take.items() if n}, "short": short, "skip": sorted(skip), "seed_overlap": overlap}


# ------------------------------------------------------------------------------------------------ nhiễu lúc đánh giá
# spec 009: kịch bản chỉ giữ bố cục đã được expert thử (ô, vị trí món, món cần lấy). Mọi lần expert từ chối đều do hình
# học (món quá rộng, không có đường đi, va món bên cạnh), không do ánh sáng / khối lượng / ma sát, nên hai nhóm này được
# rút ngẫu nhiên lúc đánh giá theo khoảng train của checkpoint, không sinh lại dữ liệu. Vị trí / độ chật nằm trong bố cục:
# bố cục chỉ dùng được cho một phần khi giá trị đã lưu của nó thuộc phần đó.
SUITE_VARY = {"E01": (), "E02": ("spatial_jitter",), "E04": ("spatial_behind",), "E07": ("visual",),
              "E08": ("physical",), "E09": (), "C1": ("spatial_jitter", "spatial_behind"),
              "C2": ("visual", "spatial_behind")}  # như shelf_local_sim.py
DRAWN_KEYS = ("visual", "physical")  # áp lên bố cục đã lưu
LAYOUT_KEYS = ("spatial_jitter", "spatial_behind")  # nằm trong bố cục
OUT_PART = {"dev": "ood", "test": "heldout"}


def _segments(part: str, lo: float, hi: float, g: float) -> list[tuple[float, float]]:
    if part == "id":
        return [(lo, hi)]
    if part == "test_id":
        return [(TEST_LO + g, TEST_HI - g)]
    if part == "ood":
        segs = [(TEST_LO + g, lo - g), (hi + g, TEST_HI - g)]
    else:
        segs = [(0.0, TEST_LO), (TEST_HI, 100.0)]
    return [(a, b) for a, b in segs if b - a >= 0.3]


def in_part(v: float, part: str, lo: float, hi: float, g: float) -> bool:
    """Giá trị thuộc phần: id = trong khoảng; ood = ngoài khoảng đệm và cách vùng Final Test một khoảng đệm (khớp
    `scene_class`); heldout = vùng giữ lại 0–10 / 90–100."""
    if part == "id":
        return lo <= v <= hi
    if part == "test_id":
        return TEST_LO + g <= v <= TEST_HI - g
    if part == "ood":
        return TEST_LO + g <= v < lo - g or hi + g < v <= TEST_HI - g
    return v < TEST_LO or v > TEST_HI


def draw_value(part: str, lo: float, hi: float, g: float, rng: random.Random) -> float | None:
    """Một giá trị của phần, làm tròn 0,1 và nằm hẳn trong vùng mở (giá trị trên biên sẽ thành khoảng đệm)."""
    if part == "id" and lo == hi:
        return lo
    segs = _segments(part, lo, hi, g)
    if not segs:
        return None
    if part == "test_id" and segs[0][0] == segs[0][1]:
        return segs[0][0]
    a, b = rng.choices(segs, weights=[y - x for x, y in segs])[0]
    v = round(rng.uniform(a, b), 1)
    if part == "test_id":
        return min(max(v, a), b)
    if part == "id":
        return min(max(v, lo), hi)
    return min(max(v, round(a + 0.1, 1)), round(b - 0.1, 1))


def noisy_trial(layout: dict[str, Any], suite: str, part: str, ranges: dict[str, Any],
                gap: dict[str, float] | None, split: str | None = None, *, sample: int = 0) -> dict[str, Any] | None:
    """Draw valid DR on a saved layout. Sample zero preserves existing trial IDs and draws."""
    if suite == "E09" and len(layout.get("front") or []) < 2:
        return None
    own = SUITE_VARY.get(suite, ())
    split = split or layout.get("split", "dev")
    reference = "test_id" if split == "test" else "id"

    def factor_part(key: str) -> str:
        return part if part != "id" and key in own else reference

    scope = dict(layout.get("scope") or {})
    for key in LAYOUT_KEYS:
        group = SCOPE_GROUP[key]
        if group not in ranges:
            if key in own and part != "id":
                return None
            continue
        value = scope.get(key)
        value = NOMINAL if value is None else float(value)
        lo, hi = (float(x) for x in ranges[group])
        if not in_part(value, factor_part(key), lo, hi, float((gap or {}).get(group, DEFAULT_GAP))):
            return None
    base = f"{part}:{suite}:{layout['id']}"
    rng = random.Random(base if sample == 0 else f"{base}:draw:{sample}")
    for key in DRAWN_KEYS:
        if key not in ranges:
            scope[key] = NOMINAL
            continue
        lo, hi = (float(x) for x in ranges[key])
        value = draw_value(factor_part(key), lo, hi, float((gap or {}).get(key, DEFAULT_GAP)), rng)
        if value is None:
            return None
        scope[key] = value
    # Additional IDs describe the actual DR, not the random draw index: equal DR cannot count twice.
    identity = {key: (None if key == "geometry" and scope.get(key) is None
                      else float(scope[key]) if scope.get(key) is not None else NOMINAL) for key in SCOPE_GROUP}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    tid = base if sample == 0 else f"{base}:dr:{digest}"
    return {**layout, "id": tid, "suite": suite, "part": part, "split": split, "layout": layout["id"],
            "scope": scope, "dr_sample": sample}


def _dr_distance_keys(suite: str) -> tuple[str, ...]:
    own = SUITE_VARY.get(suite, ())
    # Spatial-only suites need another verified spatial layout, not another background-lighting draw.
    return tuple(key for key in DRAWN_KEYS if key in own) if own else DRAWN_KEYS


def _trial_identifier(trial: dict[str, Any]) -> str | None:
    return trial.get("scenario") or trial.get("id")


def plan_noisy(layouts: list[dict[str, Any]], used: set[str], ranges: dict[str, Any],
               gap: dict[str, float] | None, want: dict[str, int], want_out: dict[str, int] | None,
               split: str, exclude_seeds: set[int] | None = None, *, resample: bool = False,
               used_trials: list[dict[str, Any]] | None = None, min_dr_delta: float = DEFAULT_MIN_DR_DELTA) -> dict[str, Any]:
    """Plan deterministic valid trials; dev extensions may reuse layouts with well-separated DR.

    Fresh layouts are preferred. Repeated layouts must differ from all their previous/pending
    trials in this suite/part by at least min_dr_delta on a suite-relevant drawn factor.
    Spatial poses, ID/OOD/gap rules and final-test sampling remain unchanged.
    A bounded search reports shortages rather than accepting near duplicates.
    """
    if not 0 < min_dr_delta <= 100:
        raise ValueError("min_dr_delta must be in (0, 100]")
    trials: list[dict[str, Any]] = []
    take, short, take_out, short_out = {}, {}, {}, {}
    free = [layout for layout in layouts if not seed_overlaps(layout, exclude_seeds)]
    overlap = len(layouts) - len(free)
    for suite in dict.fromkeys([*want, *(want_out or {})]):
        keys = _dr_distance_keys(suite)
        for part, count, target, shortage in (("id", int(want.get(suite, 0)), take, short),
                                             (OUT_PART[split], int((want_out or {}).get(suite, 0)), take_out, short_out)):
            if not count:
                continue
            initial = [] if part != "id" and not SUITE_VARY.get(suite) else [
                candidate for layout in free
                if (candidate := noisy_trial(layout, suite, part, ranges, gap, split)) is not None]
            initial.sort(key=lambda row: random.Random(row["id"]).random())
            by_layout = {layout["id"]: layout for layout in free}
            previous: dict[str, list[dict[str, Any]]] = {}
            unknown = set()
            for candidate in initial:
                layout_id, base = candidate["layout"], candidate["id"]
                history = [row for row in (used_trials or [])
                           if row.get("suite") == suite and row.get("part", "id") == part
                           and row.get("split", split) == split
                           and (row.get("layout") == layout_id or _trial_identifier(row) == base
                                or str(_trial_identifier(row) or "").startswith(base + ":dr:"))]
                scopes = []
                for row in history:
                    scope = row.get("scope")
                    if not isinstance(scope, dict) or any(not isinstance(scope.get(key), (int, float)) for key in keys):
                        unknown.add(layout_id)
                    else:
                        scopes.append(scope)
                known_ids = {_trial_identifier(row) for row in history}
                if base in used and base not in known_ids:
                    scopes.append(candidate["scope"])  # original deterministic draw, when only its ID was supplied
                if any(identifier.startswith(base + ":dr:") and identifier not in known_ids for identifier in used):
                    unknown.add(layout_id)  # cannot establish separation without the recorded DR
                previous[layout_id] = scopes
            rows: list[dict[str, Any]] = []
            selected_ids = set(used)

            def accept(candidate: dict[str, Any]) -> None:
                layout_id = candidate["layout"]
                if candidate["id"] in selected_ids or (resample and layout_id in unknown):
                    return
                for scope in previous[layout_id]:
                    if keys:
                        distance = max(abs(float(candidate["scope"][key]) - float(scope[key])) for key in keys)
                        too_close = distance + 1e-9 < min_dr_delta if resample else distance <= 1e-9
                        if too_close:
                            return
                selected_ids.add(candidate["id"])
                previous[layout_id].append(candidate["scope"])
                rows.append(candidate)

            for candidate in initial:
                accept(candidate)
            if resample and split == "dev" and keys:
                for sample in range(1, MAX_DR_DRAWS + 1):
                    if len(rows) >= count:
                        break
                    candidates = [candidate for first in initial
                                  if (candidate := noisy_trial(by_layout[first["layout"]], suite, part, ranges,
                                                               gap, split, sample=sample)) is not None]
                    candidates.sort(key=lambda row: random.Random(row["id"]).random())
                    for candidate in candidates:
                        if len(rows) >= count:
                            break
                        accept(candidate)
            if len(rows) < count:
                shortage[suite] = len(rows)
            if rows[:count]:
                target[suite] = len(rows[:count])
                trials += rows[:count]
    return {"trials": trials, "take": take, "short": short, "take_out": take_out, "short_out": short_out,
            "seed_overlap": overlap}


def validation_classes(scenes_by_suite: dict[str, list[dict[str, Any]]], ranges: dict[str, Any] | None,
                       gap: dict[str, float] | None, target: int = VAL_TARGET,
                       exclude_seeds: set[int] | None = None) -> dict[str, Any]:
    """Số kịch bản dev khả thi mỗi suite theo lớp in / gap / ood (spec 009 US1). Kịch bản trùng seed train bị bỏ và đếm
    vào `seed_overlap`. `ood_short` = suite có ít kịch bản OOD hơn `target` (chỉ cảnh báo)."""
    out: dict[str, dict[str, int]] = {}
    overlap = 0
    for suite, xs in scenes_by_suite.items():
        c = {"in": 0, "gap": 0, "ood": 0}
        for x in xs:
            if not x.get("feasible"):
                continue
            if seed_overlaps(x, exclude_seeds):
                overlap += 1
                continue
            c[scene_class(x.get("scope"), ranges or {}, gap) if ranges else "in"] += 1
        out[suite] = c
    return {"by_suite": out, "ood_short": sorted(s for s, c in out.items() if ranges and c["ood"] < target),
            "seed_overlap": overlap, "target": target}


def validation_counts(scenes_by_suite: dict[str, list[dict[str, Any]]], ranges: dict[str, Any] | None,
                      target: int = VAL_TARGET) -> dict[str, Any]:
    """Số kịch bản validation khả thi trong khoảng, mỗi suite; suite dưới `target` vào `short` (cảnh báo ở bước Chuẩn bị)."""
    counts = {s: sum(1 for x in xs if x.get("feasible") and scene_in_ranges(x.get("scope"), ranges))
              for s, xs in scenes_by_suite.items()}
    return {"by_suite": counts, "short": sorted(s for s, n in counts.items() if n < target), "target": target}


# ------------------------------------------------------------------------------------------------ chỉ số nghiệp vụ
NOMINAL_SUITE = "E01"


def _pctl(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    i = (len(xs) - 1) * q
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def business_metrics(suites: list[dict[str, Any]], trials: list[dict[str, Any]],
                     gpu_cost_per_hour: float | None = None) -> dict[str, Any]:
    """Số đo của luồng ROBIT (ADR-017) trên kết quả gộp: tỉ lệ cảnh chuẩn (E01), tỉ lệ gộp các suite có nhiễu, độ tụt
    Δ = chuẩn − nhiễu, Wilson trên tổng, ms suy luận (trung bình theo trial, p95 = lớn nhất các p95 của trial), VRAM đỉnh,
    GPU-giây mỗi lượt thành công (tổng thời gian trial / số thành công) và tiền nếu biết giá GPU. Thiếu số đo → None."""
    used = [s for s in suites if s.get("n")]
    nom = next((s for s in used if s["suite"] == NOMINAL_SUITE), None)
    pk = sum(s["k"] for s in used if s["suite"] != NOMINAL_SUITE)
    pn = sum(s["n"] for s in used if s["suite"] != NOMINAL_SUITE)
    k, n = sum(s["k"] for s in used), sum(s["n"] for s in used)
    nominal = round(nom["k"] / nom["n"], 4) if nom else None
    perturbed = round(pk / pn, 4) if pn else None
    lo, hi = (round(max(0.0, x), 4) for x in wilson(k, n)) if n else (None, None)
    infer = [float(t["infer_ms_mean"]) for t in trials if t.get("infer_ms_mean") is not None]
    p95 = [float(t["infer_ms_p95"]) for t in trials if t.get("infer_ms_p95") is not None]
    vram = [float(t["vram_peak_gib"]) for t in trials if t.get("vram_peak_gib") is not None]
    walls = [float(t["wall_s"]) for t in trials if t.get("wall_s") is not None]
    gpu_s = round(sum(walls) / k, 1) if walls and k else None
    return {
        "nominal_rate": nominal, "perturbed_rate": perturbed,
        "robustness_delta": round(nominal - perturbed, 4) if nominal is not None and perturbed is not None else None,
        "overall_k": k, "overall_n": n, "overall_rate": round(k / n, 4) if n else None,
        "overall_lo": lo, "overall_hi": hi,
        "infer_ms_mean": round(sum(infer) / len(infer), 1) if infer else None,
        "infer_ms_p95": round(max(p95), 1) if p95 else (round(_pctl(infer, 0.95), 1) if infer else None),
        "infer_ms_p95_from": "trial_p95" if p95 else ("trial_mean" if infer else None),
        "vram_peak_gib": round(max(vram), 3) if vram else None,
        "gpu_s_total": round(sum(walls), 1) if walls else None,
        "gpu_s_per_success": gpu_s,
        "cost_per_success_usd": round(gpu_s * gpu_cost_per_hour / 3600, 4) if gpu_s and gpu_cost_per_hour else None,
    }


# ------------------------------------------------------------------------------------------------ lọc lúc huấn luyện
FILTER_GROUPS = ("visual", "spatial", "physical")  # kích thước kệ / vật: sim chưa áp dụng nên không có trong bộ lọc


def filter_ranges(raw: dict[str, Any] | None) -> dict[str, list[float]]:
    """Khoảng của bộ lọc DR: chỉ các nhóm lọc được (bỏ `geometry` nếu client gửi kèm), số thực."""
    return {g: [float(v[0]), float(v[1])] for g, v in (raw or {}).items() if g in FILTER_GROUPS}


def ood_space(ranges: dict[str, list[float]], gap: dict[str, float] | None) -> dict[str, dict[str, float]]:
    """Vùng kiểm tổng quát (OOD) còn lại mỗi nhóm sau khoảng huấn luyện và khoảng đệm, trong dải phát triển 10–90, trừ
    thêm khoảng đệm sát vùng Final Test: below = max(0, lo − gap − (10 + gap)), above = max(0, (90 − gap) − hi − gap)."""
    lo_b, hi_b = POOL_BAND
    out = {}
    for g, (lo, hi) in ranges.items():
        gg = float((gap or {}).get(g, 0.0))
        out[g] = {"below": round(max(0.0, float(lo) - gg - (lo_b + gg)), 2),
                  "above": round(max(0.0, (hi_b - gg) - float(hi) - gg), 2)}
    return out


def check_filter_ranges(ranges: dict[str, list[float]],
                        gap: dict[str, float] | None = None) -> tuple[list[str], list[str]]:
    """Luật khoảng của bộ lọc DR, trả (lỗi, cảnh báo). Lỗi (chặn gửi train): số không hợp lệ, chạm vùng Final Test, khoảng
    rộng dưới 10, khoảng đệm ngoài 0–40. Cảnh báo (không chặn, spec 009 FR-003): vùng OOD còn lại sau khoảng đệm dưới 10
    đơn vị — kèm khoảng hẹp hơn gợi ý để mỗi phía còn 10. Nhóm không gửi thì không lọc nhóm đó."""
    from src.services.shelf_scope import GROUP_NAMES, MIN_TRAIN_WIDTH
    from src.services.shelf_scope import MIN_OOD as OOD
    from src.services.shelf_scope import TEST_HI as HI
    from src.services.shelf_scope import TEST_LO as LO

    errors, warnings = [], []
    space = ood_space({g: v for g, v in ranges.items() if 0 <= v[0] <= v[1] <= 100}, gap)
    for g, (lo, hi) in ranges.items():
        name = GROUP_NAMES.get(g, g)
        gg = float((gap or {}).get(g, 0.0))
        if not 0 <= gg <= 40:
            errors.append(f"{name}: khoảng đệm phải trong 0–40")
            continue
        if not 0 <= lo <= hi <= 100:
            errors.append(f"{name}: giá trị không hợp lệ")
            continue
        if lo < LO:
            errors.append(f"{name}: biên dưới {lo:g} chạm vùng Final Test [0, {LO:g}) đã khóa")
        elif lo < LO + gg:
            errors.append(f"{name}: biên dưới {lo:g} phải cách vùng Final Test ít nhất {gg:g} (từ {LO + gg:g} trở lên)")
        if hi > HI:
            errors.append(f"{name}: biên trên {hi:g} chạm vùng Final Test ({HI:g}, 100] đã khóa")
        elif hi > HI - gg:
            errors.append(f"{name}: biên trên {hi:g} phải cách vùng Final Test ít nhất {gg:g} (tới {HI - gg:g})")
        if hi - lo < MIN_TRAIN_WIDTH:
            errors.append(f"{name}: khoảng train cần rộng ít nhất {MIN_TRAIN_WIDTH:g}")
        left = space[g]["below"] + space[g]["above"]
        if left < OOD:
            side = 2 * gg + OOD  # mỗi phía: đệm train–validation + OOD + đệm sát vùng Final Test
            width = (HI - LO) - 2 * side  # khoảng rộng nhất để mỗi phía còn OOD đơn vị
            hint = ""
            if width >= MIN_TRAIN_WIDTH:
                mid = min(max((lo + hi) / 2, LO + side + width / 2), HI - side - width / 2)
                hint = f"; thu hẹp còn {mid - width / 2:g}–{mid + width / 2:g} để có vùng"
            head = ("không còn vùng kiểm tổng quát sau khoảng đệm" if left <= 0
                    else f"chỉ còn {left:g} đơn vị kiểm tổng quát sau khoảng đệm (nên ≥ {OOD:g})")
            warnings.append(f"{name}: {head}{hint}")
    return errors, warnings


def episode_scopes(files: list[str], pool_episodes: list[dict[str, Any]]) -> list[dict[str, Any] | None]:
    """Giá trị DR của từng episode trong dataset: episode thứ i là `files[i]` (thứ tự `shelf_local_select.py` liên kết
    rồi chuyển LeRobot), giá trị lấy từ `pool_index.json`. Episode không có trong kho → None (không lọc được)."""
    by_file = {e["file"]: e.get("scope") for e in pool_episodes}
    return [by_file.get(f) for f in files]


def filter_episodes(scopes: list[dict[str, Any] | None], ranges: dict[str, Any], demos: int | None = None,
                    seed: int = 0) -> dict[str, Any]:
    """Episode của dataset khớp khoảng (luật `in_ranges`); `demos` = lấy ngẫu nhiên bấy nhiêu bằng `seed` (None = lấy
    hết). Trả chỉ số episode đã sắp xếp để đưa vào `--dataset.episodes`. Episode không rõ DR không được chọn."""
    eligible = [i for i, sc in enumerate(scopes) if sc is not None and in_ranges(sc, ranges)]
    if demos is not None and demos > len(eligible):
        raise ValueError(f"dataset chỉ có {len(eligible)} episode trong khoảng đã chọn; chọn tối đa {len(eligible)}")
    pick = eligible if demos is None else random.Random(seed).sample(eligible, demos)
    return {"total": len(scopes), "known": sum(1 for sc in scopes if sc is not None), "available": len(eligible),
            "episodes": sorted(pick)}


MIN_WIDTH = 10.0


def improve_ranges(scenes: list[dict[str, Any]], pad: float = 10.0) -> dict[str, list[float]]:
    """Khoảng lọc từ các kịch bản lỗi đã chọn (như `curate_ranges` của ADR-017, nhưng để LỌC dữ liệu đã sinh): mỗi nhóm
    lấy [min − pad, max + pad] của giá trị khác cảnh chuẩn, kẹp trong 15–85 (dải phát triển 10–90 trừ chỗ cho validation
    ngoài khoảng, luật `check_ranges` cần ≥ 10 đơn vị); nhóm không đổi → 40–60. Chỉ các nhóm của bộ lọc (không có kích
    thước)."""
    buckets: dict[str, list[float]] = {g: [] for g in FILTER_GROUPS}
    for sc in scenes:
        for key, v in (sc.get("scope") or {}).items():
            g = SCOPE_GROUP.get(key)
            if g in buckets and isinstance(v, (int, float)) and float(v) != NOMINAL:
                buckets[g].append(float(v))
    lo_b, hi_b = POOL_BAND[0] + MIN_OOD / 2, POOL_BAND[1] - MIN_OOD / 2
    out: dict[str, list[float]] = {}
    for g, v in buckets.items():
        if not v:
            out[g] = [40.0, 60.0]
            continue
        lo, hi = max(lo_b, min(v) - pad), min(hi_b, max(v) + pad)
        if hi - lo < MIN_WIDTH:  # luật check_ranges: rộng ít nhất 10, vẫn trong [lo_b, hi_b]
            mid = min(max((lo + hi) / 2, lo_b + MIN_WIDTH / 2), hi_b - MIN_WIDTH / 2)
            lo, hi = mid - MIN_WIDTH / 2, mid + MIN_WIDTH / 2
        out[g] = [round(lo, 1), round(hi, 1)]
    return out


def fault_scenes(base_scenes: list[dict[str, Any]], fault: str) -> list[dict[str, Any]]:
    """Kịch bản của một suite chạy lại E01 (lỗi F0x, baseline B0x, tư thế P0x): kịch bản E01 với mã `<suite>:<mã E01>` và
    suite = <suite> (cảnh, seed, câu lệnh giữ nguyên)."""
    return [{**x, "id": f"{fault}:{x['id']}", "suite": fault} for x in base_scenes]


# ------------------------------------------------------------------------------------------------ phễu tiến độ
# Các bước của một lần gắp, theo thứ tự; mỗi bước là một cờ sim ghi trong bản ghi trial (shelf_local_sim.py).
PROGRESS_STEPS = (
    ("closed_in_shelf", "Đóng kẹp trong ô"),
    ("held_target_in_shelf", "Giữ đúng vật"),
    ("extracted_target", "Kéo ra khỏi kệ"),
    ("target_in_tote", "Vào thùng"),
)


def _median(xs: list[float]) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    m = len(xs) // 2
    return round(xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2, 2)


def progress(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Phễu tiến độ trên các trial (bản ghi sau cùng mỗi kịch bản): mỗi bước k/n, n = trial có ghi cờ đó (bản ghi thiếu
    cờ không tính là "không đạt"). Kèm trung vị thời gian đặt vật (trial đặt được) và trung vị xô lệch vật bên cạnh."""
    steps = []
    for key, label in PROGRESS_STEPS:
        seen = [t for t in trials if t.get(key) is not None]
        steps.append({"key": key, "label": label, "k": sum(1 for t in seen if t.get(key)), "n": len(seen)})
    places = [float(t["time_to_place_s"]) for t in trials if t.get("time_to_place_s") is not None]
    shifts = [float(t["max_neighbor_shift_cm"]) for t in trials if t.get("max_neighbor_shift_cm") is not None]
    return {"n": len(trials), "steps": steps, "time_to_place_median_s": _median(places),
            "neighbor_shift_median_cm": _median(shifts)}


# ------------------------------------------------------------------------------------------------ chỉ số spec 009 (US0)
# Mỗi chỉ số k/n chỉ tính trên trial CÓ đầu vào của nó: thiếu đầu vào = không vào n, không bao giờ tính là 0 (FR-S09).
EXPERT_CONTROLLER_REF = {"k": 1707, "n": 1750}  # BT bỏ vào thùng sau bàn giao của expert (dữ liệu sinh, research R2)


def _tote_run(t: dict[str, Any]) -> bool:
    """Trial chạy tới thùng. `tote: "not run"` = dừng ở bàn giao (chỉ sàng lọc): không vào n tỉ lệ thùng (FR-E05)."""
    return t.get("tote") != "not run"


def _kn(flags: list[bool | None]) -> dict[str, Any]:
    seen = [f for f in flags if f is not None]
    return _rate(sum(1 for f in seen if f), len(seen))


def _held_target(t: dict[str, Any]) -> bool | None:
    held = (t.get("telemetry") or {}).get("held")
    if held is not None:
        return any(h == t.get("target") for h in held)
    d = (t.get("fc_detail") or {}).get("FC02") or {}
    return d.get("target_held")


def _lifted_flag(t: dict[str, Any]) -> bool | None:
    det = t.get("fc_detail") or {}
    d3, d2 = det.get("FC03") or {}, det.get("FC02") or {}
    if t.get("fc_version") == "fc-v2":
        if "target_lifted" in d3:
            return bool(d3["target_lifted"])
        if d3.get("target_held") is False:
            return False
        return None
    if "target_lifted" in d2:
        return bool(d2["target_lifted"])
    if d2.get("closed_in_shelf") is False:
        return False
    return None


def handover_ok(t: dict[str, Any]) -> bool | None:
    h = t.get("handover")
    return h.get("ok") if isinstance(h, dict) else None


def funnel_v2(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Phễu 5 bước của phần việc policy: tới ô → đóng kẹp trong ô → giữ đúng vật → nhấc lên → bàn giao."""
    def reached(t):
        ins = (t.get("telemetry") or {}).get("tip_in_shelf")
        return any(ins) if ins is not None else None

    def handed(t):
        ok = handover_ok(t)
        return ok if ok is not None else t.get("extracted_target")

    steps = (("reached", reached), ("closed", lambda t: t.get("closed_in_shelf")), ("held", _held_target),
             ("lifted", _lifted_flag), ("handover", handed))
    return [{"key": key, **{k: v for k, v in _kn([f(t) for t in trials]).items() if k in ("k", "n")}}
            for key, f in steps]


def handover_rate(trials: list[dict[str, Any]], by_suite: bool = True) -> dict[str, Any] | None:
    """Chỉ số chính (FR-S06): tỉ lệ bàn giao thành công, tổng và từng suite, Wilson 95%. None khi chưa có trial chấm
    theo fc-v2 (bản ghi cũ: chấm lại trước)."""
    rows = [t for t in trials if handover_ok(t) is not None]
    if not rows:
        return None
    out = {**_kn([handover_ok(t) for t in rows]),
           "in_range_measured": any((t.get("handover") or {}).get("in_range") is not None for t in rows)}
    if by_suite:
        suites: dict[str, list[dict[str, Any]]] = {}
        for t in rows:
            suites.setdefault(t.get("suite") or "-", []).append(t)
        out["by_suite"] = {s: _kn([handover_ok(t) for t in xs]) for s, xs in suites.items()}
    return out


def side_effect_rates(trials: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Tác dụng phụ: va kệ (FC04, cảnh báo — không đổi kết quả) và xô vật bên cạnh (FC06, lỗi)."""
    out = {}
    for key, role in (("FC04", "warning"), ("FC06", "failure")):
        flags = [(t.get("fc") or {}).get(key) for t in trials]
        kn = _kn(flags)
        out[key] = {"k": kn["k"], "n": kn["n"], "role": role}
    return out


def in_vs_ood(trials: list[dict[str, Any]], ranges: dict[str, Any] | None, gap: dict[str, float] | None,
              exclude_seeds: set[int] | None = None) -> dict[str, Any] | None:
    """Tỉ lệ thành công trong khoảng huấn luyện và ngoài khoảng (FR-S09 chỉ số 6); trial trong khoảng đệm và trial trùng
    seed train không tính. None khi không biết khoảng huấn luyện."""
    if not ranges:
        return None
    by: dict[str, list[bool]] = {"id": [], "ood": []}
    gap_n = overlap = 0
    for t in trials:
        if t.get("split", "dev") != "dev" or not t.get("scenario"):
            continue
        if seed_overlaps(t, exclude_seeds):
            overlap += 1
            continue
        lab = label_scenario(t.get("scope"), ranges, "dev", gap)
        if lab == "gap":
            gap_n += 1
        elif lab in by:
            by[lab].append(bool(t.get("success")))
    return {"in": _kn(by["id"]) if by["id"] else None, "ood": _kn(by["ood"]) if by["ood"] else None,
            "gap_runs_excluded": gap_n, "seed_overlap": overlap}


def timing_summary(trials: list[dict[str, Any]]) -> dict[str, Any] | None:
    out = {f"{k}_median": _median([float(t[k]) for t in trials if t.get(k) is not None])
           for k in ("wall_s", "sim_s", "infer_s")}
    return out if any(v is not None for v in out.values()) else None


def _rotate_inv(q, v) -> list[float]:
    """v trong hệ dụng cụ: Rᵀ·v với R từ quaternion wxyz."""
    w, x, y, z = (float(a) for a in q)
    n = (w * w + x * x + y * y + z * z) ** 0.5 or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    r = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    return [sum(r[i][j] * v[i] for i in range(3)) for j in range(3)]


def grasp_offset_mm(trials: list[dict[str, Any]], close_cmd_m: float = 0.01) -> dict[str, Any] | None:
    """Độ lệch tâm vật so với tâm má kẹp lúc đóng kẹp lần đầu trong ô (mm, hệ dụng cụ; độ lớn). None khi chưa trial nào
    có tư thế đầu kẹp (bản ghi trước spec 009)."""
    vals = []
    for t in trials:
        tel = t.get("telemetry") or {}
        tip, quat, pos = tel.get("tip_pos"), tel.get("tip_quat"), tel.get("target_pos")
        cmd, ins = tel.get("grip_cmd"), tel.get("tip_in_shelf")
        if not (tip and quat and pos and cmd and ins):
            continue
        i = next((j for j, (c, s) in enumerate(zip(cmd, ins)) if s and c < close_cmd_m), None)
        if i is None or i >= min(len(tip), len(quat), len(pos)):
            continue
        off = _rotate_inv(quat[i], [float(pos[i][a]) - float(tip[i][a]) for a in range(3)])
        vals.append(1000.0 * sum(c * c for c in off) ** 0.5)
    if not vals:
        return None
    return {"median": _median(vals), "p90": round(_pctl(vals, 0.9), 2), "n": len(vals)}


def controller_after_handover(trials: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Bộ điều khiển bỏ vào thùng sau một lần bàn giao tốt (trong vùng expert): vào thùng ÷ bàn giao trong vùng, kèm mốc
    của expert. None khi chưa đo được vùng bàn giao (chưa có tư thế đầu kẹp hoặc file vùng expert)."""
    rows = [t for t in trials if (t.get("handover") or {}).get("in_range") is True and _tote_run(t)]
    if not rows:
        return None
    return {**_kn([bool(t.get("target_in_tote")) for t in rows]), "expert": dict(EXPERT_CONTROLLER_REF)}


def stopped_suites(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Suite dừng sớm theo vòng (dòng `suite_stop` của sim): cận trên Wilson đã dưới ngưỡng nên tính là Không đạt (bảng
    vẫn giữ `state` gộp của suite; kết luận Noise Check đọc danh sách này)."""
    out = {}
    for t in trials:
        if t.get("suite_stop"):
            up = float(t.get("upper", 0.0))
            out[t["suite_stop"]] = {
                "suite": t["suite_stop"], "k": int(t.get("k", 0)), "n": int(t.get("n", 0)), "upper": up,
                "threshold": t.get("threshold"), "status": "Không đạt",
                "note": f"dừng sớm sau {int(t.get('n', 0))} lần (cận trên Wilson {up * 100:.0f}% < ngưỡng)"}
    return list(out.values())
