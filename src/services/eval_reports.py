"""Báo cáo đánh giá theo protocol (spec 003, data-model §5): tổng hợp kết quả suite, xếp mảng yếu, xuất Markdown.

Đọc thư mục `<STUDIO_DATA_ROOT>/results/evalproto/<report_id>/` (`plan.json`, `suites/<suite>.json`). Mọi số (tỉ lệ,
Wilson, mức sụt so với suite chuẩn, trung bình theo nhóm) tính ở đây, frontend không tự tính (constitution III).
"""

from __future__ import annotations

import json
from pathlib import Path

from src.models.eval_protocol import Protocol
from src.services.eval_protocol import validate
from src.services.studio_indexer import wilson

LABEL_SIM = "Kết quả trong sim; không suy ra tỉ lệ ngoài thật."
LABEL_PROXY = "Yếu tố chèn giữa sim và model là xấp xỉ 2D của hiện tượng vật lý (độ sáng ảnh ≈ ánh sáng cảnh, dịch khung ≈ lệch camera)."
LABEL_FEW = "Suite dưới {n} lần thử: chưa đủ lần thử để kết luận; chỉ dùng để tìm mảng yếu."
GROUP_VI = {"visual": "thị giác", "control": "điều khiển", "physics": "vật lý", "layout": "bố cục", "language": "ngôn ngữ"}


def suite_result(name: str, episodes: list[dict], *, kind: str, sim_kind: str, min_conclusive: int,
                 expected: int, skipped_reason: str | None = None, extra: dict | None = None) -> dict:
    """Kết quả một suite từ các dòng JSONL của sim (mỗi seed lấy dòng mới nhất)."""
    if skipped_reason:
        return {"suite": name, "kind": kind, "skipped_reason": skipped_reason, "n": 0, "k": 0, "rate": None,
                "wilson95": None, "complete": False, "conclusive": False, "sim_kind": sim_kind, **(extra or {})}
    n, k = len(episodes), sum(bool(e.get("success")) for e in episodes)
    rejected = sum(int(e.get("rejected_layouts") or 0) for e in episodes)
    return {"suite": name, "kind": kind, "n": n, "k": k, "rate": round(k / n, 4) if n else None,
            "wilson95": list(wilson(k, n)) if n else None, "rejected": rejected, "complete": n >= expected,
            "conclusive": n >= min_conclusive, "sim_kind": sim_kind, "skipped_reason": None, **(extra or {})}


def _factor_meta(p: Protocol) -> dict[str, dict]:
    meta = {f.name: {"group": f.group, "common": f.common, "where": f.where} for f in p.factors}
    for c in p.categorical_suites:
        meta[c.name] = {"group": c.group, "common": False, "where": "sim"}
    return meta


def summarize(report_dir: Path, protocol: Protocol, running: bool | None = None) -> dict:
    """`running`: trạng thái chạy do người gọi biết chắc (vd job đã kết thúc → False, spec 004 Q08); None = theo cờ
    `running` trong plan.json (runner ghi; có thể kẹt `true` khi tiến trình bị kết thúc cưỡng bức)."""
    plan = json.loads((report_dir / "plan.json").read_text(encoding="utf-8"))
    is_running = bool(plan.get("running")) if running is None else running
    suites = []
    for s in plan["suites"]:
        f = report_dir / "suites" / f"{s['name']}.json"
        if f.is_file():
            suites.append(json.loads(f.read_text(encoding="utf-8")))
        else:
            suites.append({"suite": s["name"], "kind": s["kind"], "n": 0, "k": 0, "rate": None, "wilson95": None,
                           "complete": False, "conclusive": False, "skipped_reason": s.get("skipped_reason"),
                           "pending": s.get("skipped_reason") is None})
    by_name = {s["suite"]: s for s in suites}
    nominal = (by_name.get("nominal") or {}).get("rate")
    meta = _factor_meta(protocol)
    for s in suites:
        s["drop_vs_nominal"] = round(nominal - s["rate"], 4) if nominal is not None and s["rate"] is not None else None
        name = s["suite"]
        if s["kind"] == "ood":
            m = meta.get(name.removeprefix("ood_"), {})
            s.update(factor=name.removeprefix("ood_"), group=m.get("group"), common=m.get("common"), where=m.get("where"))
        elif s["kind"] == "categorical":
            m = meta.get(name, {})
            s.update(factor=name, group=m.get("group"), common=False, where="sim")
        elif s["kind"] == "language":
            s.update(factor=name, group="language", common=True, where="proxy")
    singles = [s for s in suites if s["kind"] in ("ood", "categorical", "language") and s["drop_vs_nominal"] is not None]
    weakest = sorted(singles, key=lambda s: -s["drop_vs_nominal"])
    groups: dict[str, dict] = {}
    for s in singles:
        kind = "chung" if s["common"] else "riêng task"
        for key, detail in ((f"{kind} · {GROUP_VI.get(s['group'], s['group'])}", True),
                            ("chung (mọi task)" if s["common"] else "riêng task", False)):
            g = groups.setdefault(key, {"suites": 0, "drops": [], "rates": [], "kind": kind, "detail": detail})
            g["suites"] += 1
            g["drops"].append(s["drop_vs_nominal"])
            g["rates"].append(s["rate"])
    # mean_rate: tỉ lệ trung bình các suite một nhiễu của nhóm (để so với suite chuẩn trên cùng thang, biểu đồ cột)
    group_rows = [{"group": k, "kind": v["kind"], "detail": v["detail"], "suites": v["suites"],
                   "mean_rate": round(sum(v["rates"]) / len(v["rates"]), 4),
                   "mean_drop": round(sum(v["drops"]) / len(v["drops"]), 4), "max_drop": round(max(v["drops"]), 4)}
                  for k, v in groups.items()]
    group_rows.sort(key=lambda g: -g["mean_drop"])
    done = sum(1 for s in suites if s.get("complete"))
    runnable = sum(1 for s in suites if not s.get("skipped_reason"))
    issues = [i.model_dump() for i in validate(protocol) if i.level == "warning"]
    min_c = plan.get("min_conclusive", protocol.levels.min_conclusive)
    labels = [LABEL_SIM, LABEL_PROXY, LABEL_FEW.format(n=min_c)]
    if plan.get("sim_kind") == "demo":
        labels.append("Chạy bằng bản sim demo (chưa đồng nhất với sim gốc của task).")
    if plan.get("illustrative"):
        labels.insert(0, f"DỮ LIỆU MINH HỌA: {plan['illustrative']}")
    return {
        "report_id": plan["report_id"], "task_id": plan["task_id"], "protocol_version": plan["protocol_version"],
        "model_id": plan["model_id"], "policy_type": plan.get("policy_type"), "uses_language": plan.get("uses_language"),
        "level": plan["level"], "sim_kind": plan.get("sim_kind"), "created": plan.get("created"),
        "status": "complete" if done == runnable else ("running" if is_running else "partial"),
        "suites_done": done, "suites_total": runnable, "nominal_rate": nominal, "suites": suites,
        "weakest": [{"suite": s["suite"], "group": s.get("group"), "common": s.get("common"),
                     "rate": s["rate"], "drop_vs_nominal": s["drop_vs_nominal"]} for s in weakest[:5]],
        "groups": group_rows, "warnings": issues, "labels": labels, "min_conclusive": min_c,
    }


def write_report(report_dir: Path, protocol: Protocol) -> dict:
    """Chỉ lưu `report.json`; Markdown sinh khi tải (`GET .../report.md`) để một nguồn dữ liệu, đổi định dạng không
    phải sinh lại file cũ."""
    rep = summarize(report_dir, protocol)
    (report_dir / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------------------------------------- Markdown
def _pct(x) -> str:
    return "—" if x is None else f"{100 * x:.0f}%"


def _ci(w) -> str:
    return "—" if not w else f"{100 * w[0]:.0f}–{100 * w[1]:.0f}%"


def _mermaid_bars(title: str, labels: list[str], rates: list[float], nominal: float) -> list[str]:
    """Biểu đồ cột ngang Mermaid (xychart): tỉ lệ (%) mỗi mục + đường suite chuẩn. Hiển thị trên GitHub / VS Code."""
    names = ", ".join(f'"{x}"' for x in labels)
    vals = ", ".join(f"{100 * r:.0f}" for r in rates)
    nom = ", ".join(f"{100 * nominal:.0f}" for _ in labels)
    return ["```mermaid", "xychart-beta horizontal", f'    title "{title}"', f"    x-axis [{names}]",
            '    y-axis "Tỉ lệ thành công (%)" 0 --> 100', f"    bar [{vals}]", f"    line [{nom}]", "```"]


def _mermaid_charts(rep: dict) -> list[str]:
    nominal = rep.get("nominal_rate")
    singles = sorted((s for s in rep["suites"] if s["kind"] in ("ood", "categorical", "language") and s["rate"] is not None),
                     key=lambda s: s["rate"])
    detail = sorted((g for g in rep["groups"] if g.get("detail") and g.get("mean_rate") is not None),
                    key=lambda g: g["mean_rate"])
    if nominal is None or not singles:
        return []
    out = ["", "## Biểu đồ: từng nhiễu so với suite chuẩn", "",
           f"Cột = tỉ lệ thành công của suite một nhiễu (yếu nhất trên cùng); đường = suite chuẩn ({_pct(nominal)}).", ""]
    out += _mermaid_bars("Từng nhiễu so với suite chuẩn", [s["suite"] for s in singles], [s["rate"] for s in singles],
                         nominal)
    if detail:
        out += ["", "## Biểu đồ: trung bình theo nhóm nhiễu (chung / riêng task)", "",
                "Cột = tỉ lệ trung bình các suite một nhiễu trong nhóm; đường = suite chuẩn.", ""]
        out += _mermaid_bars("Trung bình theo nhóm", [g["group"] for g in detail], [g["mean_rate"] for g in detail],
                             nominal)
    return out


def to_markdown(rep: dict) -> str:
    """Báo cáo để tải về (contracts/api.md `GET /api/eval-reports/{id}/report.md`); không có đường dẫn máy chủ."""
    lines = [f"# Báo cáo đánh giá theo nhiễu: {rep['model_id']} trên {rep['task_id']}", ""]
    lines += [f"> {x}" for x in rep["labels"]] + [""]
    lines += ["| Mục | Giá trị |", "|---|---|",
          f"| Báo cáo | `{rep['report_id']}` |", f"| Model / loại policy | `{rep['model_id']}` / {rep.get('policy_type')} |",
          f"| Task / protocol | `{rep['task_id']}` / v{rep['protocol_version']} |",
          f"| Sim | {rep.get('sim_kind')} |", f"| Mức kỹ | {rep['level']} |",
          f"| Trạng thái | {rep['status']} ({rep['suites_done']}/{rep['suites_total']} suite) |",
          f"| Suite chuẩn | {_pct(rep['nominal_rate'])} |", ""]
    lines += ["## Mảng yếu nhất (theo mức sụt so với suite chuẩn)", "",
          "| # | Suite | Nhóm | Chung / riêng | Tỉ lệ | Sụt |", "|---|---|---|---|---|---|"]
    for i, w in enumerate(rep["weakest"], 1):
        lines.append(f"| {i} | `{w['suite']}` | {GROUP_VI.get(w['group'], w['group'])} | "
                 f"{'chung' if w['common'] else 'riêng task'} | {_pct(w['rate'])} | {_pct(w['drop_vs_nominal'])} |")
    lines += _mermaid_charts(rep)
    lines += ["", "## Theo nhóm nhiễu", "",
              "| Nhóm | Số suite | Tỉ lệ trung bình | Sụt trung bình | Sụt lớn nhất |", "|---|---|---|---|---|"]
    for g in rep["groups"]:
        lines.append(f"| {g['group']} | {g['suites']} | {_pct(g.get('mean_rate'))} | {_pct(g['mean_drop'])} | "
                     f"{_pct(g['max_drop'])} |")
    lines += ["", "## Tất cả suite", "", "| Suite | Loại | Lần thử | Thành công | Tỉ lệ | Wilson 95% | Kết luận được |",
          "|---|---|---|---|---|---|---|"]
    for s in rep["suites"]:
        if s.get("skipped_reason"):
            lines.append(f"| `{s['suite']}` | {s['kind']} | — | — | bỏ qua | — | {s['skipped_reason']} |")
            continue
        lines.append(f"| `{s['suite']}` | {s['kind']} | {s['n']} | {s['k']} | {_pct(s['rate'])} | {_ci(s['wilson95'])} | "
                 f"{'có' if s['conclusive'] else 'chưa đủ lần thử'} |")
    if rep["warnings"]:
        lines += ["", "## Cảnh báo của protocol", ""]
        lines += [f"- `{w['code']}`{' (' + w['factor'] + ')' if w.get('factor') else ''}: {w['reason']}. "
              f"Bước nên làm: {w['next_step']}." for w in rep["warnings"]]
    return "\n".join(lines) + "\n"
