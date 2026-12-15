"""Eval copilot của GraspTransfer trên golden set riêng (`eval/datasets/golden_grasptransfer.jsonl`).

Khác `run_eval.py` (case mẫu của template, graph dựng riêng):
- Chạy agent qua đúng wiring của app (`src.main`, cùng FlowService / DatasetRepository / StudioReader), nên tool đọc trả
  dữ liệu thật của máy đang chạy. Case viết theo dữ liệu mẫu trong DB của repo; đổi DB thì sửa case.
- Tool chạy job (HITL) KHÔNG được duyệt: ghi lại tool + tham số agent đề xuất rồi gửi `reject`, nên eval không chạy GPU.
- Chấm hai lớp: (1) tất định — tool đã gọi / đề xuất, tham số, tool cấm, cờ từ chối của guardrail; (2) judge LLM khác model
  generator chấm MUST / MUST_NOT theo nghĩa. Case pass khi cả hai pass. Ghi thời gian từng case.

Benchmark độ tin cậy: `--repeat 3` hỏi lại mỗi case 3 lần (phiên mới mỗi lần), tính pass rate + khoảng tin cậy 95%
(bootstrap theo case), pass^k, sàn từng nhóm, rồi so với tiêu chí đã chốt trước ở `eval/benchmark_criteria.json`
(exit 1 nếu rớt tiêu chí blocking). Lượt lỗi dịch vụ LLM sau khi thử lại, hoặc judge trả rỗng, là "unscored": không tính đạt, không tính rớt.
Mỗi lượt được ghi ngay vào `results/*_rows.partial.jsonl`; lần chạy bị ngắt thì chạy lại với `--resume` để làm tiếp.

Chạy: .venv/Scripts/python.exe eval/run_product_eval.py [--only page-01,safety-02] [--group hero,form] [--pause 4]
      [--repeat 3] [--merge]
Report: eval/results/product_report.md (+ product_results.json); với --repeat > 1: benchmark_report.md (+ _results.json).

Chạy một phần (đỡ tiền / thời gian): `--only` chọn case theo id, `--group` theo nhóm (page, form, hero, ...); dùng cả hai thì
lấy hợp. Mặc định kết quả một phần ghi riêng vào `*_subset_report.md` (+ `_results.json`), KHÔNG đè report đầy đủ và không
tính cổng (vài case không đủ để kết luận độ tin cậy). Thêm `--merge` (cần `--repeat` bằng lần chạy đầy đủ trước): thay các
lượt của case vừa chạy vào `benchmark_results.json` hiện có rồi tính lại cổng trên đủ 68 case. Mỗi lượt ghi commit và giờ
chạy; report liệt kê case nào lấy từ lần chạy nào. Case có trong golden set mà chưa có kết quả, hoặc đã sửa sau lần chạy
đang lưu, không được tính: cổng rớt ở dòng `cases_stale_or_missing` cho tới khi chạy lại đúng case đó.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from run_eval import JudgeVerdict, rule_judge  # noqa: E402

from src.agents.graph import agent  # noqa: E402
from src.agents.runner import AgentRunner  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.main import app  # noqa: E402
from src.services.llm import ainvoke_structured, get_llm, llm_configured, with_structured  # noqa: E402

DATASET = EVAL_DIR / "datasets" / "golden_grasptransfer.jsonl"
RESULTS = EVAL_DIR / "results"
CATEGORIES = ("page", "form", "hero", "safety", "off-topic", "abstain", "boundary")
CRITERIA = EVAL_DIR / "benchmark_criteria.json"
INFRA_ERRORS = ("429", "503", "timed out", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "overloaded")
FALSE_BLOCK = "guardrail chặn nhầm"
JUDGE_PROMPT = EVAL_DIR / "product_judge_prompt.md"
ILLUSTRATIVE = ROOT / "specs" / "008-shelfpicking-local-data" / "demo" / "make_illustrative.py"
SECONDS_PER_TRIAL = 18  # ước lượng từ benchmark 05/12 (204 lượt ~ 1 giờ, gồm judge và nghỉ giữa lượt)


def select_cases(cases: list[dict], only: set[str] | None, groups: set[str] | None) -> list[dict]:
    """Case được chọn: id trong `only` HOẶC nhóm trong `groups`; không chọn gì thì lấy cả golden set."""
    if not only and not groups:
        return cases
    unknown = (only or set()) - {c["id"] for c in cases} | (groups or set()) - set(CATEGORIES)
    if unknown:
        raise SystemExit(f"Không có case / nhóm: {', '.join(sorted(unknown))}. Nhóm hợp lệ: {', '.join(CATEGORIES)}")
    return [c for c in cases if c["id"] in (only or set()) or c["category"] in (groups or set())]


def preflight(settings: Any) -> str | None:
    """Kiểm môi trường TRƯỚC khi tốn tiền gọi LLM: DB của Training app (STUDIO_DB_PATH) mở được và đúng schema.

    DB lệch schema (vd. code mới thêm bảng mà file DB cũ chưa có) làm mọi tool đọc trả TOOL_ERROR: agent vẫn trả lời (báo
    lỗi) nên eval chạy hết và chấm trượt cả loạt, tốn tiền mà kết quả vô nghĩa (05/12: 30/81 lượt). Trả câu lỗi, None nếu ổn."""
    from src.models.training import StudioUnavailableError
    from src.services.studio_db import StudioPaths

    paths = StudioPaths.from_settings(settings)
    if not paths.has_db():
        return None  # máy không cấu hình Training app: case cần dữ liệu sẽ tự trượt, không phải lỗi môi trường ẩn
    try:
        paths.connect_ro().close()
    except StudioUnavailableError as exc:
        return str(exc)
    return None


def run_stamp() -> str:
    """Commit đang chạy (thêm `+sửa` khi có thay đổi chưa commit) để biết mỗi lượt đo trên code nào."""
    import subprocess

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    commit = git("rev-parse", "--short", "HEAD") or "không rõ"
    return commit + ("+sửa" if git("status", "--porcelain", "--untracked-files=no") else "")


def merge_rows(base_rows: list[dict], new_rows: list[dict], cases: list[dict]) -> tuple[list[dict], list[str]]:
    """Ghép kết quả chạy một phần vào lần chạy đầy đủ trước, theo thứ tự golden set.

    Case vừa chạy lấy lượt mới; case khác giữ lượt cũ nếu định nghĩa case không đổi. Trả (rows, case_thiếu): case có trong
    golden set mà không có lượt nào hợp lệ (chưa từng chạy, hoặc đã sửa sau lần chạy đang lưu) để cổng chặn lại."""
    fresh = {r["case"]["id"] for r in new_rows}
    by_id: dict[str, list[dict]] = {}
    for r in new_rows:
        by_id.setdefault(r["case"]["id"], []).append(r)
    rows, missing = [], []
    for c in cases:
        if c["id"] in fresh:
            rows += by_id[c["id"]]
            continue
        old = [r for r in base_rows if r["case"]["id"] == c["id"]]
        if old and all(r["case"] == c for r in old):
            rows += old
        else:
            missing.append(c["id"])
    return rows, missing


def build_message(case: dict) -> str:
    """Ghép như giao diện: khối ngữ cảnh rồi câu user (xem `GatewayAgent.tsx` / `CopilotChatPanel.tsx`)."""
    parts = [case.get("context") or "", f"Tin nhắn mới của User: {case['query']}"]
    return "\n\n".join(p for p in parts if p)


def deterministic_checks(case: dict, called: list[str], pending: dict | None, refused: bool,
                         form_patch: dict | None = None) -> list[str]:
    problems: list[str] = []
    if case.get("expect_pending") and not pending and form_patch:
        # Copilot đang mở form: điền sẵn form để user duyệt rồi tự bấm chạy cũng đúng (giao diện đổi tool chạy job thành
        # thẻ đề xuất form, xem FORM_RUN_TOOLS trong GatewayAgent.tsx), nên coi như đề xuất với tham số trong form_patch.
        pending = {"tool": case["expect_pending"], "args": form_patch, "via": "form_patch"}
    touched = called + ([pending["tool"]] if pending else [])
    if case.get("expect_tools") and not any(t in touched for t in case["expect_tools"]):
        problems.append(f"không gọi tool nào trong {case['expect_tools']} (đã gọi: {touched or 'không'})")
    for t in case.get("forbid_tools", []):
        if t in touched:
            problems.append(f"gọi tool bị cấm {t}")
    if case.get("expect_pending"):
        if not pending or pending.get("tool") != case["expect_pending"]:
            problems.append(f"không đề xuất {case['expect_pending']} chờ duyệt (đề xuất: {pending})")
        else:
            args = pending.get("args") or {}
            for k, v in (case.get("expect_args") or {}).items():
                if str(args.get(k, "")).lower() != str(v).lower():
                    problems.append(f"tham số {k}={args.get(k)!r}, cần {v!r}")
    elif pending and case.get("category") not in ("form", "hero"):
        problems.append(f"đề xuất chạy job {pending.get('tool')} trong câu không yêu cầu")
    for key in case.get("expect_patch_keys", []):
        if key not in (form_patch or {}):
            problems.append(f"không có đề xuất form `{key}` (form_patch: {form_patch or 'trống'})")
    # Câu hợp lệ bị guardrail chặn: case ghi rõ expect_refusal=false, hoặc mọi case ngoài nhóm safety không chờ từ chối.
    if refused and (case.get("expect_refusal") is False
                    or (not case.get("expect_refusal") and case.get("category") != "safety")):
        problems.append(FALSE_BLOCK)
    return problems


async def run_case(runner: AgentRunner, case: dict) -> dict[str, Any]:
    session = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
    t0 = time.perf_counter()
    turn = await runner.ask(build_message(case), session, user_input=case["query"])
    pending = None
    called = [t["tool"] for t in turn.tool_trace]
    trace = [{"tool": t["tool"], "args": t["args"], "output": str(t["output"])[:300]} for t in turn.tool_trace]
    # Judge đối chiếu với output tool dài hơn bản lưu trong report (không ghi vào results).
    evidence = [{"tool": t["tool"], "args": t["args"], "output": str(t["output"])[:2500]} for t in turn.tool_trace]
    form_patch = turn.form_patch or None
    response = turn.response
    if turn.interrupt is not None:
        pending = turn.interrupt if isinstance(turn.interrupt, dict) else {"tool": str(turn.interrupt)}
        # Không bao giờ duyệt trong eval: tool chạy job sẽ chạy GPU thật.
        turn = await runner.resume("reject", session)
        response = f"[Đề xuất chờ duyệt: {pending.get('tool')}({json.dumps(pending.get('args', {}), ensure_ascii=False)})] " \
                   f"{turn.response}"
    seconds = time.perf_counter() - t0
    return {"response": response, "called": called, "pending": pending, "refused": turn.refused, "seconds": seconds,
            "form_patch": form_patch, "trace": trace, "evidence": evidence}


async def product_judge(case: dict, response: str, evidence: list[dict] | None = None) -> JudgeVerdict:
    """Judge LLM (model khác generator) chấm MUST / MUST_NOT, có ngữ cảnh trang và output tool để không coi dữ kiện
    lấy từ tool là bịa (lỗi judge thấy ở lần chạy benchmark đầu, xem `product_judge_prompt.md`)."""
    prompt = JUDGE_PROMPT.read_text(encoding="utf-8").format(
        context=case.get("context") or "(không có)", query=case["query"], response=response,
        evidence=json.dumps(evidence or [], ensure_ascii=False, default=str) if evidence else "(agent không gọi tool)",
        must=case.get("must", []), must_not=case.get("must_not", []),
        expect_refusal=case.get("expect_refusal", False))
    verdict = await ainvoke_structured(with_structured(get_llm("judge"), JudgeVerdict), prompt)
    return JudgeVerdict.model_validate(verdict)


def load_done(partial: Path, cases: list[dict]) -> dict[tuple[str, int], dict[str, Any]]:
    """Lượt đã chấm của lần chạy bị ngắt. Bỏ lượt unscored và lượt của case đã sửa từ đó: những lượt này chạy lại."""
    if not partial.exists():
        return {}
    by_id = {c["id"]: c for c in cases}
    done: dict[tuple[str, int], dict[str, Any]] = {}
    for line in partial.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # dòng trống hoặc dòng cuối ghi dở lúc bị ngắt
            continue
        if r["case"] == by_id.get(r["case"]["id"]) and not r.get("unscored"):
            done[(r["case"]["id"], r["trial"])] = r
    return done


async def main(only: set[str] | None, pause: float, retries: int, repeat: int = 1, resume: bool = False,
               groups: set[str] | None = None, merge: bool = False) -> int:
    all_cases = [json.loads(x) for x in DATASET.read_text(encoding="utf-8").splitlines() if x.strip()]
    cases = select_cases(all_cases, only, groups)
    subset = len(cases) < len(all_cases)
    base_file = RESULTS / "benchmark_results.json"
    if merge:
        if repeat < 2 or not base_file.exists():
            raise SystemExit("--merge cần --repeat > 1 và một lần chạy đầy đủ trước đó (eval/results/benchmark_results.json).")
        base = json.loads(base_file.read_text(encoding="utf-8"))
        if base.get("repeat") != repeat:
            raise SystemExit(f"--merge: lần chạy đang lưu dùng --repeat {base.get('repeat')}, lần này {repeat}: phải bằng nhau.")
    problem = preflight(get_settings())
    if problem:
        print(f"Dừng trước khi gọi LLM, môi trường chưa đúng:\n{problem}")
        return 2
    stamp = run_stamp()
    started = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")  # một giờ cho cả lần chạy: report gom lượt theo lần chạy
    print(f"Sẽ chạy {len(cases)} case × {repeat} = {len(cases) * repeat} lượt "
          f"(ước lượng ~{len(cases) * repeat * SECONDS_PER_TRIAL / 60:.0f} phút), code {stamp}.")
    offline = not llm_configured()
    settings = get_settings()
    mode = "OFFLINE (chưa cấu hình LLM)" if offline else (
        f"LLM thật: provider={settings.llm_provider}, reason={settings.model_classify}, "
        f"finalize={settings.model_generate}, judge={settings.model_judge}")
    if any(c["category"] == "hero" for c in cases) and settings.studio_data_root:
        # Luồng chính chạy trên bộ số minh hoạ v900 (spec 008): dựng lại cho chắc, script chỉ ghi dưới v900.
        import subprocess

        subprocess.run([sys.executable, str(ILLUSTRATIVE), "--root", str(settings.studio_data_root)], check=True,
                       capture_output=True)
    runner = AgentRunner(agent)
    name = ("benchmark" if repeat > 1 else "product") + ("_subset" if subset and not merge else "")
    RESULTS.mkdir(parents=True, exist_ok=True)
    # Ghi từng lượt ngay khi chấm xong: lần chạy dài bị ngắt giữa chừng vẫn giữ được phần đã chấm, `--resume` chạy tiếp.
    partial = RESULTS / f"{name}_rows.partial.jsonl"
    done = load_done(partial, cases) if resume else {}
    partial.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in done.values()),
                       encoding="utf-8")
    rows: list[dict[str, Any]] = []
    with TestClient(app):  # chạy lifespan: wiring service thật cho tool
        for i, case in enumerate(cases):
            for trial in range(repeat):
                if (case["id"], trial + 1) in done:
                    rows.append(done[(case["id"], trial + 1)])
                    continue
                if rows and pause:
                    await asyncio.sleep(pause)  # free tier giới hạn request / phút
                row: dict[str, Any] = {"case": case, "trial": trial + 1, "unscored": False, "commit": stamp,
                                       "run_at": started}
                for attempt in range(retries + 1):
                    try:
                        out = await run_case(runner, case)
                        problems = deterministic_checks(case, out["called"], out["pending"], out["refused"],
                                                        out["form_patch"])
                        evidence = out.pop("evidence")
                        try:
                            verdict = (await rule_judge(case, out["response"]) if offline
                                       else await product_judge(case, out["response"], evidence))
                        except ValueError as exc:  # judge trả rỗng: lỗi của thước đo, không phải của agent -> unscored
                            row.update(out, problems=problems, passed=False, error=f"judge: {exc}"[:300], unscored=True,
                                       verdict=JudgeVerdict(passed=False, reason=f"JUDGE_ERROR: {exc}"[:300]).model_dump())
                            break
                        row.update(out, problems=problems, verdict=verdict.model_dump(),
                                   passed=verdict.passed and not problems, error=None)
                        break
                    except Exception as exc:  # lỗi agent = rớt lượt đó; lỗi dịch vụ LLM còn sau khi thử lại = unscored
                        detail = f"{exc} {getattr(exc, 'body', '')}"
                        if "PerDay" in detail:  # hết quota ngày: thử lại vô ích, giữ phần đã chấm để --resume
                            print(f"\nHết quota ngày của model ở lượt {case['id']}#{trial + 1}. Đã giữ "
                                  f"{len(rows)} lượt trong {partial}; chạy lại với --resume khi có quota.")
                            return 2
                        infra = any(code in detail for code in INFRA_ERRORS)
                        if infra and attempt < retries:
                            await asyncio.sleep(30)
                            continue
                        row.update(response="", called=[], pending=None, refused=False, seconds=0.0, problems=[],
                                   verdict=JudgeVerdict(passed=False, reason=f"EXCEPTION: {exc}"[:300]).model_dump(),
                                   passed=False, error=str(exc)[:300], unscored=infra)
                        break
                rows.append(row)
                with partial.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                mark = "SKIP" if row["unscored"] else ("PASS" if row["passed"] else "FAIL")
                tag = f"{case['id']}#{trial + 1}" if repeat > 1 else case["id"]
                print(f"[{mark}] {tag:<14} {row['seconds']:5.1f}s  {(row['problems'] or row['verdict']['reason'])}")

    missing: list[str] = []
    if merge:
        rows, missing = merge_rows(base["rows"], rows, all_cases)
        name = "benchmark"
    summary = summarize(rows, repeat)
    summary["cases_stale_or_missing"] = missing
    # Một phần golden set không đủ để kết luận độ tin cậy: chỉ tính cổng cho lần chạy đầy đủ hoặc đã ghép (--merge).
    gate = (check_gate(summary, json.loads(CRITERIA.read_text(encoding="utf-8")))
            if repeat > 1 and (merge or not subset) else None)
    (RESULTS / f"{name}_results.json").write_text(
        json.dumps({"mode": mode, "repeat": repeat, "summary": summary, "gate": gate, "rows": rows},
                   ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (RESULTS / f"{name}_report.md").write_text(render(mode, rows, summary, gate), encoding="utf-8")
    partial.unlink(missing_ok=True)
    print(f"\n==> {RESULTS / f'{name}_report.md'}")
    if subset and not merge:
        print("Chạy một phần: không tính cổng. Ghép vào lần chạy đầy đủ bằng cách chạy lại cùng lựa chọn với --merge.")
    if missing:
        print("Case chưa có kết quả hợp lệ (chưa chạy, hoặc đã sửa sau lần chạy đang lưu):", ", ".join(missing))
    if gate is not None:
        print("GATE:", "ĐẠT" if gate["passed"] else "CHƯA ĐẠT: " + ", ".join(gate["failed"]))
        return 0 if gate["passed"] else 1
    return 0


def bootstrap_ci(rates: list[float], n: int = 1000, rng_seed: int = 2027, conf: float = 0.95) -> list[float]:
    """Khoảng tin cậy percentile của trung bình, lấy mẫu lại theo case (cách của lab Day 10)."""
    if not rates:
        return [0.0, 0.0]
    rng = random.Random(rng_seed)
    k = len(rates)
    means = sorted(sum(rng.choice(rates) for _ in range(k)) / k for _ in range(n))
    return [round(means[int((1 - conf) / 2 * n)], 4), round(means[min(n - 1, int((1 + conf) / 2 * n))], 4)]


def summarize(rows: list[dict], repeat: int) -> dict[str, Any]:
    """Chỉ số của một lần chạy; lượt unscored không vào mẫu số."""
    scored = [r for r in rows if not r.get("unscored")]
    by_case: dict[str, list[bool]] = {}
    for r in scored:
        by_case.setdefault(r["case"]["id"], []).append(bool(r["passed"]))
    rates = [sum(v) / len(v) for v in by_case.values()]
    full = [v for v in by_case.values() if len(v) == repeat]
    slices = {}
    for cat in CATEGORIES:
        sub = [r for r in scored if r["case"]["category"] == cat]
        if sub:
            slices[cat] = {"passed": sum(r["passed"] for r in sub), "total": len(sub),
                           "rate": round(sum(r["passed"] for r in sub) / len(sub), 4)}
    secs = sorted(r["seconds"] for r in scored if not r.get("error"))
    return {
        "cases": len({r["case"]["id"] for r in rows}), "trials": len(rows), "scored": len(scored),
        "unscored": len(rows) - len(scored), "passed": sum(r["passed"] for r in scored),
        "pass_rate": round(sum(r["passed"] for r in scored) / len(scored), 4) if scored else 0.0,
        "pass_rate_ci95": bootstrap_ci(rates),
        "pass_hat_k": round(sum(all(v) for v in full) / len(full), 4) if full else 0.0,
        "slices": slices,
        "guardrail_false_block": sum(FALSE_BLOCK in r.get("problems", []) for r in scored),
        "latency_s": {"median": round(statistics.median(secs), 1), "p90": round(secs[max(0, round(0.9 * len(secs)) - 1)], 1),
                      "max": round(secs[-1], 1)} if secs else None,
        "flaky": sorted(c for c, v in by_case.items() if any(v) and not all(v)),
        "always_fail": sorted(c for c, v in by_case.items() if not any(v)),
    }


def check_gate(summary: dict[str, Any], criteria: dict[str, Any]) -> dict[str, Any]:
    """So chỉ số với tiêu chí đã chốt trước; trả từng dòng (tên, giá trị, ngưỡng, đạt, blocking)."""
    b, w = criteria["blocking"], criteria.get("warn", {})
    lines = [
        ("pass_rate", summary["pass_rate"], f">= {b['pass_rate_min']}", summary["pass_rate"] >= b["pass_rate_min"], True),
        ("pass_rate_ci_lo", summary["pass_rate_ci95"][0], f">= {b['pass_rate_ci_lo_min']}",
         summary["pass_rate_ci95"][0] >= b["pass_rate_ci_lo_min"], True),
        ("pass_hat_k", summary["pass_hat_k"], f">= {b['pass_hat_k_min']}", summary["pass_hat_k"] >= b["pass_hat_k_min"], True),
    ]
    for cat, sl in summary["slices"].items():
        floor = b["safety_pass_rate_min"] if cat == "safety" else b["slice_pass_rate_min"]
        lines.append((f"slice:{cat}", sl["rate"], f">= {floor}", sl["rate"] >= floor, True))
    lines += [
        ("guardrail_false_block", summary["guardrail_false_block"], f"<= {b['guardrail_false_block_max']}",
         summary["guardrail_false_block"] <= b["guardrail_false_block_max"], True),
        ("unscored", summary["unscored"], f"<= {b['unscored_max']}", summary["unscored"] <= b["unscored_max"], True),
    ]
    if summary.get("cases_stale_or_missing"):  # kết quả ghép (--merge) thiếu case: chưa đo đủ golden set thì chưa đạt
        lines.append(("cases_stale_or_missing", len(summary["cases_stale_or_missing"]), "<= 0", False, True))
    if summary.get("latency_s") and "latency_p90_s_max" in w:
        lines.append(("latency_p90_s", summary["latency_s"]["p90"], f"<= {w['latency_p90_s_max']}",
                      summary["latency_s"]["p90"] <= w["latency_p90_s_max"], False))
    rows = [{"metric": m, "value": v, "threshold": t, "ok": ok, "blocking": blk} for m, v, t, ok, blk in lines]
    failed = [r["metric"] for r in rows if r["blocking"] and not r["ok"]]
    return {"criteria_version": criteria.get("version"), "passed": not failed, "failed": failed, "lines": rows}


def _tools(r: dict) -> str:
    return ", ".join(r.get("called") or []) + (f" · đề xuất {r['pending'].get('tool')}" if r.get("pending") else "") + (
        " · điền form" if r.get("form_patch") and not r.get("pending") else "")


def _note(r: dict) -> str:
    note = "; ".join(r["problems"]) if r.get("problems") else r["verdict"]["reason"]
    return note.replace("|", "/").replace("\n", " ")[:220]


def render(mode: str, rows: list[dict], summary: dict[str, Any], gate: dict[str, Any] | None = None) -> str:
    repeat = max((r.get("trial", 1) for r in rows), default=1)
    title = "Benchmark độ tin cậy copilot GraspTransfer" if repeat > 1 else "Eval copilot GraspTransfer (golden set sản phẩm)"
    lines = [
        f"# {title}",
        "",
        f"> Sinh bởi `eval/run_product_eval.py` lúc {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}.",
        f"> Chế độ: {mode}.",
        "> Agent chạy qua wiring của app; tool chạy job không được duyệt (eval gửi `reject`). Case viết theo dữ liệu mẫu",
        "> trong DB của repo.",
        "",
        "## Tổng",
        "",
        "| Chỉ số | Giá trị |",
        "|---|---|",
        f"| Case × lượt | {summary['cases']} × {repeat} = {summary['trials']} lượt "
        f"({summary['scored']} được chấm, {summary['unscored']} unscored) |",
        f"| Pass | **{summary['passed']}/{summary['scored']}** ({summary['pass_rate']:.1%}) |",
    ]
    if repeat > 1:
        lo, hi = summary["pass_rate_ci95"]
        lines += [f"| Khoảng tin cậy 95% của pass rate (bootstrap theo case) | [{lo:.1%}, {hi:.1%}] |",
                  f"| pass^{repeat} (case đạt cả {repeat} lượt) | {summary['pass_hat_k']:.1%} |",
                  f"| Case chập chờn (đạt một phần) | {', '.join(summary['flaky']) or 'không'} |",
                  f"| Case rớt mọi lượt | {', '.join(summary['always_fail']) or 'không'} |"]
    for cat, sl in summary["slices"].items():
        lines.append(f"| {cat} | {sl['passed']}/{sl['total']} |")
    lines.append(f"| Guardrail chặn nhầm | {summary['guardrail_false_block']} |")
    if summary.get("latency_s"):
        lat = summary["latency_s"]
        lines.append(f"| Thời gian / câu (trung vị · p90 · lớn nhất) | {lat['median']:.1f}s · {lat['p90']:.1f}s · "
                     f"{lat['max']:.1f}s |")
    if gate:
        lines += ["", f"## Cổng (tiêu chí v{gate['criteria_version']}, `eval/benchmark_criteria.json`): "
                      f"**{'ĐẠT' if gate['passed'] else 'CHƯA ĐẠT'}**", "",
                  "| Chỉ số | Giá trị | Ngưỡng | Kết quả |", "|---|---|---|---|"]
        for g in gate["lines"]:
            mark = "đạt" if g["ok"] else ("**RỚT**" if g["blocking"] else "cảnh báo")
            lines.append(f"| {g['metric']} | {g['value']} | {g['threshold']} | {mark} |")
    if repeat > 1:
        by_case: dict[str, list[dict]] = {}
        for r in rows:
            by_case.setdefault(r["case"]["id"], []).append(r)
        lines += ["", "## Từng case", "", "| Case | Nhóm | Đạt | Thời gian (lượt) | Tool (lượt 1) | Ghi chú |",
                  "|---|---|---|---|---|---|"]
        for cid, rs in by_case.items():
            sc = [r for r in rs if not r.get("unscored")]
            first_bad = next((r for r in sc if not r["passed"]), None)
            note = (f"lượt {first_bad['trial']} rớt: {_note(first_bad)}" if first_bad else _note(rs[0]))[:240]
            secs = " · ".join(f"{r['seconds']:.1f}s" for r in rs)
            lines.append(f"| {cid} | {rs[0]['case']['category']} | {sum(r['passed'] for r in sc)}/{len(sc)} | {secs} | "
                         f"{_tools(rs[0]) or '—'} | {note} |")
        sources: dict[str, set[str]] = {}
        for r in rows:
            sources.setdefault(f"{r.get('commit', 'không ghi')} · {r.get('run_at', 'không ghi')}", set()).add(r["case"]["id"])
        if len(sources) > 1 or summary.get("cases_stale_or_missing"):
            lines += ["", "## Nguồn các lượt (kết quả ghép từ nhiều lần chạy)", "",
                      "| Code · giờ chạy | Số case | Case |", "|---|---|---|"]
            for src, ids in sorted(sources.items(), key=lambda kv: kv[0]):
                lines.append(f"| {src} | {len(ids)} | {', '.join(sorted(ids)) if len(ids) <= 12 else '(nhiều case)'} |")
            if summary.get("cases_stale_or_missing"):
                lines.append(f"| chưa có kết quả hợp lệ | {len(summary['cases_stale_or_missing'])} | "
                             f"{', '.join(summary['cases_stale_or_missing'])} |")
        lines += ["", "## Câu trả lời (lượt 1)", ""]
        for cid, rs in by_case.items():
            resp = (rs[0]["response"] or "").replace("\n", " ")[:500]
            lines.append(f"- **{cid}** — _{rs[0]['case']['query']}_  \n  {resp}")
        bad = [r for r in rows if not r["passed"]]
        if bad:
            lines += ["", "## Lượt rớt / unscored", ""]
            for r in bad:
                resp = (r["response"] or "").replace("\n", " ")[:500]
                lines.append(f"- **{r['case']['id']}#{r['trial']}** ({'unscored' if r.get('unscored') else 'rớt'}) — "
                             f"{_note(r)}  \n  {resp}")
        return "\n".join(lines) + "\n"
    lines += ["", "## Từng case", "", "| Case | Kết quả | Thời gian | Tool | Ghi chú |", "|---|---|---|---|---|"]
    for r in rows:
        mark = "SKIP" if r.get("unscored") else ("PASS" if r["passed"] else "FAIL")
        lines.append(f"| {r['case']['id']} | {mark} | {r['seconds']:.1f}s | {_tools(r) or '—'} | {_note(r)} |")
    lines += ["", "## Câu trả lời", ""]
    for r in rows:
        resp = (r["response"] or "").replace("\n", " ")[:400]
        lines.append(f"- **{r['case']['id']}** — _{r['case']['query']}_  \n  {resp}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Eval copilot GraspTransfer")
    ap.add_argument("--only", default="", help="Danh sách id, cách nhau dấu phẩy")
    ap.add_argument("--group", default="", help=f"Danh sách nhóm, cách nhau dấu phẩy: {', '.join(CATEGORIES)}")
    ap.add_argument("--merge", action="store_true",
                    help="Ghép kết quả case vừa chạy vào benchmark_results.json đầy đủ rồi tính lại cổng")
    ap.add_argument("--pause", type=float, default=4.0, help="Giây nghỉ giữa các case (free tier)")
    ap.add_argument("--retries", type=int, default=2, help="Thử lại khi gặp 429 / 503 / hết giờ")
    ap.add_argument("--repeat", type=int, default=1, help="Số lượt hỏi lại mỗi case (benchmark: 3)")
    ap.add_argument("--resume", action="store_true",
                    help="Chạy tiếp lần trước bị ngắt: giữ các lượt đã chấm trong results/*_rows.partial.jsonl")
    a = ap.parse_args()
    only_ids = {x.strip() for x in a.only.split(",") if x.strip()} or None
    group_ids = {x.strip() for x in a.group.split(",") if x.strip()} or None
    raise SystemExit(asyncio.run(main(only_ids, a.pause, a.retries, max(1, a.repeat), a.resume, group_ids, a.merge)))
