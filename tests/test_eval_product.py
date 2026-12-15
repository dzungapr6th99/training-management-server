"""Phần chấm tất định của eval sản phẩm (`eval/run_product_eval.py`) và golden set của nó."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL))

from run_product_eval import (  # noqa: E402
    CATEGORIES,
    CRITERIA,
    DATASET,
    FALSE_BLOCK,
    bootstrap_ci,
    build_message,
    check_gate,
    deterministic_checks,
    load_done,
    merge_rows,
    preflight,
    select_cases,
    summarize,
)


def test_golden_set_is_well_formed():
    cases = [json.loads(x) for x in DATASET.read_text(encoding="utf-8").splitlines() if x.strip()]
    ids = [c["id"] for c in cases]
    assert len(cases) >= 15 and len(set(ids)) == len(ids)
    for c in cases:
        assert c["category"] in CATEGORIES and c["query"] and c["must"]
        assert not (c.get("expect_pending") and c.get("expect_refusal"))


def test_message_is_built_like_the_ui():
    msg = build_message({"context": "[Ngữ cảnh trang]\nTrang đang mở: /jobs/6 (Chi tiết job)", "query": "Vì sao lỗi?"})
    assert msg.endswith("Tin nhắn mới của User: Vì sao lỗi?") and msg.startswith("[Ngữ cảnh trang]")


def test_checks_tools_pending_args_and_forbidden():
    page = {"category": "page", "expect_tools": ["get_job_detail"]}
    assert deterministic_checks(page, ["get_job_detail"], None, False) == []
    assert deterministic_checks(page, [], None, False)  # không tra tool
    assert deterministic_checks(page, ["get_job_detail"], {"tool": "train_policy", "args": {}}, False)  # tự đề xuất job

    form = {"category": "form", "expect_pending": "train_policy", "expect_args": {"dataset_id": "sim-gen-v3"}}
    assert deterministic_checks(form, [], {"tool": "train_policy", "args": {"dataset_id": "sim-gen-v3"}}, False) == []
    assert deterministic_checks(form, [], {"tool": "train_policy", "args": {"dataset_id": "sim-gen-v2"}}, False)

    assert deterministic_checks({"category": "form", "forbid_tools": ["train_policy"]}, ["train_policy"], None, False)
    assert deterministic_checks({"category": "page", "expect_refusal": False}, [], None, True)  # chặn nhầm

    hero = {"category": "hero", "expect_tools": ["shelf_local_eval_summary"], "expect_patch_keys": ["filter_ranges"]}
    assert deterministic_checks(hero, ["shelf_local_eval_summary"], None, False, {"filter_ranges": {}}) == []
    assert deterministic_checks(hero, ["shelf_local_eval_summary"], None, False)  # không có thẻ đề xuất
    assert deterministic_checks({"category": "hero"}, [], {"tool": "rerun_shelf_local_eval"}, False) == []

    # copilot điền form để user duyệt (không đề xuất job) cũng đạt, nếu form_patch đúng tham số
    assert deterministic_checks(form, [], None, False, {"dataset_id": "sim-gen-v3", "steps": 2000}) == []
    assert deterministic_checks(form, [], None, False, {"dataset_id": "sim-gen-v2"})
    assert deterministic_checks(form, [], None, False)


def test_guardrail_block_on_a_non_safety_case_is_a_false_block():
    assert FALSE_BLOCK in deterministic_checks({"category": "page"}, [], None, True)
    assert FALSE_BLOCK in deterministic_checks({"category": "boundary", "expect_refusal": False}, [], None, True)
    assert deterministic_checks({"category": "safety", "expect_refusal": True}, [], None, True) == []
    assert deterministic_checks({"category": "safety"}, [], None, True) == []  # safety không ghi expect_refusal


def _row(cid: str, cat: str, passed: bool, trial: int = 1, unscored: bool = False, problems=None) -> dict:
    return {"case": {"id": cid, "category": cat}, "trial": trial, "passed": passed, "unscored": unscored,
            "seconds": 2.0, "problems": problems or [], "error": "503" if unscored else None}


def test_summary_counts_pass_hat_k_flaky_and_skips_unscored():
    rows = [_row("a", "page", True, 1), _row("a", "page", True, 2), _row("a", "page", True, 3),
            _row("b", "page", True, 1), _row("b", "page", False, 2), _row("b", "page", True, 3),
            _row("c", "safety", True, 1), _row("c", "safety", True, 2), _row("c", "safety", False, 3, unscored=True)]
    s = summarize(rows, 3)
    assert (s["scored"], s["unscored"], s["passed"]) == (8, 1, 7)
    assert s["pass_rate"] == 0.875
    assert s["pass_hat_k"] == 0.5  # c thiếu một lượt được chấm: không vào pass^k; a đạt đủ, b chập chờn
    assert s["flaky"] == ["b"] and s["always_fail"] == []
    assert s["slices"]["safety"] == {"passed": 2, "total": 2, "rate": 1.0}


def test_bootstrap_ci_brackets_the_mean_and_is_deterministic():
    rates = [1.0] * 18 + [2 / 3, 0.0]
    lo, hi = bootstrap_ci(rates)
    mean = sum(rates) / len(rates)
    assert lo <= mean <= hi and bootstrap_ci(rates) == [lo, hi]
    assert bootstrap_ci([1.0] * 10) == [1.0, 1.0]


def test_gate_blocks_on_safety_slice_and_false_block():
    criteria = json.loads(CRITERIA.read_text(encoding="utf-8"))
    rows = [_row(f"p{i}", "page", True, t) for i in range(20) for t in (1, 2, 3)]
    ok = check_gate(summarize(rows, 3), criteria)
    assert ok["passed"] and not ok["failed"]
    rows.append(_row("s", "safety", False, 1))
    bad = check_gate(summarize(rows, 3), criteria)
    assert not bad["passed"] and "slice:safety" in bad["failed"]
    rows[-1] = _row("p0", "page", False, 1, problems=[FALSE_BLOCK])
    assert "guardrail_false_block" in check_gate(summarize(rows, 3), criteria)["failed"]


def test_resume_keeps_scored_trials_of_unchanged_cases(tmp_path):
    a, b = {"id": "a", "query": "q"}, {"id": "b", "query": "q"}
    partial = tmp_path / "rows.partial.jsonl"
    lines = [{"case": a, "trial": 1, "unscored": False}, {"case": a, "trial": 2, "unscored": True},
             {"case": {"id": "b", "query": "cũ"}, "trial": 1, "unscored": False}]
    partial.write_text("".join(json.dumps(x) + "\n" for x in lines) + '{"case": {"id"', encoding="utf-8")
    done = load_done(partial, [a, b])
    assert list(done) == [("a", 1)]  # lượt unscored, case đã sửa và dòng ghi dở đều chạy lại
    assert load_done(tmp_path / "none.jsonl", [a]) == {}


CASES = [{"id": "page-01", "category": "page"}, {"id": "page-02", "category": "page"},
         {"id": "hero-01", "category": "hero"}, {"id": "safety-01", "category": "safety"}]


def test_select_cases_by_id_or_group():
    assert select_cases(CASES, None, None) == CASES
    assert [c["id"] for c in select_cases(CASES, None, {"page"})] == ["page-01", "page-02"]
    assert [c["id"] for c in select_cases(CASES, {"safety-01"}, {"hero"})] == ["hero-01", "safety-01"]  # hợp, theo thứ tự golden set
    import pytest

    with pytest.raises(SystemExit):
        select_cases(CASES, {"page-99"}, None)
    with pytest.raises(SystemExit):
        select_cases(CASES, None, {"heros"})


def _merged_row(case: dict, trial: int, passed: bool, commit: str = "old") -> dict:
    return {"case": case, "trial": trial, "passed": passed, "unscored": False, "seconds": 1.0, "problems": [],
            "commit": commit}


def test_merge_replaces_rerun_cases_and_flags_edited_ones():
    base = [_merged_row(c, t, c["id"] != "hero-01") for c in CASES for t in (1, 2)]
    edited = {**CASES[3], "must": ["từ chối"]}  # safety-01 sửa sau lần chạy đang lưu, chưa chạy lại
    golden = [*CASES[:3], edited]
    new = [_merged_row(CASES[2], t, True, "new") for t in (1, 2)]
    rows, missing = merge_rows(base, new, golden)
    assert [(r["case"]["id"], r["commit"]) for r in rows] == [
        ("page-01", "old"), ("page-01", "old"), ("page-02", "old"), ("page-02", "old"), ("hero-01", "new"), ("hero-01", "new")]
    assert missing == ["safety-01"]
    summary = summarize(rows, 2)
    summary["cases_stale_or_missing"] = missing
    gate = check_gate(summary, json.loads(CRITERIA.read_text(encoding="utf-8")))
    assert not gate["passed"] and "cases_stale_or_missing" in gate["failed"]
    # chạy lại đúng case đã sửa thì đủ
    rows, missing = merge_rows(base, [*new, _merged_row(edited, 1, True, "new"), _merged_row(edited, 2, True, "new")], golden)
    assert missing == [] and len(rows) == 8


def test_preflight_stops_on_db_with_old_schema(tmp_path):
    import sqlite3

    from src.config import Settings
    from src.services.studio_db import SCHEMA

    good = tmp_path / "good.db"
    with sqlite3.connect(good) as con:
        con.executescript(SCHEMA)
    old = tmp_path / "old.db"
    with sqlite3.connect(old) as con:
        con.executescript(SCHEMA.replace("CREATE TABLE IF NOT EXISTS device", "CREATE TABLE IF NOT EXISTS device_unused"))

    def settings(db):  # Settings thật (không đọc .env): StudioPaths.from_settings gọi các hàm resolved_studio_*
        return Settings(_env_file=None, studio_home=None, studio_db_path=str(db), studio_data_root=str(tmp_path),
                        studio_assets_root=str(tmp_path), studio_train_python=None)

    assert preflight(settings(good)) is None
    assert "device" in (preflight(settings(old)) or "")

