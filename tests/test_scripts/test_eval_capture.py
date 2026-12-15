"""Quay lỗi eval và tiêu chí chính / phụ (apps/Training-Management-Server/scripts/eval_capture.py)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.models.flow import Shop2Criterion
from src.services import eval_package as rules

SCRIPTS = Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"
spec = importlib.util.spec_from_file_location("eval_capture", SCRIPTS / "eval_capture.py")
cap = importlib.util.module_from_spec(spec)
sys.modules["eval_capture"] = cap
spec.loader.exec_module(cap)



@pytest.fixture
def rec(tmp_path, monkeypatch):
    import types

    fake = types.SimpleNamespace(fromarray=lambda _a: types.SimpleNamespace(save=lambda p, quality: Path(p).write_bytes(b"x")))
    monkeypatch.setitem(sys.modules, "PIL", types.SimpleNamespace(Image=fake))
    monkeypatch.setitem(sys.modules, "PIL.Image", fake)
    return cap.EvalRecorder(tmp_path / "cap", 25)


def run(rec, steps):
    for _ in range(steps):
        rec.step(lambda: None)


def test_scripts_and_server_share_the_same_rules():
    from typing import get_args

    assert cap.POST_FAIL_S == rules.POST_FAIL_S
    assert cap.CRITERIA == {k: f for k, (_, f) in rules.CRITERIA.items()}
    assert cap.SHOP2_CRITERIA == get_args(Shop2Criterion)


def test_failure_is_recorded_from_the_start_until_5_s_after(rec):
    rec.start("S01-3")
    run(rec, 100)
    rec.fail()
    while rec.remaining():
        run(rec, 1)
    row = {}
    rec.finish(row, failed=True)
    info = json.loads((rec.out / "S01-3" / "info.json").read_text())
    assert row["fail_t_s"] == 4.0
    assert info["frames"] * info["every"] / info["hz"] >= 9.0


def test_passed_case_keeps_nothing_unless_a_secondary_criterion_failed(rec):
    rec.start("a")
    run(rec, 10)
    rec.finish({}, failed=False)
    assert not (rec.out / "a").exists()
    rec.start("b")
    run(rec, 50)
    rec.mark()
    assert rec.remaining() >= 125
    run(rec, rec.remaining())
    row = {"secondary": [{"fc": "FC06"}]}
    rec.finish(row, failed=False)
    assert cap.captured(rec.out, "b") and "fail_t_s" not in row


def test_criteria_roles():
    c = cap.parse_criteria("finish,place", "neighbors")
    assert [cap.role_of(c, fc) for fc in ("FC08", "FC07", "FC06", "FC02")] == ["main", "main", "secondary", None]
    for main, extra in (("", "grasp"), ("grasp", "grasp"), ("nope", "")):
        with pytest.raises(ValueError):
            cap.parse_criteria(main, extra)


def test_resume_records_old_failures_again_without_changing_the_score(tmp_path):
    f = tmp_path / "r.jsonl"
    rows = [{"case": "ok", "valid": True, "success": True}, {"case": "bad", "valid": True, "success": False},
            {"case": "lost", "valid": False, "success": False}]
    f.write_text("\n".join(map(json.dumps, rows)))
    key = lambda r: r["case"]  # noqa: E731
    assert cap.resume_rows(f, key) == ({"ok", "bad", "lost"}, {})
    done, redo = cap.resume_rows(f, key, tmp_path / "cap")
    assert done == {"ok", "lost"} and set(redo) == {"bad"}
    assert not cap.keep_rerun({"valid": True, "success": True}, redo["bad"])
    assert cap.keep_rerun({"valid": True, "success": False}, redo["bad"])
    with pytest.raises(SystemExit, match="other criteria"):
        cap.resume_rows(f, key, None, cap.parse_criteria("finish"))


@pytest.mark.parametrize("kw,fc", [
    ({"wrong": True}, "FC01"), ({"on_front": False}, "FC03"), ({"on_front": False, "item_moved_m": 0.05}, "FC02"),
    ({"on_front": False, "lifted_m": 0.1}, "FC05"), ({"on_front": False, "lifted_m": 0.1, "item_dz_m": 0.1}, "FC08"),
    ({"tilted": True}, "FC07"), ({"moved": True}, "FC06"), ({}, None)])
def test_end_state_failure(kw, fc):
    base = dict(wrong=False, on_front=True, tilted=False, moved=False, lifted_m=0.0, item_moved_m=0.0, item_dz_m=0.0)
    got = cap.end_state_failure(**{**base, **kw})
    assert (got and got[0]) == fc
