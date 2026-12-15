"""Chấm lại lượt đã lưu theo fc-v2 (spec 009 US0): ghi file bên cạnh, không đụng file gốc, đếm đúng số thay đổi."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "Training-Management-Server" / "scripts"))
import shelf_local_rescore as rs  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "shelf_local_009" / "trials_v1.jsonl"


def test_rescore_writes_sibling_and_keeps_original(tmp_path, capsys):
    src = tmp_path / "trials_v1.jsonl"
    shutil.copy(FIX, src)
    before = src.read_bytes()
    assert rs.main(["--runs-dir", str(tmp_path)]) == 0
    assert src.read_bytes() == before
    out = tmp_path / "trials_v1.fc-v2.jsonl"
    assert out.is_file()
    summary = json.loads(capsys.readouterr().out)
    assert summary["success_delta"] == 2 and summary["fc02_to_fc03"] == 2
    rows = {r["scenario"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    soup = rows["E08-dev-1"]
    assert soup["success"] is True and soup["fc"]["FC08"] is False and soup["fc_version"] == "fc-v2"
    assert soup["sim_version"].endswith("+fc-v2+sim1") and soup["rescored_from"] == "fc-v1"
    held = rows["E01-dev-0"]
    assert held["fc"]["FC02"] is False and held["fc"]["FC03"] is True
    assert held["fc_detail"]["FC03"]["reason"] == "not lifted" and "FC04" in held["warnings"]
    drift = rows["E08-dev-1-drift"]
    assert drift["success"] is True and drift["notes"]["settle_drift_cm"] == 1.2
    assert rows["E09-dev-3"]["fc"]["FC08"] is True  # skill timed out stays a timeout


def test_rescore_skips_already_rescored_files(tmp_path, capsys):
    shutil.copy(FIX, tmp_path / "a.jsonl")
    rs.main(["--runs-dir", str(tmp_path)])
    rs.main(["--runs-dir", str(tmp_path)])
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert [f["file"] for f in summary["files"]] == ["a.jsonl"]
    assert not list(tmp_path.glob("*.fc-v2.fc-v2.jsonl"))
