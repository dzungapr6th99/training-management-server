"""scripts/import_baseline_final.py: đặt lượt Behaviour Tree trên trial Final vào chỗ app đọc, và từ chối khi không khớp."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "import_baseline_final.py"
MODEL = "turbo_stage2/020000"
RUN = "20261213-225720-abc-final"
SHA = "1dffd285"


def setup(tmp: Path, *, sha=SHA, clean=True) -> tuple[Path, Path]:
    data = tmp / "studio"
    runs = data / "results" / "shelfpicking_local_data" / "v2" / "test" / "turbo_stage2_020000" / "runs"
    runs.mkdir(parents=True)
    (runs / f"{RUN}.json").write_text(json.dumps({
        "run_id": RUN, "kind": "final", "model_id": MODEL, "version": "v2", "threshold": 0.8,
        "sim_version": "local-map-v2+fc-v1+sim2+id-domain-v2", "origin_job_id": 94,
        "freeze": {"manifest_sha256": SHA}}), encoding="utf-8")
    exp = tmp / "exp"
    exp.mkdir()
    (exp / "provenance.json").write_text(json.dumps({
        "final_run_id": RUN, "final_job_id": 94, "code_commit": "80c57a0", "bt_files_clean": clean,
        "manifest_and_scenes_sha256": sha}), encoding="utf-8")
    rows = [{"scenario": f"E01-test-{i}", "suite": "E01", "success": i != 0} for i in range(5)]
    (exp / "classic_bt.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return exp, data


def run(exp: Path, data: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), "--exp", str(exp), "--data-root", str(data), "--model", MODEL],
                          capture_output=True, text=True)


def test_writes_baseline_run_next_to_the_final_with_provenance(tmp_path):
    exp, data = setup(tmp_path)
    out = run(exp, data)
    assert out.returncode == 0, out.stderr
    d = data / "results" / "shelfpicking_local_data" / "v2" / "test" / "classic_bt" / "runs"
    meta = json.loads((d / f"{RUN}-classic_bt.json").read_text(encoding="utf-8"))
    assert meta["split"] == "test" and meta["model_id"] == "classic_bt" and meta["suites"] == {"E01": 5}
    assert meta["baseline_of"] == {"model_id": MODEL, "final_run_id": RUN, "final_job_id": 94}
    assert meta["provenance"]["code_commit"] == "80c57a0" and meta["sim_version"].endswith("sim2+id-domain-v2")
    assert len((d / f"{RUN}-classic_bt.jsonl").read_text(encoding="utf-8").splitlines()) == 5
    assert not (data / "results" / "shelfpicking_local_data" / "v2" / "test" / "freezes.jsonl").exists()


@pytest.mark.parametrize("kw", [{"sha": "other"}, {"clean": False}])
def test_refuses_other_scenes_or_uncommitted_bt_code(tmp_path, kw):
    exp, data = setup(tmp_path, **kw)
    out = run(exp, data)
    assert out.returncode != 0
    assert not (data / "results" / "shelfpicking_local_data" / "v2" / "test" / "classic_bt").exists()
