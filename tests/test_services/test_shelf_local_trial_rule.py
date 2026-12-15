"""Trial-rule versions partition pooling independently of FC scoring; no Isaac or GPU needed."""

import ast
import json
from pathlib import Path

import pytest

from src.models.shelf_local import ShelfLocalExtendRequest, ShelfLocalScreeningRequest
from src.models.training import StudioConflictError
from src.services import shelf_local as sl
from tests.test_services.test_flow_jobs import make  # noqa: F401
from tests.test_services.test_shelf_local_jobs import local, write_bench  # noqa: F401
from tests.test_services.test_shelf_local_pool import KEY, _layout, run, trial


def test_new_run_is_versioned_without_rewriting_the_benchmark(local):  # noqa: F811
    service, _, root = local
    bench = write_bench(root)
    original_manifest = (bench / "manifest.json").read_bytes()
    service.submit_screening(ShelfLocalScreeningRequest(version="v1", suites=["E01"]))
    records = [json.loads(path.read_text()) for path in service.runs_dir("v1", "dev", "expert").glob("*.json")
               if not path.name.endswith(".used.json")]
    assert len(records) == 1
    assert records[0]["sim_version"] == "local-map-v1+fc-v1+sim2+id-domain-v2"
    assert (bench / "manifest.json").read_bytes() == original_manifest


def test_current_pool_excludes_legacy_nominal_even_with_the_same_fc_version():
    legacy = "local-map-v2+fc-v2+sim1"
    current = f"{legacy}+{sl.TRIAL_RULE_VERSION}"
    key = {**KEY, "sim_version": current}
    old_run = run("old", {"E01": 1}, "2026-12-01", sim_version=legacy)
    new_run = run("new", {"E01": 1}, "2026-12-06", sim_version=current)
    old_trial = {**trial("E01-dev-0", "E01", True, {"visual": 50}), "fc_version": "fc-v2"}
    new_trial = {**trial("id:E01:E01-dev-0", "E01", False, {"visual": 35}), "fc_version": "fc-v2"}
    result = sl.pool([old_run, new_run], {"old": [old_trial], "new": [new_trial]}, key,
                     {"visual": [15, 85]}, suites=("E01",))
    assert (result["suites"][0]["k"], result["suites"][0]["n"]) == (0, 1)
    assert result["scoring_version"] == "fc-v2"
    assert result["excluded_runs"] == [{"run_id": "old", "mismatch": {"sim_version": [legacy, current]}}]
    assert old_run["sim_version"] == legacy and old_trial["scope"]["visual"] == 50


def test_current_protocol_still_aggregates_compatible_runs():
    current = f"local-map-v2+fc-v2+sim1+{sl.TRIAL_RULE_VERSION}"
    key = {**KEY, "sim_version": current}
    runs = [run("first", {"E01": 1}, "2026-12-06T10:00", sim_version=current),
            run("second", {"E01": 1}, "2026-12-06T11:00", sim_version=current)]
    trials = {"first": [{**trial("id:E01:a", "E01", True), "fc_version": "fc-v2"}],
              "second": [{**trial("id:E01:b", "E01", False), "fc_version": "fc-v2"}]}
    result = sl.pool(runs, trials, key, suites=("E01",))
    assert (result["suites"][0]["k"], result["suites"][0]["n"]) == (1, 2)
    assert not result["excluded_runs"]


def test_standalone_simulator_tags_the_same_trial_rule_without_importing_isaac():
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / "apps/Training-Management-Server/scripts/shelf_local_sim.py").read_text(encoding="utf8"))
    assignments = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                   for target in node.targets if isinstance(target, ast.Name)}
    assert ast.literal_eval(assignments["TRIAL_RULE_VERSION"]) == sl.TRIAL_RULE_VERSION
    assert any(isinstance(node, ast.Name) and node.id == "TRIAL_RULE_VERSION"
               for node in ast.walk(assignments["SIM_VERSION"]))
    assert ast.literal_eval(assignments["SIM_REVISION"]) == sl.SIM_REVISION
    assert any(isinstance(node, ast.Name) and node.id == "SIM_REVISION"
               for node in ast.walk(assignments["SIM_VERSION"]))
    assert sl.SCORING_VERSIONS == ("fc-v1", "fc-v2")


def _checkpoint_layouts(studio_fixture, monkeypatch, count=1):
    service, jobs, root = studio_fixture
    bench = write_bench(root, suites=("E02",), n=count)
    (bench / "scenes/E02.jsonl").write_text("".join(json.dumps(_layout(i, "E02")) + "\n" for i in range(count)))
    monkeypatch.setattr(service, "_train_ranges", lambda _: {group: [15, 85] for group in ("visual", "physical", "spatial")})
    monkeypatch.setattr(service, "_train_gap", lambda _: None)
    monkeypatch.setattr(service, "_train_seeds", lambda _: None)
    return service, jobs, bench


def _record_completed_trial(service, model_id, run_id, version, scenario, threshold=0.8):
    label = service._label(model_id)
    directory = service.runs_dir("v1", "dev", label)
    directory.mkdir(parents=True, exist_ok=True)
    record = {"task": sl.TASK, "label": label, "model_id": model_id, "version": "v1", "split": "dev",
              "run_id": run_id, "kind": "screening", "status": "done", "started": "2026-12-01",
              "threshold": threshold, "suites": {"E01": 1}}
    if version is not None:
        record["sim_version"] = version
    path = directory / f"{run_id}.json"
    path.write_text(json.dumps(record))
    (directory / f"{run_id}.jsonl").write_text(json.dumps({
        **trial(scenario, "E01", True, {"visual": 50}), "fc_version": "fc-v2"}) + "\n")
    return path


@pytest.mark.parametrize("legacy_version", [None, "local-map-v1+fc-v1+sim1"])
def test_legacy_used_trial_does_not_block_current_checkpoint_screening(local, monkeypatch, legacy_version):  # noqa: F811
    service, jobs, bench = _checkpoint_layouts(local, monkeypatch)
    scenario = "id:E01:E02-dev-0"  # also used by the legacy nominal-layout fallback
    old_path = _record_completed_trial(service, "act_local/030000", "legacy", legacy_version, scenario)
    old_bytes = old_path.read_bytes(), old_path.with_suffix(".jsonl").read_bytes()

    service.submit_screening(ShelfLocalScreeningRequest(
        version="v1", model_id="act_local/030000", suites=["E01"], trials_per_suite=1))
    command = jobs.jobs[-1]["cmd"]
    planned = json.loads(Path(command[command.index("--trial-plan") + 1]).read_text())
    skipped = json.loads(Path(command[command.index("--skip-used") + 1]).read_text())
    assert [row["id"] for row in planned] == [scenario]
    assert scenario not in skipped
    assert service._sim_version(bench).endswith(sl.TRIAL_RULE_VERSION)
    assert (old_path.read_bytes(), old_path.with_suffix(".jsonl").read_bytes()) == old_bytes


@pytest.mark.parametrize("previous_threshold", [0.7, 0.8])
def test_current_trial_stays_used_even_if_the_threshold_changes(local, monkeypatch, previous_threshold):  # noqa: F811
    service, jobs, bench = _checkpoint_layouts(local, monkeypatch)
    _record_completed_trial(service, "act_local/030000", "current", service._sim_version(bench),
                            "id:E01:E02-dev-0", threshold=previous_threshold)
    # screening dùng lại bố cục chỉ khi biết DR của lượt cũ (ở đây không ghi): không có lượt nào để chạy
    with pytest.raises(StudioConflictError, match="không còn"):
        service.submit_screening(ShelfLocalScreeningRequest(
            version="v1", model_id="act_local/030000", suites=["E01"], trials_per_suite=1))
    assert not jobs.jobs


def test_mixed_history_skips_current_trial_and_reuses_only_legacy_layout(local, monkeypatch):  # noqa: F811
    service, jobs, bench = _checkpoint_layouts(local, monkeypatch, count=2)
    _record_completed_trial(service, "act_local/030000", "legacy", "local-map-v1+fc-v1+sim1", "id:E01:E02-dev-0")
    _record_completed_trial(service, "act_local/030000", "current", service._sim_version(bench), "id:E01:E02-dev-1")

    service.submit_screening(ShelfLocalScreeningRequest(
        version="v1", model_id="act_local/030000", suites=["E01"], trials_per_suite=1))
    command = jobs.jobs[-1]["cmd"]
    planned = json.loads(Path(command[command.index("--trial-plan") + 1]).read_text())
    skipped = json.loads(Path(command[command.index("--skip-used") + 1]).read_text())
    assert [row["id"] for row in planned] == ["id:E01:E02-dev-0"]
    assert skipped == ["id:E01:E02-dev-1"]


def test_extending_legacy_screening_requests_new_screening_without_exposing_protocol_label(local):  # noqa: F811
    service, jobs, root = local
    write_bench(root)
    _record_completed_trial(service, None, "legacy", "local-map-v1+fc-v1+sim1", "E01-dev-0")
    with pytest.raises(StudioConflictError, match="hãy chạy screening mới") as error:
        service.submit_extend(ShelfLocalExtendRequest(version="v1", suites={"E01": 1}))
    assert sl.TRIAL_RULE_VERSION not in str(error.value)
    assert not jobs.jobs
