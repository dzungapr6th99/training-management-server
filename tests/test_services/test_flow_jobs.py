"""Chạy cả luồng từ web (spec 005): lệnh của job sinh dữ liệu / test sim / cổng 2, runner nhiều bước, bước ghi kết quả
cổng 2. Không cần Isaac, GPU hay Jetson: hàng đợi job, kho model, cổng 1 và HTTP đều là bản giả."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.models.flow import (
    CombineJobRequest,
    Gate2JobRequest,
    GenerateJobRequest,
    ShelfGenerateJobRequest,
    Shop2BenchJobRequest,
    SimTestJobRequest,
)
from src.models.training import StudioConflictError, StudioInvalidError
from src.services import flow_runner, gate2_report
from src.services.flow_jobs import DeviceConfig, FlowJobService
from src.services.gate2_service import Gate2Results
from src.services.studio_db import StudioPaths
from tests.studio_sample import make_db

SCRIPTS = ("dual_orca_pipeline.py", "eval_harness.py", "dual_orca_pick_sim.py", "dual_orca_shop_sim.py",
           "shop_router_server.py", "export_bundle.py", "deploy_jetson.py", "policy_server.py", "combine_datasets.py",
           "deploy_build_check.py", "shelf_pipeline.py", "shelf_pick_sim.py", "shop2_sim.py", "fr2_bundle_job.py",
           "jetson_upload_bundle.py")
JETSON = DeviceConfig(instance_role="lab", host="10.0.0.5", user="u", identity_file="C:/k", agent_url="http://j/api/vla",
                      device_label="Jetson AGX Orin 32 GB (30 W)")


class FakeJobs:
    def __init__(self):
        self.jobs = []

    def submit(self, jtype, name, cmd, params, gpu=True):
        self.jobs.append(dict(type=jtype, name=name, cmd=cmd, params=params, gpu=gpu))
        return len(self.jobs)


class FakeRepo:
    def __init__(self, models):
        self.models = models

    def get_model(self, mid):
        m = self.models.get(mid)
        return None if m is None else SimpleNamespace(model=m)


class FakeGate1:
    def __init__(self, failing=()):
        self.failing = set(failing)

    def check(self, mid):
        ok = mid not in self.failing
        checks = [] if ok else [SimpleNamespace(name="dims_match", status="fail", reason="state 9-D ≠ 18-D")]
        return SimpleNamespace(passed=ok, checks=checks)


def model(run, robot="yellowarm_orca_dual", mtype="act", state_dim=None):
    return SimpleNamespace(id=f"{run}/015000", run_id=run, model_type=mtype, robot_id=robot, state_dim=state_dim,
                           path=f"outputs/{run}/checkpoints/015000/pretrained_model")


SHOP = {f"act_shop_{i}/015000": model(f"act_shop_{i}") for i in ("cola", "soda", "chips", "teddy")}
ROUTES = {i: f"act_shop_{i}/015000" for i in ("cola", "soda", "chips", "teddy")}


@pytest.fixture
def make(tmp_path):
    root = tmp_path / "root"
    (root / "datasets" / "lerobot").mkdir(parents=True)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for s in SCRIPTS:
        (scripts / s).write_text("")
    py, isaac = tmp_path / "py.exe", tmp_path / "isaac" / "python.bat"
    isaac.parent.mkdir()
    py.write_text("")
    isaac.write_text("")
    paths = StudioPaths(db=make_db(tmp_path / "studio.db"), data_root=root, assets_root=None, train_python=py)

    def build(device=DeviceConfig(), models=None, gate1=None, http_get=None, test_seed=None):
        jobs = FakeJobs()
        svc = FlowJobService(paths, jobs, FakeRepo(models or {**SHOP, "act_cube/030000": model("act_cube")}),
                             gate1 or FakeGate1(), isaac_python=isaac, scripts_dir=scripts, device=device,
                             http_get=http_get, test_seed=test_seed)
        return svc, jobs, root

    return build


# --------------------------------------------------------------------------------------------------- sinh dữ liệu
def test_generate_writes_under_data_root_with_validation_seeds(make):
    svc, jobs, root = make()
    r = svc.submit_generate(GenerateJobRequest(task_id="dual_orca_shop", set_name="shop_val", clean=30, dart=0,
                                               seed_range="validation", randomize=True))
    cmd = jobs.jobs[0]["cmd"]
    assert jobs.jobs[0]["type"] == "generate" and jobs.jobs[0]["gpu"]
    assert cmd[cmd.index("--seed-base") + 1] == "50000" and cmd[cmd.index("--data-root") + 1] == str(root)
    assert cmd[cmd.index("--task") + 1] == "shop" and "--randomize" in cmd and cmd[cmd.index("--monitor-port") + 1] == "0"
    assert r.result == "datasets/lerobot/dual_orca_pick_shop_val_all" and jobs.jobs[0]["params"]["episodes"] == 60


def test_generate_refuses_existing_dataset_and_randomize_on_pick(make):
    svc, _, root = make()
    (root / "datasets" / "lerobot" / "dual_orca_pick_v9_all").mkdir()
    with pytest.raises(StudioConflictError):
        svc.submit_generate(GenerateJobRequest(task_id="dual_orca_pick", set_name="v9"))
    with pytest.raises(StudioInvalidError, match="randomization"):
        svc.submit_generate(GenerateJobRequest(task_id="dual_orca_pick", set_name="v10", randomize=True))


STANDARD = {g: (25.0, 75.0) for g in ("visual", "spatial", "geometry", "physical")}


def test_generate_shelf_command_and_params(make):
    svc, jobs, root = make()
    r = svc.submit_generate_shelf(ShelfGenerateJobRequest(name="grip_v2", demos=300, ranges=STANDARD, preset="standard"))
    job = jobs.jobs[0]
    cmd, params = job["cmd"], job["params"]
    assert job["type"] == "generate" and job["gpu"] and cmd[2].endswith("shelf_pipeline.py")
    assert cmd[cmd.index("--demos") + 1] == "300" and cmd[cmd.index("--seed-base") + 1] == "0"
    assert cmd[cmd.index("--out") + 1] == str(root / "datasets" / "lerobot" / "franka_shelf_grip_v2")
    assert json.loads(cmd[cmd.index("--ranges") + 1])["visual"] == [25.0, 75.0]
    assert params["task_id"] == "franka_shelf_pick" and params["randomize"] and params["preset"] == "standard"
    assert r.result == "datasets/lerobot/franka_shelf_grip_v2"


def test_generate_shelf_checks_ranges_on_the_server(make):
    svc, jobs, _ = make()
    bad = {**STANDARD, "physical": (5.0, 75.0)}  # chạm vùng Final Test [0, 10)
    with pytest.raises(StudioInvalidError, match="Final Test"):
        svc.submit_generate_shelf(ShelfGenerateJobRequest(name="bad", ranges=bad))
    with pytest.raises(StudioInvalidError, match="thiếu nhóm"):
        svc.submit_generate_shelf(ShelfGenerateJobRequest(name="bad2", ranges={"visual": (25.0, 75.0)}))
    assert not jobs.jobs


def test_generate_shelf_skips_used_seed_blocks_and_existing_sets(make):
    svc, jobs, root = make()
    raw = root / "datasets" / "raw" / "franka_shelf_grip_v1"
    raw.mkdir(parents=True)
    (raw / "episode_000123.npz").write_text("")  # bộ ghi ngoài app: khối 0 đã dùng
    svc.submit_generate_shelf(ShelfGenerateJobRequest(name="grip_v2", ranges=STANDARD))
    assert jobs.jobs[0]["params"]["seed_base"] == 5000
    with svc.paths.session() as con:
        con.execute("INSERT INTO job (type, name, status, params, gpu, created) VALUES ('generate','grip_v2','failed',?,1,'t')",
                    (json.dumps(jobs.jobs[0]["params"]),))
    svc.submit_generate_shelf(ShelfGenerateJobRequest(name="grip_v3", ranges=STANDARD))
    assert jobs.jobs[1]["params"]["seed_base"] == 10000  # khối của job trước (kể cả hỏng) không dùng lại
    svc.submit_generate_shelf(ShelfGenerateJobRequest(name="grip_v2val", seed_range="validation", ranges=STANDARD))
    assert jobs.jobs[2]["params"]["seed_base"] == 50000
    with pytest.raises(StudioConflictError):
        svc.submit_generate_shelf(ShelfGenerateJobRequest(name="grip_v1", ranges=STANDARD))


def test_test_seed_range_is_not_selectable():
    with pytest.raises(ValueError):
        GenerateJobRequest(task_id="dual_orca_pick", set_name="v11", seed_range="test")


def test_generate_picks_a_seed_block_no_earlier_set_used(make):
    """2026-11-25: base 0 cố định thì lần sinh thứ hai lặp hệt bố cục lần đầu. App bỏ khối có seed đã dùng (log
    dual_orca_gen_*.jsonl) và khối của job đang chờ / chạy."""
    svc, jobs, root = make()
    (root / "logs").mkdir()
    (root / "logs" / "dual_orca_gen_shop_v3_clean_a.jsonl").write_text(
        "\n".join(json.dumps({"seed": s, "success": True}) for s in (0, 1, 2)) + "\n", encoding="utf-8")
    (root / "logs" / "dual_orca_gen_shop_v4_dart_b.jsonl").write_text(json.dumps({"seed": 31_005}) + "\n",
                                                                       encoding="utf-8")
    svc.submit_generate(GenerateJobRequest(task_id="dual_orca_shop", set_name="a1"))
    assert jobs.jobs[0]["params"]["seed_base"] == 2000  # 0: seed 0–2; 1000: seed 31 005 ở khối DART của worker b
    with svc.paths.session() as con:  # job a1 đang chờ: khối 2000 đã có chủ
        con.execute("INSERT INTO job (type, name, status, params, gpu, created) VALUES ('generate','a1','queued',?,1,'t')",
                    (json.dumps(jobs.jobs[0]["params"]),))
    svc.submit_generate(GenerateJobRequest(task_id="dual_orca_shop", set_name="a2"))
    cmd = jobs.jobs[1]["cmd"]
    assert cmd[cmd.index("--seed-base") + 1] == "3000"
    svc.submit_generate(GenerateJobRequest(task_id="dual_orca_shop", set_name="v1", seed_range="validation"))
    assert jobs.jobs[2]["params"]["seed_base"] == 50000


def test_generate_reports_when_the_seed_range_is_used_up(make):
    svc, _, root = make()
    (root / "logs").mkdir()
    (root / "logs" / "dual_orca_gen_x.jsonl").write_text(
        "\n".join(json.dumps({"seed": s}) for s in range(0, 10000, 1000)) + "\n", encoding="utf-8")
    with pytest.raises(StudioConflictError, match="hết"):
        svc.submit_generate(GenerateJobRequest(task_id="dual_orca_shop", set_name="full"))


# --------------------------------------------------------------------------------------------------- gộp dataset
def _dataset(svc, root, did, split=None, task="dual_orca_shop", data=True):
    d = root / "datasets" / "lerobot" / did
    (d / "meta").mkdir(parents=True)
    if data:
        (d / "data").mkdir()
    if split:
        (d / "meta" / "studio.json").write_text(json.dumps({"task_id": task, "split": split}), encoding="utf-8")
    with svc.paths.session() as con:
        con.execute("INSERT INTO dataset (id, path) VALUES (?, ?)", (did, f"datasets/lerobot/{did}"))


def test_combine_merges_same_split_datasets_without_gpu(make):
    svc, jobs, root = make()
    _dataset(svc, root, "dual_orca_pick_shop_v3_all", split="train")
    _dataset(svc, root, "dual_orca_pick_shop_v3b_all", split="train")
    r = svc.submit_combine(CombineJobRequest(dataset_ids=["dual_orca_pick_shop_v3_all", "dual_orca_pick_shop_v3b_all"],
                                             name="shop_v3c", item_code=True))
    j = jobs.jobs[0]
    cmd = j["cmd"]
    assert j["type"] == "combine" and not j["gpu"] and Path(cmd[2]).name == "combine_datasets.py"
    src = cmd[cmd.index("--src") + 1:cmd.index("--out")]
    assert src == [str(root / "datasets/lerobot/dual_orca_pick_shop_v3_all"),
                   str(root / "datasets/lerobot/dual_orca_pick_shop_v3b_all")]
    assert cmd[cmd.index("--out") + 1] == str(root / "datasets/lerobot/dual_orca_pick_shop_v3c_all")
    assert "--item-code" in cmd and r.result == "datasets/lerobot/dual_orca_pick_shop_v3c_all"
    assert j["params"]["seed_range"] == "train" and j["params"]["task_id"] == "dual_orca_shop"
    assert j["params"]["origin_source"] == "combine"


def test_combine_keeps_validation_out_of_training_sets(make):
    svc, _, root = make()
    _dataset(svc, root, "tr", split="train")
    _dataset(svc, root, "va", split="validation")
    _dataset(svc, root, "pick", split="train", task="dual_orca_pick")
    _dataset(svc, root, "meta_only", split="train", data=False)
    with pytest.raises(StudioInvalidError, match="validation"):
        svc.submit_combine(CombineJobRequest(dataset_ids=["tr", "va"], name="mix"))
    with pytest.raises(StudioInvalidError, match="nhiều tác vụ"):
        svc.submit_combine(CombineJobRequest(dataset_ids=["tr", "pick"], name="mix"))
    with pytest.raises(StudioInvalidError, match="metadata"):
        svc.submit_combine(CombineJobRequest(dataset_ids=["tr", "meta_only"], name="mix"))
    with pytest.raises(StudioInvalidError, match="một lần"):
        svc.submit_combine(CombineJobRequest(dataset_ids=["tr", "tr"], name="mix"))
    with pytest.raises(LookupError):
        svc.submit_combine(CombineJobRequest(dataset_ids=["tr", "missing"], name="mix"))
    (root / "datasets" / "lerobot" / "dual_orca_pick_taken_all").mkdir()
    _dataset(svc, root, "pick2", split="train", task="dual_orca_pick")
    with pytest.raises(StudioConflictError):
        svc.submit_combine(CombineJobRequest(dataset_ids=["pick", "pick2"], name="taken"))
    _dataset(svc, root, "shelf1", split="train", task="franka_shelf_pick")
    _dataset(svc, root, "shelf2", split="train", task="franka_shelf_pick")
    shelf_out = svc.submit_combine(CombineJobRequest(dataset_ids=["shelf1", "shelf2"], name="merged_v1"))
    assert shelf_out.result == "datasets/lerobot/franka_shelf_merged_v1"
    with pytest.raises(ValueError):
        CombineJobRequest(dataset_ids=["tr"], name="one")


# --------------------------------------------------------------------------------------------------- test sim
def test_simtest_temporal_ensemble_runs_every_step_through_the_router(make):
    """2026-11-25: ACT + coordinator 8/20 → 13/20 trên cùng seed khi làm mượt (chunk 10 bước đứng yên ở chỗ rẽ nhánh)."""
    svc, jobs, _ = make()
    svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_shop", routes=ROUTES, temporal_ensemble=0.01))
    cmd = jobs.jobs[0]["cmd"]
    assert cmd[cmd.index("--exec-steps") + 1] == "1"
    assert cmd[cmd.index("--server-args") + 1].endswith(" --temporal-ensemble 0.01")
    assert jobs.jobs[0]["params"]["temporal_ensemble"] == 0.01 and jobs.jobs[0]["params"]["exec_steps"] == 1
    svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_shop", routes=ROUTES))
    cmd = jobs.jobs[1]["cmd"]
    assert cmd[cmd.index("--exec-steps") + 1] == "10" and "--temporal" not in cmd[cmd.index("--server-args") + 1]
    with pytest.raises(StudioInvalidError, match="coordinator"):
        svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_pick", model_id="act_cube/030000",
                                             temporal_ensemble=0.01))


def test_shared_model_with_item_code_is_detected_and_only_runs_in_sim(make):
    shared = model("act_shop_all_item", state_dim=22)
    models = {**SHOP, "act_shop_all_item/015000": shared, "act_cube/030000": model("act_cube", state_dim=18)}
    svc, jobs, _ = make(device=JETSON, models=models)
    routes = dict.fromkeys(ROUTES, "act_shop_all_item/015000")
    svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_shop", routes=routes, temporal_ensemble=0.01))
    args = jobs.jobs[0]["cmd"][jobs.jobs[0]["cmd"].index("--server-args") + 1]
    assert args.endswith("--temporal-ensemble 0.01 --item-onehot") and jobs.jobs[0]["params"]["item_code"]
    with pytest.raises(StudioInvalidError, match="cả bốn món"):
        svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_shop", model_id="act_shop_all_item/015000"))
    with pytest.raises(StudioInvalidError, match="trộn"):
        svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_shop", routes={**routes, "cola": ROUTES["cola"]}))
    with pytest.raises(StudioInvalidError, match="Jetson"):
        svc.submit_gate2(Gate2JobRequest(task_id="dual_orca_shop", routes=routes))


def test_simtest_single_model_uses_policy_server_and_test_seeds(make):
    svc, jobs, root = make()
    svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_pick", model_id="act_cube/030000", episodes=20))
    cmd = jobs.jobs[0]["cmd"]
    assert cmd[cmd.index("--checkpoint") + 1] == str(root / "outputs/act_cube/checkpoints/015000/pretrained_model")
    assert "--server-script" not in cmd and cmd[cmd.index("--seed") + 1] == "100000"
    assert cmd[cmd.index("--episode-seconds") + 1] == "8.0" and cmd[cmd.index("--data-root") + 1] == str(root)
    assert Path(cmd[cmd.index("--sim-script") + 1]).name == "dual_orca_pick_sim.py"


def test_lab_test_seed_replaces_the_public_range_in_simtest_and_gate2(make):
    """ADR-015: server của lab đặt STUDIO_TEST_SEED_BASE riêng; test sim và kiểm tra trên thiết bị chạy từ số đó, và job ghi
    là bộ test của lab. Không đặt thì bộ công khai 100 000 (kỹ sư luyện ở máy mình)."""
    svc, jobs, _ = make(device=JETSON, test_seed=731_000)
    svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_pick", model_id="act_cube/030000"))
    svc.submit_gate2(Gate2JobRequest(task_id="dual_orca_pick", model_id="act_cube/030000"))
    sim_cmd = jobs.jobs[0]["cmd"]
    plan = json.loads(Path(jobs.jobs[1]["cmd"][-1]).read_text(encoding="utf-8"))
    gate2_cmd = plan["steps"][-2]["cmd"]
    assert sim_cmd[sim_cmd.index("--seed") + 1] == "731000" and gate2_cmd[gate2_cmd.index("--seed") + 1] == "731000"
    assert [j["params"]["test_seeds"] for j in jobs.jobs] == ["lab", "lab"]

    svc, jobs, _ = make()
    svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_pick", model_id="act_cube/030000"))
    assert jobs.jobs[0]["params"]["test_seeds"] == "public"


def test_simtest_coordinator_routes_every_item_to_the_router(make):
    svc, jobs, _ = make()
    svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_shop", routes=ROUTES, label="act_coord_v3"))
    cmd = jobs.jobs[0]["cmd"]
    assert Path(cmd[cmd.index("--server-script") + 1]).name == "shop_router_server.py"
    route = cmd[cmd.index("--server-args") + 1]
    assert route.startswith("--route ") and all(f"{i}=" in route for i in ROUTES)
    assert cmd[cmd.index("--episode-seconds") + 1] == "24.0" and jobs.jobs[0]["params"]["label"] == "act_coord_v3"


def test_simtest_checks_routes_robot_and_gate1(make):
    svc, _, _ = make()
    with pytest.raises(StudioInvalidError, match="mỗi món"):
        svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_shop", routes={"cola": ROUTES["cola"]}))
    with pytest.raises(StudioInvalidError, match="một model"):
        svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_shop"))
    with pytest.raises(LookupError):
        svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_pick", model_id="missing/1"))
    svc, _, _ = make(models={"pallet/1": model("pallet", robot="humanoid_yellowarm")})
    with pytest.raises(StudioInvalidError, match="robot"):
        svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_pick", model_id="pallet/1"))
    svc, _, _ = make(gate1=FakeGate1(failing={"act_cube/030000"}))
    with pytest.raises(StudioInvalidError, match="kiểm tra tĩnh"):
        svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_pick", model_id="act_cube/030000"))


def test_turbovla_runs_alone_in_sim_but_not_through_the_router_or_on_the_jetson(make):
    """Một checkpoint TurboVLA chạy test sim qua policy_server.py (tự chuyển sang Python TurboVLA); coordinator của shop
    và kiểm tra trên thiết bị chưa hỗ trợ TurboVLA nên từ chối trước khi xếp job."""
    tv = model("tv_shop", mtype="turbovla")
    svc, jobs, root = make(device=JETSON, models={**SHOP, tv.id: tv})
    svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_shop", model_id=tv.id))
    cmd = jobs.jobs[0]["cmd"]
    assert cmd[cmd.index("--checkpoint") + 1] == str(root / tv.path) and "--server-script" not in cmd
    with pytest.raises(StudioInvalidError, match="coordinator"):
        svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_shop", routes={**ROUTES, "cola": tv.id}))
    with pytest.raises(StudioInvalidError, match="TurboVLA"):
        svc.submit_gate2(Gate2JobRequest(task_id="dual_orca_shop", model_id=tv.id))
    with pytest.raises(StudioInvalidError, match="chỉ hỗ trợ ACT và SmolVLA"):
        svc.submit_deploy_build(tv.id)
    assert len(jobs.jobs) == 1


# --------------------------------------------------------------------------------------------------- cổng 2
def test_gate2_without_device_is_skipped(make):
    svc, jobs, _ = make()
    with pytest.raises(StudioInvalidError, match="bỏ qua: máy này không có thiết bị"):
        svc.submit_gate2(Gate2JobRequest(task_id="dual_orca_pick", model_id="act_cube/030000"))
    assert jobs.jobs == []


def test_gate2_plan_exports_deploys_for_evaluation_runs_and_reports(make):
    svc, jobs, root = make(device=JETSON)
    r = svc.submit_gate2(Gate2JobRequest(task_id="dual_orca_shop", routes=ROUTES, label="act_coord_v3"))
    job = jobs.jobs[0]
    assert job["type"] == "gate2" and Path(job["cmd"][1]).name == "flow_runner.py"
    plan = json.loads(Path(job["cmd"][-1]).read_text(encoding="utf-8"))
    names = [s["name"] for s in plan["steps"]]
    assert len(names) == 2 * 4 + 2 and names[-1] == "ghi kết quả kiểm tra trên thiết bị"
    deploys = [s["cmd"] for s in plan["steps"] if s["name"].startswith("deploy")]
    assert all("--force" in c and c[c.index("--host") + 1] == "10.0.0.5" for c in deploys)
    sim = plan["steps"][-2]
    assert sim["env"]["RMW_IMPLEMENTATION"] == "rmw_fastrtps_cpp" and sim["env"]["PATH"][0] == "prepend"
    route = sim["cmd"][sim["cmd"].index("--agent-route") + 1]
    assert route.split() == [f"{i}=act_shop_{i}" for i in ("cola", "soda", "chips", "teddy")]
    assert sim["cmd"][sim["cmd"].index("--seed") + 1] == "100000"
    assert r.result.startswith("results/gate2/act_coord_v3__jetson-agx-orin-32-gb-30-w__")
    report = json.loads((Path(job["cmd"][-1]).parent / "report.json").read_text(encoding="utf-8"))
    assert [m["item"] for m in report["models"]] == ["cola", "soda", "chips", "teddy"]


# --------------------------------------------------------------------------------------------------- thiết bị
def test_device_status_never_exposes_connection_details(make):
    svc, _, _ = make(device=JETSON, http_get=lambda url: [{"id": "act-cube", "version": "v1"}])
    st = svc.device_status(probe=True)
    assert st.jetson_configured and st.reachable and st.models == ["act-cube/v1"]
    assert "10.0.0.5" not in st.model_dump_json() and "C:/k" not in st.model_dump_json()

    def down(url):
        raise OSError("refused")

    svc, _, _ = make(device=JETSON, http_get=down)
    assert svc.device_status(probe=True).reachable is False
    svc, _, _ = make()
    st = svc.device_status(probe=True)
    assert not st.jetson_configured and st.reachable is None and "bỏ qua" in st.detail


# --------------------------------------------------------------------------------------------------- runner
def test_flow_runner_stops_at_the_first_failing_step(tmp_path):
    status = tmp_path / "status.json"
    plan = {"status": str(status), "steps": [
        {"name": "a", "cmd": [sys.executable, "-c", "print('a')"], "env": {"X_FLOW": "1"}},
        {"name": "b", "cmd": [sys.executable, "-c", "import sys; sys.exit(3)"]},
        {"name": "c", "cmd": [sys.executable, "-c", "open('never', 'w')"], "cwd": str(tmp_path)},
    ]}
    assert flow_runner.run(plan) == 3
    rows = json.loads(status.read_text(encoding="utf-8"))["steps"]
    assert [r["state"] for r in rows] == ["done", "failed", "pending"] and not (tmp_path / "never").exists()


def test_flow_runner_prepends_path_like_variables(monkeypatch):
    monkeypatch.setenv("FLOW_TEST_PATH", "old")
    import os
    env = flow_runner.merged_env({"FLOW_TEST_PATH": ["prepend", "new"], "PLAIN": 5})
    assert env["FLOW_TEST_PATH"] == "new" + os.pathsep + "old" and env["PLAIN"] == "5"


# --------------------------------------------------------------------------------------------------- kết quả cổng 2
def test_gate2_report_splits_episodes_per_item_and_is_readable_by_gate2_service(tmp_path):
    rows = [{"seed": 100000 + i, "success": i % 2 == 0, "routed_item": ("cola", "teddy")[i % 2]} for i in range(10)]
    eps = tmp_path / "episodes.jsonl"
    eps.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "root" / "results" / "gate2"
    plan = {"episodes": str(eps), "out_dir": str(out), "run": "coord__jetson__20261123", "version": "web-1",
            "since": "2026-11-23 16:00:00", "device_label": "Jetson AGX Orin 32 GB (30 W)", "ssh": None,
            "models": [{"model_id": "act_shop_cola/015000", "profile": "act_shop_cola", "item": "cola"},
                       {"model_id": "act_shop_teddy/015000", "profile": "act_shop_teddy", "item": "teddy"}]}
    written = gate2_report.write(plan)
    assert [p.name for p in written] == ["coord__jetson__20261123__cola.json", "coord__jetson__20261123__teddy.json"]
    cola = json.loads(written[0].read_text(encoding="utf-8"))
    assert cola["infer_ms"] is None and "Không đo được độ trễ" in cola["notes"]
    paths = StudioPaths(db=None, data_root=tmp_path / "root", assets_root=None, train_python=None)
    runs = {r.model_id: r for r in Gate2Results(paths).list_runs()}
    assert runs["act_shop_cola/015000"].n == 5 and runs["act_shop_cola/015000"].k == 5
    assert runs["act_shop_teddy/015000"].k == 0 and runs["act_shop_teddy/015000"].verdict == "fail"


def test_gate2_report_keeps_the_bundle_plan_for_the_latency_budget(tmp_path):
    """ADR-026: the report copies H / k / Hz from the deployed bundle, so the app judges p95 against that bundle's spare
    steps (16 − 10 steps at 30 Hz → 80% × 200 ms = 160 ms), not the legacy 200 ms."""
    import zipfile

    bundle = tmp_path / "b.zip"
    with zipfile.ZipFile(bundle, "w") as z:
        z.writestr("manifest.json", json.dumps({"control_hz": 30, "chunk_size": 16, "exec_steps": 10}))
    eps = tmp_path / "episodes.jsonl"
    eps.write_text("".join(json.dumps({"seed": i, "success": True}) + "\n" for i in range(5)), encoding="utf-8")
    out = tmp_path / "root" / "results" / "gate2"
    plan = {"episodes": str(eps), "out_dir": str(out), "run": "shelf__jetson__20261213", "version": "web-1",
            "since": "2026-12-13 20:00:00", "ssh": None,
            "models": [{"model_id": "turbo/020000", "profile": "turbo", "item": None, "bundle": str(bundle)}]}
    (path,) = gate2_report.write(plan)
    desc = json.loads(path.read_text(encoding="utf-8"))
    assert (desc["control_hz"], desc["chunk_size"], desc["exec_steps"]) == (30, 16, 10)
    paths = StudioPaths(db=None, data_root=tmp_path / "root", assets_root=None, train_python=None)
    (run,) = Gate2Results(paths).list_runs()
    assert run.latency_budget_ms == 160.0
    assert gate2_report.bundle_plan(str(tmp_path / "missing.zip")) == {}


def test_gate2_latency_summary():
    s = gate2_report.summary([40.0, 42.0, 41.0, 120.0] + [41.5] * 16)
    assert s["n"] == 20 and s["max"] == 120.0 and s["median"] == 41.5 and s["p95"] <= 120.0
    assert gate2_report.summary([]) is None


def test_simtest_passes_the_rule_sets_failure_limit(make):
    """Cổng vào: bộ luật 40/50 cho hỏng tối đa 10, harness dừng sim ở lượt hỏng thứ 11 (`--max-fails`)."""
    svc, jobs, _ = make()
    svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_pick", model_id="act_cube/030000", episodes=50, max_fails=10))
    cmd = jobs.jobs[0]["cmd"]
    assert cmd[cmd.index("--max-fails") + 1] == "10" and jobs.jobs[0]["params"]["max_fails"] == 10
    svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_pick", model_id="act_cube/030000", episodes=10))
    assert "--max-fails" not in jobs.jobs[1]["cmd"]
    with pytest.raises(StudioInvalidError):
        svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_pick", model_id="act_cube/030000", episodes=10,
                                             max_fails=10))


def test_deploy_build_is_a_cpu_job_writing_under_the_data_root(make):
    svc, jobs, root = make()
    r = svc.submit_deploy_build("act_cube/030000")
    j = jobs.jobs[0]
    assert j["type"] == "deploy_build" and j["gpu"] is False
    cmd = j["cmd"]
    assert cmd[cmd.index("--family") + 1] == "act" and cmd[cmd.index("--robot-id") + 1] == "yellowarm_orca_dual"
    assert r.result == "results/deploy_build/act_cube_030000.json"
    assert cmd[cmd.index("--out") + 1] == str(root / "results" / "deploy_build" / "act_cube_030000.json")
    with pytest.raises(LookupError):
        svc.submit_deploy_build("nope/1")


# --------------------------------------------------------------------------------------------------- shop2 bằng bundle
def _shop2_inputs(root, dims=46, kinds=("single", "single", "chain")):
    import zipfile

    (root / "bundles").mkdir(exist_ok=True)
    with zipfile.ZipFile(root / "bundles" / "groot-shop2-reach_v3-x2-20k.zip", "w") as z:
        z.writestr("manifest.json", json.dumps({"id": "groot-shop2-reach", "version": "v3-x2-20k", "family": "groot",
                                                "state_dim": dims, "action_dim": dims, "training_steps": 20000}))
        z.writestr("encoder.onnx", b"x")
    (root / "bundles" / "half_written.zip").write_bytes(b"PK")  # bước xuất chưa xong
    (root / "eval").mkdir(exist_ok=True)
    cases = [{"id": f"{k}_s{100000 + i}", "kind": k, "seed": 100000 + i} for i, k in enumerate(kinds)]
    (root / "eval" / "fr2_cases_v2.json").write_text(json.dumps(
        {"schema": "shop2-fr2-cases/1", "made": "2026-12-09 10:00:00", "items": ["yakult", "coca_cola"],
         "scene": {"layout": "half", "counter_top_m": 1.1}, "switches": {}, "cases": cases}), encoding="utf-8")
    (root / "eval" / "notes.json").write_text("{}", encoding="utf-8")
    return [c["id"] for c in cases if c["kind"] == "single"]


BUNDLE_RUN = "groot-shop2-reach-v3-x2-20k-fr2_cases_v2"


def test_shop2_inputs_lists_u8_bundles_and_case_files(make):
    svc, _, root = make(device=JETSON)
    _shop2_inputs(root)
    got = svc.shop2_inputs()
    assert [b.file for b in got.bundles] == ["groot-shop2-reach_v3-x2-20k.zip"]
    assert got.bundles[0].version == "v3-x2-20k" and got.bundles[0].training_steps == 20000
    assert [(c.file, c.single, c.chain) for c in got.cases] == [("fr2_cases_v2.json", 2, 1)]
    assert got.jetson_agent


def test_shop2_bundle_fr2_runs_the_bundle_server_job_on_the_case_file(make):
    svc, jobs, root = make()
    _shop2_inputs(root)
    r = svc.submit_simtest(SimTestJobRequest(task_id="shop2", bundle="groot-shop2-reach_v3-x2-20k.zip",
                                             cases="fr2_cases_v2.json", kinds=["single", "chain_expert"]))
    job = jobs.jobs[0]
    cmd = job["cmd"]
    assert job["type"] == "simtest" and Path(cmd[2]).name == "fr2_bundle_job.py"
    assert cmd[cmd.index("--kinds") + 1] == "single,chain_expert"
    assert cmd[cmd.index("--label") + 1] == BUNDLE_RUN and "--agent-url" not in cmd
    assert r.result == f"logs/eval_simtest_shop2_{BUNDLE_RUN}_single.episodes.jsonl"  # đọc bởi danh sách FR2 của web
    assert job["params"]["bundle_version"] == "v3-x2-20k" and len(job["params"]["results"]) == 2


def test_job_cases_shows_every_scene_while_the_job_runs(make):
    svc, jobs, root = make()
    ids = _shop2_inputs(root, kinds=("single", "single", "single", "chain"))
    r = svc.submit_simtest(SimTestJobRequest(task_id="shop2", bundle="groot-shop2-reach_v3-x2-20k.zip", cases="fr2_cases_v2.json"))
    job = SimpleNamespace(status="running", params=jobs.jobs[0]["params"])
    svc.repository.get_job = lambda jid: job if jid == 1 else None
    (root / "logs").mkdir(exist_ok=True)
    row = {"case": ids[0], "kind": "single", "seed": 100000, "target": "yakult", "side": "left", "valid": True, "success": False,
           "fc": "FC02", "cause": "missed", "wall_s": 9.0}
    (root / r.result).write_text(json.dumps(row) + '\n{"half', encoding="utf-8")
    got = svc.job_cases(1)
    assert [c.state for c in got.cases] == ["done", "running", "waiting"]
    assert (got.total, got.done, got.success) == (3, 1, 0) and got.cases[0].failure == "gắp trượt (missed)"
    assert not got.cases[0].video and svc.job_case_video(1, ids[0], "single") is None
    shots = root / r.result.replace(".episodes.jsonl", ".captures")
    shots.mkdir()
    (shots / f"{ids[0]}.mp4").write_bytes(b"x")
    assert svc.job_cases(1).cases[0].video and svc.job_case_video(1, ids[0], "single") == shots / f"{ids[0]}.mp4"
    assert svc.job_case_video(1, "../../secret", "single") is None and svc.job_case_video(1, ids[0], "other") is None
    job.status = "cancelled"
    assert [c.state for c in svc.job_cases(1).cases] == ["done", "waiting", "waiting"]
    job.params = {"steps": 5}
    assert svc.job_cases(1).total == 0
    with pytest.raises(LookupError):
        svc.job_cases(2)


def test_twinbelt_cases_need_a_49_joint_bundle_and_their_own_criteria(make):
    svc, jobs, root = make()
    _shop2_inputs(root, dims=49, kinds=("single",))
    path = root / "eval" / "fr2_cases_v2.json"
    req = dict(task_id="shop2", bundle="groot-shop2-reach_v3-x2-20k.zip", cases="fr2_cases_v2.json")
    with pytest.raises(StudioInvalidError, match="46 chiều"):
        svc.submit_simtest(SimTestJobRequest(**req))
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "robot": "twinbelt"}), encoding="utf-8")
    with pytest.raises(StudioInvalidError, match="tiêu chí"):
        svc.submit_simtest(SimTestJobRequest(**req, main_criteria=["item"]))
    svc.submit_simtest(SimTestJobRequest(**req))
    assert len(jobs.jobs) == 1 and [b.file for b in svc.shop2_inputs().bundles] == [req["bundle"]]


def test_shop2_bundle_fr2_checks_dims_case_kinds_and_task(make):
    svc, jobs, root = make()
    _shop2_inputs(root, kinds=("single",))
    with pytest.raises(StudioInvalidError, match="không có case cho: chain_policy"):
        svc.submit_simtest(SimTestJobRequest(task_id="shop2", bundle="groot-shop2-reach_v3-x2-20k.zip",
                                             cases="fr2_cases_v2.json", kinds=["chain_policy"]))
    with pytest.raises(StudioInvalidError, match="không phải bộ case FR2"):
        svc.submit_simtest(SimTestJobRequest(task_id="shop2", bundle="groot-shop2-reach_v3-x2-20k.zip",
                                             cases="notes.json"))
    with pytest.raises(StudioInvalidError, match="chỉ dùng cho task shop2"):
        svc.submit_simtest(SimTestJobRequest(task_id="dual_orca_pick", model_id="act_cube/030000",
                                             bundle="groot-shop2-reach_v3-x2-20k.zip"))
    _shop2_inputs(root, dims=18)
    with pytest.raises(StudioInvalidError, match="46 chiều"):
        svc.submit_simtest(SimTestJobRequest(task_id="shop2", bundle="groot-shop2-reach_v3-x2-20k.zip",
                                             cases="fr2_cases_v2.json"))
    with pytest.raises(ValueError):  # tên file có đường dẫn: request bị từ chối trước khi tới service
        SimTestJobRequest(task_id="shop2", bundle="../x.zip", cases="fr2_cases_v2.json")
    assert jobs.jobs == []


def test_shop2_bundle_gate2_needs_agent_url_and_a_passed_fr2(make):
    svc, jobs, root = make()
    _shop2_inputs(root)
    req = Gate2JobRequest(task_id="shop2", bundle="groot-shop2-reach_v3-x2-20k.zip", cases="fr2_cases_v2.json")
    with pytest.raises(StudioInvalidError, match="STUDIO_JETSON_AGENT_URL"):
        svc.submit_gate2(req)
    svc, jobs, root = make(device=DeviceConfig(agent_url="http://j:3000/backend/api/vla"))  # không cần SSH host
    singles = _shop2_inputs(root)
    with pytest.raises(StudioConflictError, match="FR2 chưa đạt"):
        svc.submit_gate2(req)
    res = root / "logs" / f"eval_simtest_shop2_{BUNDLE_RUN}_single.episodes.jsonl"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text("".join(json.dumps({"case": c, "seed": 1, "valid": True, "success": i == 0}) + "\n"
                           for i, c in enumerate(singles)), encoding="utf-8")
    with pytest.raises(StudioConflictError, match="1/2 đạt"):
        svc.submit_gate2(req)
    res.write_text("".join(json.dumps({"case": c, "seed": 1, "valid": True, "success": True}) + "\n"
                           for c in singles), encoding="utf-8")
    r = svc.submit_gate2(req)
    plan = json.loads(Path(jobs.jobs[0]["cmd"][-1]).read_text(encoding="utf-8"))
    upload, sim = plan["steps"]
    assert Path(upload["cmd"][2]).name == "jetson_upload_bundle.py" and "--host" not in upload["cmd"]
    assert sim["cmd"][sim["cmd"].index("--agent-url") + 1] == "http://j:3000/backend/api/vla"
    assert sim["env"]["RMW_IMPLEMENTATION"] == "rmw_fastrtps_cpp"
    assert r.result == f"results/jetson_eval_groot_shop2_{BUNDLE_RUN}_single.jsonl"


# --------------------------------------------------------------------------------------------------- shop2 benchmark
def _shop2_bench(root):
    d = root / "benchmarks" / "shop2" / "v1" / "dev"
    (d / "scenes").mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(
        {"schema": "shop2-bench/1", "split": "dev", "made": "2026-12-09", "items": ["yakult", "coca_cola"],
         "scene": {"layout": "rand", "counter_top_m": 1.1}, "switches": {},
         "suites": {"S01": {"about": "one request", "scenes": 4}, "R2": {"about": "second request", "scenes": 0}}}),
        encoding="utf-8")
    return d


def test_shop2_bench_listed_and_run_locally_or_on_the_jetson(make):
    svc, jobs, root = make()
    _shop2_inputs(root)
    d = _shop2_bench(root)
    got = svc.shop2_inputs().benchmarks
    assert [(b.name, b.split, b.suites) for b in got] == [("v1/dev", "dev", {"S01": 4, "R2": 0})]
    req = Shop2BenchJobRequest(bundle="groot-shop2-reach_v3-x2-20k.zip", benchmark="v1/dev", suites=["S01"],
                               items=["yakult"], arms=["left"], limit_per_suite=3)
    r = svc.submit_shop2_bench(req)
    cmd = jobs.jobs[0]["cmd"]
    assert jobs.jobs[0]["type"] == "simtest" and Path(cmd[2]).name == "fr2_bundle_job.py"
    assert cmd[cmd.index("--bench") + 1] == str(d) and cmd[cmd.index("--bench-suites") + 1] == "S01"
    assert cmd[cmd.index("--bench-items") + 1] == "yakult" and cmd[cmd.index("--bench-limit") + 1] == "3"
    assert "--agent-url" not in cmd and r.result.startswith("results/shop2_bench_")
    with pytest.raises(StudioInvalidError, match="không có cảnh cho suite: R2"):
        svc.submit_shop2_bench(req.model_copy(update={"suites": ["R2"], "label": "other"}))
    with pytest.raises(StudioInvalidError, match="STUDIO_JETSON_AGENT_URL"):
        svc.submit_shop2_bench(req.model_copy(update={"where": "jetson", "label": "j"}))
    svc, jobs, root = make(device=DeviceConfig(agent_url="http://j:3000/backend/api/vla"))
    _shop2_inputs(root)
    _shop2_bench(root)
    svc.submit_shop2_bench(req.model_copy(update={"where": "jetson"}))  # not Gate 2: no FR2 needed first
    upload, sim = json.loads(Path(jobs.jobs[0]["cmd"][-1]).read_text(encoding="utf-8"))["steps"]
    assert Path(upload["cmd"][2]).name == "jetson_upload_bundle.py"
    assert sim["cmd"][sim["cmd"].index("--agent-url") + 1] == "http://j:3000/backend/api/vla"
    with pytest.raises(ValueError):
        Shop2BenchJobRequest(bundle="groot-shop2-reach_v3-x2-20k.zip", benchmark="../x/dev", suites=["S01"])


def test_shop2_bench_runs_summarise_cases(make):
    svc, _, root = make()
    (root / "results").mkdir()
    stage = {"request": 1, "target": "yakult", "side": "left", "grasp": "top", "task": "put the yakult ...",
             "success": False, "valid": True, "fc": "FC05", "fail_step": "carry", "cause": "dropped", "sim_s": 9.0,
             "stopped_early": True, "phases": [["reach", 0.0]]}
    rows = [{"case": "S01-dev-0", "suite": "S01", "seed": 1, "valid": True, "success": False, "requests": 1,
             "requests_done": 1, "wall_s": 60, "stages": [stage], "profile": "p", "version": "v", "transport": "jetson",
             "benchmark": {"task": "shop2", "version": "v1", "split": "dev"}},
            {"case": "S01-dev-1", "suite": "S01", "seed": 2, "valid": True, "success": True, "requests": 1,
             "requests_done": 1, "wall_s": 50, "stages": [{**stage, "success": True, "fc": None, "fail_step": None}]}]
    (root / "results" / "shop2_bench_x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (run,) = svc.shop2_bench_runs()
    assert (run.cases, run.valid, run.success, run.transport) == (2, 2, 1, "jetson")
    assert run.suites[0]["early_stops"] == 2 and run.item_arm == [{"item": "yakult", "side": "left", "requests": 2,
                                                                  "success": 1}]
    assert run.failures == [{"fc": "FC05", "name": "dropped the item", "step": "carry", "count": 1}]
    assert run.rows[0]["stages"][0]["cause"] == "dropped" and run.report is None


def test_shop2_bench_capture_and_criteria(make):
    svc, jobs, root = make()[:3]
    flags = svc._shop2_eval_flags
    base = {"bundle": "b.zip", "benchmark": "v1/dev", "suites": ["S01"]}
    assert flags(Shop2BenchJobRequest(**base)) == (["--capture", "head"], "")
    got, suffix = flags(Shop2BenchJobRequest(**base, capture="off", main_criteria=["finish"], extra_criteria=["hold"]))
    assert got == ["--main-criteria", "finish", "--extra-criteria", "hold"] and suffix == "-main-finish-extra-hold"
    for bad in ({"main_criteria": []}, {"extra_criteria": ["hold"]}, {"main_criteria": ["hold"], "extra_criteria": ["hold"]}):
        with pytest.raises(ValueError):
            Shop2BenchJobRequest(**base, **bad)
