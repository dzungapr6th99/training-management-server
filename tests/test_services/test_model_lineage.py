"""ADR-016: model = dòng huấn luyện; huấn luyện tiếp từ checkpoint. Dữ liệu từ cây mẫu (`smolvla_pallet_l1`, 2 checkpoint)
cộng các run huấn luyện tiếp ghi thẳng vào chỉ mục."""

from __future__ import annotations

import sqlite3

import pytest

from src.models.training import StudioInvalidError
from src.services.model_lineage import LineageService
from src.services.studio_indexer import StudioIndex
from src.services.studio_jobs import StudioJobs
from tests.studio_sample import make_db, make_sample_tree

BASE = "smolvla_pallet_l1"
PARENT = f"{BASE}/000200"
PARENT_PATH = f"outputs/{BASE}/checkpoints/000200/pretrained_model"


@pytest.fixture
def env(tmp_path):
    tree = make_sample_tree(tmp_path / "sample")
    db = make_db(tmp_path / "studio.db")
    py = tmp_path / "py"
    py.write_text("")
    paths = tree.paths(db, train_python=py)
    StudioIndex(paths).reindex()
    return tree, db, paths


def add_run(db, rid: str, init: str | None, ckpts=("001000", "002000"), mtype="smolvla"):
    con = sqlite3.connect(db)
    try:
        con.execute("INSERT INTO train_run (id, model_type, dataset_id, init, steps, checkpoints, last_checkpoint) "
                    "VALUES (?,?,?,?,?,?,?)", (rid, mtype, "yellowarm_pallet_l1", init, 2000,
                                               '["' + '","'.join(ckpts) + '"]', ckpts[-1]))
        for i, c in enumerate(ckpts):
            con.execute("INSERT INTO model (id, run_id, checkpoint, model_type, path, state_dim, action_dim, status, hidden) "
                        "VALUES (?,?,?,?,?,?,?,?,0)", (f"{rid}/{c}", rid, c, mtype,
                                                       f"outputs/{rid}/checkpoints/{c}/pretrained_model", 16, 16,
                                                       "final" if i == len(ckpts) - 1 else "intermediate"))
        con.commit()
    finally:
        con.close()


# --------------------------------------------------------------------------------------------- nhận ra cha
@pytest.mark.parametrize("init", [PARENT_PATH, PARENT_PATH.removesuffix("/pretrained_model"),
                                  "D:/lab/data/" + PARENT_PATH, PARENT_PATH.replace("/", "\\"), PARENT])
def test_continued_run_joins_the_parent_lineage(env, init):
    """Đường dẫn checkpoint cha ở mọi dạng hay gặp (có / không /pretrained_model, tuyệt đối, dấu \\, id model)."""
    _, db, paths = env
    add_run(db, "ft_shop", init)
    lines = {d.id: d for d in LineageService(paths).list()}
    assert "ft_shop" not in lines
    line = LineageService(paths).get(BASE)
    assert [r.run_id for r in line.runs] == [BASE, "ft_shop"]
    assert line.runs[1].parent_model_id == PARENT and line.runs[1].parent_source == "auto"
    assert line.n_checkpoints == 4 and line.latest_model_id == "ft_shop/002000"
    assert LineageService(paths).of_model("ft_shop/001000") == BASE


def test_unrelated_start_is_its_own_model(env):
    _, db, paths = env
    add_run(db, "fresh_act", "scratch (lerobot defaults)", mtype="act")
    ids = {d.id for d in LineageService(paths).list()}
    assert {BASE, "fresh_act"} <= ids


def test_checkpoints_are_ordered_by_step(env):
    _, db, paths = env
    add_run(db, "ft_order", PARENT_PATH, ckpts=("010000", "002000", "005000"))
    run = LineageService(paths).get(BASE).runs[1]
    assert [c.checkpoint for c in run.checkpoints] == ["002000", "005000", "010000"]


def test_lineages_file_names_and_hides_lineages(env):
    """`lineages.json`: tên hiển thị thay id ở danh sách và chi tiết; dòng bị ẩn không có trong danh sách, vẫn mở theo id."""
    import json

    _, db, paths = env
    add_run(db, "fresh_act", "scratch (lerobot defaults)", mtype="act")
    (paths.data_root / "lineages.json").write_text(
        json.dumps({"names": {BASE: "pallet-smolvla", "fresh_act": "  "}, "hidden": ["fresh_act"]}), encoding="utf-8")
    svc = LineageService(paths)
    listed = {d.id: d for d in svc.list()}
    assert "fresh_act" not in listed and listed[BASE].name == "pallet-smolvla"
    assert svc.get(BASE).name == "pallet-smolvla"
    assert svc.get("fresh_act") is not None and svc.get("fresh_act").name is None  # tên rỗng = không đặt


def test_broken_lineages_file_is_ignored(env):
    _, _, paths = env
    (paths.data_root / "lineages.json").write_text("{not json", encoding="utf-8")
    assert BASE in {d.id for d in LineageService(paths).list()}


# --------------------------------------------------------------------------------------------- gắn tay
def test_manual_parent_links_unlinks_and_rejects_cycles(env):
    _, db, paths = env
    svc = LineageService(paths)
    add_run(db, "cli_run", "/home/x/some/other/path")  # chạy tay, chỉ mục không nhận ra
    assert {d.id for d in svc.list()} >= {BASE, "cli_run"}

    line = svc.set_parent("cli_run", PARENT)
    assert line.id == BASE and line.runs[1].parent_source == "manual"
    assert "cli_run" not in {d.id for d in svc.list()}

    with pytest.raises(StudioInvalidError, match="chính run"):
        svc.set_parent("cli_run", "cli_run/001000")
    add_run(db, "grandchild", "cli_run/002000")
    with pytest.raises(StudioInvalidError, match="vòng"):
        svc.set_parent(BASE, "grandchild/002000")  # gốc huấn luyện tiếp từ cháu của nó: vòng
    with pytest.raises(LookupError):
        svc.set_parent("no_such_run", PARENT)

    svc.set_parent("cli_run", None)  # bỏ gắn tay: về tự nhận ra (không nhận ra → gốc riêng)
    assert "cli_run" in {d.id for d in svc.list()}


def test_hand_registered_model_is_its_own_lineage(env):
    _, db, paths = env
    con = sqlite3.connect(db)
    con.execute("INSERT INTO model (id, run_id, model_type, path, status, hidden) VALUES "
                "('custom/ckpt-1', NULL, 'act', 'models/custom', 'custom', 0)")
    con.commit()
    con.close()
    line = LineageService(paths).get("custom/ckpt-1")
    assert line is not None and line.runs[0].run_id is None and line.latest_model_id == "custom/ckpt-1"


# --------------------------------------------------------------------------------------------- huấn luyện tiếp
def test_train_from_checkpoint_uses_policy_path_and_records_parent(env):
    tree, _, paths = env
    (tree.data_root / PARENT_PATH).mkdir(parents=True, exist_ok=True)
    r = StudioJobs(paths, StudioIndex(paths), gpu_probe=lambda: None)
    cmd, params = r.build_train("yellowarm_pallet_l1", "smolvla", 100, 8, "ft_web", init_model_id=PARENT)
    assert f"--policy.path={tree.data_root / PARENT_PATH}" in cmd and not any(c.startswith("--policy.type") for c in cmd)
    assert params["init"] == PARENT_PATH and params["init_model"] == PARENT


@pytest.mark.parametrize(("args", "match"), [
    (("yellowarm_pallet_l1", "act"), "là smolvla"),
    (("dual_orca_pick_v1", "smolvla"), "không khớp dataset"),
])
def test_train_from_checkpoint_checks_type_and_dims(env, args, match):
    tree, _, paths = env
    (tree.data_root / PARENT_PATH).mkdir(parents=True, exist_ok=True)
    (tree.data_root / "datasets" / "lerobot" / "dual_orca_pick_v1" / "data").mkdir(parents=True, exist_ok=True)
    r = StudioJobs(paths, StudioIndex(paths), gpu_probe=lambda: None)
    with pytest.raises(StudioInvalidError, match=match):
        r.build_train(*args, 100, 8, "ft_bad", init_model_id=PARENT)
    with pytest.raises(StudioInvalidError, match="không có checkpoint"):
        r.build_train("yellowarm_pallet_l1", "smolvla", 100, 8, "ft_bad", init_model_id="nope/000001")


def test_routes_list_get_and_set_parent(env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api.deps import get_lineage
    from src.api.lineage_routes import router

    _, db, paths = env
    add_run(db, "cli_run", "/elsewhere")
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_lineage] = lambda: LineageService(paths)
    c = TestClient(app)
    assert {x["id"] for x in c.get("/api/lineages").json()} >= {BASE, "cli_run"}
    assert c.get("/api/lineage", params={"id": "missing"}).status_code == 404
    r = c.put("/api/runs/cli_run/parent", json={"model_id": PARENT})
    assert r.status_code == 200 and r.json()["id"] == BASE
    assert c.get("/api/lineage-of", params={"model_id": "cli_run/002000"}).json() == BASE
    assert c.put("/api/runs/nope/parent", json={"model_id": PARENT}).status_code == 404
    assert c.put("/api/runs/cli_run/parent", json={"model_id": "cli_run/001000"}).status_code == 400
