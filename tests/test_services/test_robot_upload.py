"""Thêm robot từ gói mô tả tải lên: giải nén an toàn, kiểm URDF, mesh thiếu, USD tùy chọn, trùng id, và route (kèm chủ)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.deps import get_access_guard, get_identity, get_robot_uploader
from src.api.robot_upload_routes import router
from src.models.auth import Identity
from src.models.training import StudioConflictError, StudioInvalidError
from src.services.access_service import AccessService
from src.services.robot_upload import RobotUploadService, resolve_mesh
from src.services.studio_indexer import StudioIndex
from src.services.studio_manage import StudioManage
from src.services.studio_repository import SqliteStudioRepository
from tests.studio_sample import make_db, make_sample_tree, seed_user_rows

URDF = """<?xml version="1.0"?>
<robot name="gripper_bot">
  <link name="base"><visual><geometry><mesh filename="package://gb_description/meshes/base.stl"/></geometry></visual></link>
  <link name="l1"><visual><geometry><mesh filename="../meshes/l1.stl"/></geometry></visual></link>
  <link name="l2"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/></joint>
  <joint name="j2" type="prismatic"><parent link="l1"/><child link="l2"/></joint>
  <joint name="fixed_cam" type="fixed"><parent link="l2"/><child link="base"/></joint>
</robot>
"""


def make_zip(files: dict[str, bytes | str]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n, b in files.items():
            z.writestr(n, b)
    return out.getvalue()


GOOD = {
    "gb/gb_description/robots/gb.urdf": URDF,
    "gb/gb_description/meshes/base.stl": b"solid",
    "gb/gb_description/meshes/l1.stl": b"solid",
    "gb/gb_description/CMakeLists.txt": "cmake",
    "gb/gb_description/launch/view.launch.py": "print()",
}


@pytest.fixture
def env(tmp_path):
    tree = make_sample_tree(tmp_path / "sample")
    db = make_db(tmp_path / "studio.db")
    seed_user_rows(db)
    paths = tree.paths(db)
    index = StudioIndex(paths)
    index.reindex()
    svc = RobotUploadService(paths, StudioManage(paths, index), max_bytes=50 << 20)
    return svc, paths, SqliteStudioRepository(paths)


def up(svc, data: bytes, rid="gb_arm", filename=None, **kw):
    p = svc.incoming_path()
    Path(p).write_bytes(data)
    return svc.upload(p, robot_id=rid, name=kw.pop("name", None), kind=kw.pop("kind", "arm"), description=None,
                      filename=filename, **kw)


def test_zip_upload_creates_robot(env):
    svc, paths, repo = env
    r = up(svc, make_zip(GOOD))
    assert r.urdf == "gb/gb_description/robots/gb.urdf" and r.usd is None and r.joints == 2
    assert r.missing_meshes == [] and sorted(r.skipped) == ["gb/gb_description/CMakeLists.txt",
                                                            "gb/gb_description/launch/view.launch.py"]
    assert any("Chưa có USD" in w for w in r.warnings)
    assert (paths.design / "gb_arm" / "gb" / "gb_description" / "meshes" / "l1.stl").is_file()
    assert not (paths.design / "gb_arm" / "gb" / "gb_description" / "CMakeLists.txt").exists()
    robot = repo.get_robot("gb_arm")
    assert robot.robot.name == "gripper_bot" and robot.robot.urdf and robot.robot.state_dim == 2
    assert [d.dir for d in repo.design_dirs() if d.dir.startswith(".")] == []  # thư mục tạm không hiện ở form
    assert not list((paths.design / ".incoming").iterdir())


def test_usd_in_package_is_used(env):
    svc, _, repo = env
    r = up(svc, make_zip({**GOOD, "gb/gb_description/usd/gb.usda": "#usda 1.0"}), rid="gb_usd")
    assert r.usd == "gb/gb_description/usd/gb.usda" and not any("Chưa có USD" in w for w in r.warnings)
    assert repo.get_robot("gb_usd").robot.usd


def test_single_urdf_file_reports_missing_meshes(env):
    svc, _, _ = env
    r = up(svc, URDF.encode(), rid="only_urdf", filename="gb.urdf", state_dim=7, action_dim=7)
    assert r.urdf == "gb.urdf" and len(r.missing_meshes) == 2 and r.joints == 2


@pytest.mark.parametrize(
    ("files", "match"),
    [
        ({"a/../../evil.urdf": URDF}, "không hợp lệ"),
        ({"r/robot.urdf.xacro": "<robot/>"}, "xacro"),
        ({"r/readme.txt": "x"}, "không có file .urdf"),
        ({"r/a.urdf": URDF, "r/b.urdf": URDF}, "chọn một"),
        ({"r/a.urdf": "<robot name='x'></robot>"}, "không có <link>"),
        ({"r/a.urdf": "<!DOCTYPE x [<!ENTITY a 'b'>]><robot><link name='a'/></robot>"}, "DOCTYPE"),
        ({"r/a.urdf": "<robot><link"}, "XML"),
    ],
)
def test_bad_packages_rejected_and_nothing_kept(env, files, match):
    svc, paths, repo = env
    with pytest.raises(StudioInvalidError, match=match):
        up(svc, make_zip(files), rid="bad_one")
    assert not (paths.design / "bad_one").exists() and repo.get_robot("bad_one") is None
    assert not list((paths.design / ".incoming").iterdir())


def test_existing_id_or_folder_conflicts(env):
    svc, paths, _ = env
    up(svc, make_zip(GOOD), rid="dup_arm")
    with pytest.raises(StudioConflictError):
        up(svc, make_zip(GOOD), rid="dup_arm")


def test_mesh_resolution_matches_viewer():
    urdf = Path("gb_description/robots/gb.urdf").as_posix()
    from pathlib import PurePosixPath

    u = PurePosixPath(urdf)
    assert str(resolve_mesh("package://gb_description/meshes/a.stl", u)) == "gb_description/meshes/a.stl"
    assert str(resolve_mesh("package://other_pkg/m/a.stl", u)) == "other_pkg/m/a.stl"
    assert str(resolve_mesh("../meshes/a.stl", u)) == "gb_description/meshes/a.stl"
    assert resolve_mesh("../../../outside.stl", u) is None
    assert resolve_mesh("file:///abs/a.stl", u) is None


def test_route_upload_claims_owner(env, tmp_path):
    svc, _, _ = env
    access = AccessService(tmp_path / "access.db")
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_robot_uploader] = lambda: svc
    app.dependency_overrides[get_access_guard] = lambda: access
    me = Identity(mode="cloudflare", email="long@lab.vn", role="engineer")
    app.dependency_overrides[get_identity] = lambda: me
    c = TestClient(app)
    r = c.post("/api/robots/upload", params={"id": "route_arm", "kind": "arm"}, content=make_zip(GOOD),
               headers={"Content-Type": "application/zip"})
    assert r.status_code == 201, r.text
    assert access.describe(me, "robot", "route_arm").owner == "long@lab.vn"
    assert c.post("/api/robots/upload", params={"id": "x_arm"}, content=b"").status_code == 400
    bad = c.post("/api/robots/upload", params={"id": "y_arm"}, content=b"not a zip", headers={"Content-Type": "application/zip"})
    assert bad.status_code == 400


def test_single_top_folder_is_the_ros_package(env):
    """Zip nén cả thư mục gói ROS: giữ thư mục đó, vì `package://<gói>/` trỏ vào nó."""
    svc, _, _ = env
    files = {k.removeprefix("gb/"): v for k, v in GOOD.items()}
    r = up(svc, make_zip(files), rid="pkg_root")
    assert r.urdf == "gb_description/robots/gb.urdf" and r.missing_meshes == []


def test_deleting_uploaded_robot_deletes_its_folder(env):
    svc, paths, repo = env
    up(svc, make_zip(GOOD), rid="gone_arm")
    assert (paths.design / "gone_arm" / ".uploaded.json").is_file()
    assert svc.manager.delete_robot("gone_arm") == "removed_with_files"
    assert not (paths.design / "gone_arm").exists() and repo.get_robot("gone_arm") is None
    up(svc, make_zip(GOOD), rid="gone_arm")  # cùng id tải lại được


def test_folders_not_made_by_upload_are_kept(env):
    svc, paths, _ = env
    # robot tự tạo trỏ vào thư mục chép tay (không có dấu): xóa robot, giữ file
    hand = paths.design / "hand_made"
    (hand / "r").mkdir(parents=True)
    (hand / "r" / "a.urdf").write_text(URDF, encoding="utf-8")
    (hand / "r" / "a.usda").write_text("#usda 1.0", encoding="utf-8")
    svc.manager.create_robot({"id": "hand_made", "name": "x", "design_dir": "hand_made", "urdf": "r/a.urdf",
                              "usd": "r/a.usda"})
    assert svc.manager.delete_robot("hand_made") == "removed" and (hand / "r" / "a.urdf").is_file()
    # dấu của robot khác: không xóa
    up(svc, make_zip(GOOD), rid="owner_a")
    (paths.design / "owner_a" / ".uploaded.json").write_text('{"robot_id": "someone_else"}', encoding="utf-8")
    assert svc.manager.delete_robot("owner_a") == "removed" and (paths.design / "owner_a").is_dir()
