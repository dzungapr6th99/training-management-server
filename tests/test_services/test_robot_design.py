"""Thiết kế robot: đọc URDF, các lớp USD (.usda, lớp mạnh thắng, độ → radian), ghi đè sim, và chỉ phục vụ file trong thư mục.

Dữ liệu dựng tay theo đúng hình dạng của `yellowarm_orca_dual`: lớp sim chỉ `over` drive, lớp physics của importer giữ giới hạn
(theo độ), `embodiment.yaml` ghi đè giới hạn J1 lúc chạy sim.
"""

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient

from src.models.review import RobotMeta
from src.services.robot_design import RobotDesignService

URDF = """<robot name="r">
  <joint name="j1" type="revolute"><limit lower="-6.14355" upper="-0.13961" effort="22.8" velocity="1.57079"/></joint>
  <joint name="finger" type="revolute"><limit lower="0" upper="1.5" effort="100" velocity="100"/></joint>
  <joint name="mount" type="fixed"/>
</robot>
"""

SIM = """#usda 1.0
def Xform "robot" (
    prepend references = @./base/robot.usda@
)
{
    over "Physics"
    {
        over "j1" (
            prepend apiSchemas = ["PhysicsDriveAPI:angular"]
        )
        {
            float drive:angular:physics:maxForce = 22.8
            float physxJoint:maxJointVelocity = 33.460735
            float drive:angular:physics:stiffness = 1745.3292
        }
    }
}
"""

BASE = """#usda 1.0
def Xform "robot" (
    prepend payload = [@./physics.usda@, @./geometries.usd@]
)
{
}
"""

PHYSICS = """#usda 1.0
def Scope "Physics"
{
    def PhysicsRevoluteJoint "j1" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        float drive:angular:physics:maxForce = 99
        float physics:lowerLimit = -351.99948
        float physics:upperLimit = -7.999
    }
    def PhysicsRevoluteJoint "finger"
    {
        float drive:angular:physics:maxForce = 1
        float physics:lowerLimit = 0
        float physics:upperLimit = 85.94
    }
}
"""


class Reader:
    def __init__(self, robot):
        self.robot = robot

    def get_robot(self, robot_id):
        return self.robot if robot_id == self.robot.id else None


def make(tmp_path: Path, design_dir: str = "bot") -> RobotDesignService:
    base = tmp_path / "design" / design_dir
    (base / "usd" / "base").mkdir(parents=True)
    (base / "meshes").mkdir()
    (base / "r.urdf").write_text(URDF, encoding="utf-8")
    (base / "usd" / "sim.usda").write_text(SIM, encoding="utf-8")
    (base / "usd" / "base" / "robot.usda").write_text(BASE, encoding="utf-8")
    (base / "usd" / "base" / "physics.usda").write_text(PHYSICS, encoding="utf-8")
    (base / "usd" / "base" / "geometries.usd").write_bytes(b"PXR-USDC")
    (base / "meshes" / "link.stl").write_bytes(b"solid x")
    (base / "embodiment.yaml").write_text(json.dumps({"sim_overrides": {"joint_limits_rad": {"j1": [-1.0, 4.0]}}}))
    (tmp_path / "design" / "secret.urdf").write_text("<robot/>")
    robot = RobotMeta(id="bot", urdf="r.urdf", usd="usd/sim.usda", design_dir=design_dir)
    return RobotDesignService(Reader(robot), tmp_path / "design")


def test_layers_strongest_wins_units_and_differences(tmp_path):
    d = make(tmp_path).design("bot")
    assert d.movable == 2 and [j.name for j in d.joints] == ["j1", "finger"]  # khớp fixed bỏ qua
    assert d.usd_layers == ["usd/sim.usda", "usd/base/robot.usda", "usd/base/physics.usda"]
    assert any("geometries.usd" in n for n in d.notes)  # lớp nhị phân ghi rõ là bỏ qua
    j1 = d.joints[0]
    assert j1.usd.max_force == 22.8  # lớp sim (mạnh) thắng 99 của lớp physics
    assert math.isclose(j1.usd.lower, -6.14355, abs_tol=1e-4)  # độ → radian
    assert math.isclose(j1.usd.max_velocity, 0.584, abs_tol=1e-3)
    assert math.isclose(j1.usd.stiffness, 1745.3292 * 180 / math.pi, rel_tol=1e-6)  # N·m/độ → N·m/rad
    assert (j1.override_lower, j1.override_upper) == (-1.0, 4.0)
    text = " | ".join(j1.differences)
    assert "Vận tốc tối đa USD 0.584 khác URDF 1.57" in text
    assert "Giới hạn USD" not in text  # -351.99948° / -7.999° = -6.14355 / -0.13961 rad: khớp URDF sau khi đổi đơn vị
    assert "ghi đè [-1; 4]" in text and "robot thật chỉ hợp lệ trong dải URDF" in text
    finger = d.joints[1]
    assert finger.override_lower is None and finger.differences == ["Lực tối đa USD 1 khác URDF 100"]


def test_assets_only_inside_robot_dir_and_allowed_types(tmp_path):
    svc = make(tmp_path)
    assert svc.asset("bot", "r.urdf").name == "r.urdf"
    assert svc.asset("bot", "meshes/link.stl").name == "link.stl"
    assert svc.asset("bot", "../secret.urdf") is None  # ra ngoài thư mục robot
    assert svc.asset("bot", "embodiment.yaml") is None  # không phải file cho trình xem
    assert svc.asset("bot", "missing.stl") is None
    assert svc.asset("other", "r.urdf") is None


def test_assets_reject_absolute_nested_escape_and_symlink_out(tmp_path):
    """Góp ý bot (#46): `resolve()` đi theo symlink rồi mới so với thư mục robot, nên link trỏ ra ngoài bị chặn."""
    svc = make(tmp_path)
    secret = tmp_path / "design" / "secret.urdf"
    assert svc.asset("bot", str(secret)) is None  # đường dẫn tuyệt đối
    assert svc.asset("bot", secret.as_posix()) is None
    assert svc.asset("bot", "meshes/../../secret.urdf") is None  # thoát qua thư mục con
    assert svc.asset("bot", "meshes/./link.stl").name == "link.stl"  # chuẩn hóa hợp lệ vẫn được
    link = tmp_path / "design" / "bot" / "meshes" / "out.urdf"
    try:
        link.symlink_to(secret)
    except (OSError, NotImplementedError):  # Windows không có quyền tạo symlink: bỏ phần này
        return
    assert svc.asset("bot", "meshes/out.urdf") is None


def test_missing_design_root_or_usd_degrades_with_note(tmp_path):
    no_root = RobotDesignService(Reader(RobotMeta(id="bot", urdf="r.urdf", design_dir="bot")), None).design("bot")
    assert no_root.joints == [] and "STUDIO_ASSETS_ROOT" in no_root.notes[0]
    svc = make(tmp_path)
    svc.reader.robot = RobotMeta(id="bot", urdf="r.urdf", usd=None, design_dir="bot")
    d = svc.design("bot")
    assert d.movable == 2 and all(j.usd is None for j in d.joints) and "Robot chưa có USD" in d.notes


def test_routes_serve_design_and_files(tmp_path):
    from src.main import app

    previous = getattr(app.state, "robot_design", None)
    app.state.robot_design = make(tmp_path)
    try:
        client = TestClient(app)
        r = client.get("/api/robots/bot/design")
        assert r.status_code == 200 and r.json()["movable"] == 2
        f = client.get("/api/robots/bot/design/files/meshes/link.stl")
        assert f.status_code == 200 and f.content == b"solid x"
        assert client.get("/api/robots/bot/design/files/r.urdf").headers["content-type"].startswith("application/xml")
        assert client.get("/api/robots/bot/design/files/..%2Fsecret.urdf").status_code == 404
        assert client.get("/api/robots/nope/design").status_code == 404
    finally:
        app.state.robot_design = previous


def test_usd_values_with_metadata_or_comment_and_unreadable_lines_noted(tmp_path):
    """Góp ý bot (#46): giá trị kèm metadata / comment vẫn đọc được; dòng khóa cần mà không đọc được thì có ghi chú."""
    from src.services.robot_design import read_usd_layers

    layer = tmp_path / "x.usda"
    lines = [
        "#usda 1.0",
        'def PhysicsRevoluteJoint "j1"',
        "{",
        "    float physics:lowerLimit = -90 (",
        '        doc = "giới hạn dưới"',
        "    )",
        "    float physics:upperLimit = 45  # độ",
        "    float drive:angular:physics:stiffness.timeSamples = {0: 100}",
        "}",
    ]
    layer.write_text("\n".join(lines) + "\n", encoding="utf-8")
    values, read, notes = read_usd_layers(layer)
    assert values["j1"] == {"physics:lowerLimit": -90.0, "physics:upperLimit": 45.0}
    assert read == [layer.resolve()] and len(notes) == 1


PNG = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) + b"rest-of-png"


def _with_snapshots(tmp_path: Path) -> RobotDesignService:
    svc = make(tmp_path)
    svc.snapshot_dir = tmp_path / "cache" / "robot-snapshots"
    return svc


def test_image_snapshot_is_saved_and_tied_to_the_urdf(tmp_path):
    """Chưa có ảnh: None (trình duyệt dựng). Lưu ảnh chụp thì dùng được; URDF đổi thì ảnh cũ không còn dùng."""
    svc = _with_snapshots(tmp_path)
    assert svc.image("bot") is None
    svc.save_snapshot("bot", PNG)
    path, source = svc.image("bot")
    assert source == "snapshot" and path.read_bytes() == PNG
    urdf = tmp_path / "design" / "bot" / "r.urdf"
    urdf.write_text(URDF + "<!-- changed -->", encoding="utf-8")
    assert svc.image("bot") is None  # URDF đổi: dựng lại


def test_own_image_wins_over_snapshot(tmp_path):
    svc = _with_snapshots(tmp_path)
    svc.save_snapshot("bot", PNG)
    (tmp_path / "design" / "bot" / "preview.jpg").write_bytes(b"jpeg")
    path, source = svc.image("bot")
    assert source == "own" and path.name == "preview.jpg"


def test_snapshot_rejects_bad_input(tmp_path):
    import pytest

    svc = _with_snapshots(tmp_path)
    with pytest.raises(ValueError):
        svc.save_snapshot("bot", b"GIF89a not a png")
    with pytest.raises(LookupError):
        svc.save_snapshot("nope", PNG)
    svc.reader.robot = RobotMeta(id="bot", urdf=None, design_dir="bot")
    with pytest.raises(LookupError):  # không có URDF để chụp
        svc.save_snapshot("bot", PNG)
    no_dir = make(tmp_path / "b")
    with pytest.raises(RuntimeError):  # chưa cấu hình chỗ lưu
        no_dir.save_snapshot("bot", PNG)


def test_routes_image_and_snapshot(tmp_path):
    from src.main import app

    previous = getattr(app.state, "robot_design", None)
    app.state.robot_design = _with_snapshots(tmp_path)
    try:
        client = TestClient(app)
        assert client.get("/api/robots/bot/image").status_code == 404
        assert client.put("/api/robots/bot/snapshot", content=b"nope", headers={"Content-Type": "image/png"}).status_code == 400
        assert client.put("/api/robots/nope/snapshot", content=PNG, headers={"Content-Type": "image/png"}).status_code == 404
        assert client.put("/api/robots/bot/snapshot", content=PNG, headers={"Content-Type": "image/png"}).status_code == 204
        r = client.get("/api/robots/bot/image")
        assert r.status_code == 200 and r.content == PNG and r.headers["x-image-source"] == "snapshot"
        assert r.headers["content-type"] == "image/png"
    finally:
        app.state.robot_design = previous
