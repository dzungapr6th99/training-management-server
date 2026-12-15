"""`scripts/assign_default_scopes.py`: robot SO-101, Franka cùng tác vụ và dataset của chúng thành của admin, public."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as Row

from src.models.auth import Identity
from src.services.access_service import AccessService

ROOT = Path(__file__).resolve().parents[2]


def load():
    spec = importlib.util.spec_from_file_location("assign_default_scopes", ROOT / "scripts" / "assign_default_scopes.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # @dataclass cần module có trong sys.modules (chú thích dạng chuỗi do `from __future__ import annotations`)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeIndex:
    def list_robots(self, include_hidden=False):
        return [Row(id="so101"), Row(id="franka_fr3"), Row(id="yellowarm")]

    def list_tasks(self):
        return [Row(id="shelf_pick", robot_id="franka_fr3"), Row(id="pick_place", robot_id="yellowarm")]

    def list_datasets(self, include_old=True):
        return [Row(id="so101_demo", robot_id="so101", task_id=None),
                Row(id="shelf_v2", robot_id=None, task_id="shelf_pick"),
                Row(id="sim-gen-v3", robot_id="yellowarm", task_id="pick_place")]


def test_plan_picks_robots_their_tasks_and_datasets():
    m = load()
    assert m.plan(FakeIndex(), m.DEFAULT_ROBOTS) == [
        ("robot", "so101"), ("robot", "franka_fr3"), ("task", "shelf_pick"),
        ("dataset", "so101_demo"), ("dataset", "shelf_v2"),
    ]


def test_dry_run_writes_nothing_then_apply_makes_them_public(tmp_path):
    m = load()
    guard = AccessService(tmp_path / "access.db")
    guard.ensure_defaults(members={"engineer": "member"})
    alice = Identity(mode="otp", email="alice@lab.vn", role="engineer")
    guard.ensure_defaults(members={alice.email: "member"})
    guard.claim(alice, "dataset", "so101_demo")  # đã có chủ khác admin: giữ nguyên
    targets = m.plan(FakeIndex(), m.DEFAULT_ROBOTS)
    guest = Identity(mode="otp", email="guest@x.vn", role="engineer")

    notes = {c.id: c.note for c in m.apply_plan(guard, targets, admin="admin", apply=False)}
    assert notes["so101"] == "chủ admin, public (chưa ghi)" and not guard.can_view(guest, "robot", "so101")

    notes = {c.id: c.note for c in m.apply_plan(guard, targets, admin="admin", apply=True)}
    assert notes["so101_demo"] == "giữ nguyên: đã có chủ alice@lab.vn"
    for kind, rid in [("robot", "so101"), ("robot", "franka_fr3"), ("task", "shelf_pick"), ("dataset", "shelf_v2")]:
        o = guard.describe(guest, kind, rid)
        assert (o.owner, o.visibility, o.can_view, o.can_use) == ("admin", "public", True, False)
    assert not guard.can_view(guest, "dataset", "sim-gen-v3")  # robot khác: vẫn thuộc nhóm lab
    assert guard.describe(Identity(mode="otp", email="engineer", role="engineer"), "dataset", "shelf_v2").can_use

    again = {c.id: c.note for c in m.apply_plan(guard, targets, admin="admin", apply=True)}
    assert again["so101"] == "đã đúng"
