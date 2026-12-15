"""The test harness must reject real backend storage before constructing an app."""

from pathlib import Path

import pytest

from src.services.studio_db import StudioPaths
from tests.fault_injection.common import ROOT, make_app, require_fixture_path


@pytest.mark.parametrize(
    "outside",
    [
        ROOT / "data" / "studio.db",
        ROOT / "data" / "review.db",
        ROOT / "apps" / "Training-Management-Server" / "backend" / "data" / "studio.db",
        ROOT / "data" / "fault-injection" / ".." / "studio.db",
    ],
)
def test_real_storage_paths_are_rejected_without_opening_them(outside):
    with pytest.raises(ValueError, match="only accepts paths below"):
        require_fixture_path(outside)


@pytest.mark.parametrize("field", ["db", "data_root", "assets_root", "review_db"])
def test_every_app_storage_path_is_checked_before_wiring(field):
    base = ROOT / "data" / "fault-injection" / "isolation-check-no-files-created"
    values = dict(
        db=base / "studio.db", data_root=base / "data", assets_root=base / "assets", review_db=base / "review.db"
    )
    values[field] = ROOT / "data" / "real-backend"
    review = values.pop("review_db")
    with pytest.raises(ValueError, match="only accepts paths below"):
        make_app(StudioPaths(**values), review)


def test_only_a_child_of_fixture_root_is_accepted():
    base = ROOT / "data" / "fault-injection"
    with pytest.raises(ValueError):
        require_fixture_path(base)
    child = base / "isolation-check-no-files-created" / "studio.db"
    assert require_fixture_path(child) == Path(child).resolve()
