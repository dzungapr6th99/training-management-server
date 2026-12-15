import pytest

from src.config import Settings
from src.models.training import StudioUnavailableError
from src.services.studio_db import OLD_DEFAULT_DB, StudioPaths


def test_agent_max_iterations_default_matches_env_example():
    assert Settings(_env_file=None).agent_max_iterations == 8


def test_env_example_value_is_accepted(monkeypatch):
    monkeypatch.setenv("AGENT_MAX_ITERATIONS", "8")
    assert Settings(_env_file=None).agent_max_iterations == 8


# ---- Training app (spec 001 FR-010, FR-015) ----

STUDIO_VARS = ("STUDIO_DB_PATH", "STUDIO_DATA_ROOT", "STUDIO_ASSETS_ROOT", "STUDIO_TRAIN_PYTHON")


@pytest.fixture
def no_studio_env(monkeypatch):
    for name in STUDIO_VARS:
        monkeypatch.delenv(name, raising=False)


def test_studio_paths_have_no_default(no_studio_env):
    """Không có đường dẫn mặc định, nhất là không trỏ vào DB của backend cũ."""
    s = Settings(_env_file=None)
    assert (s.studio_db_path, s.studio_data_root, s.studio_assets_root, s.studio_train_python) == (None,) * 4


def test_empty_env_value_counts_as_unset(monkeypatch):
    """`.env.example` để `STUDIO_DB_PATH=` rỗng: coi như chưa điền."""
    monkeypatch.setenv("STUDIO_DB_PATH", "")
    with pytest.raises(StudioUnavailableError, match="STUDIO_HOME"):
        StudioPaths.from_settings(Settings(_env_file=None)).require_db()


def test_old_backend_default_db_is_rejected():
    with pytest.raises(StudioUnavailableError, match="backend cũ"):
        StudioPaths(db=OLD_DEFAULT_DB).require_db()


def test_old_backend_default_db_is_computed_from_repo_root():
    """Đường dẫn DB cũ tính từ gốc repo, không theo thư mục hiện tại."""
    assert OLD_DEFAULT_DB.is_absolute()
    assert OLD_DEFAULT_DB.parts[-5:] == ("apps", "Training-Management-Server", "backend", "data", "studio.db")


@pytest.mark.parametrize(
    ("attr", "variable"),
    [("datasets", "STUDIO_HOME"), ("outputs", "STUDIO_HOME"), ("design", "STUDIO_HOME")]  # một biến cho mọi đường dẫn,
)
def test_missing_directory_setting_names_the_variable(attr, variable):
    with pytest.raises(StudioUnavailableError, match=variable):
        getattr(StudioPaths(), attr)


def test_assets_root_is_the_folder_containing_design(tmp_path):
    paths = StudioPaths(data_root=tmp_path / "data", assets_root=tmp_path / "assets")
    assert paths.design == tmp_path / "assets" / "design"
    assert paths.datasets == tmp_path / "data" / "datasets" / "lerobot"


def test_composition_does_not_touch_disk_without_settings(no_studio_env, tmp_path, monkeypatch):
    """Dựng service từ Settings rỗng không mở DB, không tạo file; chỉ lỗi lúc gọi (spec FR-016)."""
    from src.services.studio_repository import SqliteStudioRepository

    monkeypatch.chdir(tmp_path)
    repo = SqliteStudioRepository(StudioPaths.from_settings(Settings(_env_file=None)))
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(StudioUnavailableError, match="STUDIO_HOME"):
        repo.list_datasets()
