"""Luật tương thích model ↔ robot (`src/services/compat.py`, Khoa).

Gộp từ dev 17/11: test này chuyển nguyên văn từ `tests/test_services/test_studio_models_runs.py` của Khoa. File đó bị bỏ
cùng repository đọc DB cũ và proxy job (quyết định gộp: nền là bản chuyển của nhánh `001-copy-training-backend`; các
route đó đã có test route và 64 test parity của nhánh). Thêm `n_evals=0`: trong nhánh này `ModelSummary.n_evals` bắt
buộc như bản cũ (danh sách model luôn có trường này).
"""

from src.models.review import RobotMeta
from src.models.training import ModelSummary
from src.services.compat import model_robot_problems


def test_compat_matches_legacy_rules():
    robot = RobotMeta(id="arm", state_dim=8, action_dim=8, cameras=["a", "b"])
    assert (
        model_robot_problems(robot, ModelSummary(id="m", robot_id="arm", state_dim=8, action_dim=8, cameras=["b", "a"], n_evals=0))
        == []
    )
    problems = model_robot_problems(
        robot, ModelSummary(id="m", robot_id=None, state_dim=6, action_dim=8, cameras=["a"], n_evals=0)
    )
    assert len(problems) == 3 and "chưa gắn robot" in problems[0]
