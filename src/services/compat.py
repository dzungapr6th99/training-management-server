"""Kiểm tương thích model ↔ robot — chép luật `compat_model` của app cũ (`backend/app/main.py`).

Vì sao tồn tại: màn Models hiện robot nào dùng được model kèm lý do; luật phải giống hệt chỗ app cũ chặn khi gán
(`POST /api/robots/{id}/assign`), để giao diện không báo "dùng được" rồi bị chặn khi bấm.
"""

from __future__ import annotations

from src.models.review import RobotMeta
from src.models.training import DatasetSummary, ModelSummary


def model_robot_problems(robot: RobotMeta, model: ModelSummary) -> list[str]:
    problems: list[str] = []
    if not model.robot_id:
        problems.append("model chưa gắn robot nào (bấm Sửa model để chọn robot hoặc dataset)")
    elif model.robot_id != robot.id:
        problems.append(f"model thuộc robot '{model.robot_id}', không phải '{robot.id}'")
    if robot.state_dim and model.state_dim and robot.state_dim != model.state_dim:
        problems.append(f"state {model.state_dim}-D ≠ robot {robot.state_dim}-D")
    if robot.action_dim and model.action_dim and robot.action_dim != model.action_dim:
        problems.append(f"action {model.action_dim}-D ≠ robot {robot.action_dim}-D")
    if model.inputs:
        from src.services.training_inputs import robot_sensor_ids

        missing = set(model.root_sensors) - robot_sensor_ids(robot.model_dump())
        if missing:
            problems.append("Robot thiếu sensor: " + ", ".join(sorted(missing)))
        return problems
    robot_cams, model_cams = set(robot.cameras), set(model.cameras)
    if robot_cams and model_cams and robot_cams != model_cams:
        problems.append(f"camera model {sorted(model_cams)} ≠ robot {sorted(robot_cams)}")
    return problems


def dataset_robot_problems(robot: RobotMeta, dataset: DatasetSummary) -> list[str]:
    """Chép `compat_dataset` của app cũ."""
    problems: list[str] = []
    if dataset.robot_id != robot.id:
        problems.append(f"dataset thuộc robot '{dataset.robot_id}', không phải '{robot.id}'")
    if robot.state_dim and dataset.state_dim and robot.state_dim != dataset.state_dim:
        problems.append(f"state {dataset.state_dim}-D ≠ robot {robot.state_dim}-D")
    if robot.action_dim and dataset.action_dim and robot.action_dim != dataset.action_dim:
        problems.append(f"action {dataset.action_dim}-D ≠ robot {robot.action_dim}-D")
    if dataset.status == "superseded":
        problems.append("dataset là bản cũ đã được thay thế")
    return problems
