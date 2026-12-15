"""Cổng 1 (không sim) trên metadata của chỉ mục — hiện thực `Gate1Checker` (roadmap D3, PRD FR4, ADR-010).

Vì sao tồn tại: màn Review và Deployment checks cần kết quả cổng 1 theo hợp đồng D3 ngay ở T1. Bản đầu này
chạy những kiểm tra làm được chỉ từ `studio.db` (thống kê chuẩn hóa, số chiều, camera, trạng thái dataset,
asset sim). Quy ước khớp (thứ tự cột, grasp, fps, giới hạn) đọc `embodiment.yaml` của robot trong `design/`
(`embodiment_check.py`, ADR-014); robot không có file đó thì `skip`. So bản nén với bản gốc đọc kết quả job CPU
`deploy_build` (`deploy_build_check.py`); chưa chạy thì `skip`, lần kiểm từ cổng vào tự chạy job đó trước.

Quy tắc: `passed` = không có kiểm tra `fail`. `warn` và `skip` không chặn nhưng hiện cho Reviewer.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from src.models.flow import ITEM_CODE_NAMES, split_item_code
from src.models.review import Gate1Check, Gate1Result, ModelMeta, RobotMeta, StudioMetadataReader
from src.models.training import DatasetDetail
from src.services.data_check import check_dataset
from src.services.deploy_build_check import check_deploy_build
from src.services.embodiment_check import LABEL as JOINT_LABEL
from src.services.embodiment_check import NAME as JOINT_NAME
from src.services.embodiment_check import EmbodimentError, check_joint_convention, load_embodiment
from src.services.fingerprint_check import check_fingerprint
from src.services.fingerprint_check import skip as fingerprint_skip
from src.services.grounding_check import applies as grounding_applies
from src.services.grounding_check import check_grounding, read_config
from src.services.hf_files import HfCheckpoint, HfDataset, HfRobot, HfSmallFiles, is_fusion_gate, parse_hf_path
from src.services.image_check import check_image_resolution
from src.services.image_check import skip as image_skip
from src.services.normalizer_check import LABEL as VARIANCE_LABEL
from src.services.normalizer_check import NAME as VARIANCE_NAME
from src.services.normalizer_check import check_state_variance
from src.services.safetensor_peek import local_reader, mean_abs
from src.services.studio_registry import ROBOTS
from src.services.train_stats import read_record

CHECKER = (
    "metadata-v1: chỉ mục studio.db + embodiment.yaml của robot + bộ chuẩn hóa của checkpoint (so với dataset) + "
    "kết quả so bản nén (ONNX) với bản gốc"
)


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _check_dataset_stats(dataset: DatasetDetail | None, model: ModelMeta) -> Gate1Check:
    label = "Thống kê chuẩn hóa của dataset"
    if dataset is None and not model.dataset_id:
        # Train ngoài lab (vd. nhập checkpoint từ Hugging Face, dataset là tùy chọn): không có dataset nào để soi.
        # Thống kê chuẩn hóa nằm trong checkpoint; khai dataset mà không thấy mới là lỗi (nhánh dưới).
        return Gate1Check(
            name="dataset_stats",
            label=label,
            status="skip",
            reason="Checkpoint train ngoài lab, không gắn dataset: thống kê chuẩn hóa nằm trong checkpoint",
            next_step=None,
        )
    if dataset is None:
        return Gate1Check(
            name="dataset_stats",
            label=label,
            status="fail",
            reason=f"Không thấy dataset '{model.dataset_id}' của model trong chỉ mục",
            next_step="Gắn đúng dataset cho model (Models › sửa model) rồi lập chỉ mục lại",
        )
    # Cùng luật với kiểm tra dữ liệu trước khi huấn luyện (`data_check`), để màn Datasets và cổng 1 nói một câu
    # (spec 004: luật đó kiểm cả cấu trúc stats).
    data = check_dataset(dataset.id, dataset.stats)
    return Gate1Check(
        name="dataset_stats", label=label, status=data.status, reason=data.reason, next_step=data.next_step
    )


def _check_dataset_current(dataset: DatasetDetail | None) -> Gate1Check:
    label = "Dataset là bản đang dùng"
    if dataset is None:
        return Gate1Check(
            name="dataset_current", label=label, status="skip", reason="Không có dataset để kiểm", next_step=None
        )
    if dataset.status in ("superseded", "deprecated"):
        return Gate1Check(
            name="dataset_current",
            label=label,
            status="warn",
            reason=f"Model huấn luyện trên '{dataset.id}' ({dataset.status}): đã có bản dataset mới hơn",
            next_step="Huấn luyện lại trên bản dataset mới, hoặc ghi lý do khi Vượt cảnh báo",
        )
    if dataset.path is None and dataset.note and dataset.note.startswith("hf:"):
        return Gate1Check(name="dataset_current", label=label, status="pass",
                          reason=f"'{dataset.id}' đọc từ Hugging Face ({dataset.note[3:]}), bản train_config.json ghi")
    return Gate1Check(name="dataset_current", label=label, status="pass", reason=f"'{dataset.id}' đang dùng (ok)")


def _item_code(dataset: DatasetDetail | None) -> bool:
    names = dataset.feature_names.get("state") if dataset and isinstance(dataset.feature_names, dict) else None
    return isinstance(names, list) and split_item_code([str(n) for n in names])[1]


def _check_dims(model: ModelMeta, robot: RobotMeta | None, dataset: DatasetDetail | None = None) -> Gate1Check:
    label = "Số chiều state / action khớp robot"
    if robot is None:
        return Gate1Check(
            name="dims_match",
            label=label,
            status="fail",
            reason="Model chưa gắn robot nào, không kiểm được tương thích",
            next_step="Gắn robot cho model (Models › sửa model)",
        )
    if None in (model.state_dim, model.action_dim, robot.state_dim, robot.action_dim):
        return Gate1Check(
            name="dims_match",
            label=label,
            status="skip",
            reason="Thiếu số chiều ở model hoặc robot trong chỉ mục",
            next_step="Khai báo số chiều state / action cho robot",
        )
    problems = []
    # ACT dùng chung mọi món (shop): state = state robot + 4 số mã món, khi dataset của model ghi đúng tên item_*
    coded = _item_code(dataset) and model.state_dim == robot.state_dim + len(ITEM_CODE_NAMES)
    if model.state_dim != robot.state_dim and not coded:
        problems.append(f"state {model.state_dim}-D ≠ robot {robot.state_dim}-D")
    if model.action_dim != robot.action_dim:
        problems.append(f"action {model.action_dim}-D ≠ robot {robot.action_dim}-D")
    if problems:
        return Gate1Check(
            name="dims_match",
            label=label,
            status="fail",
            reason="; ".join(problems),
            next_step="Huấn luyện lại với dataset đúng robot, hoặc gắn model cho đúng robot",
        )
    return Gate1Check(
        name="dims_match",
        label=label,
        status="pass",
        reason=(f"state {robot.state_dim}-D + 4 số mã món, action {model.action_dim}-D khớp '{robot.id}'" if coded
                else f"state {model.state_dim}-D, action {model.action_dim}-D khớp '{robot.id}'"),
    )


def _check_cameras(model: ModelMeta, robot: RobotMeta | None) -> Gate1Check:
    if model.inputs:
        from src.services.training_inputs import robot_sensor_ids

        label = "Sensor cần cho đầu vào"
        available = robot_sensor_ids(robot.model_dump()) if robot else set()
        missing = sorted(set(model.root_sensors) - available)
        notes = []
        if missing:
            notes.append("Robot thiếu sensor: " + ", ".join(missing))
        if model.generators:
            notes.append("Robot phải chạy: " + ", ".join(model.generators))
        if model.unknown_inputs:
            notes.append("Chưa rõ nguồn: " + ", ".join(model.unknown_inputs))
        return Gate1Check(
            name="cameras_match", label=label,
            status="fail" if missing else ("warn" if notes else "pass"),
            reason=". ".join(notes) if notes else "Robot có đủ sensor yêu cầu",
        )
    label = "Danh sách camera khớp robot"
    if robot is None or not model.cameras or not robot.cameras:
        return Gate1Check(
            name="cameras_match",
            label=label,
            status="skip",
            reason="Thiếu danh sách camera ở model hoặc robot",
            next_step="Khai báo camera cho robot và lập chỉ mục lại model",
        )
    if set(model.cameras) != set(robot.cameras):
        return Gate1Check(
            name="cameras_match",
            label=label,
            status="fail",
            reason=f"camera model {sorted(model.cameras)} ≠ robot {sorted(robot.cameras)}",
            next_step="Huấn luyện lại với đủ camera của robot (sai camera làm policy hỏng mà không báo lỗi)",
        )
    return Gate1Check(
        name="cameras_match", label=label, status="pass", reason=f"{len(model.cameras)} camera khớp robot"
    )


def _registry_robot(robot_id: str) -> RobotMeta:
    """DB-first: máy không có thư mục design/ của robot (vd. máy chỉ kéo dữ liệu từ Neon) thì chỉ mục không có dòng robot.
    Số chiều và camera của robot khai trong registry vẫn đủ để kiểm `dims_match` / `cameras_match`; asset để trống nên
    `robot_assets` báo Cảnh báo (chưa chạy được kiểm tra trong Isaac Sim trên máy này), không chặn."""
    reg = ROBOTS[robot_id]
    return RobotMeta(id=robot_id, name=reg.get("name"), kind=reg.get("kind"), status=reg.get("status"),
                     state_dim=reg.get("state_dim"), action_dim=reg.get("action_dim"), cameras=reg.get("cameras") or [])


def _check_robot_assets(robot: RobotMeta | None, hf_robot: HfRobot | None = None) -> Gate1Check:
    label = "Asset sim của robot (cho kiểm tra trên thiết bị)"
    if robot is None:
        return Gate1Check(
            name="robot_assets", label=label, status="skip", reason="Model chưa gắn robot", next_step=None
        )
    have = {"URDF": bool(robot.urdf) or bool(hf_robot and hf_robot.has(".urdf")),
            "USD": bool(robot.usd) or bool(hf_robot and (hf_robot.has(".usd") or hf_robot.has(".usda")))}
    missing = [name for name, ok in have.items() if not ok]
    if hf_robot is not None and not robot.urdf and have["URDF"] and missing:
        return Gate1Check(
            name="robot_assets", label=label, status="warn",
            reason=f"Robot '{robot.id}' có URDF trên Hugging Face ({hf_robot.repo}), thiếu {', '.join(missing)}: "
                   "chưa chạy được kiểm tra trên thiết bị trong Isaac Sim",
            next_step="Đẩy USD của robot lên kho robot trên Hugging Face, hoặc dùng USD từ máy chủ asset của Isaac",
        )
    if missing:
        return Gate1Check(
            name="robot_assets",
            label=label,
            status="warn",
            reason=f"Robot '{robot.id}' thiếu {', '.join(missing)}: chưa chạy được kiểm tra trên thiết bị trong Isaac Sim",
            next_step="Thêm file vào design/ của robot (Robots › sửa robot)",
        )
    return Gate1Check(name="robot_assets", label=label, status="pass", reason="Có URDF và USD")


def _joint_skip(reason: str, next_step: str) -> Gate1Check:
    return Gate1Check(name=JOINT_NAME, label=JOINT_LABEL, status="skip", reason=reason, next_step=next_step)


def _check_joint_convention(
    dataset: DatasetDetail | None, robot: RobotMeta | None, design_root: Path | None, hf_robot: HfRobot | None = None
) -> Gate1Check:
    """ADR-014: so dataset với `<design_root>/<design_dir>/embodiment.yaml`; máy không có thư mục design thì dùng
    embodiment.yaml của robot đã nhập từ Hugging Face; thiếu đầu vào thì `skip` kèm lý do."""
    local = (design_root / robot.design_dir / "embodiment.yaml") if design_root and robot and robot.design_dir else None
    if hf_robot is not None and dataset is None and (local is None or not local.is_file()):
        return _joint_skip(f"Có embodiment.yaml của robot ({hf_robot.repo}) nhưng không có dataset huấn luyện để so",
                           "Gắn dataset cho model, hoặc đẩy kèm train_config.json khi đưa checkpoint lên Hugging Face")
    if hf_robot is not None and dataset is not None and (local is None or not local.is_file()):
        path = hf_robot.dir / "embodiment.yaml"
        if not path.is_file() and (hf_robot.dir / "embodiment_pan_tilt.yaml").is_file():
            path = hf_robot.dir / "embodiment_pan_tilt.yaml"
        try:
            return check_joint_convention(load_embodiment(path), dataset)
        except EmbodimentError as exc:
            return Gate1Check(name=JOINT_NAME, label=JOINT_LABEL, status="fail",
                              reason=f"embodiment.yaml của {hf_robot.repo} không đọc được: {exc}",
                              next_step="Sửa embodiment.yaml / URDF trong kho robot trên Hugging Face")
    if design_root is None:
        return _joint_skip("Chưa cấu hình STUDIO_HOME nên không đọc được embodiment.yaml",
                           "Đặt STUDIO_HOME rồi khởi động lại backend")
    if robot is None or not robot.design_dir:
        return _joint_skip("Model chưa gắn robot có thư mục design", "Gắn model với robot trong registry")
    if dataset is None:
        return _joint_skip("Không có dataset để so với embodiment", "Gắn model với dataset đã huấn luyện")
    path = (design_root / robot.design_dir / "embodiment.yaml").resolve()
    if not path.is_file():
        pan_tilt = (design_root / robot.design_dir / "embodiment_pan_tilt.yaml").resolve()
        if pan_tilt.is_file():
            path = pan_tilt
    if not path.is_relative_to(design_root.resolve()):
        return _joint_skip(f"design_dir '{robot.design_dir}' nằm ngoài design/", "Sửa design_dir của robot")
    if not path.is_file():
        return _joint_skip(
            f"Robot '{robot.id}' chưa có embodiment.yaml (design/{robot.design_dir}/)",
            "Thêm embodiment.yaml cho robot (định dạng như yellowarm_orca_dual) để kiểm thứ tự khớp và giới hạn",
        )
    try:
        embodiment = load_embodiment(path)
    except EmbodimentError as exc:
        return Gate1Check(
            name=JOINT_NAME,
            label=JOINT_LABEL,
            status="fail",
            reason=f"embodiment.yaml của '{robot.id}' không đọc được: {exc}",
            next_step="Sửa embodiment.yaml / URDF của robot (nguồn duy nhất cho thứ tự khớp và giới hạn)",
        )
    return check_joint_convention(embodiment, dataset)


def _variance_skip(reason: str, next_step: str | None) -> Gate1Check:
    return Gate1Check(name=VARIANCE_NAME, label=VARIANCE_LABEL, status="skip", reason=reason, next_step=next_step)


def _check_state_variance(model: ModelMeta, dataset: DatasetDetail | None, data_root: Path | None,
                          hf: HfCheckpoint | None = None, hf_err: tuple[str, str | None] | None = None) -> Gate1Check:
    """Đọc bộ chuẩn hóa trong `<data_root>/<model.path>` (hay file nhỏ tải từ Hugging Face); thiếu thì `skip` kèm lý do."""
    if hf is not None:
        return check_state_variance(hf.dir, *_expected_state(dataset))
    if parse_hf_path(model.path):
        return _variance_skip(*(hf_err or HF_PENDING))
    if data_root is None:
        return _variance_skip("Chưa cấu hình STUDIO_HOME nên không đọc được checkpoint",
                              "Đặt STUDIO_HOME rồi khởi động lại backend")
    if not model.path:
        return _variance_skip("Chỉ mục không ghi đường dẫn checkpoint của model", "Lập chỉ mục lại (POST /api/reindex)")
    pretrained = (data_root / model.path).resolve()
    if not pretrained.is_relative_to(data_root.resolve()):
        return _variance_skip(f"Đường dẫn model '{model.path}' nằm ngoài STUDIO_DATA_ROOT", "Sửa đường dẫn model")
    if not pretrained.is_dir():
        return _variance_skip(f"Không thấy thư mục checkpoint {model.path} trên máy này",
                              "Chép checkpoint về máy chạy backend, hoặc kiểm ở máy có checkpoint")
    return check_state_variance(pretrained, *_expected_state(dataset))


def _expected_state(dataset: DatasetDetail | None) -> tuple[list[str] | None, int | None]:
    names = dataset.feature_names.get("state") if dataset and isinstance(dataset.feature_names, dict) else None
    names = names if isinstance(names, list) else None
    # Số chiều mong đợi lấy từ dataset (bộ chuẩn hóa được tính từ dataset), không từ `model.state_dim`: config.json của
    # checkpoint có thể còn số chiều cũ của base (SmolVLA fine-tune từ `smolvla_base` giữ `observation.state` 6-D trong
    # khi train trên state 18-D), chỗ lệch đó do `dims_match` báo; ở đây báo nữa sẽ đổ lỗi nhầm cho bộ chuẩn hóa.
    expected = len(names) if names else (dataset.state_dim if dataset else None)
    return names, expected


def _check_fingerprint(model: ModelMeta, dataset: DatasetDetail | None, data_root: Path | None,
                       hf: HfCheckpoint | None = None, hf_err: tuple[str, str | None] | None = None) -> Gate1Check:
    """ADR-015: bộ chuẩn hóa của checkpoint so với thống kê của dataset được khai; thiếu đầu vào thì `skip` kèm lý do."""
    if hf is not None and dataset is not None:
        if hf.train_episodes:  # train trên một phần episode: LeRobot chuẩn hóa bằng stats của phần đó, không phải cả dataset
            return fingerprint_skip(f"Run train trên {hf.train_episodes} episode của '{dataset.id}': thống kê của đúng phần "
                                    "đó không có trên Hugging Face nên không so với stats của cả dataset (sẽ lệch oan)",
                                    "Đẩy kèm train_stats.json của run khi đưa checkpoint lên Hugging Face")
        return check_fingerprint(hf.dir, dataset.id, dataset.stats)
    if dataset is None:
        if hf is not None:
            return fingerprint_skip(*_HF_NO_DATASET)
        if hf_err:
            return fingerprint_skip(*hf_err)
        return fingerprint_skip("Model chưa gắn dataset có trong chỉ mục", "Gắn đúng dataset cho model (màn Model)")
    if parse_hf_path(model.path):
        return fingerprint_skip(*(hf_err or HF_PENDING))
    if data_root is None:
        return fingerprint_skip("Chưa cấu hình STUDIO_HOME nên không đọc được checkpoint",
                                "Đặt STUDIO_HOME rồi khởi động lại backend")
    if not model.path:
        return fingerprint_skip("Chỉ mục không ghi đường dẫn checkpoint của model", "Lập chỉ mục lại (POST /api/reindex)")
    pretrained = (data_root / model.path).resolve()
    if not pretrained.is_relative_to(data_root.resolve()):
        return fingerprint_skip(f"Đường dẫn model '{model.path}' nằm ngoài STUDIO_DATA_ROOT", "Sửa đường dẫn model")
    if not pretrained.is_dir():
        return fingerprint_skip(f"Không thấy thư mục checkpoint {model.path} trên máy này",
                                "Chép checkpoint về máy chạy backend, hoặc kiểm ở máy có checkpoint")
    record = read_record(data_root / "outputs", model.run_id, dataset.id)
    if record:  # run train trên một phần episode: lerobot chuẩn hóa bằng stats của các episode đó, không phải cả dataset
        return check_fingerprint(pretrained, dataset.id, record["stats"], len(record.get("episodes") or []) or None)
    return check_fingerprint(pretrained, dataset.id, dataset.stats)


def _check_image_resolution(model: ModelMeta, dataset: DatasetDetail | None, data_root: Path | None,
                            hf: HfCheckpoint | None = None, hf_ds: HfDataset | None = None,
                            hf_err: tuple[str, str | None] | None = None) -> Gate1Check:
    """Spec 004 (X01): H×W ảnh của checkpoint so với dataset gắn với model; thiếu đầu vào thì `skip` kèm lý do."""
    if hf is not None or hf_ds is not None:
        cfg = hf.dir / "config.json" if hf is not None else None
        if cfg is None and data_root is not None and model.path and not parse_hf_path(model.path):
            cfg = (data_root / model.path).resolve() / "config.json"
        info = hf_ds.info_path if hf_ds is not None else (
            (data_root / dataset.path).resolve() / "meta" / "info.json" if data_root and dataset and dataset.path else None)
        if cfg is not None and info is not None:
            return check_image_resolution(cfg, info)
        if info is None:
            return image_skip(*_HF_NO_DATASET)
    if parse_hf_path(model.path):
        return image_skip(*(hf_err or HF_PENDING))
    if data_root is None:
        return image_skip("Chưa cấu hình STUDIO_HOME nên không đọc được checkpoint / dataset",
                          "Đặt STUDIO_HOME rồi khởi động lại backend")
    if not model.path or dataset is None or not dataset.path:
        return image_skip("Thiếu đường dẫn checkpoint hoặc dataset trong chỉ mục", "Lập chỉ mục lại (POST /api/reindex)")
    root = data_root.resolve()
    pretrained, ds = (data_root / model.path).resolve(), (data_root / dataset.path).resolve()
    if not pretrained.is_relative_to(root) or not ds.is_relative_to(root):
        return image_skip("Đường dẫn checkpoint / dataset nằm ngoài STUDIO_DATA_ROOT", "Sửa đường dẫn trong chỉ mục")
    return check_image_resolution(pretrained / "config.json", ds / "meta" / "info.json")


HF_PENDING = ("Đang tải file nhỏ của checkpoint từ Hugging Face (config, bộ chuẩn hóa); mở lại sau ít giây",
              "Nếu vẫn thế: kiểm token Hugging Face của máy chủ có quyền đọc kho")
_HF_NO_DATASET = ("Không tìm thấy dataset huấn luyện trên Hugging Face: train_config.json thiếu, hoặc tên dataset của máy "
                  "train không khớp kho nào đã nhập: không có thống kê để so",
                  "Đẩy kèm train_config.json khi đưa checkpoint lên Hugging Face, hoặc gắn dataset của lab cho model")


def _hf_dataset_detail(ds: HfDataset) -> DatasetDetail:
    """Dataset trên Hugging Face → dạng mà các mục kiểm tra đọc (thống kê, tên cột state, số chiều, camera)."""
    feats = ds.info.get("features") if isinstance(ds.info.get("features"), dict) else {}
    state = feats.get("observation.state") or {}
    action = feats.get("action") or {}
    shape = state.get("shape") if isinstance(state, dict) else None
    ashape = action.get("shape") if isinstance(action, dict) else None
    def _names(feat: object) -> list | None:
        n = feat.get("names") if isinstance(feat, dict) else None
        if isinstance(n, dict):  # LeRobot cũ: {"motors": [...]}
            n = next((v for v in n.values() if isinstance(v, list)), None)
        return n if isinstance(n, list) else None

    names, anames = _names(state), _names(action)
    cams = [k.split(".", 2)[-1] for k, v in feats.items()
            if k.startswith("observation.images.") and isinstance(v, dict)]
    return DatasetDetail(
        id=ds.repo, path=None, status="ok", note=f"hf:{ds.repo}@{ds.commit[:8]}", stats=ds.stats,
        state_dim=shape[0] if isinstance(shape, list) and shape else None,
        action_dim=ashape[0] if isinstance(ashape, list) and ashape else None,
        cameras=cams or None, fps=ds.info.get("fps") if isinstance(ds.info.get("fps"), (int, float)) else None,
        feature_names={k: v for k, v in (("state", names), ("action", anames)) if v} or None,
    )


class MetadataGate1Checker:
    def __init__(
        self,
        reader: StudioMetadataReader,
        clock: Callable[[], str] = _now,
        design_root: Path | None = None,
        data_root: Path | None = None,
        hf_files: HfSmallFiles | None = None,
    ):
        self.reader = reader
        self.hf_files = hf_files
        self.clock = clock
        self.design_root = design_root
        self.data_root = data_root

    def _grounding(self, model: ModelMeta, hf: HfCheckpoint | None) -> Gate1Check | None:
        """Mục "Đọc câu lệnh" cho TurboVLA nhiều câu lệnh (checkpoint trên máy hoặc file nhỏ từ Hugging Face); None nếu
        không áp dụng."""
        local = self.data_root / model.path if self.data_root and model.path and not parse_hf_path(model.path) else None
        config = read_config(hf.dir / "config.json") if hf else read_config(local / "config.json") if local else None
        if not grounding_applies(config):
            return None
        gates = None
        if hf is not None and self.hf_files is not None:
            gates = self.hf_files.fusion_gates(hf, model.id.rsplit("/", 1)[-1])
        elif local is not None and (local / "model.safetensors").is_file():
            try:
                gates = mean_abs(local_reader(local / "model.safetensors"), is_fusion_gate)
            except (OSError, ValueError):
                gates = None
        return check_grounding(config, gates)

    def check(self, model_id: str) -> Gate1Result | None:
        model = self.reader.get_model(model_id)
        if model is None:
            return None
        dataset = self.reader.get_dataset(model.dataset_id) if model.dataset_id else None
        # Checkpoint chỉ có trên Hugging Face: file nhỏ ở đúng commit đã ghim, và dataset mà train_config.json ghi
        hf = self.hf_files.checkpoint(model.path, model.id.rsplit("/", 1)[-1]) if self.hf_files else None
        hf_ds = None
        why = self.hf_files.error(model.path, model.id.rsplit("/", 1)[-1]) if self.hf_files and hf is None else None
        hf_err = (why, None) if why else None
        if hf is not None and dataset is None:
            hf_ds = self.hf_files.dataset_for(hf)
            dataset = _hf_dataset_detail(hf_ds) if hf_ds is not None else None
        robot = self.reader.get_robot(model.robot_id) if model.robot_id else None
        if robot is None and model.robot_id in ROBOTS:
            robot = _registry_robot(model.robot_id)
        hf_robot = (self.hf_files.robot(model.robot_id, robot.design_dir if robot else None)
                    if self.hf_files and model.robot_id else None)
        checks = [
            _check_dataset_stats(dataset, model),
            _check_dataset_current(dataset),
            _check_dims(model, robot, dataset),
            _check_cameras(model, robot),
            _check_image_resolution(model, dataset, self.data_root, hf, hf_ds, hf_err),
            _check_robot_assets(robot, hf_robot),
            _check_joint_convention(dataset, robot, self.design_root, hf_robot),
            _check_state_variance(model, dataset, self.data_root, hf, hf_err),
            _check_fingerprint(model, dataset, self.data_root, hf, hf_err),
            check_deploy_build(model, self.data_root),
        ]
        grounding = self._grounding(model, hf)
        if grounding is not None:
            checks.append(grounding)
        return Gate1Result(
            model_id=model.id,
            dataset_id=model.dataset_id or (dataset.id if hf_ds is not None and dataset is not None else None),
            robot_id=model.robot_id,
            ran_at=self.clock(),
            passed=not any(c.status == "fail" for c in checks),
            checks=checks,
            checker=CHECKER,
        )
