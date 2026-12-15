"""Kiểm tra `image_resolution` của cổng 1 (spec 004, case X01).

Dạng file lấy theo checkpoint thật 20/11: ACT smoke 60 bước (`input_features.observation.images.*.shape = [3, 256, 256]`,
không có resize) và SmolVLA base (`resize_imgs_with_padding: [512, 512]`); dataset LeRobot ghi ảnh `[H, W, C]`.
"""

import json
from pathlib import Path

from src.models.review import ModelMeta
from src.models.training import DatasetDetail
from src.services.gate1_service import MetadataGate1Checker
from src.services.image_check import check_image_resolution

CAMS = ("camera1", "camera2", "camera3")


def write(tmp_path: Path, model_hw=(256, 256), data_hw=(256, 256), resize=None, names=True, cams=CAMS, cam3_model=None):
    pm = tmp_path / "outputs" / "run" / "pretrained_model"
    meta = tmp_path / "datasets" / "ds" / "meta"
    pm.mkdir(parents=True)
    meta.mkdir(parents=True)
    feats = {f"observation.images.{c}": {"type": "VISUAL", "shape": [3, *model_hw]} for c in cams}
    if cam3_model:
        feats["observation.images.camera3"]["shape"] = [3, *cam3_model]
    config = {"type": "act", "input_features": {"observation.state": {"shape": [18]}, **feats}}
    if resize:
        config["resize_imgs_with_padding"] = list(resize)
    (pm / "config.json").write_text(json.dumps(config), encoding="utf-8")
    image = {"dtype": "video", "shape": [*data_hw, 3]}
    if names:
        image["names"] = ["height", "width", "channels"]
    info = {"fps": 25, "features": {f"observation.images.{c}": dict(image) for c in CAMS}}
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    return pm / "config.json", meta / "info.json"


def test_same_resolution_passes(tmp_path):
    c = check_image_resolution(*write(tmp_path))
    assert c.status == "pass" and "3 camera" in c.reason


def test_mismatch_without_resize_fails(tmp_path):  # X01: camera3 128×128 vs dataset 256×256, ACT
    c = check_image_resolution(*write(tmp_path, cam3_model=(128, 128)))
    assert c.status == "fail" and "camera3: model 128×128, dataset 256×256" in c.reason and c.next_step
    assert "camera1" not in c.reason


def test_mismatch_with_policy_resize_passes(tmp_path):
    c = check_image_resolution(*write(tmp_path, model_hw=(480, 640), resize=(512, 512)))
    assert c.status == "pass" and "512×512" in c.reason and "resize_imgs_with_padding" in c.reason


def test_dataset_without_names_uses_channel_position(tmp_path):
    assert check_image_resolution(*write(tmp_path, names=False, cam3_model=(128, 128))).status == "fail"
    assert check_image_resolution(*write(tmp_path / "b", data_hw=(240, 320), model_hw=(240, 320),
                                         names=False)).status == "pass"


def test_missing_information_skips(tmp_path):
    config, info = write(tmp_path)
    info.unlink()
    c = check_image_resolution(config, info)
    assert c.status == "skip" and "Chưa xác minh được" in c.reason
    config2, info2 = write(tmp_path / "noshape")
    data = json.loads(config2.read_text(encoding="utf-8"))
    for c in CAMS:
        del data["input_features"][f"observation.images.{c}"]["shape"]
    config2.write_text(json.dumps(data), encoding="utf-8")
    assert check_image_resolution(config2, info2).status == "skip"
    config3, info3 = write(tmp_path / "nocommon", cams=("wrist",))
    assert check_image_resolution(config3, info3).status == "skip"


class Reader:
    def __init__(self, model_path, dataset_path):
        self.model_path, self.dataset_path = model_path, dataset_path

    def get_model(self, model_id):
        return ModelMeta(id=model_id, dataset_id="ds", path=self.model_path)

    def get_dataset(self, dataset_id):
        return DatasetDetail(id=dataset_id, path=self.dataset_path, stats={"action": {"mean": [0.0]}})

    def get_robot(self, robot_id):
        return None

    def list_models(self):
        return []


def _image(result):
    return next(c for c in result.checks if c.name == "image_resolution")


def test_gate1_runs_image_resolution_after_cameras_and_fails_on_mismatch(tmp_path):
    write(tmp_path, cam3_model=(128, 128))
    result = MetadataGate1Checker(Reader("outputs/run/pretrained_model", "datasets/ds"), data_root=tmp_path).check("m")
    names = [c.name for c in result.checks]
    assert names.index("image_resolution") == names.index("cameras_match") + 1
    assert _image(result).status == "fail" and result.passed is False


def test_gate1_image_resolution_skips_without_root_or_outside_root(tmp_path):
    assert _image(MetadataGate1Checker(Reader("x", "y")).check("m")).status == "skip"
    outside = MetadataGate1Checker(Reader("../../etc", "datasets/ds"), data_root=tmp_path).check("m")
    assert _image(outside).status == "skip" and "ngoài STUDIO_DATA_ROOT" in _image(outside).reason
