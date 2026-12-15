"""Mục "Đọc câu lệnh" (instruction_grounding) của kiểm tra tĩnh, với số đo thật của lab làm ca kiểm.

Cổng nối `gamma_v` đo ngày 13/12 trên Hugging Face: bản train cũ (plus80k) trung bình theo lớp 0,0019 / 0,0010 / 0,0008 /
0,0003 / 0,0002 / 0,0002, câu lệnh cắt thành cụm; bản grounded 020000 0,0561 / 0,0467 / 0,0443 / 0,0370 / 0,0353 / 0,0549,
đọc nguyên câu. Không gọi mạng: Hugging Face là bản giả trong bộ nhớ.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from src.models.review import ModelMeta
from src.services.gate1_service import MetadataGate1Checker
from src.services.grounding_check import applies, check_grounding
from src.services.hf_files import HfSmallFiles, is_fusion_gate
from src.services.safetensor_peek import local_reader, mean_abs
from src.services.static_fix import fix_kind, fix_plan

OLD = [0.0019, 0.0010, 0.0008, 0.0003, 0.0002, 0.0002]
GROUNDED = [0.0561, 0.0467, 0.0443, 0.0370, 0.0353, 0.0549]
TASKS = ["pick the coffee can from the bin in row 2, column 2", "pick the cookie box from the bin in row 3, column 1"]
COMMIT = "c" * 40


def config(split: bool, tasks=TASKS, kind="turbovla") -> dict:
    return {"type": kind, "tasks": tasks, "turbovla": {"text": {"sub_sentence_present": split, "frozen": True}},
            "input_features": {}, "output_features": {}}


def gates(values: list[float]) -> dict[str, float]:
    out = {}
    for i, v in enumerate(values):
        out[f"vision_language_interaction.fusion_layers.{i}.gamma_v"] = v
        out[f"vision_language_interaction.fusion_layers.{i}.gamma_l"] = v * 2
    return out


def write_weights(path: Path, values: list[float], dtype: str = "BF16") -> None:
    """safetensors nhỏ: mỗi cổng 256 số cùng độ lớn (dấu xen kẽ), cộng một tensor khác không phải cổng."""
    header, blob = {}, b""
    tensors = {k: np.array([v if j % 2 else -v for j in range(256)], dtype=np.float32) for k, v in gates(values).items()}
    tensors["action_head.weight"] = np.ones(8, dtype=np.float32)
    for name, arr in tensors.items():
        raw = ((arr.view(np.uint32) + 0x8000) >> 16).astype(np.uint16).tobytes() if dtype == "BF16" else arr.tobytes()
        header[name] = {"dtype": dtype, "shape": [arr.size], "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + blob)


# ------------------------------------------------------------------ đọc tensor không tải cả file
@pytest.mark.parametrize("dtype", ["BF16", "F32"])
def test_mean_abs_reads_only_gate_tensors(tmp_path, dtype):
    f = tmp_path / "model.safetensors"
    write_weights(f, GROUNDED, dtype)
    got = mean_abs(local_reader(f), is_fusion_gate)
    assert len(got) == 12 and "action_head.weight" not in got
    assert got["vision_language_interaction.fusion_layers.0.gamma_v"] == pytest.approx(0.0561, rel=0.01)


def test_not_safetensors_is_an_error(tmp_path):
    f = tmp_path / "x.safetensors"
    f.write_bytes(b"\xff" * 16)
    with pytest.raises(ValueError):
        mean_abs(local_reader(f), is_fusion_gate)


# ------------------------------------------------------------------ kết luận
def test_old_recipe_fails_with_both_causes_and_both_fixes():
    c = check_grounding(config(split=True), gates(OLD))
    assert c.status == "fail" and c.name == "instruction_grounding"
    assert "cắt thành cụm" in c.reason and "gần như đóng" in c.reason and "0,0019" in c.reason
    assert "sub_sentence_present: false" in c.next_step and "hai giai đoạn" in c.next_step


def test_grounded_checkpoint_passes():
    c = check_grounding(config(split=False), gates(GROUNDED))
    assert c.status == "pass" and "0,035" in c.reason


def test_split_sentence_alone_fails_before_weights_are_read():
    c = check_grounding(config(split=True), None)
    assert c.status == "fail" and "cắt thành cụm" in c.reason


def test_unknown_gate_without_config_bug_waits():
    assert check_grounding(config(split=False), None).status == "skip"


def test_tiny_gates_keep_their_digits():
    """pick_v1 có cổng lớn nhất 0,00018: không được in thành 0,000."""
    c = check_grounding(config(split=False), gates([0.00018, 0.0001, 0.00012]))
    assert c.status == "fail" and "0,00018" in c.reason


def test_weak_gate_is_a_warning_that_asks_for_the_pair_test():
    c = check_grounding(config(split=False), gates([0.015] * 6))
    assert c.status == "warn" and "phép thử cặp" in c.next_step


def test_applies_only_to_turbovla_with_several_instructions():
    assert applies(config(split=True))
    assert not applies(config(split=True, tasks=["pick the cube"]))
    assert not applies(config(split=True, kind="smolvla"))
    assert not applies(None)


def test_fix_kind_is_training_and_ordered_after_data():
    assert fix_kind("instruction_grounding", "fail") == "fix_training"
    plan = fix_plan([{"name": "instruction_grounding", "status": "fail", "label": "Đọc câu lệnh"},
                     {"name": "state_variance", "status": "fail", "label": "Phương sai"}])
    assert [p["fix_kind"] for p in plan] == ["fix_data", "fix_training"]


# ------------------------------------------------------------------ trong kiểm tra tĩnh
class Reader:
    def __init__(self, model: ModelMeta):
        self.model = model

    def list_models(self):
        return [self.model]

    def get_model(self, mid):
        return self.model if mid == self.model.id else None

    def get_robot(self, rid):
        return None

    def get_dataset(self, did):
        return None


def _local(tmp_path: Path, cfg: dict, values: list[float], model_id="turbo/020000") -> dict:
    d = tmp_path / "data" / "outputs" / "run" / "pretrained_model"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    write_weights(d / "model.safetensors", values)
    model = ModelMeta(id=model_id, model_type=cfg["type"], path="outputs/run/pretrained_model")
    res = MetadataGate1Checker(Reader(model), data_root=tmp_path / "data").check(model_id)
    return {c.name: c for c in res.checks}


def test_local_old_turbovla_gets_the_check_and_fails(tmp_path):
    c = _local(tmp_path, config(split=True), OLD)
    assert c["instruction_grounding"].status == "fail"


def test_local_grounded_turbovla_passes(tmp_path):
    assert _local(tmp_path, config(split=False), GROUNDED)["instruction_grounding"].status == "pass"


def test_single_instruction_model_has_no_new_check(tmp_path):
    """Model không cần đọc câu lệnh: không thêm mục, kết luận kiểm tra tĩnh không đổi."""
    assert "instruction_grounding" not in _local(tmp_path, config(split=True, tasks=["pick"]), OLD)


class GateHub:
    """Kho Hugging Face giả cho checkpoint TurboVLA lồng `<step>/pretrained_model/`; cổng đọc qua hàm giả (không mạng)."""

    def __init__(self, cfg: dict, values: list[float]):
        self.files = {"040000/pretrained_model/config.json": json.dumps(cfg).encode(),
                      "040000/pretrained_model/model.safetensors": b"WEIGHTS"}
        self.values = values
        self.gate_calls: list[tuple[str, str]] = []
        self.downloaded: list[str] = []

    def list_files(self, repo, revision, repo_type):
        return list(self.files)

    def download(self, repo, filename, revision, repo_type, local_dir: Path) -> Path:
        self.downloaded.append(filename)
        out = local_dir / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.files[filename])
        return out

    def read_gates(self, repo, filename, revision):
        self.gate_calls.append((filename, revision))
        return gates(self.values)

    def small(self, root: Path) -> HfSmallFiles:
        return HfSmallFiles(root, list_files=self.list_files, download=self.download, resolve_sha=lambda *a: COMMIT,
                            read_gates=self.read_gates, background=False)


def test_hf_turbovla_reads_gates_by_range_once_and_never_downloads_weights(tmp_path):
    hub = GateHub(config(split=True), OLD)
    model = ModelMeta(id="hf_plus80k/040000", model_type="turbovla", path=f"hf:org/plus80k@{COMMIT}")
    checker = MetadataGate1Checker(Reader(model), data_root=tmp_path / "data", hf_files=hub.small(tmp_path / "c"))
    first = {c.name: c for c in checker.check("hf_plus80k/040000").checks}
    again = {c.name: c for c in checker.check("hf_plus80k/040000").checks}
    assert first["instruction_grounding"].status == again["instruction_grounding"].status == "fail"
    assert "gần như đóng" in again["instruction_grounding"].reason
    assert hub.gate_calls == [("040000/pretrained_model/model.safetensors", COMMIT)]  # đọc một lần, cache theo commit
    assert not any(f.endswith("model.safetensors") for f in hub.downloaded)
