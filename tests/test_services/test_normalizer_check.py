"""Kiểm tra `state_variance` của cổng 1: đọc bộ chuẩn hóa safetensors của checkpoint bằng thư viện chuẩn.

Ca chính lấy đúng hình dạng của checkpoint `act_dual_orca_v1_30k` (19/11): 9 chiều tay trái std ~0 (1e-13 … 3.8e-6),
9 chiều tay phải 0.06 … 0.49. Bản đã che (`_masked`) đặt std của 9 chiều đó = 1e6.
"""

import json
import struct
from pathlib import Path

from src.models.review import ModelMeta
from src.models.training import DatasetDetail
from src.services.gate1_service import MetadataGate1Checker
from src.services.normalizer_check import NormalizerError, check_state_variance, read_f32

NAMES = [f"left_{i}" for i in range(9)] + [f"right_{i}" for i in range(9)]
LEFT = [2e-13, 1.2e-10, 1.6e-12, 1.5e-10, 1.4e-12, 5.1e-11, 2.9e-11, 3.81e-06, 0.0]
RIGHT = [0.204, 0.489, 0.283, 0.213, 0.403, 0.0715, 0.359, 0.0634, 0.294]
FILE = "policy_preprocessor_step_3_normalizer_processor.safetensors"


def write_safetensors(path: Path, tensors: dict[str, list[float]]) -> None:
    header, blob = {}, b""
    for name, values in tensors.items():
        data = struct.pack(f"<{len(values)}f", *values)
        header[name] = {"dtype": "F32", "shape": [len(values)], "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + blob)


def checkpoint(tmp_path: Path, std: list[float], name: str = "pretrained_model") -> Path:
    d = tmp_path / name
    d.mkdir(parents=True)
    write_safetensors(d / FILE, {"observation.state.mean": [0.0] * len(std), "observation.state.std": std})
    return d


def test_reads_f32_tensor_and_missing_key(tmp_path):
    d = checkpoint(tmp_path, LEFT + RIGHT)
    std = read_f32(d / FILE, "observation.state.std")
    assert len(std) == 18 and abs(std[9] - 0.204) < 1e-6
    assert read_f32(d / FILE, "action.std") is None


def test_idle_arm_zero_variance_warns_with_amplification(tmp_path):
    c = check_state_variance(checkpoint(tmp_path, LEFT + RIGHT), NAMES)
    assert c.status == "warn", c.reason
    assert "9/18" in c.reason and "left_0" in c.reason and "(+5)" in c.reason
    assert "e+" in c.reason and c.next_step  # mức khuếch đại tính từ std nhỏ nhất, không viết cứng


def test_masked_copy_passes_and_says_so(tmp_path):
    c = check_state_variance(checkpoint(tmp_path, [1e6] * 9 + RIGHT), NAMES)
    assert c.status == "pass" and "9 chiều đã che" in c.reason and c.next_step is None


def test_all_moving_dims_pass(tmp_path):
    assert check_state_variance(checkpoint(tmp_path, RIGHT)).status == "pass"


def test_missing_normalizer_skips_and_broken_file_fails(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert check_state_variance(empty).status == "skip"
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / FILE).write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00{not json")
    assert check_state_variance(broken).status == "fail"
    try:
        read_f32(broken / FILE, "observation.state.std")
    except NormalizerError:
        pass
    else:
        raise AssertionError("expected NormalizerError")


def _raises(path, key="observation.state.std"):
    try:
        read_f32(path, key)
    except NormalizerError as exc:
        return str(exc)
    raise AssertionError("expected NormalizerError")


def test_truncated_or_malformed_file_fails_with_one_clear_reason(tmp_path):
    d = checkpoint(tmp_path, LEFT + RIGHT)
    f = d / FILE
    whole = f.read_bytes()
    f.write_bytes(whole[:-8])  # cắt 2 số cuối: không được trả 16 phần tử như thể đúng
    assert "file chỉ còn" in _raises(f)
    assert check_state_variance(d, NAMES).status == "fail"
    raw = json.dumps([1, 2]).encode()  # header là list, không phải object: không được làm sập cổng 1
    f.write_bytes(struct.pack("<Q", len(raw)) + raw)
    assert "không phải object" in _raises(f)
    f.write_bytes(struct.pack("<Q", 10**9))
    msg = _raises(f)
    assert msg == f"{FILE}: header quá lớn"  # tên file một lần, không lặp


class Reader:
    def __init__(self, path):
        self.path = path

    def get_model(self, model_id):
        return ModelMeta(id=model_id, dataset_id=None, robot_id=None, path=self.path)

    def get_dataset(self, dataset_id):
        return None

    def get_robot(self, robot_id):
        return None

    def list_models(self):
        return []


def _variance(result):
    return next(c for c in result.checks if c.name == "state_variance")


def test_gate1_reads_checkpoint_under_data_root(tmp_path):
    checkpoint(tmp_path, LEFT + RIGHT, "outputs/run/checkpoints/030000/pretrained_model")
    rel = "outputs/run/checkpoints/030000/pretrained_model"
    result = MetadataGate1Checker(Reader(rel), data_root=tmp_path).check("run/030000")
    assert _variance(result).status == "warn"  # warn không chặn, Reviewer thấy lý do


def test_gate1_skips_without_data_root_path_or_outside_root(tmp_path):
    assert _variance(MetadataGate1Checker(Reader("x")).check("m")).status == "skip"
    assert _variance(MetadataGate1Checker(Reader(None), data_root=tmp_path).check("m")).status == "skip"
    outside = _variance(MetadataGate1Checker(Reader("../../etc"), data_root=tmp_path).check("m"))
    assert outside.status == "skip" and "ngoài STUDIO_DATA_ROOT" in outside.reason
    missing = _variance(MetadataGate1Checker(Reader("outputs/nope"), data_root=tmp_path).check("m"))
    assert missing.status == "skip" and "Không thấy" in missing.reason


class StaleConfigReader(Reader):
    """SmolVLA fine-tune từ `smolvla_base`: config.json giữ `observation.state` 6-D của base, dataset và bộ chuẩn hóa 18-D."""

    def get_model(self, model_id):
        return ModelMeta(id=model_id, dataset_id="ds", robot_id=None, path=self.path, state_dim=6)

    def get_dataset(self, dataset_id):
        return DatasetDetail(id=dataset_id, state_dim=18, feature_names={"state": NAMES})


def test_gate1_compares_std_with_dataset_not_stale_model_config(tmp_path):
    rel = "outputs/smolvla/checkpoints/030000/pretrained_model"
    checkpoint(tmp_path, [1e6] * 9 + RIGHT, rel)
    result = MetadataGate1Checker(StaleConfigReader(rel), data_root=tmp_path).check("smolvla/030000")
    v = _variance(result)
    assert v.status == "pass", v.reason  # bộ chuẩn hóa đúng với dataset: không đổ lỗi cho nó
    dims = next(c for c in result.checks if c.name == "dims_match")
    assert dims.status != "pass"  # config 6-D lệch: dims_match là chỗ báo (ở đây: chưa gắn robot)

    checkpoint(tmp_path, [0.2] * 17, "short")  # bộ chuẩn hóa thật sự lệch dataset thì vẫn fail
    short = _variance(MetadataGate1Checker(StaleConfigReader("short"), data_root=tmp_path).check("m"))
    assert short.status == "fail" and "state của dataset 18-D" in short.reason


# ------------------------------------------------------------------------------------------------ spec 004 (X04–X09, B05)
def _raw_normalizer(path: Path, std_bytes: bytes, shape, offsets=None) -> None:
    header = {"observation.state.std": {"dtype": "F32", "shape": shape,
                                        "data_offsets": offsets or [0, len(std_bytes)]}}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + std_bytes)


def _state18(tmp_path, std, name="pm"):
    return check_state_variance(checkpoint(tmp_path, std, name), state_dim=18)


def test_valid_18d_control_still_passes(tmp_path):
    c = _state18(tmp_path, [0.2] * 18)
    assert c.status == "pass" and "18 chiều" in c.reason


def test_nan_inf_negative_std_fail(tmp_path):
    for i, bad in enumerate((float("nan"), float("inf"), -0.2)):
        c = _state18(tmp_path, [bad] + [0.2] * 17, f"pm{i}")
        assert c.status == "fail", (bad, c.reason)
        assert "không hữu hạn hoặc âm" in c.reason and "cột 0" in c.reason and c.next_step


def test_masked_finite_1e6_still_passes_but_inf_is_not_masking(tmp_path):
    ok = _state18(tmp_path, [1e6] * 9 + [0.2] * 9, "masked")
    assert ok.status == "pass" and "9 chiều đã che" in ok.reason
    inf = _state18(tmp_path, [float("inf")] * 9 + [0.2] * 9, "inf")
    assert inf.status == "fail"


def test_near_zero_std_still_warns(tmp_path):
    assert _state18(tmp_path, [1e-6] + [0.2] * 17).status == "warn"


def test_std_length_must_match_state_dim(tmp_path):
    c = _state18(tmp_path, [0.2] * 17)
    assert c.status == "fail" and "17 phần tử" in c.reason and "18-D" in c.reason
    # không có state_dim: số tên cột state là số chiều mong đợi
    by_names = check_state_variance(checkpoint(tmp_path, [0.2] * 17, "names"), NAMES)
    assert by_names.status == "fail" and "17 phần tử" in by_names.reason


def test_empty_std_fails(tmp_path):
    c = _state18(tmp_path, [])
    assert c.status == "fail" and "rỗng" in c.reason


def test_header_shape_must_match_payload(tmp_path):
    d = tmp_path / "shape"
    d.mkdir()
    _raw_normalizer(d / FILE, struct.pack("<17f", *[0.2] * 17), shape=[18])
    assert "khai shape [18] (18 số)" in _raises(d / FILE)
    c = check_state_variance(d, state_dim=18)
    assert c.status == "fail" and "không đọc được" in c.reason


def test_huge_offset_fails_without_reading(tmp_path):
    d = tmp_path / "huge"
    d.mkdir()
    _raw_normalizer(d / FILE, b"\0" * 72, shape=[18], offsets=[0, 2**100])
    msg = _raises(d / FILE)
    assert "data_offsets" in msg or "shape" in msg
    _raw_normalizer(d / FILE, b"\0" * 72, shape=[2**60], offsets=[0, 2**62])  # shape khớp offsets, file chỉ 72 byte
    assert "file chỉ còn 72" in _raises(d / FILE)
    assert check_state_variance(d).status == "fail"


def test_non_integer_offsets_fail(tmp_path):
    d = tmp_path / "float"
    d.mkdir()
    _raw_normalizer(d / FILE, struct.pack("<18f", *[0.2] * 18), shape=[18], offsets=[0.0, 72.0])
    assert "data_offsets sai" in _raises(d / FILE)
