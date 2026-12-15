"""Kiểm tra `state_variance` của cổng 1: chiều state có phương sai ~0 lúc huấn luyện (PRD FR4, ADR-010).

Vì sao tồn tại: LeRobot chuẩn hóa state theo MEAN_STD, chia cho (std + 1e-8). Chiều không đổi trong dữ liệu huấn luyện (vd
tay trái đứng yên trong `dual_orca_pick_v1_all`) có std ~0, nên nhiễu cảm biến rất nhỏ trên robot thật vào model thành giá
trị hàng nghìn tới hàng triệu. Trong sim không thấy (sim gửi đúng số), FR3 thấy (nhiễu state làm mọi bộ thử về 0/20). Lỗi
này đọc được tĩnh từ bộ chuẩn hóa lưu cùng checkpoint, không cần sim.

Đọc `policy_preprocessor_step_*_normalizer_processor.safetensors` bằng thư viện chuẩn (định dạng safetensors: 8 byte độ dài
header, header JSON, rồi dữ liệu thô), để backend không cần torch / safetensors.

Luật: chiều có std < `ZERO_STD` → warn (chưa che); chiều có std ≥ `MASKED_STD` được coi là đã che (input bị bỏ qua) → pass
kèm ghi chú; không có bộ chuẩn hóa → skip. Bộ chuẩn hóa hỏng → fail (spec 004): file hỏng / cắt / offset ngoài file,
`shape` khác số phần tử, tensor rỗng, số phần tử khác số chiều state, std NaN / Inf / âm. Che chiều state dùng std hữu
hạn (10⁶, `drafts/gate2-gate3-plan.md` §2); Inf không thuộc hợp đồng đó.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

from src.models.review import Gate1Check

NAME = "state_variance"
LABEL = "Đầu vào state có phương sai ~0 lúc huấn luyện"
ZERO_STD = 1e-3  # rad: dưới mọi chuyển động khớp thật, trên rung số của sim
MASKED_STD = 1e3  # std lớn cỡ này = chiều đã bị che (input chuẩn hóa ~0 với mọi giá trị đọc)
NOISE = 0.01  # rad: nhiễu encoder giả định để báo mức khuếch đại
EPS = 1e-8  # eps của bộ chuẩn hóa LeRobot
KEY = "observation.state.std"
SHOW = 4
MAX_HEADER = 1_000_000


class NormalizerError(ValueError):
    """File chuẩn hóa không đọc được / sai định dạng."""


def read_f32(path: Path, key: str) -> list[float] | None:
    """Đọc một tensor float32 theo tên từ file safetensors; None nếu không có tên đó."""
    def bad(why: str) -> NormalizerError:
        return NormalizerError(f"{path.name}: {why}")

    try:
        total = path.stat().st_size
        with path.open("rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            if size > MAX_HEADER:  # header của bộ chuẩn hóa cỡ vài KB; lớn hơn thì không phải file này
                raise bad("header quá lớn")
            header = json.loads(f.read(size))
            if not isinstance(header, dict):
                raise bad("header không phải object JSON")
            meta = header.get(key)
            if meta is None:
                return None
            if not isinstance(meta, dict) or meta.get("dtype") != "F32":
                raise bad(f"{key} có dtype {meta.get('dtype') if isinstance(meta, dict) else None}, cần F32")
            begin, end = _offsets(meta.get("data_offsets"))
            if begin is None or not 0 <= begin <= end:
                raise bad(f"{key} có data_offsets sai {meta.get('data_offsets')}")
            count = _shape_count(meta.get("shape"))
            if count is None:
                raise bad(f"{key} có shape sai {meta.get('shape')}")
            if count * 4 != end - begin:  # header tự mâu thuẫn: shape khác số byte khai trong offsets
                raise bad(f"{key} khai shape {meta['shape']} ({count} số) nhưng data_offsets chứa {end - begin} byte")
            # Kiểm offset trong kích thước file TRƯỚC khi đọc: không seek / cấp phát theo số tùy ý trong header.
            available = max(0, total - 8 - size - begin)
            if available < end - begin:  # file bị cắt: không trả về tensor thiếu phần tử
                raise bad(f"{key} cần {end - begin} byte, file chỉ còn {available}")
            f.seek(8 + size + begin)
            raw = f.read(end - begin)
    except NormalizerError:
        raise
    except (OSError, ValueError, KeyError, TypeError, OverflowError, struct.error) as exc:
        raise bad(str(exc)) from exc
    if len(raw) != end - begin:
        raise bad(f"{key} cần {end - begin} byte, file chỉ còn {len(raw)}")
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def _offsets(value) -> tuple[int | None, int]:
    """`data_offsets` phải là [begin, end] số nguyên (không bool, không float)."""
    if (not isinstance(value, list) or len(value) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in value)):
        return None, 0
    return value[0], value[1]


def _shape_count(shape) -> int | None:
    """Số phần tử theo `shape` (list số nguyên không âm); None nếu sai định dạng."""
    if not isinstance(shape, list) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in shape):
        return None
    return math.prod(shape)


def find_normalizer(pretrained: Path) -> Path | None:
    files = sorted(pretrained.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    return files[0] if files else None


def _names(idx: list[int], names: list[str] | None) -> str:
    shown = [names[i] if names and i < len(names) else f"cột {i}" for i in idx[:SHOW]]
    more = f" (+{len(idx) - SHOW})" if len(idx) > SHOW else ""
    return ", ".join(shown) + more


def _invalid(std: list[float], state_dim: int | None) -> list[str]:
    """Lỗi giá trị / số chiều của tensor std (spec 004): rỗng, lệch số chiều state, NaN / Inf / âm."""
    if not std:
        return ["tensor std rỗng (0 phần tử)"]
    problems = []
    if state_dim is not None and len(std) != state_dim:
        problems.append(f"std có {len(std)} phần tử, state của dataset {state_dim}-D")
    bad = [i for i, s in enumerate(std) if not math.isfinite(s) or s < 0]
    if bad:
        shown = ", ".join(f"cột {i} = {std[i]:g}" for i in bad[:SHOW])
        more = f" (+{len(bad) - SHOW})" if len(bad) > SHOW else ""
        problems.append(f"{len(bad)} std không hữu hạn hoặc âm ({shown}{more})")
    return problems


def check_state_variance(
    pretrained: Path, state_names: list[str] | None = None, state_dim: int | None = None
) -> Gate1Check:
    """`pretrained`: thư mục `pretrained_model` của checkpoint LeRobot. `state_dim`: số chiều state mà bộ chuẩn hóa phải có,
    tức số chiều state của dataset đã dùng để tính nó (cổng 1 truyền số cột state của dataset, không phải `state_dim` trong
    config.json của checkpoint, vì config có thể còn số chiều của base); không có thì dùng số tên cột state; không biết cả
    hai thì chỉ kiểm tính nhất quán của file."""
    norm = find_normalizer(pretrained)
    if norm is None:
        return Gate1Check(
            name=NAME, label=LABEL, status="skip",
            reason="Checkpoint không có bộ chuẩn hóa LeRobot (policy_preprocessor_*_normalizer_processor.safetensors)",
            next_step="Chỉ kiểm được checkpoint LeRobot 0.6 trở lên",
        )
    try:
        std = read_f32(norm, KEY)
    except NormalizerError as exc:
        return Gate1Check(name=NAME, label=LABEL, status="fail", reason=f"Bộ chuẩn hóa không đọc được: {exc}",
                          next_step="Kiểm lại checkpoint (file chuẩn hóa hỏng)")
    if std is None:
        return Gate1Check(name=NAME, label=LABEL, status="skip", reason=f"Bộ chuẩn hóa không có {KEY}", next_step=None)
    expected = state_dim if state_dim is not None else (len(state_names) if state_names else None)
    problems = _invalid(std, expected)
    if problems:
        return Gate1Check(
            name=NAME, label=LABEL, status="fail",
            reason=f"Bộ chuẩn hóa {norm.name} không hợp lệ: " + "; ".join(problems),
            next_step=("Lấy lại bộ chuẩn hóa từ checkpoint gốc / tính lại từ dataset đúng robot; che chiều state bằng std "
                       "hữu hạn lớn (10⁶), không dùng NaN / Inf / số âm"),
        )

    zero = [i for i, s in enumerate(std) if s < ZERO_STD]
    masked = [i for i, s in enumerate(std) if s >= MASKED_STD]
    masked_txt = f"; {len(masked)} chiều đã che ({_names(masked, state_names)})" if masked else ""
    if zero:
        gain = NOISE / (min(abs(std[i]) for i in zero) + EPS)
        return Gate1Check(
            name=NAME, label=LABEL, status="warn",
            reason=(f"{len(zero)}/{len(std)} chiều state có độ lệch chuẩn < {ZERO_STD:g} lúc huấn luyện "
                    f"({_names(zero, state_names)}): nhiễu cảm biến {NOISE:g} rad vào model thành ~{gain:.0e} sau chuẩn "
                    f"hóa. Sim gửi đúng số nên eval và kiểm tra trên thiết bị không thấy; robot thật có nhiễu{masked_txt}"),
            next_step=("Che các chiều này (đặt std lớn trong bộ chuẩn hóa của bản sao checkpoint) hoặc huấn luyện lại với "
                       "dữ liệu có chuyển động / sàn std; đo lại bằng đánh giá độ bền có nhiễu state"),
        )
    return Gate1Check(
        name=NAME, label=LABEL, status="pass",
        reason=f"{len(std)} chiều state đều có độ lệch chuẩn ≥ {ZERO_STD:g} hoặc đã che{masked_txt}",
    )
