"""Checkpoint normalizer faults; fixture generation is shared with the gate1 control."""

CASES = [
    ("N01", "State gần như không đổi", "Chín chiều state có std=0", "state_variance", "warn"),
    ("N02", "State đã che", "Chín chiều state có std=1e6", "state_variance", "pass"),
    ("N03", "Thiếu normalizer", "Bỏ file normalizer của checkpoint", "state_variance", "skip"),
    ("N04", "Normalizer bị cắt", "Cắt 8 byte cuối safetensors", "state_variance", "fail"),
    ("N05", "Header hỏng", "Header không phải JSON", "state_variance", "fail"),
    ("N06", "Sai dtype normalizer", "Tensor ghi dtype F16 thay vì F32", "state_variance", "fail"),
    ("N07", "Thiếu tensor state std", "Normalizer chỉ có action.std", "state_variance", "skip"),
]
