"""Đọc vài tensor nhỏ trong một file safetensors mà không tải cả file (kiểm tra tĩnh không bao giờ tải trọng số).

Định dạng safetensors: 8 byte đầu là độ dài header (little-endian), tiếp theo là header JSON ghi `dtype`, `shape` và
`data_offsets` của từng tensor, rồi tới dữ liệu. Biết offset thì đọc đúng đoạn byte của tensor cần: với file trên Hugging
Face là vài request HTTP Range (mỗi tensor cổng nối của TurboVLA chỉ 256 số), với file trên máy là vài lần `seek`.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np

Reader = Callable[[int, int], bytes]  # (byte đầu, byte cuối, tính cả hai đầu) -> bytes
MAX_HEADER = 50_000_000  # header bình thường vài chục KB; lớn hơn thì file không phải safetensors


def _decode(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":  # numpy không có bfloat16: dời 16 bit lên nửa cao của float32
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    kinds = {"F32": np.float32, "F16": np.float16, "F64": np.float64}
    if dtype not in kinds:
        raise ValueError(f"dtype {dtype} chưa hỗ trợ")
    return np.frombuffer(raw, dtype=kinds[dtype]).astype(np.float32)


def mean_abs(read: Reader, keep: Callable[[str], bool]) -> dict[str, float]:
    """Trung bình |giá trị| của mọi tensor có tên thỏa `keep`; rỗng nếu không có tensor nào."""
    n = struct.unpack("<Q", read(0, 7))[0]
    if not 0 < n < MAX_HEADER:
        raise ValueError("không phải file safetensors (độ dài header lạ)")
    header = json.loads(read(8, 7 + n))
    out: dict[str, float] = {}
    for name in sorted(k for k in header if k != "__metadata__" and keep(k)):
        meta = header[name]
        a, b = meta["data_offsets"]
        if b <= a:
            continue
        out[name] = float(np.abs(_decode(read(8 + n + a, 8 + n + b - 1), meta["dtype"])).mean())
    return out


def local_reader(path: Path) -> Reader:
    def read(a: int, b: int) -> bytes:
        with path.open("rb") as f:
            f.seek(a)
            return f.read(b - a + 1)

    return read


def hub_reader(repo: str, filename: str, revision: str, timeout: float = 20.0) -> Reader:
    """Đọc từng đoạn byte của một file trên Hugging Face (dùng token đã đăng nhập trên máy, nếu có)."""
    import requests
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    url = hf_hub_url(repo, filename, revision=revision)
    headers = build_hf_headers()

    def read(a: int, b: int) -> bytes:
        r = requests.get(url, headers={**headers, "Range": f"bytes={a}-{b}"}, timeout=timeout, allow_redirects=True)
        r.raise_for_status()
        if len(r.content) != b - a + 1:
            raise OSError(f"máy chủ trả {len(r.content)} byte thay vì {b - a + 1} (không hỗ trợ Range?)")
        return r.content

    return read
