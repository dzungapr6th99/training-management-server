"""Giao thức sim ⇄ policy server (tương thích `scripts/wire.py` của sim gốc).

Khung tin: 8 byte độ dài (`!Q`) + pickle của đối tượng; mảng numpy gửi dạng `{"__nd__": (dtype, shape, bytes)}` để hai
phía không cần cùng phiên bản numpy. Viết lại ở đây (không nạp script theo đường dẫn) để bộ chèn nhiễu và runner nằm
trong `src/`, có test; `tests/test_services/test_eval_proxy.py` đối chiếu byte với `wire.py`.
"""

from __future__ import annotations

import pickle
import socket
import struct

import numpy as np


def _pack(obj):
    if isinstance(obj, np.ndarray):
        return {"__nd__": (str(obj.dtype), obj.shape, np.ascontiguousarray(obj).tobytes())}
    if isinstance(obj, dict):
        return {k: _pack(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_pack(v) for v in obj)
    return obj


def _unpack(obj):
    if isinstance(obj, dict):
        if "__nd__" in obj:
            dtype, shape, buf = obj["__nd__"]
            return np.frombuffer(buf, dtype=dtype).reshape(shape).copy()
        return {k: _unpack(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_unpack(v) for v in obj)
    return obj


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


def encode(obj) -> bytes:
    data = pickle.dumps(_pack(obj), protocol=pickle.HIGHEST_PROTOCOL)
    return struct.pack("!Q", len(data)) + data


def send_msg(sock: socket.socket, obj) -> None:
    sock.sendall(encode(obj))


def recv_msg(sock: socket.socket):
    (n,) = struct.unpack("!Q", _recv_exact(sock, 8))
    return _unpack(pickle.loads(_recv_exact(sock, n)))
