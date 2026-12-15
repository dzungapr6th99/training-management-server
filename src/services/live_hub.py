"""Chuyển tiếp phiên chạy thử trực tiếp giữa runner và trình duyệt (ADR-028).

Runner ở máy lab (sau NAT) mở WebSocket ra backend và giữ nó suốt phiên; backend không cần vào được máy lab. Giao thức:

- runner → backend, text JSON: `{"type": "ready"}` khi phiên sim đã nghe; `{"type": "res", "id", "status", "body"}` trả
  một yêu cầu; `{"type": "phase", "text"}` báo bước đang làm (tải checkpoint, deploy Jetson, mở Isaac…).
- runner → backend, nhị phân: một byte tên camera (`F` trước, `W` cổ tay) + ảnh JPEG.
- backend → runner, text JSON: `{"type": "req", "id", "method", "path", "query", "body"}`; `{"type": "stop"}`.

Một tiến trình backend giữ mọi kết nối trong bộ nhớ (chưa chia ngang nhiều instance). Trình duyệt nhận ảnh mới nhất qua
MJPEG; không có ảnh mới thì không gửi gì.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

CAMERA_BY_BYTE = {ord("F"): "front", ord("W"): "wrist"}
REQUEST_TIMEOUT_S = 30.0  # /api/events của phiên chờ tối đa 20 s


@dataclass
class _Session:
    ws: Any
    ready: bool = False
    phase: str | None = None
    next_id: int = 0
    pending: dict[int, asyncio.Future] = field(default_factory=dict)
    frames: dict[str, bytes] = field(default_factory=dict)
    cam_seq: dict[str, int] = field(default_factory=dict)
    seq: int = 0
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)
    closed: bool = False
    connected_at: float = field(default_factory=time.monotonic)


class LiveHub:
    """Hiện thực `LiveTunnel`."""

    def __init__(self) -> None:
        self._s: dict[int, _Session] = {}

    # ------------------------------------------------------------------ trạng thái
    def connected(self, job_id: int) -> bool:
        s = self._s.get(job_id)
        return bool(s and s.ready and not s.closed)

    def phase(self, job_id: int) -> str | None:
        s = self._s.get(job_id)
        return s.phase if s else None

    def cameras(self, job_id: int) -> list[str]:
        s = self._s.get(job_id)
        return sorted(s.frames) if s else []

    def latest(self, job_id: int, camera: str) -> bytes | None:
        s = self._s.get(job_id)
        return s.frames.get(camera) if s else None

    # ------------------------------------------------------------------ phía runner
    async def attach(self, job_id: int, websocket: Any) -> None:
        old = self._s.get(job_id)
        if old is not None:  # runner nối lại: kết nối cũ coi như đã đóng
            await self._close(job_id, old)
        s = _Session(ws=websocket)
        self._s[job_id] = s
        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    await self._frame(s, msg["bytes"])
                elif msg.get("text"):
                    self._text(s, msg["text"])
        finally:
            if self._s.get(job_id) is s:
                await self._close(job_id, s)

    async def _frame(self, s: _Session, data: bytes) -> None:
        cam = CAMERA_BY_BYTE.get(data[0])
        if cam is None or len(data) < 4:
            return
        s.frames[cam] = bytes(data[1:])
        s.cam_seq[cam] = s.cam_seq.get(cam, 0) + 1
        async with s.changed:
            s.seq += 1
            s.changed.notify_all()

    def _text(self, s: _Session, text: str) -> None:
        try:
            m = json.loads(text)
        except ValueError:
            return
        kind = m.get("type")
        if kind == "ready":
            s.ready = True
        elif kind == "phase":
            s.phase = str(m.get("text") or "")[:200]
        elif kind == "res":
            fut = s.pending.pop(int(m.get("id", -1)), None)
            if fut is not None and not fut.done():
                fut.set_result((int(m.get("status") or 502), m.get("body")))

    async def _close(self, job_id: int, s: _Session) -> None:
        s.closed = True
        for fut in s.pending.values():
            if not fut.done():
                fut.set_result((503, {"detail": "phiên đã đóng"}))
        s.pending.clear()
        async with s.changed:
            s.changed.notify_all()
        if self._s.get(job_id) is s:
            self._s.pop(job_id, None)

    # ------------------------------------------------------------------ phía trình duyệt
    async def request(self, job_id: int, method: str, name: str, query: str, body: Any) -> tuple[int, Any]:
        s = self._s.get(job_id)
        if s is None or not s.ready or s.closed:
            return 503, {"detail": "phiên chưa sẵn sàng"}
        s.next_id += 1
        rid = s.next_id
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        s.pending[rid] = fut
        try:
            await s.ws.send_text(json.dumps({"type": "req", "id": rid, "method": method, "path": f"/api/{name}",
                                             "query": query, "body": body}, ensure_ascii=False))
            return await asyncio.wait_for(fut, REQUEST_TIMEOUT_S)
        except TimeoutError:
            return 504, {"detail": "phiên không trả lời kịp"}
        except Exception:  # kết nối vừa đóng
            return 503, {"detail": "phiên đã đóng"}
        finally:
            s.pending.pop(rid, None)

    async def stop(self, job_id: int) -> None:
        s = self._s.get(job_id)
        if s is not None and not s.closed:
            with contextlib.suppress(Exception):
                await s.ws.send_text(json.dumps({"type": "stop"}))

    async def frames(self, job_id: int, camera: str) -> AsyncIterator[bytes]:
        """Ảnh mới của một camera, tới khi phiên đóng (gửi ngay ảnh mới nhất nếu có)."""
        s = self._s.get(job_id)
        if s is None:
            return
        seen = -1
        while not s.closed:
            img, n = s.frames.get(camera), s.cam_seq.get(camera, 0)
            if img is not None and n != seen:
                seen = n
                yield img
            async with s.changed:
                if s.cam_seq.get(camera, 0) == seen and not s.closed:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(s.changed.wait(), 10.0)
