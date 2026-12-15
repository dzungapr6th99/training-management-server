"""Bộ chèn nhiễu giữa sim và policy server (spec 003, research R6, contracts/perturbation-interface.md §2).

Sim kết nối tới proxy (127.0.0.1, cổng tự chọn) thay vì policy server; proxy chuyển tiếp từng tin nhắn `wire.py` và áp
các yếu tố `where = proxy` của suite hiện tại:

- `reset{seed}`: lấy mẫu giá trị của episode (cùng seed → cùng giá trị ở mọi model), ghi lại, xóa bộ đệm trễ.
- `infer`: ảnh (độ sáng, lệch màu, mờ hộp, dịch khung, nhiễu Gauss — đều là xấp xỉ 2D), trạng thái khớp (nhiễu Gauss),
  câu lệnh (diễn đạt khác / rỗng / tiếng Việt).
- phản hồi `actions`: nhiễu Gauss; trễ N bước = đệm N hàng đầu chunk bằng hành động đã thực hiện cuối của chunk trước.

Chỉ dùng numpy. Nhiễu trạng thái / hành động áp lên mọi chiều (kể cả gripper): xấp xỉ, ghi trong nhãn báo cáo.
"""

from __future__ import annotations

import json
import re
import socket
import threading
import zlib
from pathlib import Path

import numpy as np

from src.models.eval_protocol import Factor, LanguageSpec, Protocol
from src.services.eval_protocol import sample
from src.services.eval_wire import recv_msg, send_msg

HOST = "127.0.0.1"
PROXY_FACTORS = ("image_brightness", "image_color_shift", "image_blur", "image_shift", "image_noise", "obs_noise",
                 "action_noise", "action_delay")


def _rng(seed: int, *salt) -> np.random.Generator:
    return np.random.default_rng([seed, *(zlib.crc32(str(s).encode()) for s in salt)])


# ---------------------------------------------------------------------------------------------------------- ảnh
def box_blur(img: np.ndarray, r: int) -> np.ndarray:
    """Mờ hộp tách trục, bán kính r px, đệm biên."""
    if r <= 0:
        return img
    out = img.astype(np.float32)
    k = 2 * r + 1
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
        hi = np.take(c, np.arange(k, k + out.shape[axis]), axis=axis)
        lo = np.take(c, np.arange(0, out.shape[axis]), axis=axis)
        out = (hi - lo) / k
    return out


def shift(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return img
    h, w = img.shape[:2]
    p = max(abs(dx), abs(dy))
    padded = np.pad(img, ((p, p), (p, p), (0, 0)), mode="edge")
    return padded[p - dy : p - dy + h, p - dx : p - dx + w]


def perturb_image(img: np.ndarray, v: dict, ep: dict, step: int, cam: int) -> np.ndarray:
    out = img.astype(np.float32)
    if v.get("image_brightness", 1.0) != 1.0:
        out = out * v["image_brightness"]
    if v.get("image_color_shift", 0.0):
        out = out * (1.0 + v["image_color_shift"] * ep["color_dir"])[None, None, :]
    if v.get("image_blur", 0):
        out = box_blur(out, int(v["image_blur"]))
    if v.get("image_shift", 0.0):
        dx, dy = (np.round(v["image_shift"] * ep["shift_dir"])).astype(int)
        out = shift(out, int(dx), int(dy))
    if v.get("image_noise", 0.0):
        out = out + _rng(ep["seed"], "img", step, cam).normal(0.0, v["image_noise"] * 255.0, out.shape)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------- câu lệnh
def rewrite_task(task: str, lang: LanguageSpec | None, mode: str, seed: int) -> tuple[str, bool]:
    """(câu mới, có làm được không). `train`: giữ nguyên. Không khớp mẫu: giữ câu gốc, báo không làm được."""
    if mode == "train" or lang is None:
        return task, True
    if mode == "empty":
        return "", True
    m = re.match(lang.template, task)
    if not m:
        return task, False
    obj = m.group("obj")
    rng = _rng(seed, "lang")
    if mode == "heldout":
        return lang.heldout[int(rng.integers(len(lang.heldout)))].format(obj=obj), True
    if mode == "vi":
        words = obj.split(" ", 1)
        color, noun = (words[0], words[1]) if len(words) == 2 and words[0] in lang.colors_vi else (None, obj)
        noun_vi = lang.nouns_vi.get(noun)
        if noun_vi is None:
            return task, False
        obj_vi = f"{noun_vi} màu {lang.colors_vi[color]}" if color else noun_vi
        return lang.vi[int(rng.integers(len(lang.vi)))].format(obj_vi=obj_vi), True
    raise ValueError(f"chế độ ngôn ngữ không hợp lệ: {mode}")


# ---------------------------------------------------------------------------------------------------------- proxy
class PerturbProxy:
    """Proxy TCP một luồng mỗi kết nối. `set_suite` đổi suite giữa các lần chạy sim (sim mở kết nối mới mỗi lần)."""

    def __init__(self, protocol: Protocol, upstream_port: int, exec_steps: int = 8):
        self.protocol = protocol
        self.factors: dict[str, Factor] = {f.name: f for f in protocol.factors if f.where == "proxy"}
        self.upstream_port = upstream_port
        self.exec_steps = exec_steps
        self.modes: dict[str, str] = {}
        self.language = "train"
        self.log_path: Path | None = None
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self.port = 0

    # -------------------------------------------------------------- vòng đời
    def start(self) -> int:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, 0))
        s.listen(4)
        self._sock, self.port = s, s.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True, name="eval-proxy").start()
        return self.port

    def stop(self) -> None:
        if self._sock:
            self._sock.close()
            self._sock = None

    def set_suite(self, perturb: dict, log_path: Path | None) -> None:
        with self._lock:
            self.modes = {n: f["mode"] for n, f in perturb["factors"].items() if f.get("where") == "proxy"}
            self.language = (perturb.get("language") or {}).get("mode", "train")
            self.log_path = log_path

    def _accept(self) -> None:
        while self._sock is not None:
            try:
                client, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(client,), daemon=True, name="eval-proxy-conn").start()

    # -------------------------------------------------------------- một kết nối sim
    def _serve(self, client: socket.socket) -> None:
        with self._lock:
            modes, language, log_path = dict(self.modes), self.language, self.log_path
        up = socket.create_connection((HOST, self.upstream_port))
        ep = self._new_episode(0, modes)  # sim gửi infer trước reset: dùng seed 0
        record: dict | None = None
        try:
            while True:
                try:
                    req = recv_msg(client)
                except (ConnectionError, OSError):
                    break
                cmd = req.get("cmd", "infer")
                if cmd == "reset":
                    self._flush(record, log_path)
                    ep = self._new_episode(int(req.get("seed") or 0), modes)
                    record = {"seed": ep["seed"], "values": ep["values"], "language": language}
                elif cmd == "infer":
                    req = self._infer_request(req, ep, language, record)
                send_msg(up, req)
                resp = recv_msg(up)
                if cmd == "infer" and isinstance(resp, dict) and resp.get("actions") is not None:
                    resp = dict(resp, actions=self._actions(np.asarray(resp["actions"]), ep))
                    ep["step"] += 1
                send_msg(client, resp)
        finally:
            self._flush(record, log_path)
            up.close()
            client.close()

    def _new_episode(self, seed: int, modes: dict) -> dict:
        values = {n: sample(f, modes.get(n, "nominal"), seed) for n, f in self.factors.items()}
        r = _rng(seed, "dirs")
        ang = r.uniform(0, 2 * np.pi)
        return {"seed": seed, "values": values, "last": None, "step": 0,
                "shift_dir": np.array([np.cos(ang), np.sin(ang)]), "color_dir": r.uniform(-1.0, 1.0, 3)}

    def _infer_request(self, req: dict, ep: dict, language: str, record: dict | None) -> dict:
        v = ep["values"]
        out = dict(req)
        if any(v.get(k) for k in ("image_noise", "image_blur", "image_color_shift", "image_shift")) or \
                v.get("image_brightness", 1.0) != 1.0:
            out["images"] = [perturb_image(np.asarray(im), v, ep, ep["step"], i) for i, im in enumerate(req["images"])]
        if v.get("obs_noise"):
            st = np.asarray(req["state"], dtype=np.float32)
            out["state"] = (st + _rng(ep["seed"], "obs", ep["step"]).normal(0, v["obs_noise"], st.shape)).astype(
                np.float32)
        if language != "train" and "task" in req:
            new, ok = rewrite_task(str(req["task"]), self.protocol.language, language, ep["seed"])
            out["task"] = new
            if record is not None and "task_in" not in record:
                record.update(task_in=req["task"], task_out=new, language_supported=ok)
        return out

    def _actions(self, a: np.ndarray, ep: dict) -> np.ndarray:
        v = ep["values"]
        out = a.astype(np.float32, copy=True)
        if v.get("action_noise"):
            out = out + _rng(ep["seed"], "act", ep["step"]).normal(0, v["action_noise"], out.shape).astype(np.float32)
        n = int(v.get("action_delay") or 0)
        if n > 0 and out.ndim == 2 and len(out):
            hold = ep["last"] if ep["last"] is not None else out[0]
            out = np.concatenate([np.repeat(hold[None], n, axis=0), out], axis=0)[: len(a)]
        if out.ndim == 2 and len(out):
            ep["last"] = out[min(self.exec_steps, len(out)) - 1].copy()
        return out.astype(a.dtype, copy=False)

    @staticmethod
    def _flush(record: dict | None, log_path: Path | None) -> None:
        if record is None or log_path is None:
            return
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
