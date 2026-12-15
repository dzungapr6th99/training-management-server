"""Bộ chèn nhiễu giữa sim và policy server (spec 003): đóng gói wire, biến đổi ảnh / trạng thái / câu lệnh / hành động."""

from __future__ import annotations

import importlib.util
import socket
import threading
from pathlib import Path

import numpy as np
import pytest

from src.services import eval_wire
from src.services.eval_protocol import bands, load_protocol, perturb_file, suites
from src.services.eval_proxy import PerturbProxy, box_blur, perturb_image, rewrite_task, shift

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def pallet():
    return load_protocol("humanoid_pallet")


def _load_script_wire():
    path = REPO / "apps" / "Training-Management-Server" / "scripts" / "wire.py"
    spec = importlib.util.spec_from_file_location("scripts_wire", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wire_bytes_match_script_wire():
    """eval_wire đóng gói giống hệt scripts/wire.py (cùng định dạng trên socket)."""
    w = _load_script_wire()
    msg = {"cmd": "infer", "state": np.arange(16, dtype=np.float32), "task": "put the red cube on the pallet",
           "images": [np.zeros((4, 4, 3), np.uint8)], "exec_steps": 8}
    a, b = socket.socketpair()
    try:
        w.send_msg(a, msg)
        got = eval_wire.recv_msg(b)
        eval_wire.send_msg(b, got)
        back = w.recv_msg(a)
    finally:
        a.close()
        b.close()
    assert back["task"] == msg["task"] and np.array_equal(back["state"], msg["state"])
    assert eval_wire.encode({"x": 1}) == len(eval_wire.encode({"x": 1})[8:]).to_bytes(8, "big") + eval_wire.encode(
        {"x": 1})[8:]


# ------------------------------------------------------------------------------------------------ ảnh
def test_image_ops():
    img = np.full((32, 32, 3), 100, np.uint8)
    img[10:20, 10:20] = 200
    ep = {"seed": 1, "shift_dir": np.array([1.0, 0.0]), "color_dir": np.array([1.0, 0.0, -1.0])}
    assert np.array_equal(perturb_image(img, {}, ep, 0, 0), img)
    assert perturb_image(img, {"image_brightness": 2.0}, ep, 0, 0).mean() > img.mean() * 1.5
    c = perturb_image(img, {"image_color_shift": 0.2}, ep, 0, 0).astype(float).mean(axis=(0, 1))
    assert c[0] > c[1] > c[2]
    assert box_blur(img, 2).std() < img.std()
    assert np.array_equal(shift(img, 3, 0)[:, 3:], img[:, :-3])
    n = perturb_image(img, {"image_noise": 0.05}, ep, 0, 0)
    assert n.shape == img.shape and n.dtype == np.uint8 and not np.array_equal(n, img)
    assert np.array_equal(n, perturb_image(img, {"image_noise": 0.05}, ep, 0, 0))  # cùng seed / bước → cùng nhiễu


# ------------------------------------------------------------------------------------------------ câu lệnh
@pytest.mark.parametrize(
    ("mode", "check"),
    [
        ("train", lambda t: t == "put the red cube on the pallet"),
        ("empty", lambda t: t == ""),
        ("heldout", lambda t: "red cube" in t and t != "put the red cube on the pallet"),
        ("vi", lambda t: t == "đặt khối lập phương màu đỏ lên pallet"),
    ],
)
def test_rewrite_task(pallet, mode, check):
    new, ok = rewrite_task("put the red cube on the pallet", pallet.language, mode, 100000)
    assert ok and check(new)


def test_rewrite_task_unmatched_keeps_original(pallet):
    assert rewrite_task("do something else", pallet.language, "vi", 1) == ("do something else", False)


# ------------------------------------------------------------------------------------------------ proxy qua socket
class EchoServer:
    """Policy server giả trong tiến trình: ghi lại yêu cầu, trả chunk hành động cố định (cột = chỉ số hàng)."""

    def __init__(self):
        self.seen: list[dict] = []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(2)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c):
        with c:
            while True:
                try:
                    req = eval_wire.recv_msg(c)
                except (ConnectionError, OSError):
                    return
                self.seen.append(req)
                if req.get("cmd") == "infer":
                    a = np.tile(np.arange(10, dtype=np.float32)[:, None], (1, 4))
                    eval_wire.send_msg(c, {"actions": a})
                else:
                    eval_wire.send_msg(c, {"ok": True})


def _episode(port, seed=100000, n=2, task="put the red cube on the pallet"):
    img = np.full((64, 64, 3), 120, np.uint8)
    out = []
    with socket.create_connection(("127.0.0.1", port)) as s:
        eval_wire.send_msg(s, {"cmd": "reset", "seed": seed})
        eval_wire.recv_msg(s)
        for _ in range(n):
            eval_wire.send_msg(s, {"cmd": "infer", "state": np.zeros(4, np.float32), "images": [img], "task": task})
            out.append(eval_wire.recv_msg(s)["actions"])
    return out


def _wait_lines(path: Path, n: int = 1, timeout: float = 5.0) -> list[str]:
    """Dòng log của episode được ghi khi luồng phục vụ đóng kết nối: chờ."""
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists() and len(lines := path.read_text(encoding="utf-8").splitlines()) >= n:
            return lines
        time.sleep(0.02)
    raise AssertionError(f"chưa có {n} dòng trong {path.name}")


def _proxy(pallet, suite_name, tmp_path):
    srv = EchoServer()
    p = PerturbProxy(pallet, srv.port, exec_steps=8)
    p.start()
    s = next(x for x in suites(pallet) if x.name == suite_name)
    log = tmp_path / f"{suite_name}.jsonl"
    p.set_suite(perturb_file(pallet, s), log)
    return srv, p, log


def test_nominal_passes_through_unchanged(pallet, tmp_path):
    srv, p, log = _proxy(pallet, "nominal", tmp_path)
    acts = _episode(p.port)
    p.stop()
    infer = [r for r in srv.seen if r.get("cmd") == "infer"][0]
    assert np.array_equal(infer["images"][0], np.full((64, 64, 3), 120, np.uint8))
    assert infer["task"] == "put the red cube on the pallet" and np.all(infer["state"] == 0)
    assert np.array_equal(acts[0], np.tile(np.arange(10, dtype=np.float32)[:, None], (1, 4)))
    assert len(_wait_lines(log)) == 1  # một dòng mỗi episode


@pytest.mark.parametrize(
    ("suite", "check"),
    [
        ("ood_image_brightness", lambda req, acts: abs(req["images"][0].mean() - 120) > 15),
        ("ood_obs_noise", lambda req, acts: np.abs(req["state"]).mean() > 0.01),
        ("lang_vi", lambda req, acts: req["task"].startswith("đặt ")),
        ("ood_action_noise", lambda req, acts: not np.allclose(acts[0][:, 0], np.arange(10))),
        ("ood_action_delay", lambda req, acts: acts[0][0, 0] == 0 and acts[0][4, 0] == 0 and acts[0][5, 0] == 1),
    ],
)
def test_ood_suites_change_what_they_should(pallet, tmp_path, suite, check):
    srv, p, _ = _proxy(pallet, suite, tmp_path)
    acts = _episode(p.port)
    p.stop()
    req = [r for r in srv.seen if r.get("cmd") == "infer"][0]
    assert check(req, acts)


def test_delay_uses_last_executed_action_of_previous_chunk(pallet, tmp_path):
    srv, p, _ = _proxy(pallet, "ood_action_delay", tmp_path)
    acts = _episode(p.port, n=2)
    p.stop()
    # chunk 2: 4 hàng đầu = hành động đã thực hiện cuối của chunk 1 (hàng exec_steps-1 của chunk 1 sau trễ)
    assert np.allclose(acts[1][:4], acts[0][7])


def test_episode_values_logged_and_inside_band(pallet, tmp_path):
    import json

    srv, p, log = _proxy(pallet, "ood_image_shift", tmp_path)
    _episode(p.port, seed=100003)
    p.stop()
    rec = json.loads(_wait_lines(log)[0])
    f = next(x for x in pallet.factors if x.name == "image_shift")
    v = rec["values"]["image_shift"]
    assert rec["seed"] == 100003 and any(lo <= v <= hi for lo, hi in bands(f).ood)
