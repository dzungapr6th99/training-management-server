"""VLM eligibility check for the `hybrid_bt` baseline (PRD v1.3 FR14): one call per pick, outside the control loop.

The VLM gets the wrist camera's image (hand parked in front of the bin) and the target's name, and answers whether the
target can be picked from the front with the parallel gripper, plus a box around it. It never commands the arm: the
behaviour tree reads `decision` ("yes" goes on, "no" / "unsure" hand the pick to a person) and the box only says which
depth segment is the target.

Provider and model come from the environment, so the same baseline runs on a local model or a hosted one:

    SHELF_VLM_PROVIDER = ollama (default) | gemini
    SHELF_VLM_MODEL    = qwen3-vl:8b (ollama default) | gemini-2.5-flash (gemini default)
    OLLAMA_HOST        = http://127.0.0.1:11434
    GEMINI_API_KEY or GOOGLE_API_KEY (gemini)
    SHELF_VLM_TIMEOUT  = seconds per call (default 180)

Standard library only (urllib): it runs on Isaac Sim's python. Any error or timeout is an "unsure" answer with the
error as its reason, never a crash: an unsure VLM hands the pick to a person, as the PRD requires.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass

GRIPPER_MAX_CM = 8  # widest finger opening of the Franka hand (shelf_local_sim.GRIP_MAX)
# Long enough to stay loaded between trials, short enough not to hold the GPU after a run. A trial in a slow sim (shop2:
# ~5 min per request) outlasts 2m, and every reload then costs ~2.5 min, so such runs set SHELF_VLM_KEEP_ALIVE (e.g. 30m).
KEEP_ALIVE = os.environ.get("SHELF_VLM_KEEP_ALIVE") or "2m"

PROMPT = (
    "You are the eligibility check of a warehouse robot arm. The image is from the camera on the robot's hand, parked "
    "in front of one shelf bin and looking into it. The robot must take out the item named \"{target}\" with a "
    "parallel two-finger gripper that opens at most {grip} cm, reaching straight in from the front.\n"
    "Answer \"yes\" only if that item is clearly visible, its front is not blocked by another item, and it looks narrow "
    "enough for the gripper. Answer \"no\" if it is missing, blocked or too wide. Answer \"unsure\" if you cannot tell.\n"
    "Reply with JSON only: {{\"decision\": \"yes\" | \"no\" | \"unsure\", {box_spec}, \"reason\": \"<short reason>\"}}. "
    "If the item is not visible, use null for the box."
)
BOX_SPEC = {
    "ollama": "\"bbox_2d\": [x1, y1, x2, y2] (the item's box, coordinates from 0 to 1000 relative to the image)",
    "gemini": "\"box_2d\": [ymin, xmin, ymax, xmax] (the item's box, coordinates from 0 to 1000)",
}


@dataclass
class VlmAnswer:
    decision: str  # yes | no | unsure
    box_px: list[float] | None  # x1, y1, x2, y2 in image pixels
    reason: str
    provider: str
    model: str
    ms: float
    raw: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def config() -> tuple[str, str]:
    provider = (os.environ.get("SHELF_VLM_PROVIDER") or "ollama").strip().lower()
    if provider not in BOX_SPEC:
        raise ValueError(f"SHELF_VLM_PROVIDER must be one of {sorted(BOX_SPEC)}, got {provider!r}")
    default = "qwen3-vl:8b" if provider == "ollama" else "gemini-2.5-flash"
    return provider, (os.environ.get("SHELF_VLM_MODEL") or default).strip()


def encode_jpeg(rgb) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed provider URLs
        return json.loads(resp.read().decode("utf-8"))


def _ollama_host() -> str:
    host = (os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434").rstrip("/")
    if not host.startswith("http"):
        host = "http://" + host
    # OLLAMA_HOST is also the server's bind address: 0.0.0.0 (listen everywhere) is not an address to call, and a bare
    # host means the default port
    scheme, _, rest = host.partition("://")
    name, _, port = rest.partition(":")
    if name in ("0.0.0.0", "::", "[::]", ""):
        name = "127.0.0.1"
    host = f"{scheme}://{name}:{port or '11434'}"
    return host


def _ask_ollama(model: str, prompt: str, image_b64: str, timeout: float) -> str:
    host = _ollama_host()
    out = _post(f"{host}/api/chat", {
        "model": model, "stream": False, "format": "json", "keep_alive": KEEP_ALIVE,
        "options": {"temperature": 0},
        "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
    }, {}, timeout)
    return out["message"]["content"]


def _ask_gemini(model: str, prompt: str, image_b64: str, timeout: float) -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY is not set")
    out = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", {
        "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }, {"x-goog-api-key": key}, timeout)
    return out["candidates"][0]["content"]["parts"][0]["text"]


def parse(text: str, provider: str, width: int, height: int) -> tuple[str, list[float] | None, str]:
    """(decision, box in pixels, reason) from the model's reply; anything unreadable is "unsure"."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return "unsure", None, "reply was not JSON"
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return "unsure", None, "reply was not valid JSON"
    decision = str(data.get("decision", "")).strip().lower()
    if decision not in ("yes", "no", "unsure"):
        decision = "unsure"
    reason = str(data.get("reason") or "")[:300]
    raw_box = data.get("box_2d" if provider == "gemini" else "bbox_2d")
    box = None
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        try:
            v = [float(x) for x in raw_box]
        except (TypeError, ValueError):
            v = None
        if v is not None:
            if provider == "gemini":  # ymin, xmin, ymax, xmax
                v = [v[1], v[0], v[3], v[2]]
            scale = 1.0 if max(v) <= 1.0 else 1000.0  # some models answer in 0-1
            x1, x2 = sorted((v[0] / scale * width, v[2] / scale * width))
            y1, y2 = sorted((v[1] / scale * height, v[3] / scale * height))
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                box = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
    if decision == "yes" and box is None:
        return "unsure", None, (reason + "; " if reason else "") + "said yes without a usable box"
    return decision, box, reason


def unrotate_box(box, k: int, height: int, width: int) -> list[float]:
    """A box found in `np.rot90(img, k)` (img: height x width) back in img's pixels. k = -1 (clockwise) or 1."""
    x1, y1, x2, y2 = box
    if k % 4 == 3:  # clockwise: rotated (x, y) is img (col y, row height - 1 - x)
        pts = [(y, height - 1 - x) for x, y in ((x1, y1), (x2, y2))]
    elif k % 4 == 1:  # counter-clockwise: rotated (x, y) is img (col width - 1 - y, row x)
        pts = [(width - 1 - y, x) for x, y in ((x1, y1), (x2, y2))]
    else:
        return list(box)
    xs, ys = sorted(p[0] for p in pts), sorted(p[1] for p in pts)
    return [round(xs[0], 1), round(ys[0], 1), round(xs[1], 1), round(ys[1], 1)]


def ask(rgb, target: str, rot90: int = 0, prompt: str | None = None) -> VlmAnswer:
    """One eligibility question about `target` in the wrist image `rgb` (H, W, 3 uint8). `rot90`: quarter turns
    (numpy's `rot90` k) that make the image upright for the model; the box comes back in `rgb`'s own pixels. A sideways
    image misleads the model (a tall item standing upright looks wide). `prompt`: another question in the same reply
    format (placeholders {target}, {grip}, {box_spec}), e.g. shop2_bt.VLM_PROMPT; default the shelf's PROMPT."""
    import numpy as np

    provider, model = config()
    shown = np.ascontiguousarray(np.rot90(rgb, rot90)) if rot90 % 4 else rgb
    height, width = shown.shape[:2]
    prompt = (prompt or PROMPT).format(target=target, grip=GRIPPER_MAX_CM, box_spec=BOX_SPEC[provider])
    timeout = float(os.environ.get("SHELF_VLM_TIMEOUT") or 180)
    t0 = time.perf_counter()
    try:
        image = encode_jpeg(shown)
        text = (_ask_ollama if provider == "ollama" else _ask_gemini)(model, prompt, image, timeout)
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, ValueError, RuntimeError,
            ImportError) as e:
        return VlmAnswer("unsure", None, f"vlm error: {type(e).__name__}: {e}"[:300], provider, model,
                         round(1000 * (time.perf_counter() - t0), 1))
    decision, box, reason = parse(text, provider, width, height)
    if box is not None and rot90 % 4:
        box = unrotate_box(box, rot90, rgb.shape[0], rgb.shape[1])
    return VlmAnswer(decision, box, reason, provider, model, round(1000 * (time.perf_counter() - t0), 1), text[:600])


def unload() -> None:
    """Free the local model's GPU memory at the end of a run (Ollama: keep_alive 0). The job queue's GPU check refuses the
    next job while a 6-8 GB VLM is still resident. Best effort: a hosted provider has nothing to free."""
    provider, model = config()
    if provider != "ollama":
        return
    try:
        _post(f"{_ollama_host()}/api/generate", {"model": model, "keep_alive": 0}, {}, 30)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        pass
