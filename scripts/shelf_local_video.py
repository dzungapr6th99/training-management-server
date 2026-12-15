"""Trial videos of task `shelfpicking_local_data`, sampled: what the sim writes per trial and which videos it keeps.

Every trial of a policy / expert / baseline run is filmed from the start pose through the BT's move to the bin, the
skill (model, expert or baseline) and the BT's carry to the tote: both cameras side by side at 10 fps, with a text band
(the instruction, suite / scene / controller, the current phase: BT or MODEL, time and gripper). Frames go straight to
an ffmpeg pipe (nothing is held in memory but six thumbnails), so the cost is a few MB of RAM and the extra rendering.

Not every video is kept (MediaQuota): per merge key (task, label, version, split, sim version; the backend counts the
videos earlier runs kept and passes them in), up to PER_CLASS videos per (suite, failure class) and PER_SUCCESS per
(suite, success); always the trials that harmed something (a neighbour dragged, the wrong item taken, an item dropped,
the BT's park disturbing the scene). Every trial keeps a contact sheet of six frames (~50-100 KB) for the overview.
The index (`index.jsonl` in the run's media folder) says which file belongs to which trial and why it was kept.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

VIDEO_FPS = 10
PER_CLASS = 2
PER_SUCCESS = 1
FC_ORDER = ("FC01", "FC02", "FC03", "FC04", "FC05", "FC06", "FC07", "FC08")
CAM_W, CAM_H = 320, 240  # each camera, as the policy sees it
BAND_H = 54
THUMBS = 6
PHASE_COLOURS = {"BT": (90, 170, 255), "MODEL": (120, 230, 120), "EXPERT": (240, 200, 90)}


def ascii_text(text: str) -> str:
    """The default bitmap font has no Vietnamese glyphs: keep printable ASCII only."""
    return "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(text))


def primary_class(rec: dict) -> str:
    """'success', the first failure class the trial has (FC order), or 'other'."""
    if rec.get("success") or rec.get("first_attempt_success"):
        return "success"
    fc = rec.get("fc") or {}
    return next((k for k in FC_ORDER if fc.get(k)), "other")


def harm(rec: dict) -> str | None:
    """Why a trial is always kept: it disturbed something."""
    if rec.get("dragged"):
        return "dragged"
    if rec.get("wrong_item"):
        return "wrong item"
    if rec.get("dropped"):
        return "dropped"
    if (rec.get("park_shift_cm") or 0.0) >= 1.0:
        return "park disturbed"
    return None


class MediaQuota:
    """Which videos to keep. `counts` = videos already kept under this merge key, "<suite>|<class>" -> n."""

    def __init__(self, counts: dict[str, int] | None = None, per_class: int = PER_CLASS, per_success: int = PER_SUCCESS):
        self.counts = dict(counts or {})
        self.per_class, self.per_success = per_class, per_success

    @classmethod
    def load(cls, quota_file: str | Path | None, media_dir: Path) -> MediaQuota:
        """Counts from earlier runs (the backend's file) plus the videos this run kept already (an earlier sim launch of
        the same job writes the same index)."""
        counts: dict[str, int] = {}
        if quota_file and Path(quota_file).is_file():
            counts.update(json.loads(Path(quota_file).read_text(encoding="utf-8")).get("counts", {}))
        index = media_dir / "index.jsonl"
        for line in (index.read_text(encoding="utf-8").splitlines() if index.is_file() else []):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("video"):
                key = f"{row.get('suite')}|{row.get('class')}"
                counts[key] = counts.get(key, 0) + 1
        return cls(counts)

    def decide(self, suite: str, rec: dict) -> tuple[bool, str]:
        cls_ = primary_class(rec)
        why = harm(rec)
        if why:
            return True, why
        key = f"{suite}|{cls_}"
        cap = self.per_success if cls_ == "success" else self.per_class
        if self.counts.get(key, 0) < cap:
            return True, f"sample {cls_}"
        return False, f"{cls_}: {cap} kept already"

    def kept(self, suite: str, rec: dict) -> None:
        key = f"{suite}|{primary_class(rec)}"
        self.counts[key] = self.counts.get(key, 0) + 1


def compose(images: list[np.ndarray], lines: list[str], phase: str) -> np.ndarray:
    """One video frame: the two cameras at the policy's size side by side, a text band under them."""
    from PIL import Image, ImageDraw

    cams = [np.asarray(Image.fromarray(np.asarray(im, np.uint8)).resize((CAM_W, CAM_H))) for im in images[:2]]
    while len(cams) < 2:
        cams.append(np.zeros((CAM_H, CAM_W, 3), np.uint8))
    band = Image.new("RGB", (2 * CAM_W, BAND_H), (18, 18, 22))
    draw = ImageDraw.Draw(band)
    tag = phase.split(":")[0].split()[0].upper() if phase else ""
    draw.rectangle([0, 0, 2 * CAM_W, 3], fill=PHASE_COLOURS.get(tag, (160, 160, 160)))
    for i, text in enumerate(lines[:3]):
        draw.text((6, 6 + 16 * i), ascii_text(text)[:100], fill=(235, 235, 235) if i else PHASE_COLOURS.get(tag, (235, 235, 235)))
    return np.concatenate([np.concatenate(cams, 1), np.asarray(band)], 0)


H264_ENCODERS = ("libx264", "libopenh264", "h264_mf")  # browsers play H.264 in mp4; LGPL ffmpeg builds lack libx264
_ENCODER: dict[str, str | None] = {}


def h264_encoder(exe: str) -> str | None:
    """The first H.264 encoder this ffmpeg has (asked once per process)."""
    if exe not in _ENCODER:
        try:
            out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        names = {line.split()[1] for line in out.splitlines() if len(line.split()) > 1 and line.strip()[:1] == "V"}
        _ENCODER[exe] = next((e for e in H264_ENCODERS if e in names), None)
    return _ENCODER[exe]


def encoder_args(enc: str) -> list[str]:
    if enc == "libx264":
        return ["-c:v", enc, "-threads", "1", "-crf", "28", "-preset", "veryfast"]
    return ["-c:v", enc, "-b:v", "600k"]


class TrialVideo:
    """Frames of one trial to `<stem>.mp4` through ffmpeg (if ffmpeg is there), six thumbnails to `<stem>.jpg`."""

    def __init__(self, stem: Path, header: list[str]):
        self.stem, self.header = Path(stem), [ascii_text(h) for h in header]
        self.stem.parent.mkdir(parents=True, exist_ok=True)
        self.thumbs: list[tuple[float, np.ndarray]] = []
        self.n = 0
        self.proc = None
        exe = shutil.which("ffmpeg")
        enc = h264_encoder(exe) if exe else None
        if exe and enc:
            w, h = 2 * CAM_W, CAM_H + BAND_H
            self.proc = subprocess.Popen(
                [exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                 "-r", str(VIDEO_FPS), "-i", "pipe:0", "-an", *encoder_args(enc), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.stem) + ".mp4"],
                stdin=subprocess.PIPE)

    def add(self, images: list[np.ndarray], phase: str, t_s: float, gripper: float | None) -> None:
        status = f"[{phase or '-'}]  t {t_s:5.1f} s" + (f"  gripper {gripper * 100:.1f} cm" if gripper is not None else "")
        frame = compose(images, [status, *self.header], phase)
        if self.proc is not None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError):
                self.proc = None
        if self.n % VIDEO_FPS == 0:  # one thumbnail candidate per second, small
            self.thumbs.append((t_s, frame[::2, ::2].copy()))
        self.n += 1

    def close(self, keep: bool) -> dict:
        """Finish the files: the mp4 only if `keep`, the contact sheet always. Returns the file names written."""
        if self.proc is not None:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        video = Path(str(self.stem) + ".mp4")
        if not keep or self.proc is None:
            video.unlink(missing_ok=True)
        out = {"video": video.name if video.is_file() else None, "thumb": None, "frames": self.n}
        if self.thumbs:
            from PIL import Image

            pick = [self.thumbs[round(i * (len(self.thumbs) - 1) / max(1, THUMBS - 1))] for i in range(min(THUMBS, len(self.thumbs)))]
            tiles = [t for _, t in pick]
            while len(tiles) < THUMBS:
                tiles.append(np.zeros_like(tiles[0]))
            sheet = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:6], 1)], 0)
            thumb = Path(str(self.stem) + ".jpg")
            Image.fromarray(sheet).save(thumb, quality=70)
            out["thumb"] = thumb.name
        return out
