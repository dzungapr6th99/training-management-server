"""Record every failed eval case from its start until 5 s after the failure. No Isaac import: any eval script can use it.

    cap = EvalRecorder(out_dir, control_hz)
    cap.start("case-id")
    each control step:   cap.step(lambda: rgb_image)          # uint8 HxWx3, only called for the frames that are kept
    on the failure:      cap.fail()                           # then keep stepping until cap.remaining() is 0
    at the end:          cap.finish(row, failed=True)         # adds fail_t_s to the row; a passed case keeps no frames

Frames are JPEGs in <out_dir>/<case>/ with info.json. `eval_package.py pack` turns them into the H.264 videos of the
package (the simulator's python has no encoder). Video time = simulated time, so second 0 is the start of the case.
"""

import json
import math
import re
import shutil
from pathlib import Path

POST_FAIL_S = 5.0  # src/services/eval_package.py POST_FAIL_S (checked by tests/test_scripts/test_eval_capture.py)


# criterion -> the failure classes that break it (src/services/eval_package.py CRITERIA, same test)
CRITERIA = {"item": ("FC01",), "grasp": ("FC02",), "hold": ("FC05",), "neighbors": ("FC06",), "collision": ("FC04",),
            "place": ("FC07",), "finish": ("FC03", "FC08")}
SHOP2_CRITERIA = tuple(c for c in CRITERIA if c != "collision")  # shop2_sim.py has no counter-collision check


def parse_criteria(main, secondary=""):
    """{"main": [...], "secondary": [...]} from two comma lists. A failed main criterion fails the case and ends it; a
    failed secondary one is noted and the case goes on; a criterion in neither list is not scored."""
    out = {"main": [c for c in SHOP2_CRITERIA if c in main.split(",")],
           "secondary": [c for c in SHOP2_CRITERIA if c in secondary.split(",")]}
    unknown = {c for c in f"{main},{secondary}".split(",") if c} - set(SHOP2_CRITERIA)
    if unknown or not out["main"] or set(out["main"]) & set(out["secondary"]):
        raise ValueError(f"criteria from {', '.join(SHOP2_CRITERIA)}: at least one main, none both main and secondary")
    return out


DEFAULT_CRITERIA = parse_criteria(",".join(SHOP2_CRITERIA))


def role_of(criteria, fc):
    """"main", "secondary" or None (not scored) for a failure class."""
    return next((role for role in ("main", "secondary") for c in criteria[role] if fc in CRITERIA[c]), None)


def safe_name(case):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(case)).strip("-.") or "case"


class EvalRecorder:
    def __init__(self, out_dir, hz, every=2, post_s=POST_FAIL_S):
        self.out, self.hz, self.every = Path(out_dir), float(hz), int(every)
        self.post = math.ceil(post_s * self.hz) + self.every  # one more frame: never a frame short of 5 s
        self.out.mkdir(parents=True, exist_ok=True)
        self.dir = None

    def start(self, case):
        self.dir = self.out / safe_name(case)
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.dir.mkdir()
        self.case, self.k, self.frames, self.fail_k, self.last_k = str(case), 0, 0, None, None

    def step(self, image):
        """One control step has passed."""
        if self.dir is None:
            return
        if self.k % self.every == 0:
            from PIL import Image

            Image.fromarray(image()).save(self.dir / f"{self.frames:06d}.jpg", quality=85)
            self.frames += 1
        self.k += 1

    def fail(self, at=None):
        """The case failed now, or at step `at`. The first call counts."""
        if self.dir is not None and self.fail_k is None:
            self.fail_k = self.k if at is None else int(at)
            self.mark(self.fail_k)

    def mark(self, at=None):
        """A secondary criterion failed: the case goes on, its recording must also reach 5 s after this step."""
        if self.dir is not None:
            self.last_k = max(self.last_k or 0, self.k if at is None else int(at))

    def remaining(self):
        """Steps still to record after the last failure (0 without a failure)."""
        if self.dir is None or self.last_k is None:
            return 0
        return max(0, self.last_k + self.post - self.k)

    def finish(self, row, failed):
        """Keep the recording of a failed case, or of a passed one with secondary failures (row["secondary"])."""
        if self.dir is None:
            return
        folder, self.dir = self.dir, None
        if not failed and not row.get("secondary"):
            shutil.rmtree(folder)
            return
        if failed:
            row["fail_t_s"] = round((self.k if self.fail_k is None else self.fail_k) / self.hz, 2)
        (folder / "info.json").write_text(json.dumps(
            {"case": self.case, "hz": self.hz, "every": self.every, "frames": self.frames,
             "fail_t_s": row.get("fail_t_s")}), encoding="utf-8")


def captured(out_dir, case):
    """The case has its recording (frames, or the video packed from them)."""
    name = safe_name(case)
    return (Path(out_dir) / name / "info.json").is_file() or (Path(out_dir) / f"{name}.mp4").is_file()


def needs_video(row):
    return bool(row.get("valid") and (not row.get("success") or row.get("secondary")))


def resume_rows(path, key, capture_dir=None, criteria=DEFAULT_CRITERIA):
    """(cases done, cases to record again) of a results JSONL. With `capture_dir`, a row with a failure but no recording
    is run again to record it; `keep_rerun` decides whether the new row replaces the old one. A file scored with other
    criteria is refused: its success counts something else."""
    rows = {}
    if Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                rows[key(row)] = row
            except (ValueError, KeyError, TypeError):
                continue
    if any(r.get("criteria", DEFAULT_CRITERIA) != criteria for r in rows.values()):
        raise SystemExit(f"{path}: these results were scored with other criteria; use another results file / run name")
    redo = {k: r for k, r in rows.items() if capture_dir and needs_video(r)
            and not (captured(capture_dir, row_case(r)) and (r["success"] or r.get("fail_t_s") is not None))}
    return set(rows) - set(redo), redo


def row_case(row):
    """Id of a row in the package: the case, or the seed for runs without a case file."""
    if not row.get("case"):
        return f"seed-{row['seed']}"
    return f"{row['case']}-{row['kind']}" if str(row.get("kind", "")).startswith("chain_") else str(row["case"])


def keep_rerun(row, old):
    """A failure that is run again only to record it must not change the score: only failed cases are run again, so
    counting a lucky second try as a pass would push the success rate up."""
    return old is None or (needs_video(row) and row["success"] == old["success"])


def end_state_failure(*, wrong, on_front, tilted, moved, lifted_m, item_moved_m, item_dz_m):
    """(class, step, cause) of a run that is only scored at its end (shop2_sim.evaluate_policy), None when it passed."""
    if wrong:
        return "FC01", "unknown", "another item is on the front counter at the end"
    if not on_front:
        if lifted_m < 0.02:
            if item_moved_m > 0.01:
                return "FC02", "grasp", f"moved the item {100 * item_moved_m:.1f} cm but lifted it only {100 * lifted_m:.1f} cm"
            return "FC03", "reach", "never moved the item"
        if item_dz_m > 0.02:
            return "FC08", "carry", f"time up with the item still {100 * item_dz_m:.0f} cm up"
        return "FC05", "carry", f"lifted {100 * lifted_m:.0f} cm, then dropped off the front counter zone"
    if tilted:
        return "FC07", "release", "not upright on the front counter"
    if moved:
        return "FC06", "unknown", "another item was pushed out of place"
    return None
