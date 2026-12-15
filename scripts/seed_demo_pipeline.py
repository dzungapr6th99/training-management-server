"""Bộ dữ liệu mock "v0" cho nhánh Neon `demo`: rải checkpoint qua các bước Static → Noise Dev → Jetson → Final → Duyệt.

Vì sao: dữ liệu thật mới dừng ở Noise Dev (chưa có Jetson, Final, quyết định nào), nên bản demo trống từ bước 3 trở đi.
Script sinh file kết quả theo đúng định dạng app đọc (lượt screening / final của `shelfpicking_local_data` v2, kết quả
`gate2-run-v1`, `freezes.jsonl`), đẩy lên bảng `result_file` qua `ResultSync` với origin `mock-v0`, và ghi quyết định
duyệt vào `review_decision`. Mọi thứ sinh ra mang dấu v0: trường `"mock": "v0"` trong file, `-v0-` trong run_id,
origin `mock-v0`, người duyệt `Người duyệt v0`.

Phân bố (theo trao đổi với Long, 12/12; sửa 13/12): ACT trượt ở bộ cảnh chuẩn (Noise Dev); SmolVLA sát ngưỡng Jetson
(một trượt p95, một Cảnh báo); TurboVLA train cách cũ dừng ở kiểm tra tĩnh (mục "Đọc câu lệnh", số thật, không mock);
TurboVLA stage2 (Noise Dev thật) có Jetson, Final mock và quyết định Từ chối. GR00T (tác vụ shop2)
chưa có đường bằng chứng trong màn Pipeline nên không mock ở đây.

Chạy (DATABASE_URL / DATABASE_URL_UNPOOLED trỏ vào nhánh demo; script từ chối nếu trùng host của .env):
  python scripts/seed_demo_pipeline.py --data-root <studio/> write     # sinh file vào data root (đã kéo từ demo)
  python scripts/seed_demo_pipeline.py --data-root <studio/> push      # đẩy file mock + đổi tác vụ + ghi quyết định
  python scripts/seed_demo_pipeline.py --data-root <studio/> clean     # gỡ toàn bộ mock v0 khỏi nhánh demo
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TASK = "shelfpicking_local_data"
VERSION = "v2"
TAG = "v0"
ORIGIN = "mock-v0"
REVIEWER = "Người duyệt v0"
SUITES = ("E01", "E02", "E04", "E07", "E08", "E09", "C1", "C2")
THRESHOLD = 0.8
INFER_MS = {"act": 14.0, "smolvla": 118.0, "turbovla": 46.0}

# Checkpoint nhập từ Hugging Face ghi tác vụ cũ franka_shelf_pick (đã gộp vào shelfpicking_local_data): đổi trên demo.
REMAP = ["hf_act_franka_shelf_pick_v1_30k/030000", "hf_act_franka_shelf_grip_v1_30k/030000",
         "hf_turbovla_franka_shelf_pick_v1_20k/020000", "hf_turbovla_franka_shelf_grip_v1_20k/020000"]


def dev(*ks: int) -> dict[str, int]:
    return dict(zip(SUITES, ks, strict=True))


# dev: số trial đạt / 20 mỗi suite; final: số đạt / 5; fail: kiểu lỗi chiếm đa số khi trượt.
# jetson: (n, k đạt, p95 cả vòng ms, H = chunk_size, bước chạy mỗi lần, Hz). Ngưỡng theo ADR-026: 80% × (H − bước chạy) / Hz.
# H lấy từ config.json của checkpoint trên HF (SmolVLA 50, TurboVLA 16); p95 SmolVLA theo số thật 574–645 ms trên GPU máy chủ.
PLAN: dict[str, dict] = {
    "hf_act_franka_shelf_pick_v1_30k/030000": dict(family="act", day=8, dev=dev(7, 5, 3, 2, 6, 4, 2, 3), fail="handoff"),
    "hf_act_franka_shelf_grip_v1_30k/030000": dict(family="act", day=8, dev=dev(11, 8, 6, 5, 9, 7, 4, 5), fail="handoff"),
    "hf_run-001_412/020000": dict(family="smolvla", day=9, dev=dev(17, 15, 16, 12, 18, 14, 16, 13), fail="dropped"),
    # Qua Noise Dev và Jetson nhưng kẹt ở Final: cảnh lạ của bộ khóa (E04 che, C1 / C2 xếp sát) tụt rõ.
    "hf_franka-shelf-smolvla-pool-pair/040000": dict(family="smolvla", day=9, dev=dev(20, 19, 20, 18, 20, 19, 20, 20),
                                                     jetson=(30, 27, 612.0, 50, 30, 30)),  # còn 20 bước dự phòng: ngưỡng 533 ms → trượt
    "hf_franka-shelf-smolvla-pair-overfit20k/014000": dict(family="smolvla", day=10, dev=dev(20, 20, 20, 19, 20, 20, 20, 19),
                                                           jetson=(30, 26, 598.0, 50, 10, 30)),  # ngưỡng 1067 ms; 26/30 → Cảnh báo
    # TurboVLA train cách cũ (pick_v1, grip_v1, pool-plus80k) không có số mock: kiểm tra tĩnh "Đọc câu lệnh" báo Không
    # đạt (câu lệnh cắt thành cụm, cổng nối ≈ 0), nên chúng dừng ở bước 1 như thật. plus80k là bản 3/10 cảnh chuẩn (07/12).
    # Noise Dev thật (Cảnh báo, chạy 11/12) dùng lại, không mock thêm lượt dev.
    # stage2 (grounded): Noise Dev, Jetson (13/12 21:15) và Final Test (job 94, 13/12 22:57) đều là số thật chép từ
    # production; không mock gì, chưa có quyết định duyệt (để người duyệt quyết lúc demo).
}

DROP = ("telemetry", "final_poses", "handover", "notes", "fc_detail", "target_final_pos")


def label(model_id: str) -> str:
    return model_id.replace("/", "_")


def bench(root: Path, split: str) -> Path:
    return root / "benchmarks" / TASK / VERSION / split


def sim_key(root: Path) -> str:
    from src.services import shelf_local as sl

    m = json.loads((bench(root, "dev") / "manifest.json").read_text(encoding="utf-8"))
    return f"{m['map']}+{m['fc_version']}+{sl.SIM_REVISION}+{sl.TRIAL_RULE_VERSION}"


def scenes(root: Path, split: str, suite: str, n: int) -> list[dict]:
    rows = [json.loads(x) for x in (bench(root, split) / "scenes" / f"{suite}.jsonl").read_text().splitlines() if x]
    return [r for r in rows if r.get("feasible")][:n]


def templates(root: Path) -> tuple[dict, dict]:
    """Một trial đạt và một trial trượt thật (stage2, fc-v2), bỏ trường nặng; mọi trial mock dựng từ hai khuôn này."""
    runs = root / "results" / TASK / VERSION / "dev" / label("franka_shelf_turbovla_2026_12_10_stage2/020000") / "runs"
    f = next(p for p in sorted(runs.glob("*.jsonl")) if "-v0-" not in p.name)
    rows = [json.loads(x) for x in f.read_text().splitlines() if x]
    ok = next(r for r in rows if r.get("success"))
    bad = next(r for r in rows if not r.get("success"))
    return ({k: v for k, v in ok.items() if k not in DROP}, {k: v for k, v in bad.items() if k not in DROP})


def trial(tpl: dict, scene: dict, i: int, run_id: str, family: str, success: bool, fail: str, rng: random.Random) -> dict:
    t = copy.deepcopy(tpl)
    t.update(episode=i, seed=scene["seed"], scenario=scene["id"], suite=scene["suite"], split=scene["split"],
             target=scene["target"], task=scene["task"], scope=scene.get("scope"), run_id=run_id, mock=TAG)
    ms = INFER_MS[family] * rng.uniform(0.85, 1.15)
    t.update(infer_ms_mean=round(ms, 1), infer_ms_p95=round(ms * 1.25, 1), elapsed_s=round(rng.uniform(15, 24), 2))
    fc = {f"FC0{j}": False for j in range(1, 9)}
    if success:
        t.update(success=True, first_attempt_success=True, stage="placed", target_in_tote=True, handoff=False,
                 dragged=[], wrong_item=[], dropped=[], time_to_place_s=round(rng.uniform(15.5, 22.5), 2),
                 max_neighbor_shift_cm=round(rng.uniform(0, 1.2), 1))
        t.pop("reason", None)
    else:
        neighbour = next((it for it in (scene.get("items") or {}) if it != scene["target"]), "item")
        t.update(success=False, first_attempt_success=False, time_to_place_s=None)
        if fail == "dragged":
            t.update(stage="placed", target_in_tote=True, handoff=False, dragged=[neighbour], wrong_item=[], dropped=[],
                     max_neighbor_shift_cm=round(rng.uniform(3.5, 7.0), 1), reason="neighbour dragged out of the bin")
            fc["FC06"] = True
        elif fail == "dropped":
            t.update(stage="handoff", target_in_tote=False, handoff=True, dragged=[], wrong_item=[],
                     dropped=[scene["target"]], reason="lost the item on the way out")
            fc["FC07"] = True
        else:
            t.update(stage="handoff", target_in_tote=False, handoff=True, dragged=[], wrong_item=[], dropped=[],
                     reason=rng.choice(["skill timed out", "grasp missed"]))
            fc["FC02" if t["reason"] == "grasp missed" else "FC03"] = True
    t["fc"] = fc
    return t


def write_run(root: Path, model_id: str, p: dict, split: str, kind: str, counts: dict[str, int], started: str,
              extra: dict | None, tpl: tuple[dict, dict], rng: random.Random) -> None:
    per = 20 if split == "dev" else 5
    run_id = f"{started.replace('-', '').replace(':', '').replace('T', '-')}-{TAG}-{kind}"
    trials = []
    for suite in SUITES:
        sc = scenes(root, split, suite, per)
        wins = set(rng.sample(range(len(sc)), counts[suite]))
        trials += [trial(tpl[0] if i in wins else tpl[1], s, len(trials), run_id, p["family"], i in wins,
                         p.get("fail", "handoff"), rng) for i, s in enumerate(sc)]
    planned = {s: per for s in SUITES}
    run = {"run_id": run_id, "kind": kind, "task": TASK, "label": label(model_id), "model_id": model_id,
           "version": VERSION, "split": split, "sim_version": sim_key(root), "threshold": THRESHOLD, "suites": planned,
           "job_id": None, "status": "done", "started": started, "finished": started[:11] + "23:00:00",
           "requested": planned, "short": {}, "train_gap": None, "out_suites": {}, "requested_out": {}, "short_out": {},
           "seed_overlap": 0, "rounds": False, "end_at_handover": False, "mock": TAG,
           "source": "mock v0 (scripts/seed_demo_pipeline.py)", **(extra or {})}
    d = root / "results" / TASK / VERSION / split / label(model_id) / "runs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{run_id}.json").write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / f"{run_id}.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in trials), encoding="utf-8")


def write_final(root: Path, model_id: str, p: dict, tpl: tuple[dict, dict], rng: random.Random) -> None:
    from src.services import shelf_local as sl

    test = bench(root, "test")
    h = hashlib.sha256()
    for f in [test / "manifest.json", *sorted((test / "scenes").glob("*.jsonl"))]:
        h.update(f.read_bytes())
    frozen = f"2026-12-{p['day'] + 1:02d}T10:00:00"
    freeze = {"model_id": model_id, "version": VERSION, "threshold": THRESHOLD, "manifest_sha256": h.hexdigest(),
              "sim_version": sim_key(root), "reason": "Đủ Noise Dev và Jetson, chạy kiểm tra cuối trên bộ giữ riêng.",
              "open_dev_suites": [], "user": REVIEWER, "frozen_at": frozen, "trial_rule": sl.TRIAL_RULE_VERSION,
              "train_ranges": None, "train_gap": None, "mock": TAG}
    write_run(root, model_id, p, "test", "final", p["final"], f"2026-12-{p['day'] + 1:02d}T10:05:00",
              {"freeze": freeze}, tpl, rng)
    path = root / "results" / TASK / VERSION / "test" / "freezes.jsonl"
    keep = [x for x in (path.read_text().splitlines() if path.is_file() else [])
            if x and not (json.loads(x).get("mock") == TAG and json.loads(x).get("model_id") == model_id)]
    path.write_text("".join(x + "\n" for x in [*keep, json.dumps(freeze, ensure_ascii=False)]), encoding="utf-8")


def write_jetson(root: Path, model_id: str, p: dict, rng: random.Random) -> None:
    n, k, p95, horizon, steps, hz = p["jetson"]
    name = f"{label(model_id)}__agx-orin__{TAG}"
    d = root / "results" / "gate2"
    d.mkdir(parents=True, exist_ok=True)
    wins = set(rng.sample(range(n), k))
    eps = [{"seed": 3030000 + i, "success": i in wins, "version": TAG, "control_hz": 25.0} for i in range(n)]
    (d / f"{name}.episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps), encoding="utf-8")
    meta = {"schema": "gate2-run-v1", "episodes": f"{name}.episodes.jsonl", "model_id": model_id,
            "bundle_version": TAG, "device": "Jetson AGX Orin", "ros_distro": "jazzy", "sim_host": None, "operator": None,
            "ran_at": f"2026-12-{p['day']:02d}T20:00:00", "infer_ms": {"median": round(p95 * 0.78, 1), "p95": p95},
            "control_hz": hz, "chunk_size": horizon, "exec_steps": steps,
            "notes": "TensorRT FP16, đo cả vòng (nhận quan sát → chunk sẵn sàng)", "mock": TAG}
    (d / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def cmd_jetson(root: Path) -> None:
    """Chỉ sinh lại kết quả Jetson (vd. khi đổi luật ngưỡng): không cần bộ kịch bản hay trial mẫu."""
    for mid, p in PLAN.items():
        if p.get("jetson"):
            write_jetson(root, mid, p, random.Random(f"{TAG}:{mid}:jetson"))
            print("đã sinh Jetson", mid)


def cmd_write(root: Path) -> None:
    tpl = templates(root)
    for mid, p in PLAN.items():
        rng = random.Random(f"{TAG}:{mid}")
        if p.get("dev"):
            write_run(root, mid, p, "dev", "screening", p["dev"], f"2026-12-{p['day']:02d}T09:00:00", None, tpl, rng)
        if p.get("jetson"):
            write_jetson(root, mid, p, rng)
        if p.get("final"):
            write_final(root, mid, p, tpl, rng)
        print("đã sinh", mid)


def _guard() -> tuple[str, str]:
    """URL đích phải khác host production để không ghi nhầm dữ liệu thật. Production lấy từ `.env.production` (bản sao
    lưu khi `.env` đã trỏ sang demo), không có thì từ `.env`."""
    url, unpooled = os.environ.get("DATABASE_URL"), os.environ.get("DATABASE_URL_UNPOOLED")
    if not url or not unpooled:
        sys.exit("Cần DATABASE_URL và DATABASE_URL_UNPOOLED của nhánh demo trong môi trường")
    src = ROOT / ".env.production" if (ROOT / ".env.production").is_file() else ROOT / ".env"
    prod = next((ln.split("=", 1)[1].strip().strip("'\"") for ln in src.read_text().splitlines()
                 if ln.startswith("DATABASE_URL=")), "")
    host = lambda u: (urlparse(u).hostname or "").replace("-pooler", "")  # noqa: E731
    if prod and host(prod) == host(url):
        sys.exit("DATABASE_URL đang trỏ vào cùng nhánh với .env (production): từ chối ghi mock")
    return url, unpooled


def _sql(unpooled: str, stmts: list[tuple[str, tuple]]) -> None:
    import psycopg

    with psycopg.connect(unpooled) as con:
        for q, args in stmts:
            con.execute(q, args)


def cmd_push(root: Path) -> None:
    from src.services.result_sync import ResultSync

    url, unpooled = _guard()
    rs = ResultSync(root, database_url=url, database_url_unpooled=unpooled, origin=ORIGIN)
    rep = rs.sync(push=True, pull=False)
    print("đẩy file:", json.dumps(rep.as_dict(), ensure_ascii=False)[:400])
    stmts: list[tuple[str, tuple]] = [("UPDATE hf_import SET task_id=%s WHERE kind='checkpoint' AND local_id=%s", (TASK, m))
                                      for m in REMAP]
    stmts.append(("DELETE FROM review_decision WHERE reviewer=%s", (REVIEWER,)))
    for mid, p in PLAN.items():
        if p.get("decision"):
            d, reason = p["decision"]
            stmts.append(("INSERT INTO review_decision (model_id, decision, reason, reviewer, at, gate1_passed) "
                          "VALUES (%s, %s, %s, %s, %s, %s)", (mid, d, reason, REVIEWER, f"2026-12-{p['day'] + 2:02d}T09:30:00",
                                                               1)))
    _sql(unpooled, stmts)
    print("đã đổi tác vụ", len(REMAP), "checkpoint và ghi", sum(1 for p in PLAN.values() if p.get("decision")),
          "quyết định")


def cmd_clean(root: Path) -> None:
    _, unpooled = _guard()
    _sql(unpooled, [("DELETE FROM result_file WHERE origin=%s", (ORIGIN,)),
                    ("DELETE FROM review_decision WHERE reviewer=%s", (REVIEWER,)),
                    *[("UPDATE hf_import SET task_id='franka_shelf_pick' WHERE kind='checkpoint' AND local_id=%s", (m,))
                      for m in REMAP]])
    removed = 0
    for f in (root / "results").rglob(f"*{TAG}*"):
        if f.is_file():
            f.unlink()
            removed += 1
    print("đã gỡ mock v0 khỏi nhánh demo và", removed, "file trong data root (freezes.jsonl: xoá dòng mock bằng tay nếu có)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["write", "jetson", "push", "clean"])
    ap.add_argument("--data-root", required=True, type=Path, help="thư mục dữ liệu studio (có benchmarks/, results/)")
    a = ap.parse_args()
    {"write": cmd_write, "jetson": cmd_jetson, "push": cmd_push, "clean": cmd_clean}[a.action](a.data_root)


if __name__ == "__main__":
    main()
