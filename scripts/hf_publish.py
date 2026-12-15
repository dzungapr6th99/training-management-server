"""Đẩy robot, kịch bản, dataset của lab lên Hugging Face theo mẫu chuẩn (spec 011, mục "Mẫu kho Hugging Face").

Mặc định chỉ in kế hoạch (không ghi gì). `--push` mới tạo kho / commit. Token: HF_TOKEN của app (.env), không có thì
phiên đăng nhập `hf auth login` của máy chạy script.

    .venv/bin/python scripts/hf_publish.py                 # kế hoạch cho mọi đối tượng
    .venv/bin/python scripts/hf_publish.py --push          # đẩy thật
    .venv/bin/python scripts/hf_publish.py --only robot    # chỉ một loại

Mẫu chuẩn (mỗi đối tượng một kho, kiểu kho dataset, trong tổ chức của lab). Robot và kịch bản tạo private; dataset
đẩy lên Hugging Face thì public (luật từ 12/12/2026), script này chỉ bổ sung vào kho dataset đã có, không tạo kho:

- robot:    `robot-<embodiment id>-v<version>`. Gốc kho: embodiment.yaml (id, version, urdf, joint_groups, cameras,
            control_hz; usd nếu có), file URDF, mesh, USD, README.md.
- kịch bản: `scenario-<task_id>-<version>-<split>`. Gốc kho: manifest.json (task_id, embodiment, version, split, suites,
            seed_base…), scenes/<suite>.jsonl, README.md.
- dataset:  tên kho = id dataset trong app. Gốc kho: LeRobot v3 (meta/info.json, meta/stats.json, data/, videos/),
            meta/studio.json (task_id, split, seed_first, seed_last, embodiment), meta/scope.json nếu có, README.md.

Không bịa dữ liệu: đối tượng thiếu trường không suy ra được (robot chưa có embodiment.yaml, dataset không ghi split)
thì bỏ qua và in lý do.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
sys.path.insert(0, str(ROOT))

ORG = "aia-k5-t005-grasp-transfer"
ROBOT_SOURCE = f"{ORG}/robot-assets"
SCENARIO_SOURCE = f"{ORG}/shelfpicking-local-v2"
ROBOT_FIELDS = ("id", "version", "urdf", "joint_groups", "cameras", "control_hz")
TASK_ROBOT = {"shelfpicking_local_data": "franka_fr3", "franka_shelf_pick": "franka_fr3"}
DATASETS = ["franka_shelf_turbo_vla_validation_starter", "franka_shelf_turbo_vla_training_starter",
            "franka_shelf_set_1000_2026_12_03_0033", "shelf-local-pool2000", "shelfpicking-local-pool-pair",
            "dual_orca_shop_v2"]
IMPORT_HINT = {"robot": "Robot", "scenario": "Kịch bản", "dataset": "Bộ dữ liệu"}


def readme(kind: str, title: str, rows: list[tuple[str, str]], files: list[str], notes: list[str]) -> str:
    table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    file_list = "\n".join(f"- `{f}`" for f in files)
    note_list = "\n".join(f"- {n}" for n in notes) if notes else "- Không có."
    return f"""---
tags:
- grasptransfer
- grasptransfer-{kind}
---

# {title}

Kho {kind} của GraspTransfer theo mẫu chuẩn (spec 011). Nhập vào app: trang **{IMPORT_HINT[kind]}** →
**Nhập từ Hugging Face** → dán tên kho này. App ghim commit và kiểm tra khớp trước khi tải.

| Trường | Giá trị |
| --- | --- |
{table}

## File bắt buộc

{file_list}

## Ghi chú

{note_list}
"""


class Publisher:
    def __init__(self, push: bool):
        from huggingface_hub import HfApi

        from src.config import get_settings

        # HF_TOKEN của app nếu có, không thì phiên đăng nhập Hugging Face CLI của máy này (`hf auth login`).
        self.token = get_settings().hf_token or None
        self.api = HfApi(token=self.token)
        me = self.api.whoami()
        if ORG not in [o.get("name") for o in me.get("orgs", [])]:
            raise SystemExit(f"Tài khoản {me.get('name')} không thuộc tổ chức {ORG}")
        print(f"Tài khoản Hugging Face: {me.get('name')} (tổ chức {ORG})")
        self.push = push
        self.done: list[str] = []
        self.skipped: list[str] = []
        self.work = Path(tempfile.mkdtemp(prefix="hf-publish-"))

    # ------------------------------------------------------------------ chung
    def _exists(self, repo: str) -> bool:
        return self.api.repo_exists(repo, repo_type="dataset")

    def _download(self, repo: str, pattern: str) -> Path:
        from huggingface_hub import snapshot_download

        out = self.work / repo.replace("/", "__")
        snapshot_download(repo, repo_type="dataset", allow_patterns=pattern, local_dir=str(out), token=self.token)
        shutil.rmtree(out / ".cache", ignore_errors=True)
        return out

    def _publish_folder(self, repo: str, folder: Path, message: str) -> None:
        if not self.push:
            files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
            print(f"  [kế hoạch] tạo {repo} (private), {len(files)} file: {', '.join(files[:6])}{'…' if len(files) > 6 else ''}")
            return
        self.api.create_repo(repo, repo_type="dataset", private=True, exist_ok=False)
        info = self.api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(folder), commit_message=message)
        print(f"  ✓ {repo} @ {str(getattr(info, 'oid', ''))[:7]}")

    def _skip(self, what: str, why: str) -> None:
        self.skipped.append(f"{what}: {why}")
        print(f"  – bỏ qua {what}: {why}")

    # ------------------------------------------------------------------ robot
    def robots(self, publish: bool = True) -> dict[str, int]:
        """Mỗi thư mục robot trong robot-assets có embodiment.yaml đủ trường → một kho riêng. Trả {embodiment id: version}."""
        print(f"\nRobot (nguồn {ROBOT_SOURCE})")
        src = self._download(ROBOT_SOURCE, "*")
        versions: dict[str, int] = {}
        for d in sorted(p for p in src.iterdir() if p.is_dir()):
            emb_path = d / "embodiment.yaml"
            if not emb_path.is_file():
                self._skip(f"robot {d.name}", "chưa có embodiment.yaml (cần id, version, joint_groups, cameras, control_hz)")
                continue
            emb = yaml.safe_load(emb_path.read_text(encoding="utf-8"))
            lacking = [f for f in ROBOT_FIELDS if emb.get(f) in (None, "", [], {})]
            if lacking:
                self._skip(f"robot {d.name}", f"embodiment.yaml thiếu {', '.join(lacking)}")
                continue
            if not (d / emb["urdf"]).is_file():
                self._skip(f"robot {d.name}", f"không có file URDF {emb['urdf']}")
                continue
            versions[str(emb["id"])] = int(emb["version"])
            repo = f"{ORG}/robot-{emb['id']}-v{emb['version']}"
            usd = emb.get("usd") if emb.get("usd") and (d / emb["usd"]).is_file() else None
            joints = sum(len(v) for v in emb["joint_groups"].values() if isinstance(v, list))
            cams = list(emb["cameras"]) if isinstance(emb["cameras"], dict | list) else []
            notes = [] if usd else ["Chưa có USD: xem 3D được, chưa chạy mô phỏng Isaac (app cảnh báo khi nhập)."]
            (d / "README.md").write_text(readme(
                "robot", f"Robot {emb['id']}@{emb['version']}",
                [("embodiment", f"`{emb['id']}@{emb['version']}`"), ("Thư mục gốc trong robot-assets", f"`{d.name}`"),
                 ("Khớp", str(joints)), ("Camera", ", ".join(cams) or "—"), ("control_hz", str(emb["control_hz"])),
                 ("URDF", f"`{emb['urdf']}`"), ("USD", f"`{usd}`" if usd else "chưa có")],
                ["embodiment.yaml", emb["urdf"], *([usd] if usd else [])], notes), encoding="utf-8")
            if not publish:
                continue
            print(f"- robot {d.name} → {repo}")
            if self._exists(repo):
                self._skip(repo, "kho đã có (không ghi đè; tăng version trong embodiment.yaml để đẩy bản mới)")
                continue
            self._publish_folder(repo, d, f"Robot {emb['id']}@{emb['version']} from {ROBOT_SOURCE}/{d.name}")
            self.done.append(repo)
        return versions

    # ------------------------------------------------------------------ kịch bản
    def scenarios(self, versions: dict[str, int], robot_emb: dict[str, str]) -> None:
        print(f"\nKịch bản (nguồn {SCENARIO_SOURCE})")
        src = self._download(SCENARIO_SOURCE, "benchmarks/*")
        for m_path in sorted(src.glob("benchmarks/*/*/*/manifest.json")):
            d = m_path.parent
            m = json.loads(m_path.read_text(encoding="utf-8"))
            task = m.get("task_id") or m.get("task")
            version, split = str(m.get("version")), str(m.get("split"))
            missing = [s for s in m.get("suites", []) if not (d / "scenes" / f"{s}.jsonl").is_file()]
            if missing:
                self._skip(f"kịch bản {task} {version} {split}", f"thiếu scenes {', '.join(missing)}")
                continue
            emb = robot_emb.get(TASK_ROBOT.get(task, ""), "")
            m["task_id"] = task
            notes = []
            if emb and "embodiment" not in m:
                m["embodiment"] = emb
                notes.append(f"`embodiment` thêm khi đẩy lên: robot của tác vụ {task} ({emb}).")
            if "sim_version" not in m:
                notes.append("Chưa có `sim_version`: khi nhập, app cảnh báo chưa xác nhận được bản mô phỏng đã sinh kịch bản này.")
            m_path.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
            repo = f"{ORG}/scenario-{task}-{version}-{split}"
            span = f"{m.get('seed_base')} + 2000 × chỉ số suite"
            (d / "README.md").write_text(readme(
                "scenario", f"Kịch bản {task} {version} · {split}",
                [("Tác vụ", f"`{task}`"), ("Phiên bản", version), ("Split", split), ("embodiment", f"`{m.get('embodiment', '—')}`"),
                 ("Suite", ", ".join(m.get("suites", []))), ("Seed", span), ("map / fc_version", f"{m.get('map')} / {m.get('fc_version')}"),
                 ("Nguồn", f"`{SCENARIO_SOURCE}`")],
                ["manifest.json", *[f"scenes/{s}.jsonl" for s in m.get("suites", [])]], notes), encoding="utf-8")
            print(f"- kịch bản {task} {version} {split} → {repo}")
            if self._exists(repo):
                self._skip(repo, "kho đã có (mỗi phiên bản không ghi đè)")
                continue
            self._publish_folder(repo, d, f"Scenario {task} {version} {split} from {SCENARIO_SOURCE}")
            self.done.append(repo)

    # ------------------------------------------------------------------ dataset
    def datasets(self, versions: dict[str, int]) -> None:
        """Dataset đã đúng bố cục LeRobot ở gốc: thêm `embodiment` vào meta/studio.json và README trong một commit."""
        from huggingface_hub import CommitOperationAdd

        from src.services.hf_sync import read_repo_file, resolve_repo

        print("\nDataset (sửa tại chỗ, một commit)")
        for name in DATASETS:
            repo = f"{ORG}/{name}"
            st = resolve_repo(repo, "main", ("dataset",), token=self.token)
            if "meta/info.json" not in st.files:
                self._skip(repo, "không có meta/info.json ở gốc")
                continue
            info = json.loads(read_repo_file(st, "meta/info.json", token=self.token))
            raw = read_repo_file(st, "meta/studio.json", token=self.token)
            if raw is None:
                self._skip(repo, "không có meta/studio.json: chưa biết tác vụ và split (train / validation), cần người sinh dữ liệu ghi")
                continue
            origin = json.loads(raw)
            rtype = str(info.get("robot_type") or "")
            if rtype not in versions:
                self._skip(repo, f"robot_type '{rtype}' không trùng embodiment id nào đã chuẩn hóa")
                continue
            emb = f"{rtype}@{versions[rtype]}"
            changed = origin.get("embodiment") != emb
            origin["embodiment"] = emb
            feats = info.get("features", {})
            cams = [k.rsplit(".", 1)[-1] for k in feats if k.startswith("observation.image")]
            seeds = (f"{origin.get('seed_first')}–{origin.get('seed_last')}" if origin.get("seed_first") is not None
                     else "không ghi")
            notes = [] if "meta/scope.json" in st.files else ["Không có meta/scope.json: app không tính được phạm vi biến đổi."]
            text = readme("dataset", f"Dataset {name}",
                          [("Tác vụ", f"`{origin.get('task_id')}`"), ("Split", str(origin.get("split"))),
                           ("embodiment", f"`{emb}`"), ("Episode", str(info.get("total_episodes"))), ("fps", str(info.get("fps"))),
                           ("Camera", ", ".join(cams)), ("Seed", seeds), ("Nguồn", str(origin.get("source")))],
                          ["meta/info.json", "meta/stats.json", "meta/studio.json", "data/", "videos/"], notes)
            has_readme = "README.md" in st.files
            print(f"- dataset {repo} @ {st.sha[:7]}: studio.json {'+ embodiment' if changed else 'giữ nguyên'}"
                  f", README {'thay' if has_readme else 'thêm'}")
            if not self.push:
                self.done.append(repo)
                continue
            ops = [CommitOperationAdd("README.md", text.encode("utf-8"))]
            if changed:
                ops.append(CommitOperationAdd("meta/studio.json",
                                              json.dumps(origin, ensure_ascii=False, indent=1).encode("utf-8")))
            info_c = self.api.create_commit(repo, repo_type="dataset", operations=ops,
                                            commit_message="Standardize for GraspTransfer import (spec 011)",
                                            parent_commit=st.sha)
            print(f"  ✓ {repo} @ {str(info_c.oid)[:7]}")
            self.done.append(repo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--push", action="store_true", help="Ghi lên Hugging Face (mặc định chỉ in kế hoạch)")
    ap.add_argument("--only", choices=["robot", "scenario", "dataset"])
    args = ap.parse_args()
    p = Publisher(args.push)
    try:
        versions = p.robots(publish=args.only in (None, "robot"))  # luôn đọc để biết version của embodiment
        robot_emb = {"franka_fr3": f"franka_fr3_gripper_isaac@{versions['franka_fr3_gripper_isaac']}"} \
            if "franka_fr3_gripper_isaac" in versions else {}
        if args.only in (None, "scenario"):
            p.scenarios(versions, robot_emb)
        if args.only in (None, "dataset"):
            p.datasets(versions)
    finally:
        shutil.rmtree(p.work, ignore_errors=True)
    print(f"\n{'Đã đẩy' if args.push else 'Sẽ đẩy'}: {len(p.done)} kho. Bỏ qua: {len(p.skipped)}.")
    for s in p.skipped:
        print("  -", s)


if __name__ == "__main__":
    main()
