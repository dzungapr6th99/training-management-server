"""Model = dòng huấn luyện (ADR-016): run gốc + mọi run huấn luyện tiếp từ checkpoint của dòng đó.

Cha của một run (checkpoint mà run bắt đầu từ đó), theo thứ tự ưu tiên:
1. Gắn tay (`<STUDIO_DATA_ROOT>/run_parents.json`), cho run chạy ngoài web mà chỉ mục không nhận ra.
2. Tự nhận ra từ `init` của run: id một model, hoặc đường dẫn trùng thư mục một checkpoint đã biết. Job huấn luyện tiếp gửi
   từ web ghi `init` = đường dẫn checkpoint cha; run chạy tay với `--policy.path=<checkpoint>` ghi giống vậy.
Không có cha → run là gốc của một dòng; id dòng = id run gốc. Model đăng ký tay (không thuộc run nào) là một dòng riêng, id =
id model. Chống vòng: cha tạo vòng thì bỏ qua (run thành gốc).

Tên hiển thị và dòng bị ẩn (`<STUDIO_DATA_ROOT>/lineages.json`: `{"names": {id: tên}, "hidden": [id]}`): id dòng là tên
thư mục run gốc nên không đổi được (cha của run con nhận ra qua đường dẫn); tên chỉ thay chỗ hiện. Dòng bị ẩn không có
trong danh sách nhưng vẫn mở được theo id (link từ checkpoint).

Chỉ đọc chỉ mục (`train_run`, `model`) và file gắn tay; không đổi schema DB dùng chung với backend cũ.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.models.training import (
    LineageCheckpoint,
    LineageDetail,
    LineageRun,
    LineageSummary,
    StudioInvalidError,
)
from src.services.studio_db import StudioPaths, jload, rows

PARENTS_FILE = "run_parents.json"
META_FILE = "lineages.json"
_CKPT_SORT = re.compile(r"(\d+)")


def _norm(path: str | None) -> str | None:
    """Đường dẫn so được: dấu /, bỏ / cuối và đuôi /pretrained_model."""
    if not path:
        return None
    p = path.replace("\\", "/").rstrip("/")
    return p.removesuffix("/pretrained_model")


def _ckpt_key(c: str | None) -> tuple:
    nums = _CKPT_SORT.findall(c or "")
    return (int(nums[-1]) if nums else -1, c or "")


class LineageService:
    def __init__(self, paths: StudioPaths):
        self.paths = paths

    # ------------------------------------------------------------------------------------------ gắn tay
    def _parents_file(self) -> Path | None:
        root = self.paths.data_root
        return root / PARENTS_FILE if root is not None else None

    def _manual(self) -> dict[str, str]:
        f = self._parents_file()
        if f is None or not f.is_file():
            return {}
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str)} if isinstance(data, dict) else {}

    def _meta(self) -> tuple[dict[str, str], set[str]]:
        """(tên hiển thị theo id dòng, id dòng bị ẩn) từ `lineages.json`; file hỏng hay thiếu = không có gì."""
        root = self.paths.data_root
        f = root / META_FILE if root is not None else None
        if f is None or not f.is_file():
            return {}, set()
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}, set()
        if not isinstance(data, dict):
            return {}, set()
        names = data.get("names") if isinstance(data.get("names"), dict) else {}
        hidden = data.get("hidden") if isinstance(data.get("hidden"), list) else []
        return ({k: v.strip() for k, v in names.items() if isinstance(k, str) and isinstance(v, str) and v.strip()},
                {h for h in hidden if isinstance(h, str)})

    # ------------------------------------------------------------------------------------------ đọc chỉ mục
    def _load(self) -> tuple[dict[str, dict], dict[str, dict]]:
        with self.paths.session() as con:
            # run mà mọi checkpoint đều đã ẩn (xoá trên web) thì không còn là một model; run chưa có checkpoint vẫn hiện
            runs = {r["id"]: r for r in rows(
                con,
                "SELECT * FROM train_run t WHERE NOT EXISTS (SELECT 1 FROM model m WHERE m.run_id=t.id) "
                "OR EXISTS (SELECT 1 FROM model m WHERE m.run_id=t.id AND m.hidden=0)",
            )}
            models = {m["id"]: m for m in rows(con, "SELECT * FROM model WHERE hidden=0")}
        for r in runs.values():
            r["checkpoints"] = jload(r.get("checkpoints"), [])
        return runs, models

    def _candidates(self, runs: dict[str, dict], models: dict[str, dict],
                    manual: dict[str, str]) -> dict[str, tuple[str, str]]:
        """run → (model cha, "auto" | "manual") trước khi loại vòng."""
        by_path: dict[str, str] = {}
        for mid, m in models.items():
            p = _norm(m.get("path"))
            if p:
                by_path[p] = mid
        cand: dict[str, tuple[str, str]] = {}
        for rid, r in runs.items():
            if rid in manual and manual[rid] in models:
                cand[rid] = (manual[rid], "manual")
                continue
            init = (r.get("init") or "").strip()
            if init in models:
                cand[rid] = (init, "auto")
                continue
            p = _norm(init)
            if p:
                hit = by_path.get(p) or next((mid for mp, mid in by_path.items() if p.endswith("/" + mp)), None)
                if hit:
                    cand[rid] = (hit, "auto")
        return cand

    def _parents(self, runs: dict[str, dict], models: dict[str, dict]) -> dict[str, tuple[str, str]]:
        """run → (model cha, "auto" | "manual"); chỉ những run có cha hợp lệ, không tạo vòng."""
        cand = self._candidates(runs, models, self._manual())
        out: dict[str, tuple[str, str]] = {}
        for rid, (mid, src) in cand.items():
            parent_run = models[mid].get("run_id")
            if parent_run == rid or self._reaches(parent_run, rid, cand, models):
                continue  # vòng: bỏ cha
            out[rid] = (mid, src)
        return out

    @staticmethod
    def _reaches(start: str | None, target: str, cand: dict[str, tuple[str, str]], models: dict[str, dict]) -> bool:
        seen = set()
        cur = start
        while cur and cur not in seen:
            if cur == target:
                return True
            seen.add(cur)
            parent = cand.get(cur)
            cur = models[parent[0]].get("run_id") if parent else None
        return False

    # ------------------------------------------------------------------------------------------ dựng dòng
    def _build(self) -> list[LineageDetail]:
        runs, models = self._load()
        parents = self._parents(runs, models)
        children: dict[str, list[str]] = {}
        for rid, (mid, _) in parents.items():
            pr = models[mid].get("run_id")
            if pr:
                children.setdefault(pr, []).append(rid)
        by_run: dict[str, list[dict]] = {}
        for m in models.values():
            if m.get("run_id"):
                by_run.setdefault(m["run_id"], []).append(m)

        def run_entry(rid: str) -> LineageRun:
            r = runs.get(rid, {})
            ck = sorted(by_run.get(rid, []), key=lambda m: _ckpt_key(m.get("checkpoint")))
            parent = parents.get(rid)
            return LineageRun(
                run_id=rid, model_type=r.get("model_type") or (ck[0].get("model_type") if ck else None),
                dataset_id=r.get("dataset_id") or (ck[0].get("dataset_id") if ck else None), steps=r.get("steps"),
                batch_size=r.get("batch_size"), finished=None if r.get("finished") is None else bool(r["finished"]),
                wall_hours=r.get("wall_hours"), final_loss=r.get("final_loss"), init=r.get("init"),
                parent_model_id=parent[0] if parent else None, parent_source=parent[1] if parent else None,
                checkpoints=[LineageCheckpoint(model_id=m["id"], checkpoint=m.get("checkpoint"), status=m.get("status"))
                             for m in ck])

        def descend(rid: str, out: list[LineageRun], seen: set[str]) -> None:
            if rid in seen:
                return
            seen.add(rid)
            out.append(run_entry(rid))
            for c in sorted(children.get(rid, [])):
                descend(c, out, seen)

        all_runs = set(runs) | set(by_run)
        roots = sorted(r for r in all_runs if r not in parents)
        lines: list[LineageDetail] = []
        for root in roots:
            seq: list[LineageRun] = []
            descend(root, seq, set())
            lines.append(self._detail(root, seq, models))
        for m in sorted((m for m in models.values() if not m.get("run_id")), key=lambda m: m["id"]):
            seq = [LineageRun(run_id=None, model_type=m.get("model_type"), dataset_id=m.get("dataset_id"),
                              checkpoints=[LineageCheckpoint(model_id=m["id"], checkpoint=m.get("checkpoint"),
                                                             status=m.get("status"))])]
            lines.append(self._detail(m["id"], seq, models))
        return lines

    @staticmethod
    def _detail(lid: str, seq: list[LineageRun], models: dict[str, dict]) -> LineageDetail:
        ckpts = [c for r in seq for c in r.checkpoints]
        last_run = next((r for r in reversed(seq) if r.checkpoints), None)
        latest = None
        if last_run:
            finals = [c for c in last_run.checkpoints if c.status in ("final", "custom")]
            latest = (finals or last_run.checkpoints)[-1].model_id
        robot = models.get(latest, {}).get("robot_id") if latest else None
        datasets = list(dict.fromkeys(r.dataset_id for r in seq if r.dataset_id))
        return LineageDetail(
            id=lid, model_type=seq[0].model_type if seq else None, robot_id=robot,
            run_ids=[r.run_id for r in seq if r.run_id], datasets=datasets, n_checkpoints=len(ckpts),
            latest_model_id=latest, runs=seq)

    # ------------------------------------------------------------------------------------------ API
    def list(self) -> list[LineageSummary]:
        names, hidden = self._meta()
        return [LineageSummary(**d.model_dump(exclude={"runs", "name"}), name=names.get(d.id))
                for d in self._build() if d.id not in hidden]

    def get(self, lineage_id: str) -> LineageDetail | None:
        d = next((d for d in self._build() if d.id == lineage_id), None)
        return d.model_copy(update={"name": self._meta()[0].get(d.id)}) if d else None

    def of_model(self, model_id: str) -> str | None:
        """Id dòng chứa checkpoint này (breadcrumb của trang checkpoint)."""
        for d in self._build():
            if any(c.model_id == model_id for r in d.runs for c in r.checkpoints):
                return d.id
        return None

    def set_parent(self, run_id: str, model_id: str | None) -> LineageDetail | None:
        """Gắn tay checkpoint cha cho run (`None` = bỏ gắn tay, quay về tự nhận ra). Trả dòng mới chứa run."""
        runs, models = self._load()
        if run_id not in runs:
            raise LookupError(f"không có run '{run_id}'")
        manual = self._manual()
        if model_id is None:
            manual.pop(run_id, None)
        else:
            if model_id not in models:
                raise StudioInvalidError(f"không có checkpoint '{model_id}'")
            parent_run = models[model_id].get("run_id")
            if parent_run == run_id:
                raise StudioInvalidError("checkpoint cha không được thuộc chính run này")
            trial = {**manual, run_id: model_id}
            cand = self._candidates(runs, models, trial)  # cả cha tự nhận ra lẫn gắn tay
            if self._reaches(parent_run, run_id, cand, models):
                raise StudioInvalidError(f"gắn '{model_id}' làm cha tạo vòng: run đó huấn luyện tiếp từ run này")
            manual = trial
        f = self._parents_file()
        if f is None:
            raise StudioInvalidError("chưa cấu hình STUDIO_DATA_ROOT")
        tmp = f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manual, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(f)
        lid = next((d.id for d in self._build() if run_id in d.run_ids), None)
        return self.get(lid) if lid else None

