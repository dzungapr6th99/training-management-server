"""Kho eval: `<STUDIO_DATA_ROOT>/results/evals/<id>/`, mỗi thư mục là một gói `grasp-eval/1` (src/services/eval_package.py).

Gói vào kho bằng hai đường, cùng một bộ kiểm: tải zip lên từ web, hoặc job benchmark / FR2 trên máy này tự đóng gói khi
chạy xong. Script trong gói chỉ được lưu để xem lại, không bao giờ được chạy. Gói không đạt quy định thì từ chối cả gói.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from src.models.eval_runs import (
    EvalCase,
    EvalCriterionRule,
    EvalCriterionStat,
    EvalFailureCell,
    EvalGroup,
    EvalRule,
    EvalRules,
    EvalRunDetail,
    EvalRunSummary,
    EvalSecondaryFailure,
    EvalUploadResult,
)
from src.models.training import StudioConflictError, StudioInvalidError
from src.services import eval_package as pkg
from src.services.studio_indexer import wilson

ORIGIN = "origin.json"  # app ghi: nguồn, lúc nhận, cảnh báo của bộ kiểm
MAX_FILES = 5000
MAX_TEXT = 64 << 20  # eval.json, results.jsonl, script đọc vào bộ nhớ


def valid_id(eval_id: str) -> bool:
    return (3 <= len(eval_id) <= 160 and eval_id.isascii() and eval_id[0].isalnum() and eval_id[-1] != "."
            and all(c.isalnum() or c in "_-." for c in eval_id) and ".." not in eval_id)


def _rate(rows: list[dict]) -> dict:
    """Số đếm trên các ca hợp lệ: đạt, tỉ lệ, Wilson 95 %, lớp lỗi gặp nhiều nhất."""
    valid = [r for r in rows if r["valid"]]
    wins = sum(r["success"] for r in valid)
    fcs = Counter(r["fc"] for r in valid if pkg.failed(r))
    top = min(fcs, key=lambda c: (-fcs[c], c)) if fcs else None
    return {"valid": len(valid), "success": wins, "rate": wins / len(valid) if valid else None,
            "wilson95": list(wilson(wins, len(valid))) if valid else None,
            "top_failure": f"{top} {pkg.FAILURE_CLASSES[top]}" if top else None}


class EvalRunsService:
    def __init__(self, paths, *, max_bytes: int = 4 << 30):
        self.paths, self.max_bytes = paths, max_bytes

    def _root(self) -> Path:
        return self.paths.require_root() / "results" / "evals"

    def _incoming(self) -> Path:
        d = self._root() / ".incoming"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def incoming_path(self) -> str:
        fd, name = tempfile.mkstemp(prefix="eval-", suffix=".upload", dir=self._incoming())
        os.close(fd)
        return name

    def rules(self) -> EvalRules:
        def pairs(d):
            return [EvalRule(code=k, name=v) for k, v in d.items()]
        return EvalRules(schema_id=pkg.SCHEMA, post_fail_s=pkg.POST_FAIL_S, failure_classes=pairs(pkg.FAILURE_CLASSES),
                         criteria=[EvalCriterionRule(code=k, name=n, failure_classes=list(f)) for k, (n, f) in pkg.CRITERIA.items()],
                         steps=pairs(pkg.STEPS), environments=pairs(pkg.ENVIRONMENTS))

    # ------------------------------------------------------------------------------------------------ đọc
    def _load(self, eval_id: str) -> tuple[dict, dict, list[dict]] | None:
        """(eval.json, origin.json, các ca). Thư mục lạ hoặc hỏng thì None. Gói đã kiểm lúc nhận nên không kiểm lại."""
        folder = self._root() / eval_id
        if not valid_id(eval_id) or not folder.is_dir():
            return None
        try:
            doc = pkg.load_json((folder / "eval.json").read_text(encoding="utf-8"))
            origin = pkg.load_json((folder / ORIGIN).read_text(encoding="utf-8"))
            lines = (folder / "results.jsonl").read_text(encoding="utf-8").split("\n")
            return doc, origin, [pkg.load_json(x) for x in lines if x.strip()]
        except (OSError, ValueError):
            return None

    @staticmethod
    def _summary(eval_id: str, doc: dict, origin: dict, rows: list[dict]) -> dict:
        rate = _rate(rows)
        return {"id": eval_id, "name": doc["name"], "task": doc["task"], "profile": doc["policy"]["profile"],
                "version": doc["policy"]["version"], "environment": doc["environment"],
                "created": origin.get("created"), "source": origin.get("source", "upload"), "cases": len(rows),
                "invalid": len(rows) - rate["valid"], "failures": rate["valid"] - rate["success"], **rate}

    def list(self) -> list[EvalRunSummary]:
        root = self._root()
        out = []
        for d in root.iterdir() if root.is_dir() else ():
            got = self._load(d.name)
            if got is not None:
                out.append(EvalRunSummary(**self._summary(d.name, *got)))
        return sorted(out, key=lambda r: r.created or "", reverse=True)

    def get(self, eval_id: str) -> EvalRunDetail | None:
        got = self._load(eval_id)
        if got is None:
            return None
        doc, origin, rows = got
        cells = Counter((r["fc"], r["fail_step"]) for r in rows if pkg.failed(r))
        targets, suites = defaultdict(list), defaultdict(list)
        for r in rows:
            targets[(r["target"], r.get("side") or "")].append(r)
            if r.get("suite"):
                suites[r["suite"]].append(r)
        return EvalRunDetail(
            **self._summary(eval_id, doc, origin, rows), script=PurePosixPath(doc["script"]).name,
            post_fail_s=doc["capture"]["post_fail_s"], warnings=origin.get("warnings", []),
            criteria=self._criteria(doc, rows),
            by_failure=[EvalFailureCell(fc=fc, name=pkg.FAILURE_CLASSES[fc], step=step, step_name=pkg.STEPS[step], count=n)
                        for (fc, step), n in sorted(cells.items())],
            by_target=[EvalGroup(key=t, side=s or None, **_rate(v)) for (t, s), v in sorted(targets.items())],
            by_suite=[EvalGroup(key=s, **_rate(v)) for s, v in sorted(suites.items())],
            rows=[self._case(r) for r in rows])

    @staticmethod
    def _criteria(doc: dict, rows: list[dict]) -> list[EvalCriterionStat]:
        valid = [r for r in rows if r["valid"]]
        hit = [({r["fc"]} if pkg.failed(r) else set()) | {e["fc"] for e in r.get("secondary") or []} for r in valid]
        return [EvalCriterionStat(code=c, name=pkg.CRITERIA[c][0], main=role == "main", valid=len(valid),
                                  failed=sum(bool(h & set(pkg.CRITERIA[c][1])) for h in hit))
                for role in ("main", "secondary") for c in doc["criteria"][role]]

    @staticmethod
    def _case(r: dict) -> EvalCase:
        bad = pkg.failed(r)
        return EvalCase(
            case=r["case"], seed=r["seed"], target=r["target"], side=r.get("side"), suite=r.get("suite"),
            prompt=r.get("task"), success=r["success"], valid=r["valid"], reason=r.get("reason"), has_video=pkg.has_failure(r),
            video_s=r.get("video_s"), secondary=[EvalSecondaryFailure(
                fc=e["fc"], fc_name=pkg.FAILURE_CLASSES[e["fc"]], step=e["fail_step"], step_name=pkg.STEPS[e["fail_step"]],
                cause=e["cause"], t_s=e["t_s"]) for e in (r.get("secondary") or [] if r["valid"] else [])],
            **({"fc": r["fc"], "fc_name": pkg.FAILURE_CLASSES[r["fc"]], "step": r["fail_step"],
                "step_name": pkg.STEPS[r["fail_step"]], "cause": r["cause"], "fail_t_s": r["fail_t_s"]} if bad else {}))

    def video(self, eval_id: str, case: str) -> Path | None:
        got = self._load(eval_id)
        row = next((r for r in got[2] if r["case"] == case and pkg.has_failure(r)), None) if got else None
        path = pkg.inside(self._root() / eval_id, row["video"], "captures", (".mp4",)) if row else None
        return path if path and path.is_file() else None

    def script(self, eval_id: str) -> Path | None:
        got = self._load(eval_id)
        path = pkg.inside(self._root() / eval_id, got[0]["script"], "script") if got else None
        return path if path and path.is_file() else None

    # ------------------------------------------------------------------------------------------------ nhận gói
    def _unpack(self, src: Path, dest: Path) -> list[str]:
        """Chỉ giải nén file thuộc gói; trả về tên các file bỏ qua."""
        if not zipfile.is_zipfile(src):
            raise StudioInvalidError("tải lên file .zip của gói eval (eval.json, results.jsonl, captures/, script/)")
        skipped = []
        try:
            with zipfile.ZipFile(src) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                if len(infos) > MAX_FILES:
                    raise StudioInvalidError(f"zip có {len(infos)} file, tối đa {MAX_FILES}")
                if sum(i.file_size for i in infos) > self.max_bytes:
                    raise StudioInvalidError("gói eval giải nén vượt giới hạn dung lượng")
                names = []
                for i in infos:
                    name = PurePosixPath(i.filename.replace("\\", "/"))
                    if not name.parts or name.is_absolute() or any(p == ".." or ":" in p for p in name.parts):
                        raise StudioInvalidError(f"zip có đường dẫn không hợp lệ: {i.filename}")
                    if stat.S_ISLNK(i.external_attr >> 16):
                        raise StudioInvalidError(f"zip có symlink, không nhận: {i.filename}")
                    names.append(name)
                tops = {n.parts[0] for n in names}
                strip = len(tops) == 1 and PurePosixPath(next(iter(tops)), "eval.json") in names  # zip cả thư mục
                for i, name in zip(infos, names, strict=True):
                    rel = PurePosixPath(*name.parts[1:]) if strip else name
                    video = len(rel.parts) == 2 and rel.parts[0] == "captures" and rel.suffix.lower() == ".mp4"
                    text = str(rel) in ("eval.json", "results.jsonl") or (len(rel.parts) == 2 and rel.parts[0] == "script")
                    if not video and not text:
                        skipped.append(str(rel))
                        continue
                    if text and i.file_size > MAX_TEXT:
                        raise StudioInvalidError(f"{rel} quá lớn")
                    out = dest.joinpath(*rel.parts)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(i) as r, out.open("wb") as w:
                        shutil.copyfileobj(r, w, 1 << 20)
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError) as exc:
            raise StudioInvalidError(f"không giải nén được zip: {exc}") from exc
        return skipped

    def upload(self, src_path: str, *, eval_id: str) -> EvalUploadResult:
        src, stage = Path(src_path), None
        try:
            if not valid_id(eval_id):
                raise StudioInvalidError("id gồm chữ, số, _, - hoặc . (3–160 ký tự, bắt đầu bằng chữ / số)")
            if (self._root() / eval_id).exists():
                raise StudioConflictError(f"eval '{eval_id}' đã có: chọn id khác (app không ghi đè kết quả cũ)")
            stage = Path(tempfile.mkdtemp(prefix="stage-", dir=self._incoming()))
            skipped = self._unpack(src, stage)
            rep = install(stage, self._root() / eval_id, source="upload")
            return EvalUploadResult(id=eval_id, cases=len(rep.rows), failures=sum(map(pkg.failed, rep.rows)),
                                    warnings=rep.warnings, skipped=skipped[:200])
        finally:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
            src.unlink(missing_ok=True)

    def delete(self, eval_id: str) -> bool:
        """Xóa hẳn gói (cả video). Đổi tên vào .incoming trước để danh sách không thấy gói xóa dở."""
        folder = self._root() / eval_id
        if not valid_id(eval_id) or not (folder / "eval.json").is_file():
            return False
        trash = Path(tempfile.mkdtemp(prefix="delete-", dir=self._incoming()))
        try:
            folder.rename(trash / eval_id)
        except OSError as exc:
            raise StudioConflictError("chưa xóa được: có video của eval này đang mở, thử lại sau") from exc
        finally:
            shutil.rmtree(trash, ignore_errors=True)
        return True


def install(stage: Path, target: Path, *, source: str) -> pkg.Report:
    """Kiểm gói ở `stage`, đạt thì ghi nguồn + độ dài video rồi chuyển thành `target`. Không đạt: StudioInvalidError."""
    rep = pkg.check_folder(stage)
    if rep.errors:
        raise StudioInvalidError(f"gói eval không đạt quy định ({len(rep.errors)} lỗi):\n- " + "\n- ".join(rep.errors))
    (stage / "eval.json").write_text(json.dumps(rep.doc, ensure_ascii=False, indent=1), encoding="utf-8")
    (stage / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rep.rows),
                                         encoding="utf-8")
    (stage / ORIGIN).write_text(json.dumps({"source": source, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                            "warnings": rep.warnings}, ensure_ascii=False), encoding="utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        stage.rename(target)
    except OSError as exc:
        raise StudioConflictError(f"eval '{target.name}' đã có hoặc đang được dùng") from exc
    return rep
