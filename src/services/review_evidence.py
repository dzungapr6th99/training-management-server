"""Bằng chứng duyệt của một checkpoint, theo tác vụ của nó (`GET /api/reviews/evidence`, luật của nút Duyệt).

Vì sao tồn tại: mỗi tác vụ lưu kết quả đánh giá ở một nơi khác nhau, và trước đây màn Pipeline, màn Review và route ghi
quyết định mỗi nơi tự ghép luật riêng (nút sáng mà backend từ chối, hoặc ngược lại; Dev và Final lấy từ hai bộ thử khác
nhau; tác vụ có telemetry lỗi không bao giờ duyệt được vì route chỉ đọc kết quả của bộ thử cũ). Ở đây là MỘT hàm cho tất cả:

- Lấy hàng từ kệ (`franka_shelf_pick`): Noise Check (Dev) và Final Test của bộ thử `results/shelf/<v>/...` — cả hai từ
  CÙNG một bộ: bộ mới nhất có Final Test, không có thì bộ mới nhất có Dev.
- Lấy hàng từ kệ và bàn giao (`shelfpicking_local_data`): screening + chạy thêm gộp ở split dev, Final Test trên phần giữ
  riêng của cùng kịch bản (bộ của lần Final Test nếu có, không thì bộ mới nhất checkpoint đã chạy).
- ORCA (`dual_orca_*`): test sim của lần kiểm gần nhất (Pipeline / màn Kiểm tra) và Jetson; không có Final Test riêng.

Luật chặn Đồng ý (giữ như route cũ, chỉ gom về một chỗ): Static Check không đạt / chưa kiểm đủ; Noise Check (Dev) không đạt
(mọi tác vụ) hoặc chưa có (hai tác vụ lấy hàng); Final Test không đạt / chưa có / đang chạy (hai tác vụ lấy hàng); Jetson
không đạt (mọi tác vụ) hoặc chưa chạy (ORCA, ACT / SmolVLA). Có kết quả mà chưa kết luận thì không chặn.
"""

from __future__ import annotations

import json
from typing import Any

from src.models.review import ApprovalEvidence, EvidenceStage
from src.services.pipeline_service import gate1_status
from src.services.shelf_local import suite_label
from src.services.studio_db import one
from src.services.studio_registry import TASKS, task_for_dataset

SHELF = "franka_shelf_pick"
LOCAL = "shelfpicking_local_data"
ORCA = ("dual_orca_pick", "dual_orca_shop")
JETSON_FAMILIES = ("act", "smolvla")  # ORCA (submit_gate2)
LOCAL_JETSON_FAMILIES = ("act", "smolvla", "turbovla")  # lấy hàng và bàn giao (ShelfLocalJobs.submit_jetson)
ACTIVE = ("queued", "running")
ENDED_BAD = ("failed", "cancelled", "canceled", "interrupted")

L_STATIC, L_DEV, L_JETSON, L_FINAL = "1. Static Check", "2. Noise Check (Dev)", "3. Jetson Check", "4. Final Test"
_OLD_OUTCOME = {"pass": ("pass", "Đạt"), "pass_partial": ("warn", "Đạt một phần"),
                "inconclusive": ("warn", "Cảnh báo"), "fail": ("fail", "Không đạt")}


def _vnum(v: str | None) -> int:
    return int(v[1:]) if v and v[1:].isdigit() else -1


def _pct(x: float | None) -> str:
    return f"{round(100 * x)}%" if x is not None else "—"


def _names(codes: list[str], most: int = 3) -> str:
    """Tên suite cho người đọc, không phải mã; nhiều hơn `most` suite thì chỉ đếm để câu tóm tắt còn ngắn."""
    if len(codes) > most:
        return f"{len(codes)} suite"
    return ", ".join(suite_label(c) for c in codes)


def pooled_outcome(suites: list[dict[str, Any]], stopped: list[dict[str, Any]] | None = None) -> tuple[str, str] | None:
    """Kết luận của kết quả gộp (kịch bản có telemetry lỗi): suite Không đạt hoặc dừng sớm (cận trên Wilson đã dưới
    ngưỡng, `stopped`) → fail; còn suite chưa đủ lần thử → warn."""
    used = [s for s in suites if s.get("n")]
    if not used:
        return None
    k, n = sum(s["k"] for s in used), sum(s["n"] for s in used)
    strong = sum(1 for s in used if s["state"] == "strong")
    tally = f"{strong}/{len(used)} suite Đạt · {k}/{n} trial"
    if stopped:
        why = ", ".join(f"{suite_label(x['suite'])} {x['k']}/{x['n']}" for x in stopped)
        return "fail", f"Không đạt (dừng sớm: {why}) · {tally}"
    if any(s["state"] == "weak" for s in used):
        weak = [s["suite"] for s in used if s["state"] == "weak"]
        # quá 3 suite thì bỏ ngoặc: "0/8 suite Đạt" phía sau đã nói đủ
        return "fail", (f"Không đạt ({_names(weak)}) · {tally}" if len(weak) <= 3 else f"Không đạt · {tally}")
    if any(s["state"] in ("needs_more", "incomplete") for s in used):
        return "warn", f"Cảnh báo · {tally}"
    return "pass", f"Đạt · {tally}"


def out_warning(outcome: dict[str, Any] | None, what: str) -> str | None:
    """Cảnh báo gọn của phần ngoài khoảng train: chỉ khi có suite Không đạt hoặc chưa kết luận; Đạt hết → None."""
    if not outcome or outcome["state"] == "strong":
        return None
    tally = f"{outcome['k']}/{outcome['n']} trial"
    if outcome["weak"]:
        return f"{what}: không đạt ở {_names(outcome['weak'])} · {tally}"
    return f"{what}: cảnh báo · {tally}"


class ReviewEvidenceService:
    def __init__(self, gate1, desk, flow, shelf_local=None, checks=None, hf_task_of=None):
        """`desk`: `ReviewDeskService` (kết quả Jetson mới nhất); `flow`: `FlowJobService` (kho model, bộ thử cũ, bảng
        job); `shelf_local`: `ShelfLocalJobs`; `checks`: `CheckJobs` (lần kiểm của tác vụ ORCA); `hf_task_of`: tác vụ
        đã chọn lúc nhập checkpoint từ Hugging Face (gắn sau ở `main.py`)."""
        self.gate1, self.desk, self.flow, self.local, self.checks = gate1, desk, flow, shelf_local, checks
        self.hf_task_of = hf_task_of

    # ------------------------------------------------------------------ tra cứu
    def task_of(self, model) -> str | None:
        ds_id = getattr(model, "dataset_id", None)
        if ds_id:
            get_ds = getattr(self.flow.repository, "get_dataset", None)
            ds = get_ds(ds_id) if get_ds else None
            task = getattr(ds, "task_id", None) if ds else None
            if task:
                return task
            task = task_for_dataset(ds_id)
            if task:
                return task
        # Checkpoint nhập từ HF mà lab không có dataset train: tác vụ người nhập đã chọn, không đoán theo robot
        hf_task = self.hf_task_of(getattr(model, "id", None)) if self.hf_task_of else None
        if hf_task:
            return hf_task
        if getattr(model, "robot_id", None) == "yellowarm_orca_dual":
            return "dual_orca_pick"
        if getattr(model, "robot_id", None) == "franka_fr3":
            return SHELF
        return None

    def _active_jobs(self, model_id: str) -> list[dict[str, Any]]:
        """Job đánh giá đang chờ / chạy của checkpoint (Noise Check, Final Test, Jetson), mới nhất trước."""
        with self.flow.paths.session() as con:
            rows = con.execute(
                "SELECT id, type, status, params FROM job WHERE status IN ('queued','running') AND type IN "
                "('shelfeval','shelflocal','simtest','gate2') ORDER BY id DESC").fetchall()
        out = []
        for r in rows:
            p = json.loads(r["params"] or "{}") or {}
            mids = {p.get("model_id")} | set((p.get("models") or {}).values())
            if model_id in mids:
                out.append({"id": r["id"], "type": r["type"], "status": r["status"], "params": p})
        return out

    def _job_status(self, job_id: int | None) -> str | None:
        if job_id is None:
            return None
        with self.flow.paths.session() as con:
            row = one(con, "SELECT status FROM job WHERE id=?", (job_id,))
        return row["status"] if row else None

    # ------------------------------------------------------------------ từng bước
    def _static(self, result) -> EvidenceStage:
        s = gate1_status(result.checks)
        failed = sum(c.status == "fail" for c in result.checks)
        if not result.passed or s in ("fail", "not_run"):
            return EvidenceStage(key="static", label=L_STATIC, status="fail", blocks=True,
                                 summary=f"Không đạt ({failed} kiểm tra không đạt)")
        if s == "incomplete":
            return EvidenceStage(key="static", label=L_STATIC, status="missing", blocks=True,
                                 summary="Chưa kiểm đủ (còn kiểm tra chưa chạy)")
        checked = sum(c.status != "skip" for c in result.checks)  # mục có kết luận; còn lại là không áp dụng / chưa chạy
        word = "Đạt" if s == "pass" else "Đạt, có cảnh báo"
        return EvidenceStage(key="static", label=L_STATIC, status="pass" if s == "pass" else "warn",
                             summary=f"{word} · {checked}/{len(result.checks)} mục kiểm được")

    def _jetson(self, model_id: str, task: str | None, family: str, jobs: list[dict]) -> EvidenceStage:
        verdict = self.desk.gate2_verdict(model_id) if hasattr(self.desk, "gate2_verdict") else None
        job = next((j for j in jobs if j["type"] == "gate2"), None)
        # Franka (lấy hàng và bàn giao): bắt buộc khi máy này có Jetson; không có thì "không áp dụng", không chặn duyệt
        has_device = bool(getattr(getattr(self.flow, "device", None), "configured", False))
        required = ((task in ORCA and family in JETSON_FAMILIES)
                    or (task == LOCAL and has_device and family in LOCAL_JETSON_FAMILIES))
        if verdict == "fail":
            return EvidenceStage(key="jetson", label=L_JETSON, status="fail", blocks=True,
                                 summary="Không đạt: không được cho lên robot")
        if job is not None:
            return EvidenceStage(key="jetson", label=L_JETSON, status="running", blocks=required and verdict is None,
                                 summary="Đang xếp hàng" if job["status"] == "queued" else "Đang chạy",
                                 job_id=job["id"], job_status=job["status"])
        if verdict in ("pass", "warn"):
            return EvidenceStage(key="jetson", label=L_JETSON, status=verdict,
                                 summary="Đạt" if verdict == "pass" else "Đạt, có cảnh báo")
        if required:
            return EvidenceStage(key="jetson", label=L_JETSON, status="missing", blocks=True, summary="Chưa chạy")
        why = ("Jetson chỉ hỗ trợ ACT và SmolVLA cho tác vụ ORCA" if task in ORCA and family not in JETSON_FAMILIES
               else f"Jetson chưa hỗ trợ model {family or '?'}" if task == LOCAL and family not in LOCAL_JETSON_FAMILIES
               else "Máy này chưa cấu hình Jetson (STUDIO_JETSON_HOST / STUDIO_JETSON_AGENT_URL)" if task == LOCAL
               else "Jetson hiện chỉ kiểm tra tác vụ ORCA và tác vụ lấy hàng và bàn giao")
        return EvidenceStage(key="jetson", label=L_JETSON, status="not_required", summary=why)

    def _has_shelf_eval(self, model_id: str, jobs: list[dict]) -> bool:
        if any(j["type"] == "shelfeval" for j in jobs):
            return True
        try:
            return any(e.model_id == model_id for e in self.flow.shelf_status().evaluated)
        except Exception:
            return False

    def _shelf(self, model_id: str, thr: float, jobs: list[dict]) -> tuple[str | None, EvidenceStage, EvidenceStage]:
        evals = self.flow.shelf_evals(model_id, thr)
        benches = sorted({e.benchmark for e in evals}, key=_vnum)
        with_test = [b for b in benches if any(e.benchmark == b and e.split == "test" for e in evals)]
        bench = (with_test or benches or [None])[-1]
        dev = next((e for e in evals if e.benchmark == bench and e.split == "dev"), None)
        test = next((e for e in evals if e.benchmark == bench and e.split == "test"), None)
        dev_job = next((j for j in jobs if j["type"] == "shelfeval" and not j["params"].get("final")), None)
        test_job = next((j for j in jobs if j["type"] == "shelfeval" and j["params"].get("final")), None)

        def stage(key, label, summary_obj, job, missing_text) -> EvidenceStage:
            if summary_obj is not None:
                st, word = _OLD_OUTCOME.get(summary_obj.outcome, ("warn", summary_obj.outcome))
                extra = f" · job #{job['id']} đang chạy thêm" if job else ""
                return EvidenceStage(key=key, label=label, status=st, blocks=st == "fail", benchmark=bench,
                                     summary=f"{word} · {summary_obj.passed}/{summary_obj.supported} suite đạt · "
                                             f"{_pct(summary_obj.overall_rate)}{extra}",
                                     job_id=job["id"] if job else None, job_status=job["status"] if job else None)
            if job is not None:
                return EvidenceStage(key=key, label=label, status="running", blocks=True,
                                     benchmark=job["params"].get("benchmark") or bench,
                                     summary="Đang xếp hàng" if job["status"] == "queued" else "Đang chạy",
                                     job_id=job["id"], job_status=job["status"], href=f"/jobs/{job['id']}")
            return EvidenceStage(key=key, label=label, status="missing", blocks=True, benchmark=bench,
                                 summary=missing_text)

        return (bench, stage("noise_dev", L_DEV, dev, dev_job, "Chưa chạy"),
                stage("final", L_FINAL, test, test_job, "Chưa chạy" if bench else "Chưa có Noise Check (Dev)"))

    def _local(self, model_id: str, thr: float, jobs: list[dict]) -> tuple[str | None, EvidenceStage, EvidenceStage]:
        svc = self.local
        versions = sorted((svc.evaluated_models().get(model_id) or set()), key=_vnum)
        frozen = [v for v in versions if svc.has_final_test(v, model_id)]
        version = (frozen or versions or [svc.latest_version("dev")])[-1]
        dev_job = next((j for j in jobs if j["type"] == "shelflocal" and j["params"].get("kind") != "final"), None)
        if version is None:
            missing = EvidenceStage(key="noise_dev", label=L_DEV, status="missing", blocks=True,
                                    summary="Chưa có kịch bản dev")
            return None, missing, EvidenceStage(key="final", label=L_FINAL, status="missing", blocks=True,
                                                summary="Chưa có kịch bản")
        q = f"version={version}&model={model_id}&thr={thr:g}"
        res = svc.pooled(version, "dev", model_id, thr)
        out = pooled_outcome(res["suites"], res.get("stopped_suites"))
        if out is not None:
            st, text = out
            if dev_job:
                text += f" · job #{dev_job['id']} đang chạy thêm"
            dev = EvidenceStage(key="noise_dev", label=L_DEV, status=st, blocks=st == "fail", benchmark=version,
                                summary=text, href=f"/validate/noise-dev?{q}",
                                warning=out_warning(res.get("out_outcome"), "Ngoài khoảng train (OOD)"),
                                job_id=dev_job["id"] if dev_job else None,
                                job_status=dev_job["status"] if dev_job else None)
        elif dev_job is not None:
            dev = EvidenceStage(key="noise_dev", label=L_DEV, status="running", blocks=True, benchmark=version,
                                summary="Đang xếp hàng" if dev_job["status"] == "queued" else "Đang chạy",
                                job_id=dev_job["id"], job_status=dev_job["status"], href=f"/validate/noise-dev?{q}")
        else:
            dev = EvidenceStage(key="noise_dev", label=L_DEV, status="missing", blocks=True, benchmark=version,
                                summary="Chưa chạy", href=f"/validate/noise-dev?{q}")
        return version, dev, self._local_final(model_id, version, thr, q)

    def _local_final(self, model_id: str, version: str, thr: float, q: str) -> EvidenceStage:
        svc = self.local
        href = f"/validate/final-test?{q}"
        ft = svc.final_test(version, model_id)
        if ft is None:
            has_test = any(b.version == version and b.split == "test" for b in svc.list_benchmarks())
            return EvidenceStage(key="final", label=L_FINAL, status="missing", blocks=True, benchmark=version,
                                 href=href, summary="Chưa chạy" if has_test
                                 else f"Kịch bản {version} chưa có phần kiểm tra cuối (split test)")
        base = dict(key="final", label=L_FINAL, benchmark=version, href=href, job_id=ft.job_id, job_status=ft.job_status)
        suites = [s.model_dump() for s in ft.result.suites] if ft.result else []
        out = pooled_outcome(suites)
        if ft.job_status in ACTIVE:
            done = f" · {ft.trials} trial đã ghi" if ft.trials else ""
            return EvidenceStage(**base, status="running", blocks=True,
                                 summary=("Đang xếp hàng" if ft.job_status == "queued" else "Đang chạy") + done)
        if ft.freeze.get("showing_previous_result") and ft.job_status in ENDED_BAD:
            return EvidenceStage(**base, status="stopped", blocks=True,
                                 summary="Lượt Final mới dừng mà chưa ghi trial; kết quả trước vẫn được lưu")
        if out is None:
            if ft.can_rerun:
                why = f"job #{ft.job_id} {ft.job_status}" if ft.job_id else "không xếp được job"
                return EvidenceStage(**base, status="stopped", blocks=True,
                                     summary=f"Dừng mà chưa ghi trial nào ({why}): chạy lại được")
            return EvidenceStage(**base, status="missing", blocks=True, summary="Chưa có trial nào")
        st, text = out
        if ft.job_status in ENDED_BAD:
            text += f" · job #{ft.job_id} dừng giữa chừng ({ft.job_status})"
        held = ft.result.out_outcome.model_dump() if ft.result and ft.result.out_outcome else None
        return EvidenceStage(**base, status=st, blocks=st == "fail", summary=text,
                             warning=out_warning(held, "Vùng giữ lại (0–10 / 90–100)"))

    def _orca(self, model_id: str, jobs: list[dict]) -> tuple[None, EvidenceStage, EvidenceStage]:
        final = EvidenceStage(key="final", label=L_FINAL, status="not_required",
                              summary="Tác vụ ORCA không có Final Test riêng: test sim + Jetson là bằng chứng")
        job = next((j for j in jobs if j["type"] == "simtest"), None)
        run = self.checks.latest(model_id) if self.checks is not None else None
        sim = next((s for s in run.verdict.steps if s.key == "sim"), None) if run else None
        href = f"/checks/{run.id}" if run else None
        if sim is not None and sim.status in ("pass", "warn", "fail"):
            return None, EvidenceStage(key="noise_dev", label=L_DEV, status=sim.status, blocks=sim.status == "fail",
                                       summary=f"Test sim: {sim.summary}", href=href,
                                       job_id=run.simtest_job_id), final
        if job is not None or (sim is not None and sim.status == "running"):
            jid = job["id"] if job else run.simtest_job_id
            return None, EvidenceStage(key="noise_dev", label=L_DEV, status="running", summary="Test sim đang chạy",
                                       href=href, job_id=jid, job_status=job["status"] if job else None), final
        return None, EvidenceStage(key="noise_dev", label=L_DEV, status="missing", summary="Chưa chạy test sim",
                                   href=href), final

    # ------------------------------------------------------------------ API
    def evidence(self, model_id: str, threshold: float = 0.8) -> ApprovalEvidence | None:
        result = self.gate1.check(model_id)
        detail = self.flow.repository.get_model(model_id)
        if result is None or detail is None:
            return None
        model = detail.model
        task = self.task_of(model)
        family = (getattr(model, "model_type", None) or "").lower()
        jobs = self._active_jobs(model_id)
        if task == LOCAL and self.local is not None:
            bench, dev, final = self._local(model_id, threshold, jobs)
            if dev.status == "missing" and final.status == "missing" and self._has_shelf_eval(model_id, jobs):
                bench, dev, final = self._shelf(model_id, threshold, jobs)
        elif task in ORCA:
            bench, dev, final = self._orca(model_id, jobs)
        else:
            bench, dev, final = self._shelf(model_id, threshold, jobs)
        stages = [self._static(result), dev, self._jetson(model_id, task, family, jobs), final]
        blockers = [f"{s.label}: {s.summary}" for s in stages if s.blocks]
        return ApprovalEvidence(model_id=model_id, task_id=task, task_name=(TASKS.get(task) or {}).get("name"),
                                benchmark=bench, threshold=threshold, stages=stages, blockers=blockers,
                                can_approve=not blockers)

    def evaluated_models(self) -> list[str]:
        """DB-first: đọc checkpoint thật từ bảng `model` (và job đang chạy); chỉ giữ ID tồn tại trong repository (tránh 404)."""
        ids: set[str] = set()
        with self.flow.paths.session() as con:
            has_model_table = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='model'"
            ).fetchone() is not None
            if has_model_table:
                ids |= {r[0] for r in con.execute("SELECT id FROM model WHERE hidden=0").fetchall() if r[0]}
            rows = con.execute("SELECT params FROM job WHERE status IN ('queued','running') AND type IN "
                               "('shelfeval','shelflocal','simtest','gate2')").fetchall()
        for r in rows:
            p = json.loads(r[0] or "{}") or {}
            ids |= {m for m in [p.get("model_id"), *(p.get("models") or {}).values()] if m}
        # Nếu DB `model` trống (vd. test dùng fake repository), chỉ nhận ID từ nguồn khác khi repository thật sự có model đó.
        if not ids:
            candidates: set[str] = set()
            try:
                st = self.flow.shelf_status()
                candidates |= {e.model_id for e in st.evaluated if e.model_id}
            except Exception:
                pass
            if self.local is not None:
                try:
                    candidates |= set(self.local.evaluated_models())
                except Exception:
                    pass
            if self.checks is not None:
                candidates |= self.checks.model_ids()
            repo = getattr(self.flow, "repository", None)
            get_model = getattr(repo, "get_model", None)
            ids |= {mid for mid in candidates if get_model is None or get_model(mid) is not None}
        return sorted(ids, reverse=True)
