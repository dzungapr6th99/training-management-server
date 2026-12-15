"""Goal -> parameters -> sampling -> final approval, with real registry/preview data."""

import json
import re
from difflib import SequenceMatcher
from time import time
from uuid import uuid4

from src.config import get_settings
from src.local_agent.checkpoint_lookup import checkpoint_codes
from src.local_agent.eval_summary import EvalAnswer, _fold
from src.local_agent.training_design import state
from src.local_agent.training_design.catalog import ALIASES, CONDITIONS, DEFAULTS, PHASE_NAMES
from src.local_agent.training_design.checkpoint import CheckpointResolutionError, read_source
from src.local_agent.training_design.interpreter import delegates_defaults, interpret, numbers
from src.models.auth import demo_disabled_reason
from src.models.shelf_local import FilterPreviewRequest, PhaseSamplingRequest, ShelfLocalTrainJobRequest
from src.services.shelf_local import check_filter_ranges, filter_ranges


def _norm(value):
    return re.sub(r"[^a-z0-9]", "", _fold(value))


def resolve_task(hint, tasks):
    if not _norm(hint):
        return None, []
    exact = [t.id for t in tasks if _norm(t.id) == _norm(hint) or _norm(t.name or "") == _norm(hint)]
    if exact:
        return exact[0], []
    aliases = {t.id: [t.id, t.name or "", *ALIASES.get(t.id, [])] for t in tasks}
    exact_alias = [key for key, names in aliases.items() if any(_norm(n) == _norm(hint) for n in names)]
    if len(exact_alias) == 1:
        return exact_alias[0], []
    scores = [(max(SequenceMatcher(None, _norm(hint), _norm(name)).ratio() for name in names), key)
              for key, names in aliases.items()]
    close = [key for score, key in sorted(scores, reverse=True) if score >= 0.62][:3]
    # Fuzzy matches always need confirmation, including an apparent single match.
    return None, close


def active(session_id):
    draft = state.load(session_id)
    return bool(draft and draft.get("stage") not in {"submitted", "rejected"})


def context(session_id):
    draft = state.load(session_id)
    return {"stage": draft.get("stage"), "task_id": draft.get("task_id"),
            "init_model_id": draft.get("values", {}).get("init_model_id"),
            "continuation": draft.get("continuation", False)} if draft and active(session_id) else None


def _new():
    return {"id": uuid4().hex, "version": 0, "stage": "goal", "task_id": None, "conditions": {},
            "values": {}, "origins": {}, "approved": [], "delegated": False, "pending": None, "tools": []}


def _reset(draft):
    fresh = _new()
    fresh.update(id=draft["id"], version=draft["version"] + 1, tools=draft.get("tools", []))
    draft.clear()
    draft.update(fresh)


def _normalize_inherited_ranges(draft):
    values = draft["values"]
    raw = values.get("ranges") or {}
    origin = draft.get("origins", {}).get("ranges", "")
    if not raw or not origin.startswith("checkpoint:"):
        return
    applied = filter_ranges(raw)
    ignored = sorted(set(raw) - set(applied))
    if ignored:
        draft["source_metadata"] = {"ranges": raw, "ignored_groups": ignored}
        values["ranges"] = applied
        draft["pending"] = None
        draft["approved"] = []
        draft["version"] += 1
        draft.pop("patch", None)
        draft.pop("body", None)


def _answer(draft, response, *, action="read", pending=None, used=True):
    return EvalAnswer(action=action, response=response, used_local_model=used,
                      scenario="training_design:" + draft["stage"], tool_calls=list(dict.fromkeys(draft["tools"])),
                      pending_action=pending,
                      form_patch={"train_design": {"id": draft["id"], "version": draft["version"],
                                                  "stage": draft["stage"], "values": draft["values"],
                                                  "origins": draft.get("origins", {}),
                                                  "source_metadata": draft.get("source_metadata", {}),
                                                  "interpretation": draft.get("interpretation"),
                                                  "task_id": draft["task_id"], "approved": draft["approved"],
                                                  "preview": draft.get("preview"), "patch": draft.get("patch", {})}})


def _pending(draft, section, args):
    token = "td-" + ("run-" if section == "final" else "section-") + uuid4().hex
    draft["pending"] = {"token": token, "section": section, "issued": time()}
    return {"tool": "local_train_design" if section == "final" else "local_train_design_section",
            "proposal_id": token, "args": args,
            "navigation": {"href": "/train", "requires_approval": True}}


def _render(draft, reader, service, *, used=True):
    _normalize_inherited_ranges(draft)
    tasks = reader.list_tasks()
    draft["tools"].append("studio_reader.list_tasks")
    task = next((t for t in tasks if t.id == draft["task_id"]), None)
    if task is None:
        return _answer(draft, "Bạn muốn train task nào? Các task đang có: " + ", ".join(t.id for t in tasks) + ".", action="clarify", used=used)
    datasets = [d for d in reader.list_datasets() if d.task_id == task.id and d.robot_id == task.robot_id
                and d.path and d.status in {None, "ok"} and d.split != "validation" and (d.episodes or 0) > 0
                and d.data_check and d.data_check.status == "pass"]
    draft["tools"].append("studio_reader.list_datasets")
    values = draft["values"]
    parent_id = values.get("init_model_id")
    if parent_id:
        parent = reader.get_model(parent_id)
        draft["tools"].append("studio_reader.get_model")
        if parent is None or not parent.model.path or parent.model.robot_id != task.robot_id:
            raise ValueError("Checkpoint nguồn không còn khả dụng hoặc không đúng robot của task")
        if values.get("model_type") != parent.model.model_type:
            raise ValueError("Train tiếp phải giữ loại model theo checkpoint nguồn")
    if not datasets:
        draft["pending"] = None
        return _answer(draft, f"Task {task.id} có trong app, nhưng chưa có dataset train khả dụng, đúng robot và qua data check. Cần chuẩn bị dữ liệu trước; mình chưa thể tạo cấu hình chạy.", action="unavailable", used=used)
    if values.get("dataset_id"):
        dataset = next((d for d in datasets if d.id == values["dataset_id"]), None)
        if dataset is None:
            return _answer(draft, "Dataset đã chọn không thuộc đúng task/robot hoặc không đủ điều kiện train. Các bộ hợp lệ: " + ", ".join(d.id for d in datasets), action="clarify", used=used)
    elif len(datasets) == 1:
        dataset = datasets[0]
        values["dataset_id"] = dataset.id
        draft.setdefault("origins", {})["dataset_id"] = "default"
    else:
        return _answer(draft, "Có nhiều dataset phù hợp, hãy chọn một ID: " + ", ".join(d.id for d in datasets), action="clarify", used=used)
    if parent_id and ((dataset.state_dim, dataset.action_dim) != (parent.model.state_dim, parent.model.action_dim)
                      or not set(parent.model.cameras).issubset(dataset.cameras or [])):
        raise ValueError("Dataset không tương thích số chiều/camera với checkpoint nguồn")
    limits = get_settings()
    for key, value in DEFAULTS.items():
        if key == "steps":
            value = min(value, limits.studio_train_max_steps)
        elif key == "batch_size":
            value = min(value, limits.studio_train_max_batch)
        if key not in values:
            values[key] = value.copy() if isinstance(value, dict) else value
            draft.setdefault("origins", {})[key] = "default"
    for key, value in {"model_type": "smolvla" if (dataset.n_tasks or 0) > 1 else "act",
                       "run_name": "agent_train_" + draft["id"][:10]}.items():
        if key not in values:
            values[key] = value
            draft.setdefault("origins", {})[key] = "default"
    if not 1 <= values["steps"] <= limits.studio_train_max_steps or not 1 <= values["batch_size"] <= limits.studio_train_max_batch:
        raise ValueError(f"Steps cần 1–{limits.studio_train_max_steps}, batch cần 1–{limits.studio_train_max_batch}; không tự cắt xuống mặc định.")
    if values["lr"] is not None and not 0 < values["lr"] < 1:
        raise ValueError("Learning rate cần trong (0, 1).")
    targets = values["phase_targets"]
    if targets and ("reach" in targets or "squeeze" not in targets):
        raise ValueError("Form hiện hỗ trợ mục tiêu khâu kẹp và tùy chọn khâu rút; tiếp cận là phần còn lại. Hãy nêu tỉ lệ kẹp trước (hoặc giữ lấy mẫu tự nhiên).")
    if any(not 0 < x < 1 for x in targets.values()) or sum(targets.values()) >= 1:
        raise ValueError("Mỗi tỉ lệ khâu cần trong (0%, 100%) và tổng các tỉ lệ đã chọn phải nhỏ hơn 100%.")
    if values.get("demos") is not None and values["demos"] < 1:
        raise ValueError("Số demo/episode phải lớn hơn 0.")
    meanings = [CONDITIONS[c][2] for c in draft["conditions"].values()]
    blocked = [c for c in draft["conditions"].values() if CONDITIONS[c][0] is None]
    if blocked:
        draft["pending"] = None
        return _answer(draft, " ".join(CONDITIONS[c][2] for c in blocked) + " Nháp đã giữ lại; hãy đổi hoặc làm rõ yếu tố này.", action="clarify", used=used)
    if (draft["conditions"] or values.get("ranges")) and task.id not in {"franka_shelf_pick", "shelfpicking_local_data"}:
        return _answer(draft, f"Task {task.id} có tồn tại nhưng chưa có ánh xạ/bộ lọc DR đã xác minh cho yêu cầu này. Không dùng mapping shelf cho task khác.", action="unsupported", used=used)
    ranges = {g: [15, 85] for g in ("visual", "spatial", "physical")} if draft["conditions"] or values["demos"] is not None else None
    if ranges is not None:
        for group, key in draft["conditions"].items():
            ranges[group] = CONDITIONS[key][1]
    if values.get("ranges"):
        if "geometry" in values["ranges"]:
            raise ValueError("Geometry chưa áp dụng trong sim; không tạo bộ lọc giả cho kích thước.")
        ranges = {**(ranges or {g: [15, 85] for g in ("visual", "spatial", "physical")}), **values["ranges"]}
    if ranges:
        errors, _ = check_filter_ranges(ranges, values.get("gap") or {g: 5 for g in ranges})
        if errors:
            raise ValueError(" ".join(errors))
    sampling = PhaseSamplingRequest(targets=targets, model_type=values["model_type"], init_model_id=parent_id, steps=values["steps"],
                                    batch_size=values["batch_size"]) if targets else None
    preview = service.filter_preview(FilterPreviewRequest(
        dataset_id=dataset.id, ranges=ranges, demos=values["demos"], validation_holdout=values["validation_holdout"],
        phase_sampling=sampling, gap=values.get("gap"), validation_dataset_id=values.get("validation_dataset_id"),
    ))
    draft["tools"].append("shelf_local.filter_preview")
    draft["preview"] = {"ok": preview.ok, "ranges": ranges,
                        "available": preview.available if ranges else dataset.episodes,
                        "train_episodes": preview.train_episodes, "val_episodes": preview.val_episodes,
                        "phases": preview.phases or {}, "warnings": [*preview.warnings, *preview.range_warnings]}
    if ranges and not preview.ok:
        raise ValueError("Bộ lọc " + json.dumps(ranges) + " không sẵn sàng: " + "; ".join(preview.warnings))
    phases = preview.phases or {}
    if targets and (not phases or phases.get("error") or (phases.get("sampling") or {}).get("error")):
        raise ValueError("Chưa xác nhận được lấy mẫu theo khâu: " + str(phases.get("error") or (phases.get("sampling") or {}).get("error") or "không có profile phù hợp"))
    patch = {"train_design_new": not bool(parent_id), "copilot_mode": "train", "task_id": task.id, "robot_id": task.robot_id,
             "dataset_id": dataset.id, "model_type": values["model_type"], "init_model_id": parent_id,
             "steps": values["steps"], "batch_size": values["batch_size"], "lr": values["lr"], "run_name": values["run_name"],
             "filter_enabled": bool(ranges), "filter_ranges": ranges, "filter_demos": values["demos"],
             "filter_seed": values["seed"], "filter_gap": (values.get("gap") or {g: 5 for g in ranges}) if ranges else None,
             "save_freq": values.get("save_freq"),
             "phase_enabled": bool(targets), "phase_squeeze": targets.get("squeeze", 0.3) * 100,
             "phase_extract": targets.get("extract", 0) * 100 if "extract" in targets else None}
    draft["patch"] = patch
    profile = ", ".join(f"{PHASE_NAMES.get(x['phase'], x['phase'])} {100 * x['frame_share']:.1f}%" for x in phases.get("profile", []) if x.get("frame_share") is not None)
    lr = str(values["lr"]) if values["lr"] is not None else "mặc định của model, không override"
    goal = f"Task {task.id} · robot {task.robot_id} · dataset {dataset.id}. " + (" ".join(meanings) if meanings else "Dùng các khoảng số bạn đã chỉ định." if values.get("ranges") else "Không yêu cầu giới hạn môi trường.")
    if parent_id:
        goal = f"Train tiếp từ checkpoint {parent_id} (khởi tạo trọng số, tạo run mới). " + goal
        ignored = draft.get("source_metadata", {}).get("ignored_groups", [])
        if ignored:
            goal += " Metadata nguồn có nhóm chưa áp dụng trong sim: " + ", ".join(ignored) + "; bộ lọc chỉ kế thừa các nhóm backend hỗ trợ."
        if draft.get("source_missing"):
            goal += " Nguồn không ghi " + ", ".join(draft["source_missing"]) + "; các mục đó dùng mặc định được nêu bên dưới."
    if ranges:
        goal += " Khoảng lọc: " + json.dumps(ranges) + "; đệm: " + json.dumps(patch["filter_gap"]) + "."
        if not parent_id:
            goal += " Nhóm chưa chỉ định dùng vùng rộng 15–85 để tránh vùng test."
    params = f"{values['model_type']}, {values['steps']} steps, batch {values['batch_size']}, learning rate {lr}, " + (f"{values['demos']} demo" if values["demos"] else "mọi episode khớp bộ lọc") + "."
    phase = ("Tỉ lệ mục tiêu: " + ", ".join(f"khâu {PHASE_NAMES[k]} {100*v:g}%" for k,v in targets.items())) if targets else "Lấy mẫu tự nhiên, không tăng mẫu theo khâu."
    if targets:
        plan = phases.get("sampling") or {}
        achieved = plan.get("shares_after") or {}
        measured = [f"khâu {PHASE_NAMES[key]} khoảng {100 * achieved[key]:.1f}%" for key in targets if key in achieved]
        if measured:
            phase += ". Preview ước tính thực tế: " + ", ".join(measured) + "."
        phase_warnings = plan.get("warnings") or []
        if isinstance(phase_warnings, list):
            phase += " " + " ".join(str(warning) for warning in phase_warnings[:2])
    selected = f"Preview thật: {draft['preview']['available']} episode khớp; {preview.train_episodes} train, {preview.val_episodes} validation."
    if preview.train_episodes is not None and preview.train_episodes < 30:
        selected += " Số episode train rất ít; cấu hình này chỉ là thử nghiệm ban đầu, cần thêm dữ liệu hoặc nới khoảng trước khi kỳ vọng chất lượng tốt."
    if draft["delegated"]:
        draft["approved"] = ["goal", "parameters", "sampling"]
    missing = next((s for s in ("goal", "parameters", "sampling") if s not in draft["approved"]), None)
    if missing:
        draft["stage"] = missing
        text = {"goal": goal + " " + selected + " Bạn đồng ý cách diễn giải mục tiêu và dữ liệu này chứ? Duyệt mục này chỉ lưu nháp và hỏi tiếp thông số, chưa chạy job.",
                "parameters": params + " Bạn muốn đổi model/số bước/batch/LR/số demo hay duyệt thông số để hỏi tiếp về các khâu?",
                "sampling": ("Profile khâu thật: " + (profile or "chưa có") + ". " + phase + " Bạn muốn giữ tự nhiên hay đặt tỉ lệ kẹp/rút (ví dụ kẹp 30%)? Duyệt mục này mới tới bước xem toàn bộ cấu hình.")}[missing]
        return _answer(draft, text, pending=_pending(draft, missing, {"section": missing, **patch}), used=used)
    draft["stage"] = "final"
    body = ShelfLocalTrainJobRequest(
        dataset_id=dataset.id, model_type=values["model_type"], steps=values["steps"], batch_size=values["batch_size"],
        init_model_id=parent_id, save_freq=values.get("save_freq"),
        validation_dataset_id=values.get("validation_dataset_id"),
        run_name=values["run_name"], validation_holdout=values["validation_holdout"], lr=values["lr"],
        filter={"ranges": ranges, "demos": values["demos"], "seed": values["seed"], "gap": values.get("gap"),
                "phase_sampling": {"targets": targets} if targets else None} if ranges or targets else None,
    )
    # Build/validate through the same training runner as the form, without submitting a job.
    service.jobs.check_dataset_data(dataset.id)
    service.jobs.build_train(dataset.id, body.model_type, body.steps, body.batch_size, body.run_name,
                             body.init_model_id, body.lr, body.save_freq)
    draft["tools"].append("job_runner.preflight_train")
    draft["body"] = body.model_dump()
    note = ("Giữ các thông số đọc được từ checkpoint; mục thiếu dùng mặc định đã khai báo. " if parent_id else
            "Bạn đã giao chọn mặc định; các giá trị chưa nêu được chọn theo chính sách trên. ") if draft["delegated"] else ""
    validation = (f"Validation riêng: {values['validation_dataset_id']}. " if values.get("validation_dataset_id") else
                  f"Giữ lại {100 * values['validation_holdout']:g}% để validation. ")
    text = goal + "\n" + params + "\n" + phase + "\n" + selected + validation + f" Seed {values['seed']}; run {values['run_name']}. " + note + "Bạn có duyệt CHẠY job với toàn bộ cấu hình này không? Bấm Xác nhận để queue. Chuyển trang Train là lựa chọn riêng; chưa duyệt thì chưa queue job."
    return _answer(draft, text, pending=_pending(draft, "final", body.model_dump()), used=used)


def answer(request, settings, reader, service, *, page_model_id=None, context_operation="update", training_start=None,
           environment_request=None):
    session_id = request.session_id
    with state.LOCK:
        draft = _new() if training_start == "new_model" else state.load(session_id) or _new()
        if draft["stage"] in {"submitted", "rejected"}:
            draft = _new()
        _normalize_inherited_ranges(draft)
        question = request.raw_input or request.message
        draft["tools"] = ["training_design.load_draft", "training_design.interpret"]
        try:
            numeric_error = None
            try:
                parsed = numbers(question)
            except ValueError as exc:
                parsed, numeric_error = {}, str(exc)
            draft["tools"].append("training_design.parse_literal_configuration")
            instruction = interpret(settings, question, draft["stage"], parsed, {
                "task_id": draft["task_id"], "values": draft["values"], "conditions": draft["conditions"],
                "training_start": training_start,
                "environment_request": environment_request,
            })
            instruction["literal_fields"] = parsed.copy()
            draft["interpretation"] = instruction
            codes = checkpoint_codes(question)
            restore_source = context_operation == "reset_source" or instruction.get("restore_source", False)
            continuation = bool(codes or instruction.get("continuation") or draft["values"].get("init_model_id") or restore_source)
            if training_start == "new_model":
                continuation, restore_source = False, False
                instruction.update(continuation=False, restore_source=False)
            elif training_start == "checkpoint":
                continuation, restore_source = True, True
            elif training_start == "keep":
                # Editing the selected draft must never invent checkpoint weights
                # or restore its source because the second model guessed so.
                continuation = bool(codes or draft["values"].get("init_model_id"))
                restore_source = context_operation == "reset_source"
            if continuation:
                draft["continuation"] = True
                if codes or restore_source or not draft["values"].get("init_model_id"):
                    draft["pending"] = None
                    draft["tools"].extend(["training_design.read_checkpoint_source", "studio_reader.list_models",
                                           "studio_reader.get_model", "studio_reader.get_dataset"])
                    source = read_source(question, reader, service,
                                         fallback_id=page_model_id or draft["values"].get("init_model_id"))
                    if restore_source or source["values"]["init_model_id"] != draft["values"].get("init_model_id"):
                        _reset(draft)
                        draft["continuation"] = True
                        draft["values"] = source["values"]
                        draft["origins"] = {key: "checkpoint:" + source["values"]["init_model_id"] for key in source["values"]}
                        draft["task_id"] = source["task_id"]
                        draft["source_missing"] = source["missing"]
                        draft["source_metadata"] = source.get("metadata", {})
                        draft["conditions"] = {}
                        draft["approved"] = []
                        draft["delegated"] = False
                # Model names and continuation sentences never become task hints.
                instruction["task"] = ""
                if instruction.get("preserve") or re.search(r"\b(?:giu nguyen|keep (?:the )?(?:same|existing)|unchanged)\b", _fold(question)):
                    draft["delegated"] = True
            if delegates_defaults(question):
                instruction["intent"] = "defaults"
                draft["tools"].append("training_design.preprocess_controls")
            # Typed numeric ranges are authoritative. A weak model may label
            # both endpoints as dark/bright, which is not a user contradiction.
            instruction["conditions"] = [key for key in instruction["conditions"]
                                         if CONDITIONS[key][0] not in parsed.get("ranges", {})]
            draft["interpretation"] = instruction
            groups = [CONDITIONS[key][0] for key in instruction["conditions"] if CONDITIONS[key][0]]
            requested_ranges = {}
            for key in instruction["conditions"]:
                group, bounds, _ = CONDITIONS[key]
                if group and group in requested_ranges and requested_ranges[group] != bounds:
                    raise ValueError("Có các yêu cầu cùng một trục nhưng khác hướng; hãy chọn ưu tiên thay vì âm thầm ghi đè một yêu cầu")
                if group:
                    requested_ranges[group] = bounds
            tasks = reader.list_tasks()
            literal = next((t.id for t in tasks if re.search(rf"(?<![\w-]){re.escape(t.id)}(?![\w-])", question, re.I)), None)
            hint = literal or instruction["task"].strip()
            if not literal and (re.search(r"\b(?:task|tac vu)\b", _fold(question)) or hint and _norm(hint) not in _norm(question)):
                capture = re.search(r"\b(?:task|tac vu)\s+(.+?)(?=\s+(?:tren|voi|trong|duoi|model|hay|thiet ke)|[,.;]|$)", _fold(question))
                hint = capture[1] if capture else ""
            if hint and (not draft["task_id"] or literal or re.search(r"\b(?:task|tac vu)\b", _fold(question))):
                resolved, candidates = resolve_task(hint, tasks)
                draft["tools"].append("training_design.resolve_task")
                if resolved is None:
                    draft["task_id"] = None
                    draft["approved"] = []
                    draft["values"].pop("dataset_id", None)
                    for condition in instruction["conditions"]:
                        draft["conditions"][CONDITIONS[condition][0] or condition] = condition
                    draft["values"].update(parsed)
                    draft["delegated"] |= instruction["intent"] == "defaults"
                    draft["pending"] = None
                    draft["stage"] = "goal"
                    text = (f"Chưa có task khớp chính xác '{hint}'. Mã gần/tương đương trong registry: {', '.join(candidates)}. Hãy xác nhận một ID; chưa tự đổi task." if candidates else
                            f"Không có task phù hợp với '{hint}' trong app. Các task hiện có: {', '.join(t.id for t in tasks)}.")
                    state.save(session_id, draft)
                    return _answer(draft, text, action="clarify")
                if resolved != draft["task_id"]:
                    if draft["values"].get("init_model_id") and (codes or instruction.get("continuation")):
                        raise ValueError(f"Checkpoint nguồn thuộc task {draft['task_id']}; không đổi ngầm thành task {resolved} hoặc train từ đầu")
                    if draft["task_id"] is not None:
                        _reset(draft)
                    draft["task_id"] = resolved
                    draft["values"].pop("dataset_id", None)
                    draft["approved"] = []
            before = json.dumps({"conditions": draft["conditions"], "values": draft["values"]}, sort_keys=True)
            custom_ranges = dict(draft["values"].get("ranges") or {})
            for group in parsed.get("ranges", {}):
                draft["conditions"].pop(group, None)
            for condition in instruction["conditions"]:
                group = CONDITIONS[condition][0] or condition
                draft["conditions"][group] = condition
                custom_ranges.pop(group, None)
            if "ranges" in parsed:
                parsed["ranges"] = {**custom_ranges, **parsed["ranges"]}
            elif custom_ranges:
                draft["values"]["ranges"] = custom_ranges
            else:
                draft["values"].pop("ranges", None)
            draft["values"].update(parsed)
            draft.setdefault("origins", {}).update({key: "user" for key in parsed})
            for group in groups:
                draft["origins"]["condition:" + group] = "user"
            after = json.dumps({"conditions": draft["conditions"], "values": draft["values"]}, sort_keys=True)
            if before != after:
                # A changed design invalidates the previously reviewed final request.
                if instruction["conditions"] or "ranges" in parsed or "dataset_id" in parsed:
                    draft["approved"] = []
                elif set(parsed) <= {"phase_targets"}:
                    draft["approved"] = [x for x in draft["approved"] if x in {"goal", "parameters"}]
                else:
                    draft["approved"] = [x for x in draft["approved"] if x == "goal"]
                draft["pending"] = None
                draft["version"] += 1
            if numeric_error:
                raise ValueError(numeric_error)
            if instruction["intent"] == "defaults":
                draft["delegated"] = True
            if instruction["intent"] == "reject":
                draft["pending"] = None
                state.save(session_id, draft)
                return _answer(draft, "Đã giữ nháp và bỏ đề xuất duyệt hiện tại. Bạn muốn đổi mục tiêu, thông số hay cách lấy mẫu?", action="clarify")
            if instruction["intent"] == "confirm" and draft["stage"] in {"goal", "parameters", "sampling"} and draft.get("pending"):
                draft["approved"] = list(dict.fromkeys([*draft["approved"], draft["stage"]]))
            result = _render(draft, reader, service)
        except CheckpointResolutionError as exc:
            # No source was confirmed: do not save an empty work item or evict
            # a real configuration merely because an ID was mistyped.
            return EvalAnswer(action="clarify", response=str(exc), used_local_model=True,
                              scenario="training_design:checkpoint_lookup", tool_calls=draft["tools"],
                              unknown_checkpoint=exc.code, checkpoint_candidates=exc.candidates)
        except Exception as exc:
            draft["pending"] = None
            result = _answer(draft, f"Chưa thể duyệt chạy: {exc}. Nháp được giữ lại để bạn chỉnh tiếp.", action="clarify")
        state.save(session_id, draft)
        return result


def resume(session_id, decision, reader, service):
    action, sep, token = decision.partition(":")
    if not sep or not token.startswith("td-") or action not in {"approve", "reject"}:
        return None
    with state.LOCK:
        draft = state.for_token(session_id, token)
        pending = draft.get("pending") if draft else None
        if not pending or pending["token"] != token or time() - pending["issued"] > 1800:
            return EvalAnswer(action="clarify", response="Đề xuất train đã đổi hoặc hết hạn. Nháp vẫn còn; hãy yêu cầu xem lại trước khi duyệt.")
        if draft["stage"] in {"submitted", "submitting"}:
            return _answer(draft, "Yêu cầu này đã được xử lý, không queue job lần nữa.", used=False)
        if action == "reject":
            draft["pending"] = None
            state.save(session_id, draft)
            return _answer(draft, "Đã từ chối mục đang đề xuất. Nháp vẫn lưu; bạn có thể sửa tiếp, không có job được tạo.", used=False)
        if pending["section"] != "final":
            draft["approved"] = list(dict.fromkeys([*draft["approved"], pending["section"]]))
            draft["version"] += 1
            result = _render(draft, reader, service, used=False)
            state.save(session_id, draft)
            return result
        # Same rule as POST /shelf-local/jobs/train (`forbid_in_demo`): approving in chat cannot queue GPU work on demo.
        blocked = demo_disabled_reason(getattr(get_settings(), "demo_mode", False))
        if blocked:
            draft["pending"] = None
            state.save(session_id, draft)
            return _answer(draft, f"{blocked}: không queue job train. Nháp vẫn được lưu.", used=False)
        # Revalidate live data and all constraints at approval time. A refreshed
        # proposal is internal here; only the exact accepted body may be submitted.
        accepted = json.dumps(draft["body"], sort_keys=True)
        refreshed = _render(draft, reader, service, used=False)
        if refreshed.action != "read" or draft["stage"] != "final":
            state.save(session_id, draft)
            return refreshed
        if json.dumps(draft.get("body"), sort_keys=True) != accepted:
            state.save(session_id, draft)
            return _answer(draft, "Dữ liệu hoặc cấu hình đã thay đổi. Hãy xem lại đề xuất mới trước khi chạy.", used=False)
        draft["stage"] = "submitting"
        draft["pending"] = pending
        state.save(session_id, draft)
        try:
            job_id = service.submit_train_job(ShelfLocalTrainJobRequest.model_validate(draft["body"]))
        except Exception:
            draft["stage"] = "final"
            state.save(session_id, draft)
            raise
        draft["stage"] = "submitted"
        draft["job_id"] = job_id
        state.save(session_id, draft)
        result = _answer(draft, f"Đã queue job train #{job_id}. Trang hiện tại giữ nguyên; nháp và cấu hình đã duyệt vẫn được lưu.", used=False)
        result.job_id = job_id
        return result
