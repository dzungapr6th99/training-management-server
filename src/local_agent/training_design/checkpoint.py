"""Read a continuation source and its recorded settings without submitting training."""

import json

from src.local_agent.checkpoint_lookup import checkpoint_codes, exact_aliases, find_similar_checkpoints
from src.services.shelf_local import filter_ranges


class CheckpointResolutionError(ValueError):
    """An unresolved source is a clarification, not a new training draft."""

    def __init__(self, message, code=None, candidates=()):
        super().__init__(message)
        self.code = code
        self.candidates = list(candidates)


def read_source(question, reader, service, *, fallback_id=None):
    codes = checkpoint_codes(question)
    if len(codes) > 1:
        raise CheckpointResolutionError("Bạn muốn train tiếp từ checkpoint nào? Hãy chọn một ID")
    code = codes[0] if codes else fallback_id
    if not code:
        raise CheckpointResolutionError("Bạn muốn train tiếp từ checkpoint nào? Hãy mở trang checkpoint hoặc nhập ID đầy đủ")
    catalog = [m.id for m in reader.list_models()]
    matches = [code] if code in catalog else exact_aliases(code, catalog)
    if len(matches) != 1:
        close = matches or find_similar_checkpoints(code, catalog)
        raise CheckpointResolutionError(f"Không xác nhận được checkpoint '{code}'. " + (
            "Các ID gần đúng: " + ", ".join(close) + ". Hãy xác nhận một ID; chưa tự đổi checkpoint"
            if close else "Không tìm thấy ID phù hợp trong app"), code, close)
    detail = reader.get_model(matches[0])
    if detail is None or not detail.model.path:
        raise ValueError("Checkpoint không còn khả dụng để train tiếp")
    model = detail.model
    dataset = reader.get_dataset(model.dataset_id) if model.dataset_id else None
    if dataset is None or not dataset.task_id or dataset.robot_id != model.robot_id:
        raise ValueError("Chưa xác nhận được task/dataset đúng robot của checkpoint")
    root = service.paths.require_root().resolve()
    path = (root / model.path).resolve()
    if not path.is_relative_to(root) or not path.is_dir():
        raise ValueError("Đường dẫn checkpoint không khả dụng trong kho model của app")
    config = {}
    config_path = path / "train_config.json"
    if config_path.is_file() and config_path.resolve().is_relative_to(root):
        config = json.loads(config_path.read_text(encoding="utf-8"))
    params = service._train_job_params(model.id)
    values = {"init_model_id": model.id, "dataset_id": dataset.id, "model_type": model.model_type}
    run = detail.run
    for key, fallback in {"steps": run.steps if run else None,
                          "batch_size": run.batch_size if run else None}.items():
        value = config.get(key, fallback)
        if value is not None:
            values[key] = value
    for key in ("seed", "save_freq"):
        if config.get(key) is not None:
            values[key] = config[key]
    lr = params.get("lr", (config.get("optimizer") or {}).get("lr"))
    if lr is not None:
        values["lr"] = lr
    for key in ("validation_holdout", "validation_dataset_id"):
        if params.get(key) is not None:
            values[key] = params[key]
    flt = params.get("filter") or {}
    ranges = flt.get("ranges") or service._train_ranges(model.id)
    metadata = {}
    if ranges:
        values["ranges"] = filter_ranges(ranges)
        metadata = {"ranges": ranges, "ignored_groups": sorted(set(ranges) - set(values["ranges"]))}
    for source, target in (("demos", "demos"), ("seed", "seed"), ("gap", "gap")):
        if flt.get(source) is not None:
            values[target] = flt[source]
    sampling = params.get("phase_sampling") or flt.get("phase_sampling") or {}
    targets = sampling.get("targets")
    if targets:
        values["phase_targets"] = targets
    return {"task_id": dataset.task_id, "values": values, "metadata": metadata,
            "missing": [key for key in ("steps", "batch_size", "lr") if key not in values]}
