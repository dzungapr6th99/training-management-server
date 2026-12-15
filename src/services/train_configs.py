"""Model training config registry: loads built-in JSON templates from `backend/app/train_configs/`
and user/AI-uploaded JSON overrides/additions from `(paths.require_db().parent / 'train_configs')` (STUDIO_TRAIN_CONFIGS_DIR).

Each config file defines:
  - model metadata (id, name, vendor, runner, description, base_model)
  - architecture modules (visual / reason / projector / act) with train/freeze CLI flags & VRAM delta
  - training modes (presets with recommended module toggles, VRAM estimate, and default hyperparams)
  - configurable params (tier: basic/advanced, type, min/max, options, cli template, hint)
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from src.services.studio_db import StudioPaths

BUILTIN_DIR = Path(__file__).resolve().parents[2] / "apps/Training-Management-Server/backend/app/train_configs"
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,47}$")
VALID_RUNNERS = {"groot_native", "openpi_native", "lerobot", "external_cmd"}
VALID_PARAM_TYPES = {"int", "float", "bool", "str", "select"}
VALID_TIERS = {"basic", "advanced"}
VALID_ROLES = {"vision", "reason", "projector", "act", "other"}


class InvalidConfigError(ValueError):
    """Raised when an uploaded or loaded model training config fails validation."""


def validate_config(data: Any) -> dict[str, Any]:
    """Validate and normalize a model training config dict. Raises InvalidConfigError on error."""
    if not isinstance(data, dict):
        raise InvalidConfigError("Config phải là một JSON object.")
    cid = str(data.get("id") or "").strip().lower()
    if not ID_RE.match(cid):
        raise InvalidConfigError(
            "Trường 'id' phải gồm chữ thường/số/_/- (2–48 ký tự), ví dụ 'groot', 'pi05', 'xiaomi_robotics_0'."
        )
    name = str(data.get("name") or "").strip()
    if not name:
        raise InvalidConfigError("Thiếu trường 'name' (tên hiển thị của model).")
    runner = str(data.get("runner") or "").strip()
    if runner not in VALID_RUNNERS:
        raise InvalidConfigError(f"Trường 'runner' phải thuộc {sorted(VALID_RUNNERS)}, nhận được '{runner}'.")

    arch = data.get("architecture") or []
    if not isinstance(arch, list):
        raise InvalidConfigError("Trường 'architecture' phải là danh sách module.")
    arch_keys: set[str] = set()
    for i, m in enumerate(arch):
        if not isinstance(m, dict) or not m.get("key") or not m.get("label"):
            raise InvalidConfigError(f"architecture[{i}] phải có 'key' và 'label'.")
        role = m.get("role", "other")
        if role not in VALID_ROLES:
            raise InvalidConfigError(f"architecture[{i}].role phải thuộc {sorted(VALID_ROLES)}.")
        arch_keys.add(str(m["key"]))

    modes = data.get("modes")
    if not isinstance(modes, list) or not modes:
        raise InvalidConfigError("Config phải có ít nhất 1 training mode trong 'modes'.")
    mode_ids: set[str] = set()
    for i, md in enumerate(modes):
        if not isinstance(md, dict) or not md.get("id") or not md.get("name"):
            raise InvalidConfigError(f"modes[{i}] phải có 'id' và 'name'.")
        mid = str(md["id"])
        if mid in mode_ids:
            raise InvalidConfigError(f"Trùng mode id '{mid}'.")
        mode_ids.add(mid)
        if "modules" in md and not isinstance(md["modules"], dict):
            raise InvalidConfigError(f"modes[{i}].modules phải là object.")
        if "defaults" in md and not isinstance(md["defaults"], dict):
            raise InvalidConfigError(f"modes[{i}].defaults phải là object.")

    params = data.get("params") or []
    if not isinstance(params, list):
        raise InvalidConfigError("Trường 'params' phải là danh sách tham số.")
    seen_p: set[str] = set()
    for i, p in enumerate(params):
        if not isinstance(p, dict) or not p.get("key") or not p.get("label"):
            raise InvalidConfigError(f"params[{i}] phải có 'key' và 'label'.")
        pk = str(p["key"])
        if pk in seen_p:
            raise InvalidConfigError(f"Trùng tham số '{pk}'.")
        seen_p.add(pk)
        ptype = p.get("type", "str")
        if ptype not in VALID_PARAM_TYPES:
            raise InvalidConfigError(f"params[{i}].type phải thuộc {sorted(VALID_PARAM_TYPES)}.")
        tier = p.get("tier", "basic")
        if tier not in VALID_TIERS:
            raise InvalidConfigError(f"params[{i}].tier phải thuộc {sorted(VALID_TIERS)}.")
        if ptype == "select" and not isinstance(p.get("options"), list):
            raise InvalidConfigError(f"params[{i}] (type='select') phải có danh sách 'options'.")

    out = copy.deepcopy(data)
    out["schema_version"] = int(out.get("schema_version") or 1)
    out["id"] = cid
    out["name"] = name
    out["runner"] = runner
    out["vendor"] = str(out.get("vendor") or "").strip()
    out["description"] = str(out.get("description") or "").strip()
    out["base_vram_gib"] = float(out.get("base_vram_gib") or 4.0)
    out["architecture"] = arch
    out["modes"] = modes
    out["params"] = params
    out["extra_args"] = [str(x) for x in (out.get("extra_args") or [])]
    out["dataset_rules"] = out.get("dataset_rules") if isinstance(out.get("dataset_rules"), dict) else {}
    out["base_model"] = out.get("base_model") if isinstance(out.get("base_model"), dict) else {}
    return out


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        return validate_config(raw)
    except Exception:
        return None


def _lerobot_act_config() -> dict[str, Any]:
    """Cấu hình ACT chạy qua LeRobot (`--policy.type=act`), tương thích cả Local GPU lẫn Colab A100 của `src/`."""
    return validate_config(
        {
            "schema_version": 1,
            "id": "act",
            "name": "ACT (Action Chunking with Transformers · LeRobot)",
            "vendor": "LeRobot / Stanford ALOHA",
            "runner": "lerobot",
            "description": (
                "Huấn luyện ACT trực tiếp qua LeRobot (--policy.type=act): ResNet + Conditional VAE + Transformer. "
                "Chạy đồng nhất trên cả GPU Local và Google Colab A100."
            ),
            "base_model": {
                "policy_type": "act",
                "label": "scratch (lerobot defaults)",
            },
            "base_vram_gib": 3.0,
            "architecture": [
                {
                    "key": "vision",
                    "label": "Vision Backbone (ResNet18 / ResNet34)",
                    "role": "vision",
                    "vram_gib": 1.0,
                },
                {
                    "key": "cvae_transformer",
                    "label": "Act / CVAE + Action Transformer",
                    "role": "act",
                    "vram_gib": 1.5,
                },
            ],
            "modes": [
                {
                    "id": "standard_act",
                    "name": "Standard ACT (chunk=100 · Khuyên dùng)",
                    "description": "Cấu hình chuẩn ACT trên LeRobot: chunk_size=100, kl_weight=10, batch_size=8.",
                    "recommended": True,
                    "modules": {"vision": True, "cvae_transformer": True},
                    "vram_est_gib": 5.5,
                    "defaults": {
                        "steps": 20000,
                        "smoke_steps": 200,
                        "batch_size": 8,
                        "lr": 0.00001,
                        "save_steps": 5000,
                        "chunk_size": 100,
                        "n_action_steps": 100,
                        "kl_weight": 10.0,
                        "hidden_dim": 512,
                        "dim_feedforward": 3200,
                        "backbone": "resnet18",
                        "num_workers": 4,
                    },
                },
                {
                    "id": "short_chunk_50",
                    "name": "Fast Reactive ACT (chunk=50)",
                    "description": "Giảm chunk_size xuống 50 cho các tác vụ vật thể thay đổi vị trí nhanh.",
                    "recommended": False,
                    "modules": {"vision": True, "cvae_transformer": True},
                    "vram_est_gib": 5.0,
                    "defaults": {
                        "steps": 20000,
                        "smoke_steps": 200,
                        "batch_size": 8,
                        "lr": 0.00001,
                        "save_steps": 5000,
                        "chunk_size": 50,
                        "n_action_steps": 50,
                        "kl_weight": 10.0,
                        "hidden_dim": 512,
                        "dim_feedforward": 3200,
                        "backbone": "resnet18",
                        "num_workers": 4,
                    },
                },
                {
                    "id": "a100_high_batch",
                    "name": "A100 Fast Train (batch=32 · 40/80 GB)",
                    "description": "Tận dụng VRAM lớn của A100 (Local hoặc Colab) với batch_size=32 giúp hội tụ nhanh và mượt hơn.",
                    "recommended": False,
                    "modules": {"vision": True, "cvae_transformer": True},
                    "vram_est_gib": 14.0,
                    "defaults": {
                        "steps": 30000,
                        "smoke_steps": 200,
                        "batch_size": 32,
                        "lr": 0.00002,
                        "save_steps": 5000,
                        "chunk_size": 100,
                        "n_action_steps": 100,
                        "kl_weight": 10.0,
                        "hidden_dim": 512,
                        "dim_feedforward": 3200,
                        "backbone": "resnet18",
                        "num_workers": 8,
                    },
                },
            ],
            "params": [
                {"key": "steps", "label": "Steps", "type": "int", "tier": "basic", "min": 1, "max": 200000, "cli": "--steps={v}", "hint": "Số bước huấn luyện (chuẩn 20k–40k steps)."},
                {"key": "batch_size", "label": "Batch size", "type": "int", "tier": "basic", "min": 1, "max": 64, "cli": "--batch_size={v}", "hint": "8 cho GPU 16 GB, 32 cho A100."},
                {"key": "lr", "label": "Learning rate", "type": "float", "tier": "basic", "min": 0.000001, "max": 0.001, "step": 0.000005, "cli": "--policy.optimizer_lr={v}", "hint": "Mặc định chuẩn ACT: 1e-5."},
                {"key": "save_steps", "label": "Save freq", "type": "int", "tier": "basic", "min": 1, "max": 200000, "cli": "--save_freq={v}", "hint": "Chu kỳ lưu checkpoint."},
                {"key": "chunk_size", "label": "Chunk size", "type": "int", "tier": "basic", "min": 1, "max": 200, "cli": "--policy.chunk_size={v}", "hint": "Số bước action dự đoán mỗi lần (chuẩn 100)."},
                {"key": "n_action_steps", "label": "n_action_steps", "type": "int", "tier": "advanced", "min": 1, "max": 200, "cli": "--policy.n_action_steps={v}", "hint": "Số bước thực thi trước khi re-plan."},
                {"key": "kl_weight", "label": "KL weight", "type": "float", "tier": "advanced", "min": 0.1, "max": 100.0, "cli": "--policy.kl_weight={v}", "hint": "Trọng số KL divergence của CVAE (chuẩn 10)."},
                {"key": "hidden_dim", "label": "dim_model", "type": "int", "tier": "advanced", "min": 128, "max": 1024, "cli": "--policy.dim_model={v}", "hint": "Kích thước ẩn của Transformer (chuẩn 512)."},
                {"key": "dim_feedforward", "label": "dim_feedforward", "type": "int", "tier": "advanced", "min": 512, "max": 8192, "cli": "--policy.dim_feedforward={v}", "hint": "Chiều FFN của Transformer (chuẩn 3200)."},
                {"key": "backbone", "label": "Vision backbone", "type": "select", "tier": "advanced", "options": ["resnet18", "resnet34"], "cli": "--policy.vision_backbone={v}", "hint": "Mạng trích xuất đặc trưng ảnh."},
                {"key": "num_workers", "label": "Data workers", "type": "int", "tier": "advanced", "min": 0, "max": 16, "cli": "--num_workers={v}", "hint": "Số worker đọc dữ liệu."},
            ],
            "extra_args": [],
            "dataset_rules": {},
        }
    )


def _turbovla_config() -> dict[str, Any]:
    """Cấu hình TurboVLA (DINOv3 + BERT + Action Head) của `src/`."""
    return validate_config(
        {
            "schema_version": 1,
            "id": "turbovla",
            "name": "TurboVLA (DINOv3 + BERT)",
            "vendor": "Studio VLA",
            "runner": "lerobot",
            "description": "Policy VLA gọn nhẹ dùng encoder nền DINOv3 + BERT đóng băng, huấn luyện tầng fusion và action head.",
            "base_model": {
                "policy_type": "turbovla",
                "label": "pretrained encoders (DINOv3 + BERT), fusion + head from scratch",
            },
            "base_vram_gib": 5.0,
            "architecture": [
                {"key": "vision", "label": "Vision Encoder (DINOv3 ViT-B/16)", "role": "vision", "vram_gib": 2.0},
                {"key": "language", "label": "Language Encoder (BERT)", "role": "reason", "vram_gib": 1.0},
                {"key": "head", "label": "Fusion + Action Head", "role": "act", "vram_gib": 2.0},
            ],
            "modes": [
                {
                    "id": "standard",
                    "name": "Standard TurboVLA (Khuyên dùng)",
                    "description": "Huấn luyện tầng fusion + action head trên DINOv3 + BERT nền.",
                    "recommended": True,
                    "modules": {"vision": False, "language": False, "head": True},
                    "vram_est_gib": 7.0,
                    "defaults": {"steps": 20000, "smoke_steps": 200, "batch_size": 16, "lr": 0.0001, "save_steps": 5000, "num_workers": 4},
                },
                {
                    "id": "a100_large_batch",
                    "name": "A100 Large Batch (batch=64)",
                    "description": "Tăng tốc độ hội tụ trên GPU A100 với batch_size=64.",
                    "recommended": False,
                    "modules": {"vision": False, "language": False, "head": True},
                    "vram_est_gib": 16.0,
                    "defaults": {"steps": 30000, "smoke_steps": 200, "batch_size": 64, "lr": 0.0002, "save_steps": 5000, "num_workers": 8},
                },
            ],
            "params": [
                {"key": "steps", "label": "Steps", "type": "int", "tier": "basic", "min": 1, "max": 200000, "cli": "--steps={v}", "hint": "Số bước huấn luyện."},
                {"key": "batch_size", "label": "Batch size", "type": "int", "tier": "basic", "min": 1, "max": 64, "cli": "--batch_size={v}", "hint": "16 mặc định, 64 trên A100."},
                {"key": "lr", "label": "Learning rate", "type": "float", "tier": "basic", "min": 0.000001, "max": 0.01, "step": 0.00001, "cli": "--policy.optimizer_lr={v}", "hint": "Mặc định 1e-4."},
                {"key": "save_steps", "label": "Save freq", "type": "int", "tier": "basic", "min": 1, "max": 200000, "cli": "--save_freq={v}", "hint": "Chu kỳ lưu checkpoint."},
                {"key": "num_workers", "label": "Data workers", "type": "int", "tier": "advanced", "min": 0, "max": 16, "cli": "--num_workers={v}", "hint": "Số worker đọc dữ liệu."},
            ],
            "extra_args": [],
            "dataset_rules": {},
        }
    )


def _builtin_map() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if BUILTIN_DIR.is_dir():
        for p in [*sorted(BUILTIN_DIR.glob("*.json")), *sorted(Path(__file__).with_name("policy_presets").glob("*.json"))]:
            cfg = _read_json(p)
            if cfg:
                cfg["_source"] = "builtin"
                cfg["_has_builtin"] = True
                out[cfg["id"]] = cfg
    if not os.environ.get("STUDIO_ACT_REPO", "").strip():
        act_cfg = _lerobot_act_config()
        act_cfg["_source"] = "builtin"
        act_cfg["_has_builtin"] = True
        out["act"] = act_cfg
    tv_cfg = _turbovla_config()
    tv_cfg["_source"] = "builtin"
    tv_cfg["_has_builtin"] = True
    out.setdefault("turbovla", tv_cfg)
    return out


def _uploaded_map(paths: StudioPaths) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if (paths.require_db().parent / "train_configs").is_dir():
        for p in sorted((paths.require_db().parent / "train_configs").glob("*.json")):
            cfg = _read_json(p)
            if cfg:
                cfg["_source"] = "uploaded"
                out[cfg["id"]] = cfg
    return out


def list_configs(paths: StudioPaths) -> list[dict[str, Any]]:
    """Return merged list of model training configs (uploaded overrides built-in of same id)."""
    builtins = _builtin_map()
    uploaded = _uploaded_map(paths)
    merged: dict[str, dict[str, Any]] = {}
    for cid, cfg in builtins.items():
        merged[cid] = cfg
    for cid, cfg in uploaded.items():
        cfg["_has_builtin"] = cid in builtins
        merged[cid] = cfg
    # Stable display order: built-in preferred order first, then alphabetical
    order = ["groot", "smolvla", "act", "turbovla", "pi05", "pi0", "xiaomi_robotics_0"]
    rank = {k: i for i, k in enumerate(order)}
    return sorted(merged.values(), key=lambda c: (rank.get(c["id"], 999), c["id"]))


def get_config(paths: StudioPaths, cid: str) -> dict[str, Any] | None:
    cid = (cid or "").strip().lower()
    for cfg in list_configs(paths):
        if cfg["id"] == cid:
            return cfg
    return None


def save_config(paths: StudioPaths, data: dict[str, Any], *, trusted: bool = False) -> dict[str, Any]:
    """Validate and persist an uploaded model training config JSON to (paths.require_db().parent / 'train_configs')."""
    cfg = validate_config(data)
    if not trusted:
        builtin = _builtin_map().get(cfg["id"])
        execution_fields = ("runner", "base_model", "architecture", "params", "extra_args", "modes")
        if builtin is None or any(cfg[key] != builtin[key] for key in execution_fields):
            raise InvalidConfigError("An administrator is required to change executable training templates")
    # Strip internal metadata keys before writing to disk
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    (paths.require_db().parent / "train_configs").mkdir(parents=True, exist_ok=True)
    target = (paths.require_db().parent / "train_configs") / f"{cfg['id']}.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as stream:
        tmp = Path(stream.name)
        json.dump(clean, stream, ensure_ascii=False, indent=2)
    try:
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return get_config(paths, cfg["id"]) or cfg


def delete_config(paths: StudioPaths, cid: str) -> str | None:
    """Delete an uploaded config. Returns 'restored_builtin' if a built-in remains, 'deleted' if fully removed, None if not found."""
    cid = (cid or "").strip().lower()
    if not ID_RE.match(cid):
        return None
    target = (paths.require_db().parent / "train_configs") / f"{cid}.json"
    if not target.is_file():
        return None
    target.unlink()
    return "restored_builtin" if cid in _builtin_map() else "deleted"


def estimate_vram(cfg: dict[str, Any], mode_id: str | None, modules: dict[str, bool] | None) -> float:
    """Estimate required VRAM (GiB) for a config + selected mode/module toggles."""
    modes = {m["id"]: m for m in cfg.get("modes", [])}
    md = modes.get(mode_id or "")
    if md and not modules and md.get("vram_est_gib") is not None:
        return float(md["vram_est_gib"])
    active = modules if modules is not None else (md.get("modules") if md else {})
    total = float(cfg.get("base_vram_gib") or 4.0)
    for mod in cfg.get("architecture", []):
        if active.get(mod["key"]):
            total += float(mod.get("vram_gib") or 0.0)
    return round(total, 1)
