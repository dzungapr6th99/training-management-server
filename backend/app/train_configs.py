"""Model training config registry: loads built-in JSON templates from `backend/app/train_configs/`
and user/AI-uploaded JSON overrides/additions from `C.TRAIN_CONFIGS` (STUDIO_TRAIN_CONFIGS_DIR).

Each config file defines:
  - model metadata (id, name, vendor, runner, description, base_model)
  - architecture modules (visual / reason / projector / act) with train/freeze CLI flags & VRAM delta
  - training modes (presets with recommended module toggles, VRAM estimate, and default hyperparams)
  - configurable params (tier: basic/advanced, type, min/max, options, cli template, hint)
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from . import config as C

BUILTIN_DIR = Path(__file__).resolve().parent / "train_configs"
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,47}$")
VALID_RUNNERS = {"groot_native", "openpi_native", "lerobot", "external_cmd"}
VALID_PARAM_TYPES = {"int", "float", "bool", "str", "select"}
VALID_TIERS = {"basic", "advanced"}
VALID_ROLES = {"vision", "reason", "projector", "act", "other"}


class InvalidConfig(ValueError):
    """Raised when an uploaded or loaded model training config fails validation."""


def validate_config(data: Any) -> dict[str, Any]:
    """Validate and normalize a model training config dict. Raises InvalidConfig on error."""
    if not isinstance(data, dict):
        raise InvalidConfig("Config phải là một JSON object.")
    cid = str(data.get("id") or "").strip().lower()
    if not ID_RE.match(cid):
        raise InvalidConfig("Trường 'id' phải gồm chữ thường/số/_/- (2–48 ký tự), ví dụ 'groot', 'pi05', 'xiaomi_robotics_0'.")
    name = str(data.get("name") or "").strip()
    if not name:
        raise InvalidConfig("Thiếu trường 'name' (tên hiển thị của model).")
    runner = str(data.get("runner") or "").strip()
    if runner not in VALID_RUNNERS:
        raise InvalidConfig(f"Trường 'runner' phải thuộc {sorted(VALID_RUNNERS)}, nhận được '{runner}'.")

    arch = data.get("architecture") or []
    if not isinstance(arch, list):
        raise InvalidConfig("Trường 'architecture' phải là danh sách module.")
    arch_keys: set[str] = set()
    for i, m in enumerate(arch):
        if not isinstance(m, dict) or not m.get("key") or not m.get("label"):
            raise InvalidConfig(f"architecture[{i}] phải có 'key' và 'label'.")
        role = m.get("role", "other")
        if role not in VALID_ROLES:
            raise InvalidConfig(f"architecture[{i}].role phải thuộc {sorted(VALID_ROLES)}.")
        arch_keys.add(str(m["key"]))

    modes = data.get("modes")
    if not isinstance(modes, list) or not modes:
        raise InvalidConfig("Config phải có ít nhất 1 training mode trong 'modes'.")
    mode_ids: set[str] = set()
    for i, md in enumerate(modes):
        if not isinstance(md, dict) or not md.get("id") or not md.get("name"):
            raise InvalidConfig(f"modes[{i}] phải có 'id' và 'name'.")
        mid = str(md["id"])
        if mid in mode_ids:
            raise InvalidConfig(f"Trùng mode id '{mid}'.")
        mode_ids.add(mid)
        if "modules" in md and not isinstance(md["modules"], dict):
            raise InvalidConfig(f"modes[{i}].modules phải là object.")
        if "defaults" in md and not isinstance(md["defaults"], dict):
            raise InvalidConfig(f"modes[{i}].defaults phải là object.")

    params = data.get("params") or []
    if not isinstance(params, list):
        raise InvalidConfig("Trường 'params' phải là danh sách tham số.")
    seen_p: set[str] = set()
    for i, p in enumerate(params):
        if not isinstance(p, dict) or not p.get("key") or not p.get("label"):
            raise InvalidConfig(f"params[{i}] phải có 'key' và 'label'.")
        pk = str(p["key"])
        if pk in seen_p:
            raise InvalidConfig(f"Trùng tham số '{pk}'.")
        seen_p.add(pk)
        ptype = p.get("type", "str")
        if ptype not in VALID_PARAM_TYPES:
            raise InvalidConfig(f"params[{i}].type phải thuộc {sorted(VALID_PARAM_TYPES)}.")
        tier = p.get("tier", "basic")
        if tier not in VALID_TIERS:
            raise InvalidConfig(f"params[{i}].tier phải thuộc {sorted(VALID_TIERS)}.")
        if ptype == "select" and not isinstance(p.get("options"), list):
            raise InvalidConfig(f"params[{i}] (type='select') phải có danh sách 'options'.")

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


def _builtin_map() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if BUILTIN_DIR.is_dir():
        for p in sorted(BUILTIN_DIR.glob("*.json")):
            cfg = _read_json(p)
            if cfg:
                cfg["_source"] = "builtin"
                cfg["_has_builtin"] = True
                out[cfg["id"]] = cfg
    return out


def _uploaded_map() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if C.TRAIN_CONFIGS.is_dir():
        for p in sorted(C.TRAIN_CONFIGS.glob("*.json")):
            cfg = _read_json(p)
            if cfg:
                cfg["_source"] = "uploaded"
                out[cfg["id"]] = cfg
    return out


def list_configs() -> list[dict[str, Any]]:
    """Return merged list of model training configs (uploaded overrides built-in of same id)."""
    builtins = _builtin_map()
    uploaded = _uploaded_map()
    merged: dict[str, dict[str, Any]] = {}
    for cid, cfg in builtins.items():
        merged[cid] = cfg
    for cid, cfg in uploaded.items():
        cfg["_has_builtin"] = cid in builtins
        merged[cid] = cfg
    # Stable display order: built-in preferred order first, then alphabetical
    order = ["groot", "smolvla", "act", "pi05", "pi0", "xiaomi_robotics_0"]
    rank = {k: i for i, k in enumerate(order)}
    return sorted(merged.values(), key=lambda c: (rank.get(c["id"], 999), c["id"]))


def get_config(cid: str) -> dict[str, Any] | None:
    cid = (cid or "").strip().lower()
    for cfg in list_configs():
        if cfg["id"] == cid:
            return cfg
    return None


def save_config(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and persist an uploaded model training config JSON to C.TRAIN_CONFIGS."""
    cfg = validate_config(data)
    # Strip internal metadata keys before writing to disk
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    C.TRAIN_CONFIGS.mkdir(parents=True, exist_ok=True)
    target = C.TRAIN_CONFIGS / f"{cfg['id']}.json"
    target.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return get_config(cfg["id"]) or cfg


def delete_config(cid: str) -> str | None:
    """Delete an uploaded config. Returns 'restored_builtin' if a built-in remains, 'deleted' if fully removed, None if not found."""
    cid = (cid or "").strip().lower()
    if not ID_RE.match(cid):
        return None
    target = C.TRAIN_CONFIGS / f"{cid}.json"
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
