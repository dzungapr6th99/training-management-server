from __future__ import annotations

import hashlib
import json
from pathlib import Path

IMAGE_PREFIX = "observation.images."
STATE = "observation.state"
DEFAULT_INPUT = IMAGE_PREFIX + "camera1"
LINEAGE_FIELDS = ("inputs", "root_sensors", "generators", "unknown_inputs", "extra_dim", "sources")


def describe_features(features: dict, sources: dict | None) -> tuple[list[dict], dict]:
    observations = {k: v for k, v in features.items() if k.startswith("observation.")}
    if sources is None:
        sensors = {"joint_encoders": {"kind": "joint_state"}}
        provenance = {STATE: {"sensors": ["joint_encoders"]}}
        for key in observations:
            if key.startswith(IMAGE_PREFIX):
                sensor = key.removeprefix(IMAGE_PREFIX)
                sensors[sensor] = {"kind": "camera"}
                provenance[key] = {"sensors": [sensor]}
    else:
        if not isinstance(sources, dict) or sources.get("schema") != "feature-sources/1":
            raise ValueError("meta/sources.json: schema phải là feature-sources/1")
        sensors, provenance = sources.get("sensors"), sources.get("features")
        if not isinstance(sensors, dict) or not isinstance(provenance, dict):
            raise ValueError("meta/sources.json: thiếu sensors hoặc features")
        if any(not isinstance(sensor, dict) or not isinstance(sensor.get("kind"), str) for sensor in sensors.values()):
            raise ValueError("meta/sources.json: sensor phải có kind")
        if set(provenance) != set(observations):
            raise ValueError(f"meta/sources.json: feature không khớp info.json: {sorted(set(provenance) ^ set(observations))}")

    resolved = {}

    def resolve(key, visiting):
        if key in resolved:
            return resolved[key]
        if key in visiting:
            raise ValueError(f"meta/sources.json: vòng lặp derived_from tại {key}")
        source = provenance.get(key, {})
        if not isinstance(source, dict):
            raise ValueError(f"meta/sources.json: nguồn không hợp lệ cho {key}")
        direct = source.get("sensors")
        parents = source.get("derived_from")
        if sources is not None and ((direct is None) == (parents is None)):
            raise ValueError(f"meta/sources.json: {key} cần sensors hoặc derived_from")
        generators = set()
        roots = set()
        unknown = direct is None and parents is None
        if direct is not None:
            if not isinstance(direct, list) or not direct or any(not isinstance(k, str) or k not in sensors for k in direct):
                raise ValueError(f"meta/sources.json: sensor không hợp lệ cho {key}")
            roots.update(direct)
        if parents is not None:
            generator = source.get("generator")
            if (not isinstance(parents, list) or not parents
                or any(not isinstance(k, str) or k not in observations for k in parents)
                or not isinstance(generator, str) or not generator.strip()):
                raise ValueError(f"meta/sources.json: derived_from/generator không hợp lệ cho {key}")
            generators.add(generator)
            for parent in parents:
                parent_roots, parent_generators, parent_unknown = resolve(parent, visiting | {key})
                roots.update(parent_roots)
                generators.update(parent_generators)
                unknown |= parent_unknown
        resolved[key] = roots, generators, unknown
        return resolved[key]

    result = []
    for key, feature in observations.items():
        roots, generators, unknown = resolve(key, set())
        shape = feature.get("shape")
        dtype = feature.get("dtype")
        if not isinstance(shape, (list, tuple)) or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError(f"info.json: shape không hợp lệ cho {key}")
        if dtype == "video" and len(shape) == 3 and shape[-1] == 3:
            kind = "video"
        elif dtype in {"float32", "float64"} and len(shape) == 1:
            kind = "vector"
        elif sources is None:
            continue  # Existing datasets can have non-selectable observation metadata.
        else:
            raise ValueError(f"info.json: kiểu dữ liệu không hỗ trợ cho {key}")
        result.append({
            **provenance.get(key, {}), "key": key, "kind": kind, "shape": list(shape),
            "root_sensors": sorted(roots), "generators": sorted(generators), "unknown_source": unknown,
        })
    return result, sensors


def feature_key(name: str) -> str:
    return name if name.startswith("observation.") else IMAGE_PREFIX + name


def filter_features(info: dict, inputs: list[str]) -> None:
    chosen = set(inputs) | {STATE}
    info["features"] = {key: feature for key, feature in info["features"].items()
                        if not key.startswith("observation.") or key in chosen}


def prepared_dataset_id(dataset_id: str, inputs: list[str] | None) -> str:
    if not inputs or inputs == [DEFAULT_INPUT]:
        return dataset_id
    digest = hashlib.sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()[:16]
    return f"{dataset_id}__{digest}"


def model_input_metadata(root: Path | None, model: dict) -> dict:
    if root is None:
        return {}
    run = model.get("run_id")
    candidates = [root / model["path"] / "studio_inputs.json"] if model.get("path") else []
    if run:
        candidates.extend([
            root / "outputs" / f"{run}.studio_inputs.json",
            root / "results" / f"train_{run}.json",
        ])
    for path in candidates:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("inputs"):
                return {key: data[key] for key in LINEAGE_FIELDS if key in data}
    return {}


def robot_sensor_ids(robot: dict) -> set[str]:
    from src.services.studio_db import jload

    cameras = robot.get("cameras") or []
    if isinstance(cameras, str):
        cameras = jload(cameras, [])
    sensors = robot.get("sensors") or {}
    if isinstance(sensors, str):
        sensors = jload(sensors, {})
    return {"joint_encoders", *cameras, *(key for key, spec in sensors.items() if spec.get("kind") != "privileged")}
