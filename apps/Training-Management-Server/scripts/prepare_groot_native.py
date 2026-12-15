"""General converter to prepare any local dataset into NVIDIA Isaac-GR00T native format
(meta/modality.json + groot_modality_config.py + frame-accurate episode MP4s) using
NVIDIA's official `Isaac-GR00T/scripts/lerobot_conversion/convert_v3_to_v2.py`."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

EXTRA_COLUMN = "observation.studio_extra"


def add_extra_stats(stats: dict, layout: list[dict]) -> None:
    if not layout:
        return
    parts = [stats[item["key"]] for item in layout]
    shared = set(parts[0]).intersection(*(part.keys() for part in parts[1:])) - {"count"}
    stats[EXTRA_COLUMN] = {name: [v for part in parts for v in part[name]] for name in sorted(shared)}
    if "count" in parts[0]:
        stats[EXTRA_COLUMN]["count"] = parts[0]["count"]


def prepare(repo: Path, source: Path, destination: Path, inputs: list[str] | None = None):
    sys.path.insert(0, str(repo / "scripts/lerobot_conversion"))
    import convert_v3_to_v2 as convert

    if destination.exists():
        raise FileExistsError(destination)
    convert.validate_local_dataset_version(source)
    info = convert.load_info(source)
    features = info["features"]
    video_keys = sorted(k for k, v in features.items() if v.get("dtype") == "video")
    layout = []
    extra_dim = 0
    if inputs is not None:
        if len(set(inputs)) != len(inputs) or any(key not in features for key in inputs):
            raise ValueError(f"Invalid input keys: {inputs}")
        video_keys = [key for key in inputs if key in video_keys]
        for key in inputs:
            if key in video_keys:
                continue
            feature = features[key]
            if key == "observation.state" or feature["dtype"] not in {"float32", "float64"} or len(feature["shape"]) != 1:
                raise ValueError(f"Expected a 1D float feature: {key}")
            layout.append({"key": key, "shape": feature["shape"], "offset": extra_dim})
            extra_dim += feature["shape"][0]
    if not video_keys:
        raise ValueError(f"Dataset {source} has no video features")
    state_dim = int(features["observation.state"]["shape"][0])
    action_dim = int(features["action"]["shape"][0])

    shapes = {key: features[key]["shape"] for key in video_keys} if inputs is not None else {}
    episodes = convert.load_episode_records(source)
    chunks = info.get("chunks_size", 1000)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        output = Path(staging) / "dataset"
        output.mkdir()
        convert.convert_info(source, output, episodes, video_keys)
        convert.copy_global_stats(source, output)
        convert.convert_tasks(source, output)
        convert.convert_data(source, output, episodes, chunks)
        convert.convert_episodes_metadata(output, episodes)
        if inputs is not None:
            info_path = output / "meta/info.json"
            prepared_info = json.loads(info_path.read_text(encoding="utf-8"))
            prepared_features = prepared_info["features"]
            keep = {"observation.state", *video_keys}
            prepared_info["features"] = {
                key: feature for key, feature in prepared_features.items()
                if not key.startswith("observation.") or key in keep
            }
            if layout:
                import numpy as np
                import pyarrow as pa
                import pyarrow.parquet as pq

                prepared_info["features"][EXTRA_COLUMN] = {"dtype": "float32", "shape": [extra_dim], "names": None}
                for path in (output / "data").rglob("*.parquet"):
                    table = pq.read_table(path)
                    scene = np.concatenate([
                        np.asarray(table[item["key"]].to_pylist(), dtype=np.float32) for item in layout
                    ], axis=1)
                    values = pa.FixedSizeListArray.from_arrays(pa.array(scene.ravel()), extra_dim)
                    pq.write_table(table.append_column(EXTRA_COLUMN, values), path)
                stats_path = output / "meta/stats.json"
                stats = json.loads(stats_path.read_text(encoding="utf-8"))
                add_extra_stats(stats, layout)
                stats_path.write_text(json.dumps(stats), encoding="utf-8")
            info_path.write_text(json.dumps(prepared_info, indent=2), encoding="utf-8")
            (output / "meta/studio_inputs.json").write_text(json.dumps({
                "inputs": inputs, "vector_inputs": layout, "extra_dim": extra_dim,
                "state_dim": state_dim, "video_shapes": shapes,
            }), encoding="utf-8")
            if (source / "meta/sources.json").is_file():
                import shutil
                shutil.copyfile(source / "meta/sources.json", output / "meta/sources.json")
        for episode in episodes:
            idx = int(episode["episode_index"])
            for vk in video_keys:
                prefix = f"videos/{vk}/"
                src = source / info["video_path"].format(
                    video_key=vk,
                    chunk_index=episode[prefix + "chunk_index"],
                    file_index=episode[prefix + "file_index"],
                )
                dst = output / convert.LEGACY_VIDEO_PATH_TEMPLATE.format(
                    video_key=vk, episode_chunk=idx // chunks, episode_index=idx
                )
                dst.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["ffmpeg", "-loglevel", "error", "-nostdin", "-ss", str(episode[prefix + "from_timestamp"]),
                     "-threads", "3", "-i", str(src), "-frames:v", str(episode["length"]),
                     "-an", "-c:v", "libx264", "-threads", "4", "-preset", "ultrafast", "-crf", "0", str(dst)],
                    check=True,
                )
        cam_map = {}
        cam_names = []
        for i, vk in enumerate(video_keys):
            short = "head" if len(video_keys) == 1 else vk.split(".")[-1]
            if inputs is not None:
                short = "head" if vk == "observation.images.camera1" else vk.split(".")[-1]
            if short in cam_map and inputs is not None:
                raise ValueError(f"Duplicate camera alias {short}")
            if short in cam_map:
                short = f"cam_{i}"
            cam_map[short] = {"original_key": vk}
            cam_names.append(short)
        modality = {
            "state": {"joints": {"start": 0, "end": state_dim}},
            "action": {"joints": {"start": 0, "end": action_dim}},
            "video": cam_map,
            "annotation": {"human.task_description": {"original_key": "task_index"}},
        }
        if layout:
            modality["state"]["extra"] = {"start": 0, "end": extra_dim, "original_key": EXTRA_COLUMN}
        (output / "meta/modality.json").write_text(json.dumps(modality, indent=2), encoding="utf-8")
        mod_py = f'''"""Auto-generated NVIDIA GR00T NEW_EMBODIMENT modality config ({state_dim}-D state, {action_dim}-D action)."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

register_modality_config({{
    "video": ModalityConfig(delta_indices=[0], modality_keys={cam_names!r}),
    "state": ModalityConfig(delta_indices=[0], modality_keys={list(modality["state"])!r}),
    "action": ModalityConfig(delta_indices=list(range(16)), modality_keys=["joints"], action_configs=[
        ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
    ]),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}}, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
'''
        (output / "groot_modality_config.py").write_text(mod_py, encoding="utf-8")
        output.rename(destination)
    print(f"[prepare_groot_native] Done -> {destination}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("repo", "source", "destination"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--inputs", help="Comma-separated feature keys")
    a = ap.parse_args()
    prepare(a.repo, a.source, a.destination, a.inputs.split(",") if a.inputs else None)
