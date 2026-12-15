import json
from pathlib import Path

import pytest

from src.models.review import ModelMeta, RobotMeta
from src.models.training import StudioInvalidError
from src.services.gate1_service import _check_cameras
from src.services.studio_episodes import StudioEpisodes
from src.services.studio_indexer import StudioIndex
from src.services.studio_jobs import StudioJobs
from src.services.studio_repository import SqliteStudioRepository
from src.services.train_stats import prepare_train_root, remove_train_root
from src.services.training_inputs import DEFAULT_INPUT, STATE, describe_features, prepared_dataset_id
from tests.studio_sample import _lerobot_dataset, make_db, make_sample_tree

DEPTH = "observation.images.camera1_depth"
MAP = "observation.images.counter_map"
OBJECTS = "observation.objects"
BOXES = "observation.object_boxes"


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def multi_input(tmp_path):
    tree = make_sample_tree(tmp_path / "sample")
    paths = tree.paths(make_db(tmp_path / "studio.db"))
    _lerobot_dataset(tree.data_root, "multi", "yellowarm_isaac", 4,
                     ["camera1", "camera1_depth", "counter_map"], [("pick", 3), ("pick", 3)])
    root = paths.datasets / "multi"
    document = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    document["features"][OBJECTS] = {"dtype": "float32", "shape": [2], "names": None}
    document["features"][BOXES] = {"dtype": "float64", "shape": [1], "names": None}
    write_json(root / "meta/info.json", document)
    stats = {key: {stat: [0.1] * document["features"][key]["shape"][0]
                   for stat in ("mean", "std", "min", "max", "q01", "q99")}
             for key in (STATE, "action", OBJECTS, BOXES)}
    write_json(root / "meta/stats.json", stats)
    sources = {
        "schema": "feature-sources/1",
        "sensors": {
            "head_rgb": {"kind": "rgb_camera"}, "head_depth": {"kind": "depth_camera"},
            "joint_encoders": {"kind": "joint_state"}, "sim_ground_truth": {"kind": "privileged"},
        },
        "features": {
            STATE: {"sensors": ["joint_encoders"]},
            DEFAULT_INPUT: {"sensors": ["head_rgb"]},
            DEPTH: {"sensors": ["head_depth"]},
            MAP: {"derived_from": [DEPTH, STATE], "generator": "CounterMemory"},
            OBJECTS: {"sensors": ["sim_ground_truth"]},
            BOXES: {"sensors": ["sim_ground_truth"]},
        },
    }
    write_json(root / "meta/sources.json", sources)
    index = StudioIndex(paths)
    index.reindex()
    return paths, root, document, stats, sources, index


def test_index_and_episode_depth(multi_input):
    paths, _, _, _, _, _ = multi_input
    detail = SqliteStudioRepository(paths).get_dataset("multi")
    features = {feature.key: feature for feature in detail.features}
    assert features[MAP].root_sensors == ["head_depth", "joint_encoders"]
    assert features[OBJECTS].shape == [2]
    assert features[OBJECTS].kind == "vector"
    assert detail.sensors["head_depth"]["kind"] == "depth_camera"
    assert "camera1_depth" in detail.cameras
    reader = StudioEpisodes(paths)
    episode = reader.episode_detail("multi", 0)
    assert episode.videos["camera1_depth"].available


@pytest.mark.parametrize("issue", ["cycle", "missing", "sensor"])
def test_invalid_provenance(multi_input, issue):
    _, _, data, _, sources, _ = multi_input
    if issue == "cycle":
        sources["features"][DEPTH] = {"generator": "Circular", "derived_from": [MAP]}
    elif issue == "missing":
        del sources["features"][OBJECTS]
    else:
        sources["features"][DEPTH] = {"sensors": ["wrong"]}
    with pytest.raises(ValueError, match="sources.json"):
        describe_features(data["features"], sources)


def test_preview_uses_ordered_cache_and_gate_sensors(multi_input):
    paths, _, _, _, _, index = multi_input
    runner = StudioJobs(paths, index, gpu_probe=lambda: None)
    inputs = [DEFAULT_INPUT, MAP, BOXES, OBJECTS]
    preview = runner.preview_train("multi", "groot", inputs=inputs, target="local")
    args = preview["cmd"]
    assert args[args.index("--inputs") + 1] == ",".join(inputs)
    assert prepared_dataset_id("multi", inputs) in args[args.index("--dataset-path") + 1]
    assert prepared_dataset_id("multi", [*inputs[:2], OBJECTS, BOXES]) != prepared_dataset_id("multi", inputs)
    assert preview["params"]["extra_dim"] == 3
    assert preview["params"]["root_sensors"] == ["head_depth", "head_rgb", "joint_encoders", "sim_ground_truth"]
    assert preview["params"]["generators"] == ["CounterMemory"]
    assert runner.preview_train("multi", "groot", target="local")["params"]["inputs"] == [DEFAULT_INPUT]
    with pytest.raises(StudioInvalidError, match="không có đầu vào"):
        runner.preview_train("multi", "groot", inputs=[DEFAULT_INPUT, "observation.bad"], target="local")
    robot = RobotMeta(id="head", sensors={"head_rgb": {"kind": "rgb_camera"}, "head_depth": {"kind": "depth_camera"}})
    meta = ModelMeta(id="run", **preview["params"])
    assert "sim_ground_truth" in _check_cameras(meta, robot).reason
    assert _check_cameras(meta, robot).status == "fail"
    map_preview = runner.preview_train("multi", "groot", inputs=[DEFAULT_INPUT, MAP], target="local")
    check = _check_cameras(ModelMeta(id="map", **map_preview["params"]), robot)
    assert check.status == "warn" and "CounterMemory" in check.reason


def test_lerobot_root_filters_info_and_stats(multi_input, tmp_path):
    _, source, _, stats, _, _ = multi_input
    dest = tmp_path / "train_root"
    prepare_train_root(source, [], dest, stats, inputs=[DEFAULT_INPUT, DEPTH])
    info = json.loads((dest / "meta/info.json").read_text(encoding="utf-8"))
    actual = {key for key in info["features"] if key.startswith("observation.")}
    assert actual == {STATE, DEFAULT_INPUT, DEPTH}
    assert set(json.loads((dest / "meta/stats.json").read_text(encoding="utf-8"))) == {STATE, "action"}
    assert remove_train_root(dest)
    assert (source / "data").is_dir()

@pytest.mark.parametrize("missing", ["video", "stats"])
def test_upload_requires_selected_feature_data(multi_input, tmp_path, missing):
    from zipfile import ZipFile

    from src.services.dataset_upload import DatasetUploadService
    from src.services.task_store import TaskStore

    paths, root, _, stats, _, index = multi_input
    if missing == "stats":
        del stats[OBJECTS]
    archive = tmp_path / "upload.zip"
    with ZipFile(archive, "w") as bundle:
        for path in root.rglob("*"):
            if path.is_file():
                name = path.relative_to(root).as_posix()
                if name == "meta/stats.json":
                    bundle.writestr(name, json.dumps(stats))
                elif missing != "video" or not name.startswith(f"videos/{DEPTH}/"):
                    bundle.write(path, name)
    service = DatasetUploadService(paths, index, TaskStore(paths, index), max_bytes=50 << 20)
    staged = Path(service.incoming_path())
    staged.write_bytes(archive.read_bytes())
    match = DEPTH if missing == "video" else OBJECTS
    with pytest.raises(StudioInvalidError, match=match):
        service.upload(str(staged), dataset_id="broken", task_id="dual_orca_pick", split="train", synthetic=True)


def test_native_prepare_layout_and_bundle_shapes(multi_input, tmp_path, monkeypatch):
    import importlib.util
    import sys
    from types import SimpleNamespace

    import pyarrow as pa
    import pyarrow.parquet as pq

    _, source, info, stats, sources, _ = multi_input
    scripts = Path(__file__).resolve().parents[2] / "apps/Training-Management-Server/scripts"

    def load_script(name):
        spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    prepare = load_script("prepare_groot_native")
    export = load_script("export_groot_native")
    info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    info["features"][MAP]["shape"] = [224, 224, 3]
    records = [{"episode_index": i, "length": 2, **{
        f"videos/{key}/{field}": value
        for key in (DEFAULT_INPUT, MAP)
        for field, value in (("chunk_index", 0), ("file_index", 0), ("from_timestamp", 0))
    }} for i in range(2)]

    def convert_info(_source, output, *_args):
        (output / "meta").mkdir()
        write_json(output / "meta/info.json", info)

    def convert_data(_source, output, episodes, _chunks):
        (output / "data").mkdir()
        for i, _ in enumerate(episodes):
            table = pa.table({OBJECTS: [[1, 2], [3, 4]], BOXES: [[5], [6]]})
            pq.write_table(table, output / f"data/episode-{i}.parquet")

    monkeypatch.setitem(sys.modules, "convert_v3_to_v2", SimpleNamespace(
        validate_local_dataset_version=lambda *_: None,
        load_info=lambda *_: info,
        load_episode_records=lambda *_: records,
        convert_info=convert_info,
        copy_global_stats=lambda _, output: write_json(output / "meta/stats.json", stats),
        convert_tasks=lambda *_: None,
        convert_data=convert_data,
        convert_episodes_metadata=lambda *_: None,
        LEGACY_VIDEO_PATH_TEMPLATE="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    ))
    monkeypatch.setattr(prepare.subprocess, "run", lambda args, **_: Path(args[-1]).touch())
    dest = tmp_path / "prepared"
    prepare.prepare(tmp_path, source, dest, [DEFAULT_INPUT, MAP, BOXES, OBJECTS])
    modality = json.loads((dest / "meta/modality.json").read_text(encoding="utf-8"))
    assert list(modality["video"]) == ["head", "counter_map"]
    assert modality["state"]["extra"]["end"] == 3
    assert pq.read_table(dest / "data/episode-1.parquet")[prepare.EXTRA_COLUMN].to_pylist() == [[5, 1, 2], [6, 3, 4]]
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    write_json(checkpoint / "studio_inputs.json", {"sources": sources})
    manifest = export.manifest_inputs({"cams": ["camera1", "counter_map"], "shapes": [(64, 64, 3), (224, 224, 3)]},
                                      "bench_sim", dest, checkpoint)
    assert [camera["width"] for camera in manifest["cameras"]] == [64, 224]
    assert [part["offset"] for part in manifest["vector_inputs"]] == [0, 1]
    assert manifest["sources"]["features"][MAP]["generator"] == "CounterMemory"
