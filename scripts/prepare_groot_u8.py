"""Run with NVIDIA's scripts/lerobot_conversion environment to prepare the Studio U8 dataset."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare(repo, source, destination):
    sys.path.insert(0, str(repo / "scripts/lerobot_conversion"))
    import convert_v3_to_v2 as convert

    if destination.exists():
        raise FileExistsError(destination)
    convert.validate_local_dataset_version(source)
    info = convert.load_info(source)
    video_key = "observation.images.camera1"
    features = info["features"]
    act_shape = tuple(features["action"]["shape"])
    st_shape = tuple(features["observation.state"]["shape"])
    vid_keys = [k for k, v in features.items() if v.get("dtype") == "video"]
    if act_shape != (44,) or st_shape != (44,) or vid_keys != [video_key]:
        raise ValueError(f"Expected U8 head camera and 44-D state/action, got state={st_shape}, action={act_shape}, videos={vid_keys}")
    episodes = convert.load_episode_records(source)
    if len(episodes) != info["total_episodes"] or sum(e["length"] for e in episodes) != info["total_frames"]:
        raise ValueError("Episode and frame counts disagree with info.json")
    chunks = info.get("chunks_size", 1000)
    destination.parent.mkdir(parents=True, exist_ok=True)
    total_ep = len(episodes)
    print(f"[prepare_groot_u8] Converting {total_ep} episodes ({info['total_frames']} frames) -> {destination}", flush=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        output = Path(staging) / "dataset"
        output.mkdir()
        convert.convert_info(source, output, episodes, [video_key])
        convert.copy_global_stats(source, output)
        convert.convert_tasks(source, output)
        convert.convert_data(source, output, episodes, chunks)
        convert.convert_episodes_metadata(output, episodes)
        for i, episode in enumerate(episodes, 1):
            idx = int(episode["episode_index"])
            prefix = f"videos/{video_key}/"
            src = source / info["video_path"].format(
                video_key=video_key,
                chunk_index=episode[prefix + "chunk_index"],
                file_index=episode[prefix + "file_index"],
            )
            dst = output / convert.LEGACY_VIDEO_PATH_TEMPLATE.format(
                video_key=video_key, episode_chunk=idx // chunks, episode_index=idx
            )
            dst.parent.mkdir(parents=True, exist_ok=True)
            # Stream copy can prepend frames when an episode starts between keyframes.
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-nostdin", "-ss",
                 str(episode[prefix + "from_timestamp"]), "-threads", "3", "-i", str(src),
                 "-frames:v", str(episode["length"]), "-an", "-c:v", "libx264", "-threads", "4",
                 "-preset", "ultrafast", "-crf", "0", str(dst)],
                check=True,
            )
            count = subprocess.check_output(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(dst)],
                text=True,
            )
            if int(count.strip()) != episode["length"]:
                raise ValueError(f"Camera frame count mismatch for episode {idx}")
            if i == 1 or i % 20 == 0 or i == total_ep:
                print(f"[prepare_groot_u8] Sliced video {i}/{total_ep} episodes", flush=True)
        modality = {
            "state": {"joints": {"start": 0, "end": 44}},
            "action": {"joints": {"start": 0, "end": 44}},
            "video": {"head": {"original_key": video_key}},
            "annotation": {"human.task_description": {"original_key": "task_index"}},
        }
        (output / "meta/modality.json").write_text(json.dumps(modality, indent=2), encoding="utf-8")
        output.rename(destination)
    print(f"[prepare_groot_u8] Finished preparing {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("repo", "source", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.repo, args.source, args.destination)
