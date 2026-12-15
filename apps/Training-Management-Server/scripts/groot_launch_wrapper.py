"""Thin wrapper around NVIDIA Isaac-GR00T's launch_finetune.py that adds graceful
Save-on-Stop (SIGTERM) support without modifying the upstream Isaac-GR00T repository.

When Training Studio sends SIGTERM (via `systemctl stop` on the systemd-run unit),
the trainer finishes the current optimizer step, saves a full resumable checkpoint
(`checkpoint-<global_step>`), and exits cleanly.

Studio-only arguments, removed before NVIDIA's parser sees the command line:
  --studio-holdout-every=N  every N-th episode is never trained on (0 = train on all)
  --studio-policy-check     after training, run groot_policy_check.py on the last checkpoint
  --studio-low-vram         train the action block on a 16 GB GPU (groot_low_vram.py)
"""
import json
import os
import runpy
import signal
import sys
from pathlib import Path

_stop_requested = False


def _handle_sigterm(signum, frame):
    global _stop_requested
    if not _stop_requested:
        _stop_requested = True
        print("\n[studio] Nhận yêu cầu Lưu & Dừng (SIGTERM): hoàn tất step hiện tại rồi lưu checkpoint trước khi thoát...", flush=True)


def _install_save_on_stop():
    from gr00t.experiment.trainer import Gr00tTrainer
    from transformers import TrainerCallback

    class _SaveOnStopCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if _stop_requested:
                print(f"[studio] Đang lưu checkpoint tại step {state.global_step} trước khi dừng...", flush=True)
                control.should_save = True
                control.should_training_stop = True
            return control

    orig_init = Gr00tTrainer.__init__

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.add_callback(_SaveOnStopCallback())

    Gr00tTrainer.__init__ = _patched_init


def _take_studio_args():
    holdout, episodes, prepared_src, check, low_vram, rest = 0, None, None, False, False, []
    for arg in sys.argv:
        if arg.startswith("--studio-holdout-every="):
            holdout = int(arg.split("=", 1)[1])
        elif arg.startswith("--studio-episodes="):
            raw = arg.split("=", 1)[1].strip()
            episodes = {int(x) for x in raw.split(",") if x.strip()} if raw else set()
        elif arg.startswith("--studio-prepared-source="):
            prepared_src = Path(arg.split("=", 1)[1])
        elif arg == "--studio-policy-check":
            check = True
        elif arg == "--studio-low-vram":
            low_vram = True
        else:
            rest.append(arg)
    sys.argv = rest
    if holdout < 0 or holdout == 1:
        sys.exit("--studio-holdout-every must be 0 or at least 2")
    return holdout, episodes, prepared_src, check, low_vram


def _install_holdout(every, episodes=None):
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    from groot_policy_check import held_out

    length = ShardedSingleStepDataset.get_effective_episode_length

    def effective_length(self, index):
        idx = int(index)
        if episodes is not None and idx not in episodes:
            return 0
        return 0 if held_out(idx, every) else length(self, index)

    ShardedSingleStepDataset.get_effective_episode_length = effective_length
    if episodes is not None:
        print(f"[studio] Chỉ train trên {len(episodes)} episode đã chọn", flush=True)
    if every:
        print(f"[studio] Giữ riêng 1/{every} số episode để kiểm tra, không đưa vào train", flush=True)


def _can_symlink(folder: Path) -> bool:
    probe = folder / f".symlink-{os.getpid()}"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        os.symlink(folder, probe)
        probe.unlink()
        return True
    except OSError:
        return False


def _ensure_train_root(prepared_src: Path | None):
    """If step [1/2] just built `prepared_src` and `--dataset-path` is a per-run train root, populate it from `.train_stats.json`."""
    if prepared_src is None:
        return
    dest = Path(_option("--dataset-path"))
    if (dest / "meta/modality.json").is_file() or not (prepared_src / "meta/modality.json").is_file():
        return
    import shutil

    out = Path(_option("--output-dir"))
    rec_file = out.parent / f"{out.name}.train_stats.json"
    if not rec_file.is_file():
        return
    record = json.loads(rec_file.read_text(encoding="utf-8"))
    if not _can_symlink(dest.parent):  # a Windows drive seen from WSL: use a copy on the Linux disk (also much faster to read)
        cache = Path.home() / ".cache/studio_groot"
        copy = cache / "datasets" / prepared_src.name
        if not copy.is_dir():
            shutil.rmtree(copy.with_suffix(".part"), ignore_errors=True)
            shutil.copytree(prepared_src, copy.with_suffix(".part"))
            copy.with_suffix(".part").rename(copy)
        prepared_src, dest = copy, cache / "train_roots" / dest.name
        shutil.rmtree(dest, ignore_errors=True)
        sys.argv[sys.argv.index("--dataset-path") + 1] = str(dest)
        print(f"[studio] {dest}: liên kết tới dữ liệu ở {prepared_src}", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / ".train_root.json").write_text(
        json.dumps({"dataset_root": str(prepared_src), "episodes": len(record.get("episodes") or [])}), encoding="utf-8"
    )
    shutil.copytree(prepared_src / "meta", dest / "meta", ignore=shutil.ignore_patterns("stats.json"))
    from prepare_groot_native import add_extra_stats

    selection = prepared_src / "meta/studio_inputs.json"
    if selection.is_file():
        add_extra_stats(record["stats"], json.loads(selection.read_text(encoding="utf-8"))["vector_inputs"])
    (dest / "meta" / "stats.json").write_text(json.dumps(record["stats"], indent=1), encoding="utf-8")
    for item in prepared_src.iterdir():
        if item.name != "meta":
            os.symlink(item.resolve(), dest / item.name, target_is_directory=item.is_dir())


def _install_extra_state():
    selection = Path(_option("--dataset-path")) / "meta/studio_inputs.json"
    if not selection.is_file():
        return
    metadata = json.loads(selection.read_text(encoding="utf-8"))
    if not metadata["extra_dim"]:
        return

    import torch
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline

    required = metadata["state_dim"] + metadata["extra_dim"]
    create_model = Gr00tN1d7Pipeline._create_model
    load_processor = Gr00tN1d7Processor.from_pretrained

    def create_with_extra(pipeline):
        model = create_model(pipeline)
        width = model.config.max_state_dim
        if required > width:
            layer = model.action_head.state_encoder.layer1
            old = layer.W
            history = model.config.state_history_length
            weights = old.detach().reshape(old.shape[0], history, width, old.shape[-1])
            weights = torch.nn.functional.pad(weights, (0, 0, 0, required - width))
            layer.W = torch.nn.Parameter(weights.flatten(1, 2), requires_grad=old.requires_grad)
            if not old.requires_grad:
                raise ValueError("Enable GR00T projector training to learn the additional state inputs")
            model.config.max_state_dim = required
        pipeline.config.model.max_state_dim = model.config.max_state_dim
        Gr00tN1d7Processor.from_pretrained = staticmethod(
            lambda *args, **kwargs: load_processor(*args, **{**kwargs, "max_state_dim": model.config.max_state_dim})
        )
        return model

    Gr00tN1d7Pipeline._create_model = create_with_extra


def _option(name):
    for i, arg in enumerate(sys.argv):
        if arg == name:
            return sys.argv[i + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    sys.exit(f"Missing {name}")


def _exec_policy_check(holdout):
    """Replace this process (frees the trainer's VRAM). A failed check never fails the finished training."""
    out = Path(_option("--output-dir"))
    ckpts = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    if not ckpts:
        print("[studio] Không có checkpoint để kiểm tra policy", flush=True)
        return
    print(f"[studio] Kiểm tra policy {ckpts[-1].name} trên khung hình thật...", flush=True)
    check = [sys.executable, str(Path(__file__).resolve().with_name("groot_policy_check.py")),
             "--checkpoint", str(ckpts[-1]), "--dataset", _option("--dataset-path"),
             "--holdout-every", str(holdout), "--out", str(out / "studio_policy_check.json")]
    sys.stderr.flush()
    os.execvp("bash", ["bash", "-c", '"$@" || echo "[studio] Kiểm tra policy lỗi (checkpoint vẫn đã lưu)"', "check", *check])


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: groot_launch_wrapper.py <path/to/launch_finetune.py> [args...]")
    holdout, episodes, prepared_src, check, low_vram = _take_studio_args()
    signal.signal(signal.SIGTERM, _handle_sigterm)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_groot_native import offline_tokenizer_fix

    offline_tokenizer_fix()  # only acts when HF_HUB_OFFLINE=1
    _ensure_train_root(prepared_src)
    _install_extra_state()
    if low_vram:
        import groot_low_vram

        groot_low_vram.install()
    _install_save_on_stop()
    if holdout or episodes is not None:
        _install_holdout(holdout, episodes)
    target = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(target, run_name="__main__")
    if check and not _stop_requested and int(os.environ.get("RANK", "0")) == 0:
        _exec_policy_check(holdout)


if __name__ == "__main__":
    main()
