"""Chuỗi số liệu huấn luyện để vẽ biểu đồ (loss, accuracy, grad norm, learning rate, VRAM) và mẫu GPU trực tiếp.

Chuyển từ app Training cũ của Dũng (`backend/app/indexer.py::metrics_series`, `jobs.py::gpus_info`, PR #62) sang stack
của nhóm (ADR-012). Đọc ba kiểu log:
1. LeRobot: `step:1K smpl:8K ep:25 epch:0.13 loss:0.123 grdn:1.45 lr:1.0e-04 ... mem_gb:11.2`
2. HuggingFace Trainer / Isaac-GR00T / Xiaomi: dòng dict `{'loss': ..., 'grad_norm': ..., 'learning_rate': ...}` cộng
   thanh tiến độ tqdm để biết bước; `trainer_state.json` của checkpoint cuối nếu có (số chính xác).
3. ACT gốc (Stanford): `Epoch 120 ... Train loss: 0.082`, chỉ khi hai kiểu trên không có dòng nào.

Không có số nào được bịa: trường log không ghi thì null. Episode / epoch suy từ bước × batch hiệu dụng / số frame của
dataset khi log không ghi (ghi rõ trong mô tả trường).
"""

from __future__ import annotations

import ast
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from src.models.training import (
    GpuLive,
    GpuStat,
    TrainEvalPoint,
    TrainFinding,
    TrainMetrics,
    TrainMetricsSummary,
    TrainPoint,
)
from src.services.studio_db import StudioPaths, jload, one, rows
from src.services.studio_indexer import read_json

TAIL_BYTES = 2_000_000  # chỉ đọc phần cuối log dài
EMA = 0.8
MAX_POINTS = 400
FRAMES_PER_EPISODE_FALLBACK = 300.0

_LEROBOT = re.compile(r"step:(\S+)\s+smpl:(\S+)\s+ep:(\S+)\s+epch:(\S+)\s+loss:([0-9.eE+-]+)(.*)")
_LEROBOT_KV = re.compile(r"\b(grdn|lr|mem_gb):([0-9.eE+-]+)")
_TQDM = re.compile(r"(?:^|\s|\|)\s*(\d+)/(\d+)\s*\[")
_STEP_HINT = re.compile(r"Step\s+(\d+)\s+[—-]")
_HF_DICT = re.compile(r"\{[^{}\n]*'(?:loss|train_accuracy|eval_loss|eval_accuracy|learning_rate)'[^{}\n]*\}")
_ACT_EPOCH = re.compile(r"\bEpoch\s+(\d+)\b", re.I)
_ACT_LOSS = re.compile(r"\b(?:train[_\s]+)?loss\s*[:=]\s*([0-9.eE+-]+)", re.I)
_NUM = re.compile(r"^([0-9.]+)([KM]?)$")
_NON_FINITE = re.compile(r"(?<![\w'\"])-?(?:nan|inf)(?![\w'\"])")


def _num_token(tok: str) -> float | None:
    m = _NUM.match(tok.strip())
    if not m:
        return None
    try:
        return float(m.group(1)) * {"": 1.0, "K": 1000.0, "M": 1_000_000.0}[m.group(2)]
    except ValueError:
        return None


def _finite(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def parse_log_metrics(text: str, logging_steps: int = 10) -> dict[int, dict[str, Any]]:
    """Bước -> các số đọc được ở bước đó, từ một log huấn luyện (ba kiểu ở đầu module)."""
    text = text.replace("\r", "\n")
    by_step: dict[int, dict[str, Any]] = {}
    for ln in text.splitlines():  # 1) LeRobot
        m = _LEROBOT.search(ln)
        if not m:
            continue
        st = _num_token(m.group(1))
        loss = _finite(m.group(5))
        if st is None or loss is None:
            continue
        row = by_step.setdefault(int(round(st)), {})
        row["loss"] = loss
        if (ep := _num_token(m.group(3))) is not None:
            row["episode"] = round(ep, 2)
        if (epch := _num_token(m.group(4))) is not None:
            row["epoch"] = round(epch, 4)
        for km in _LEROBOT_KV.finditer(m.group(6)):
            v = _finite(km.group(2))
            if v is not None:
                row[{"grdn": "grad_norm", "lr": "lr", "mem_gb": "mem_gb"}[km.group(1)]] = v

    cur_step, hf_idx = 0, 0  # 2) HuggingFace Trainer / GR00T / Xiaomi
    for ln in text.splitlines():
        if sm := _STEP_HINT.search(ln):
            cur_step = int(sm.group(1))
        if tm := _TQDM.search(ln):
            cand, total = int(tm.group(1)), int(tm.group(2))
            if total >= 5 and cand <= total:
                cur_step = cand
        for dm in _HF_DICT.finditer(ln):
            try:  # a nan / inf value (grad_norm often) is not a Python literal: read it as "no number", keep the row
                d = ast.literal_eval(_NON_FINITE.sub("None", dm.group(0)))
            except (ValueError, SyntaxError):
                continue
            if not isinstance(d, dict):
                continue
            if "loss" in d and "train_accuracy" not in d:
                hf_idx += 1
            step = int(d.get("step") or cur_step or hf_idx * logging_steps) or max(1, hf_idx * logging_steps)
            _merge_hf(by_step.setdefault(step, {}), d)

    if not by_step:  # 3) ACT gốc
        cur_ep = None
        for ln in text.splitlines():
            if em := _ACT_EPOCH.search(ln):
                cur_ep = int(em.group(1))
            lm = _ACT_LOSS.search(ln)
            if lm and cur_ep is not None and (v := _finite(lm.group(1))) is not None:
                row = by_step.setdefault(cur_ep, {"epoch": float(cur_ep)})
                row["loss"] = v
    return by_step


def _merge_hf(row: dict[str, Any], d: dict[str, Any]) -> None:
    """Một dict log của HuggingFace Trainer (hoặc một mục `log_history` của trainer_state.json) vào dòng của bước."""
    for src, dst, scale in (("loss", "loss", 1.0), ("grad_norm", "grad_norm", 1.0), ("learning_rate", "lr", 1.0),
                            ("train_accuracy", "accuracy", 100.0), ("epoch", "epoch", 1.0)):
        v = _finite(d.get(src))
        if v is not None:
            row[dst] = round(v * scale, 2) if dst == "accuracy" else (round(v, 4) if dst == "epoch" else v)


# ------------------------------------------------------------------------------------------------ tóm tắt theo luật
PLATEAU_TAIL = 0.25  # phần cuối lượt train dùng để xét "đã chững"
PLATEAU_DROP = 0.05  # EMA giảm thêm dưới 5% trong phần cuối = đã chững
WARMUP_SKIP = 0.10  # bỏ 10% bước đầu khi tìm đột biến (warmup, loss / grad norm lớn là bình thường)
GRAD_SPIKE = 3.0  # grad norm > 3x trung vị = đột biến
LOSS_SPIKE = 2.0  # loss thô > 2x EMA của dòng trước = đột biến
LEVEL_ROWS = 3  # mức loss quanh một bước = trung bình loss thô của 3 dòng log gần nhất
MANY_PASSES = 50  # duyệt dataset >= 50 lần: dễ học thuộc dataset nhỏ


def _fmt(v: float, digits: int = 3) -> str:
    """Số kiểu Việt Nam như web: dấu chấm ngăn nghìn, dấu phẩy thập phân, bỏ số 0 thừa (20.000 · 0,086 · 1,0e-05)."""
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e9):
        return f"{v:.1e}".replace(".", ",")
    out = f"{v:,.{digits}f}"
    if "." in out:
        out = out.rstrip("0").rstrip(".")
    return out.replace(",", " ").replace(".", ",").replace(" ", ".")


def _pct(v: float) -> str:
    return f"{_fmt(round(v))}%"


def summarize(rows: list[dict[str, Any]], *, total_episodes: int | None, max_steps: int | None,
              eval_points: list[TrainEvalPoint], checkpoint_step: int | None = None) -> list[TrainFinding]:
    """Nhận định theo luật từ toàn bộ chuỗi (trước khi lấy mẫu), xếp theo mức quan trọng: checkpoint đang xem, mức giảm
    loss, đã chững hay chưa, đột biến, eval trong sim, độ phủ dữ liệu, learning rate. Mỗi câu chỉ dùng số có trong chuỗi."""
    out: list[TrainFinding] = []
    loss = [r for r in rows if r.get("loss") is not None and r.get("loss_ema") is not None]
    if len(loss) < 2:
        out.append(TrainFinding(key="no_data", tone="info",
                                text="Chưa đủ dòng log loss để tóm tắt (log không có trên máy này, hoặc run vừa bắt đầu)"))
    s_first, s_last = (loss[0]["step"], loss[-1]["step"]) if loss else (0, 0)
    span = max(1, s_last - s_first)

    def level(step: float) -> float:
        """Mức loss quanh một bước: trung bình loss thô của LEVEL_ROWS dòng log gần bước đó nhất. Đường EMA trễ xa khi
        log thưa (LeRobot ghi ~1000 bước một dòng), nên luật không dùng nó."""
        near = sorted(loss, key=lambda r: abs(r["step"] - step))[:LEVEL_ROWS]
        return sum(r["loss"] for r in near) / len(near)

    last_level = level(s_last) if loss else None

    if checkpoint_step is not None and loss:
        at_ckpt = level(checkpoint_step)
        where = f" ({_pct(100 * checkpoint_step / max_steps)} lượt train)" if max_steps else ""
        ratio = at_ckpt / last_level if last_level else None
        tail = ("đã gần mức cuối run" if ratio is None or ratio < 1.2
                else f"còn cao hơn cuối run {_fmt(ratio, 1)} lần")
        here = next((e for e in eval_points if e.step == checkpoint_step), None)
        sim = f"; trong sim {_pct(here.rate_pct)}" + (f" ({here.k}/{here.n})" if here.n else "") if here else ""
        out.append(TrainFinding(key="checkpoint", tone="info" if ratio is None or ratio < 1.2 else "warn",
                                text=f"Checkpoint này lưu ở bước {_fmt(checkpoint_step, 0)}{where}, loss lúc đó "
                                     f"≈ {_fmt(at_ckpt, 4)}, {tail}{sim}"))
    if loss:
        first = loss[0]["loss"]  # mốc đầu: dòng log đầu tiên (loss rơi nhanh lúc đầu, trung bình sẽ hạ thấp nó)
        drop = (1 - last_level / first) * 100 if first > 0 else 0.0
        out.append(TrainFinding(
            key="loss_drop", tone="good" if drop >= 50 else "info" if drop >= 0 else "warn",
            text=(f"Loss giảm {_pct(drop)} ({_fmt(first, 4)} → {_fmt(last_level, 4)})" if drop >= 0
                  else f"Loss tăng {_pct(-drop)} ({_fmt(first, 4)} → {_fmt(last_level, 4)})")))
    if len(loss) >= 4:
        tail_start = level(s_last - PLATEAU_TAIL * span)
        more = (tail_start - last_level) / tail_start if tail_start > 0 else 0.0
        out.append(TrainFinding(
            key="convergence", tone="good" if more < PLATEAU_DROP else "info",
            text=(f"Đã chững: 25% số bước cuối loss chỉ giảm thêm {_pct(100 * max(0.0, more))}" if more < PLATEAU_DROP
                  else f"Vẫn đang giảm: 25% số bước cuối loss giảm thêm {_pct(100 * more)}, train thêm có thể còn lợi")))
        after = [r for r in rows if r["step"] >= s_first + WARMUP_SKIP * span]
        grads = sorted(r["grad_norm"] for r in after if r.get("grad_norm") is not None)
        g_spikes = 0
        if grads:
            med = grads[len(grads) // 2]
            g_spikes = sum(1 for g in grads if med > 0 and g > GRAD_SPIKE * med)
        prev = {loss[i]["step"]: loss[i - 1]["loss_ema"] for i in range(1, len(loss))}
        l_spikes = sum(1 for r in after if r.get("loss") is not None and r["step"] in prev
                       and r["loss"] > LOSS_SPIKE * prev[r["step"]])
        if g_spikes or l_spikes:
            parts = ([f"{g_spikes} lần grad norm vọt > {_fmt(GRAD_SPIKE, 0)}× trung vị"] if g_spikes else []) + (
                [f"{l_spikes} lần loss vọt > {_fmt(LOSS_SPIKE, 0)}× đường mượt"] if l_spikes else [])
            out.append(TrainFinding(key="stability", tone="warn", text="Không ổn định sau giai đoạn đầu: " + ", ".join(parts)))
        else:
            out.append(TrainFinding(key="stability", tone="good", text="Ổn định: không thấy đột biến loss hay grad norm"))
    if eval_points:
        best = max(eval_points, key=lambda e: e.rate_pct)
        at = f" ở checkpoint bước {_fmt(best.step, 0)}" if best.step is not None else f" ({best.tag})"
        out.append(TrainFinding(key="eval", tone="info",
                                text=f"Eval trong sim tốt nhất {_pct(best.rate_pct)}"
                                     + (f" ({best.k}/{best.n})" if best.n else "") + at))
    passes = None
    if total_episodes and rows and rows[-1].get("episode") is not None:
        passes = rows[-1]["episode"] / total_episodes
    elif rows and rows[-1].get("epoch") is not None:
        passes = rows[-1]["epoch"]
    if passes is not None:
        out.append(TrainFinding(
            key="coverage", tone="warn" if passes < 1 or passes >= MANY_PASSES else "info",
            text=(f"Chưa duyệt hết dataset một lần (≈ {_fmt(passes, 2)} lần)" if passes < 1
                  else f"Duyệt dataset ≈ {_fmt(passes, 1)} lần" + (": nhiều lần lặp, dễ học thuộc dataset"
                                                                   if passes >= MANY_PASSES else ""))))
    lrs = [r["lr"] for r in rows if r.get("lr") is not None]
    if lrs:
        lo, hi = min(lrs), max(lrs)
        out.append(TrainFinding(key="lr", tone="info",
                                text=f"Learning rate cố định {_fmt(lrs[0])}" if hi <= lo * 1.01
                                else f"Learning rate thay đổi {_fmt(lrs[0])} → {_fmt(lrs[-1])} (lịch warmup / decay)"))
    return out


def build_metrics(by_step: dict[int, dict[str, Any]], *, run: str | None, dataset: str | None,
                  total_episodes: int | None, total_frames: int | None, eff_batch: int | None,
                  max_steps: int | None, eval_points: list[TrainEvalPoint] | None = None,
                  policy_check: dict[str, Any] | None = None, max_points: int = MAX_POINTS,
                  checkpoint_step: int | None = None) -> TrainMetrics:
    """Sắp theo bước, thêm EMA / % giảm loss, suy episode / epoch còn thiếu, lấy mẫu ≤ max_points, tóm tắt."""
    eb = max(1, int(eff_batch or 8))
    frames_per_ep = (total_frames / total_episodes) if (total_episodes and total_frames) else FRAMES_PER_EPISODE_FALLBACK
    ordered = [{"step": s, **by_step[s]} for s in sorted(by_step)]
    first_loss = next((r["loss"] for r in ordered if r.get("loss") is not None and r["loss"] > 0), None)
    ema = None
    for r in ordered:
        s = r["step"]
        r.setdefault("episode", round(s * eb / max(1.0, frames_per_ep), 2))
        if "epoch" not in r and total_frames:
            r["epoch"] = round(s * eb / max(1, total_frames), 4)
        if r.get("loss") is not None:
            lv = r["loss"]
            ema = lv if ema is None else EMA * ema + (1 - EMA) * lv
            r["loss"], r["loss_ema"] = round(lv, 5), round(ema, 5)
            if first_loss:
                r["convergence"] = round(max(0.0, min(100.0, (1.0 - lv / first_loss) * 100.0)), 2)
    evals = list(eval_points or [])
    for ep in evals:
        if ep.step is not None:
            ep.episode = round(ep.step * eb / max(1.0, frames_per_ep), 2)
    losses = [r["loss"] for r in ordered if r.get("loss") is not None]
    accs = [r["accuracy"] for r in ordered if r.get("accuracy") is not None]
    summary = TrainMetricsSummary(
        current_step=ordered[-1]["step"] if ordered else None,
        current_episode=ordered[-1].get("episode") if ordered else None,
        last_loss=losses[-1] if losses else None, min_loss=min(losses) if losses else None,
        last_accuracy=accs[-1] if accs else None,
        best_eval_pct=max((e.rate_pct for e in evals), default=None))
    findings = summarize(ordered, total_episodes=total_episodes, max_steps=max_steps, eval_points=evals,
                         checkpoint_step=checkpoint_step)
    if len(ordered) > max_points:
        stride = len(ordered) / max_points
        ordered = [ordered[int(i * stride)] for i in range(max_points)] + [ordered[-1]]
    return TrainMetrics(run=run, dataset=dataset, total_episodes=total_episodes, total_frames=total_frames,
                        effective_batch=eb, max_steps=max_steps, points=[TrainPoint(**r) for r in ordered],
                        eval_points=evals, summary=summary, policy_check=policy_check,
                        findings=findings)


def _read_tail(path: Path) -> str:
    with path.open("rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - TAIL_BYTES))
        return f.read().decode("utf-8", errors="replace")


def _latest_trainer_state(run_dir: Path) -> dict[str, Any] | None:
    """trainer_state.json của checkpoint có bước lớn nhất (`checkpoints/<step>/` của LeRobot hoặc `checkpoint-<step>/`)."""
    best, best_step = None, -1
    for p in [*run_dir.glob("checkpoints/*/trainer_state.json"), *run_dir.glob("checkpoint-*/trainer_state.json"),
              *run_dir.glob("checkpoints/*/pretrained_model/trainer_state.json")]:
        digits = re.findall(r"\d+", p.parent.name if p.parent.name != "pretrained_model" else p.parent.parent.name)
        step = int(digits[-1]) if digits else 0
        if step > best_step:
            best, best_step = p, step
    return read_json(best) if best else None


class StudioTrainMetrics:
    """Hiện thực `TrainMetricsReader`: log + chỉ mục. DB không đọc được thì vẫn trả chuỗi từ log (thiếu episode của
    dataset và các điểm eval trong sim)."""

    def __init__(self, paths: StudioPaths):
        self.paths = paths

    def run_metrics(self, run_id: str, checkpoint_step: int | None = None) -> TrainMetrics:
        return self._metrics(run_id=run_id, checkpoint_step=checkpoint_step)

    def job_metrics(self, job_id: int) -> TrainMetrics | None:
        try:
            con = self.paths.connect_ro()
        except Exception:  # noqa: BLE001 - không có chỉ mục thì không biết job
            return None
        try:
            job = one(con, "SELECT type, params FROM job WHERE id=?", (job_id,))
        finally:
            con.close()
        if job is None:
            return None
        params = jload(job["params"], {}) or {}
        hp = params.get("hyperparams") if isinstance(params.get("hyperparams"), dict) else {}
        grad_accum = params.get("grad_accum") or hp.get("grad_accum") or 1
        batch = int(params.get("batch_size") or 1) * int(grad_accum)
        return self._metrics(run_id=params.get("run"), dataset_id=params.get("dataset"), eff_batch=batch,
                             max_steps=params.get("steps"),
                             log=self.paths.logs / "studio" / f"job_{job_id}.log")

    def _metrics(self, run_id: str | None, dataset_id: str | None = None, eff_batch: int | None = None,
                 max_steps: int | None = None, log: Path | None = None,
                 checkpoint_step: int | None = None) -> TrainMetrics:
        root = self.paths.require_root()
        files: list[Path] = [log] if log is not None and log.is_file() else []
        if run_id:
            files += [p for p in sorted(self.paths.logs.glob(f"train_{run_id}*.log"))
                      if not p.name.startswith(f"train_{run_id}_try") and p not in files]
            j = read_json(self.paths.results / f"train_{run_id}.json") or {}
            dataset_id = dataset_id or (Path(str(j["dataset"]).replace("\\", "/")).name if j.get("dataset") else None)
            eff_batch = eff_batch or (int(j["batch_size"]) if j.get("batch_size") else None)
            max_steps = max_steps or (int(j["steps"]) if j.get("steps") else None)
            if j.get("log") and (root / j["log"]).is_file() and (root / j["log"]) not in files:
                files.append(root / j["log"])
        by_step: dict[int, dict[str, Any]] = {}
        for f in files:
            for s, r in parse_log_metrics(_read_tail(f)).items():
                by_step.setdefault(s, {}).update(r)
        run_dir = self.paths.outputs / run_id if run_id else None
        if run_dir is not None:
            for entry in (_latest_trainer_state(run_dir) or {}).get("log_history", []):
                if "step" in entry:
                    _merge_hf(by_step.setdefault(int(entry["step"]), {}), entry)
        total_episodes = total_frames = None
        evals: list[TrainEvalPoint] = []
        try:
            con = self.paths.connect_ro()
        except Exception:  # noqa: BLE001 - DB là phần thêm, log vẫn vẽ được
            con = None
        if con is not None:
            try:
                if run_id:
                    tr = one(con, "SELECT dataset_id, batch_size, steps FROM train_run WHERE id=?", (run_id,))
                    if tr:
                        dataset_id = dataset_id or tr["dataset_id"]
                        eff_batch = eff_batch or tr["batch_size"]
                        max_steps = max_steps or tr["steps"]
                    for ev in rows(con, "SELECT tag, kind, level, split, checkpoint, n, k, rate, lo, hi FROM eval_run "
                                        "WHERE run_id=? AND rate IS NOT NULL", (run_id,)):
                        ck = str(ev.get("checkpoint") or "")
                        evals.append(TrainEvalPoint(
                            step=int(ck) if ck.isdigit() else None, tag=ev["tag"], kind=ev.get("kind"),
                            split=f"L{ev['level']}·{ev['split']}" if ev.get("level") else (ev.get("split") or ev.get("kind")),
                            rate_pct=round(float(ev["rate"]) * 100.0, 1),
                            lo_pct=round(float(ev["lo"]) * 100.0, 1) if ev.get("lo") is not None else None,
                            hi_pct=round(float(ev["hi"]) * 100.0, 1) if ev.get("hi") is not None else None,
                            n=ev.get("n"), k=ev.get("k")))
                    evals.sort(key=lambda e: (e.step is None, e.step or 0, e.tag))
                if dataset_id:
                    ds = one(con, "SELECT episodes, frames FROM dataset WHERE id=?", (dataset_id,))
                    if ds:
                        total_episodes, total_frames = ds["episodes"], ds["frames"]
            finally:
                con.close()
        check = read_json(run_dir / "studio_policy_check.json") if run_dir is not None else None
        return build_metrics(by_step, run=run_id, dataset=dataset_id, total_episodes=total_episodes,
                             total_frames=total_frames, eff_batch=eff_batch, max_steps=max_steps, eval_points=evals,
                             policy_check=check if isinstance(check, dict) else None,
                             checkpoint_step=checkpoint_step)


def _float_or_none(s: str) -> float | None:
    return None if s in ("", "[N/A]", "N/A", "[Not Supported]") else _finite(s)


def parse_nvidia_smi(stdout: str) -> list[GpuStat]:
    """Dòng `index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw` (MiB, nounits)."""
    out = []
    for line in stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx, used, total = int(parts[0]), float(parts[2]) / 1024, float(parts[3]) / 1024
        except ValueError:
            continue
        extra = [_float_or_none(p) for p in parts[4:7]] + [None] * (7 - max(4, len(parts)))
        out.append(GpuStat(index=idx, name=parts[1], used_gib=round(used, 2), total_gib=round(total, 1),
                           free_gib=round(total - used, 2), util_pct=extra[0], temp_c=extra[1], power_w=extra[2]))
    return out


class NvidiaSmiTelemetry:
    """Hiện thực `GpuTelemetry`: một lần gọi nvidia-smi (máy không có thì danh sách rỗng, không lỗi)."""

    def sample(self, gpu_id: str | None = None) -> GpuLive:
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,"
                 "power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            gpus = parse_nvidia_smi(r.stdout) if r.returncode == 0 else []
        except (OSError, subprocess.SubprocessError):
            gpus = []
        selected: GpuStat | None = None
        if gpus:
            if gpu_id is not None and str(gpu_id).strip() not in ("", "auto"):
                head = str(gpu_id).split(",")[0].strip()
                if head.isdigit():
                    idx = int(head)
                    selected = next((g for g in gpus if g.index == idx), None)
            if selected is None:
                selected = max(gpus, key=lambda g: g.free_gib)
        return GpuLive(ts=time.strftime("%H:%M:%S"), gpu=selected, gpus=gpus)
