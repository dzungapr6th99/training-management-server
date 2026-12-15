"""Training charts (ported from the old Training app, PR #62): log parsing, series building, nvidia-smi parsing."""

import pytest

from src.models.training import TrainEvalPoint
from src.services.train_metrics import build_metrics, parse_log_metrics, parse_nvidia_smi

LEROBOT = """\
INFO step:200 smpl:2K ep:6 epch:0.03 loss:0.812 grdn:12.50 lr:1.0e-05 updt_s:0.31 data_s:0.01 mem_gb:3.2
INFO step:1K smpl:8K ep:25 epch:0.13 loss:0.400 grdn:4.10 lr:1.0e-05 updt_s:0.30 data_s:0.01 mem_gb:3.4
INFO step:2K smpl:16K ep:50 epch:0.26 loss:0.200 grdn:2.00 lr:5.0e-06 updt_s:0.30 data_s:0.01 mem_gb:3.4
"""

HF = """\
 10%|#         | 100/1000 [00:10<01:30,  9.90it/s]
{'loss': 1.25, 'grad_norm': 3.5, 'learning_rate': 9e-05, 'epoch': 0.1}
 20%|##        | 200/1000 [00:20<01:20,  9.90it/s]
{'loss': 0.75, 'grad_norm': nan, 'learning_rate': 8e-05, 'train_accuracy': 0.42, 'epoch': 0.2}
"""

ACT = """\
Epoch 0
Train loss: 0.9
Epoch 10
Train loss: 0.3
"""


def test_lerobot_lines_give_every_logged_measure():
    rows = parse_log_metrics(LEROBOT)
    assert sorted(rows) == [200, 1000, 2000]
    assert rows[1000] == {"loss": 0.4, "episode": 25.0, "epoch": 0.13, "grad_norm": 4.1, "lr": 1e-05, "mem_gb": 3.4}


def test_huggingface_dicts_take_their_step_from_the_progress_bar_and_skip_nan():
    rows = parse_log_metrics(HF)
    assert sorted(rows) == [100, 200]
    assert rows[100]["loss"] == 1.25 and rows[100]["grad_norm"] == 3.5 and rows[100]["lr"] == 9e-05
    assert "grad_norm" not in rows[200]  # nan is not a number to plot
    assert rows[200]["accuracy"] == 42.0


def test_act_epochs_only_when_nothing_else_matched():
    assert parse_log_metrics(ACT) == {0: {"epoch": 0.0, "loss": 0.9}, 10: {"epoch": 10.0, "loss": 0.3}}
    assert all("epoch" not in r or r["epoch"] != 10.0 for r in parse_log_metrics(LEROBOT + ACT).values())


def test_series_adds_ema_and_loss_drop_and_fills_missing_episode():
    rows = {0: {"loss": 1.0}, 100: {"loss": 0.5}, 200: {"loss": 0.25}}
    m = build_metrics(rows, run="r", dataset="d", total_episodes=10, total_frames=1000, eff_batch=10, max_steps=200)
    ema = [p.loss_ema for p in m.points]
    assert ema == pytest.approx([1.0, 0.9, 0.77])
    assert [p.convergence for p in m.points] == [0.0, 50.0, 75.0]
    assert m.points[1].episode == 10.0 and m.points[1].epoch == 1.0  # 100 steps x 10 / 100 frames per episode
    assert m.summary.current_step == 200 and m.summary.min_loss == 0.25 and m.summary.last_loss == 0.25


def test_series_downsamples_and_keeps_the_last_point():
    rows = {s: {"loss": 1.0 / (s + 1)} for s in range(1000)}
    m = build_metrics(rows, run=None, dataset=None, total_episodes=None, total_frames=None, eff_batch=None,
                      max_steps=None, max_points=50)
    assert len(m.points) == 51 and m.points[-1].step == 999
    assert m.effective_batch == 8  # unknown batch: the old app's default


def test_eval_points_are_placed_on_the_episode_axis_and_summarised():
    ev = [TrainEvalPoint(step=100, tag="a", rate_pct=40.0), TrainEvalPoint(step=None, tag="b", rate_pct=70.0)]
    m = build_metrics({100: {"loss": 1.0}}, run="r", dataset=None, total_episodes=10, total_frames=1000, eff_batch=10,
                      max_steps=100, eval_points=ev)
    assert m.eval_points[0].episode == 10.0 and m.eval_points[1].episode is None
    assert m.summary.best_eval_pct == 70.0


def test_empty_log_is_an_empty_series_not_an_error():
    m = build_metrics(parse_log_metrics(""), run="r", dataset=None, total_episodes=None, total_frames=None,
                      eff_batch=None, max_steps=None)
    assert m.points == [] and m.summary.current_step is None and m.summary.last_loss is None


def test_nvidia_smi_rows_with_missing_fields():
    gpus = parse_nvidia_smi("0, NVIDIA GeForce RTX 3060, 3072, 12288, 33, 40, 19.1\n"
                            "1, Tesla T4, 1024, 15360, [N/A], [N/A], [Not Supported]\nnot a gpu line\n")
    assert [g.index for g in gpus] == [0, 1]
    assert gpus[0].used_gib == 3.0 and gpus[0].total_gib == 12.0 and gpus[0].free_gib == 9.0 and gpus[0].util_pct == 33
    assert gpus[1].util_pct is None and gpus[1].temp_c is None and gpus[1].power_w is None


def _rows(losses, step=1000, **extra):
    m = build_metrics({(i + 1) * step: {"loss": v, **extra} for i, v in enumerate(losses)}, run="r", dataset=None,
                      total_episodes=None, total_frames=None, eff_batch=None, max_steps=len(losses) * step)
    return m


def _finding(m, key):
    return next(f for f in m.findings if f.key == key)


def test_findings_say_converged_when_the_tail_is_flat():
    m = _rows([2.0, 1.0, 0.5, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    assert _finding(m, "loss_drop").text == "Loss giảm 90% (2 → 0,2)" and _finding(m, "loss_drop").tone == "good"
    assert _finding(m, "convergence").tone == "good" and _finding(m, "convergence").text.startswith("Đã chững")
    assert _finding(m, "stability").tone == "good"


def test_findings_use_raw_loss_levels_not_the_lagging_ema():
    """Sparse logs: the EMA trails far behind; the summary must quote the loss the log shows at the end."""
    m = _rows([6.0, 1.0, 0.5, 0.3, 0.2, 0.15, 0.14, 0.137])
    assert m.points[-1].loss_ema > 0.2  # the EMA is still well above
    assert "→ 0,1423)" in _finding(m, "loss_drop").text  # mean of the last three raw lines


def test_findings_flag_spikes_after_warmup_only():
    m = build_metrics({s: {"loss": 1.0, "grad_norm": g} for s, g in
                       [(100, 50.0), (200, 1.0), (300, 1.1), (400, 0.9), (500, 9.0), (600, 1.0), (700, 1.0)]},
                      run="r", dataset=None, total_episodes=None, total_frames=None, eff_batch=None, max_steps=700)
    st = _finding(m, "stability")
    assert st.tone == "warn" and "1 lần grad norm" in st.text  # the 50.0 at step 100 is warmup, not counted


def test_findings_place_the_checkpoint_and_its_sim_result():
    ev = [TrainEvalPoint(step=2000, tag="t", rate_pct=70.0, n=10, k=7)]
    m = build_metrics({s * 1000: {"loss": v} for s, v in [(1, 2.0), (2, 1.0), (3, 0.6), (4, 0.4), (5, 0.3), (6, 0.3)]},
                      run="r", dataset=None, total_episodes=None, total_frames=None, eff_batch=None, max_steps=6000,
                      eval_points=ev, checkpoint_step=2000)
    ck = m.findings[0]
    assert ck.key == "checkpoint" and ck.tone == "warn"
    assert ck.text.startswith("Checkpoint này lưu ở bước 2.000 (33% lượt train)") and "trong sim 70% (7/10)" in ck.text
    assert _finding(m, "eval").text == "Eval trong sim tốt nhất 70% (7/10) ở checkpoint bước 2.000"


def test_findings_on_coverage_and_learning_rate():
    m = build_metrics({1000: {"loss": 1.0, "lr": 1e-4}, 2000: {"loss": 0.5, "lr": 5e-5}}, run="r", dataset=None,
                      total_episodes=100, total_frames=10_000, eff_batch=1, max_steps=2000)
    assert _finding(m, "coverage").tone == "warn" and _finding(m, "coverage").text.startswith("Chưa duyệt hết")
    assert _finding(m, "lr").text == "Learning rate thay đổi 1,0e-04 → 5,0e-05 (lịch warmup / decay)"


def test_no_log_is_one_finding():
    m = build_metrics({}, run="r", dataset=None, total_episodes=None, total_frames=None, eff_batch=None, max_steps=None)
    assert [f.key for f in m.findings] == ["no_data"]
