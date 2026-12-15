"""Thời gian từng khâu của policy so với dải expert (spec 009 US3, T045)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.services import shelf_local_phases as ph

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "shelf_local_009" / "trials_v1.jsonl"
EXPERT = [{"phase": "reach", "duration_s": {"median": 1.97, "p5": 1.83, "p95": 2.2, "n": 200}},
          {"phase": "squeeze", "duration_s": {"median": 0.5, "p5": 0.5, "p95": 0.5, "n": 200}},
          {"phase": "extract", "duration_s": {"median": 2.2, "p5": 2.17, "p95": 2.47, "n": 200}}]


def trial(**kw):
    t = [round(0.1 * i, 3) for i in range(60)]
    cmd = [0.0] * 5 + [0.08] * 25 + [0.0] * 30  # policy mở kẹp ở 0,5 s, đóng ở 3,0 s
    held = [None] * 31 + ["red"] * 29
    pos = [(0.7, 0.0, 0.80)] * 35 + [(0.7, 0.0, 0.82)] * 25  # nhấc 2 cm ở 3,5 s
    base = {"scenario": "s", "target": "red", "telemetry": {"t": t, "grip_cmd": cmd, "held": held, "target_pos": pos}}
    base.update(kw)
    return base


def test_measured_phases_with_skill_t0_and_handover():
    r = ph.trial_phases(trial(skill_t0=0.4, handover_t=5.5))
    assert r == {"reach": 2.6, "squeeze": 0.5, "extract": 2.0, "source": "measured"}


def test_missing_handover_gives_extract_null_and_derived_skill_t0():
    r = ph.trial_phases(trial())
    assert r["source"] == "derived" and r["reach"] == pytest.approx(2.5) and r["extract"] is None


def test_phase_timing_rows_with_expert_band():
    rows = ph.phase_timing([trial(skill_t0=0.4, handover_t=5.5), trial(skill_t0=0.4, handover_t=7.0)], EXPERT)
    by = {r["phase"]: r for r in rows}
    assert by["reach"]["policy"] == {"median": 2.6, "n": 2} and by["reach"]["expert"] == {"p5": 1.83, "p95": 2.2}
    assert (by["reach"]["above"]["k"], by["reach"]["above"]["n"]) == (2, 2)
    assert (by["extract"]["above"]["k"], by["extract"]["below"]["k"]) == (1, 1)
    assert by["extract"]["above"]["lo"] is not None  # Wilson


def test_old_records_show_extract_not_measured():
    rows = [json.loads(line) for line in FIX.read_text(encoding="utf-8").splitlines()]
    by = {r["phase"]: r for r in ph.phase_timing(rows, EXPERT)}
    assert by["extract"]["policy"] is None and by["reach"]["source"] == "derived"
    assert by["reach"]["policy"]["n"] == 6
    assert ph.phase_timing(rows, None)[0]["expert"] is None
