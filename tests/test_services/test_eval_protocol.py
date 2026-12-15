"""Protocol đánh giá theo nhiễu (spec 003): dải theo phân vị, kiểm, suite, lấy mẫu, file nhiễu, ước lượng."""

from __future__ import annotations

import json

import pytest

from src.models.eval_protocol import Factor
from src.services import eval_protocol as ep
from src.services.eval_protocol import bands, estimate, load_protocol, runnable, sample, suites, validate


@pytest.fixture(scope="module")
def pallet():
    return load_protocol("humanoid_pallet")


@pytest.fixture(scope="module")
def dual():
    return load_protocol("dual_orca_pick")


def factor(p, name) -> Factor:
    return next(f for f in p.factors if f.name == name)


def codes(issues, level=None):
    return {(i.code, i.factor) for i in issues if level is None or i.level == level}


# ------------------------------------------------------------------------------------------------ dải
def test_bands_match_data_model(pallet):
    b = bands(factor(pallet, "camera_pose"))  # một phía
    assert b.train == [[0.0, 0.75]] and b.buffer == [[0.75, 0.8]] and b.ood == [[0.8, 1.0]]
    b = bands(factor(pallet, "part_mass"))  # log, hai phía: train = khoảng sinh dữ liệu
    assert b.train == [[0.8, 1.25]]
    assert b.ood[0][1] == pytest.approx(0.765, abs=1e-3) and b.ood[1][0] == pytest.approx(1.307, abs=1e-3)
    b = bands(factor(pallet, "image_brightness"))
    assert b.train[0] == pytest.approx([0.632, 1.581], abs=1e-3)
    b = bands(factor(pallet, "action_delay"))  # số nguyên
    assert b.train == [[0.0, 3.0]] and b.ood == [[4.0, 4.0]] and b.buffer == []


def test_bands_never_overlap_and_cover_feasible_range(pallet):
    for f in pallet.factors:
        b = bands(f)
        lo_tr, hi_tr = b.train[0]
        for lo, hi in b.ood:
            assert hi <= lo_tr + 1e-9 or lo >= hi_tr - 1e-9, f.name
            assert f.min - 1e-9 <= lo <= hi <= f.max + 1e-9, f.name


# ------------------------------------------------------------------------------------------------ kiểm
def test_repo_protocols_are_valid(pallet, dual):
    assert not codes(validate(pallet), "error") and not codes(validate(dual), "error")


def test_expected_warnings(pallet, dual):
    w = codes(validate(pallet), "warning")
    assert ("data_overlap_ood", "camera_pose") in w  # dữ liệu sinh trên toàn khoảng khả thi
    assert ("proxy_not_trained", None) in w
    assert not any(c == "data_overlap_ood" and f != "camera_pose" for c, f in w)
    assert ("proxy_not_trained", None) in codes(validate(dual), "warning")


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"min": 2.0, "max": 1.0}, "bad_range"),
        ({"scale": "log", "min": 0.0}, "bad_range"),
        ({"nominal": 0.5}, "one_sided_nominal"),
        ({"sides": "two", "nominal": 0.0}, "nominal_outside_train"),
        ({"integer": True, "min": 0.0, "max": 0.5}, "empty_band"),
    ],
)
def test_validation_errors(pallet, change, code):
    p = pallet.model_copy(deep=True)
    f = factor(p, "image_noise")
    for k, v in change.items():
        setattr(f, k, v)
    issues = validate(p)
    found = [i for i in issues if i.code == code and i.factor == "image_noise"]
    assert found and found[0].level == "error" and found[0].next_step
    assert not ep.is_valid(p)


def test_sim_unsupported_and_heldout_rules(pallet):
    p = pallet.model_copy(deep=True)
    p.sim.supports = [s for s in p.sim.supports if s != "part_mass"]
    assert ("sim_unsupported", "part_mass") in codes(validate(p), "warning")
    skipped = {s.name: s.skipped_reason for s in suites(p)}
    assert skipped["ood_part_mass"]
    assert all(m != "ood" for n, m in next(s for s in suites(p) if s.name == "ood_all").modes.items() if n == "part_mass")
    p.language.heldout = ["x", "x"]
    assert ("heldout_overlap", "language") in codes(validate(p), "error")


# ------------------------------------------------------------------------------------------------ suite
def test_suite_counts(pallet, dual):
    assert len(suites(pallet)) == 36 and len(runnable(suites(pallet))) == 36
    act = suites(pallet, uses_language=False)
    assert len(runnable(act)) == 33
    assert {s.name for s in act if s.skipped_reason} == {"lang_heldout", "lang_empty", "lang_vi"}
    assert all("không nhận câu lệnh" in s.skipped_reason for s in act if s.skipped_reason)
    assert len(suites(dual)) == 22 and len(runnable(suites(dual, False))) == 19


def test_suite_modes(pallet):
    ss = {s.name: s for s in suites(pallet)}
    assert set(ss["nominal"].modes.values()) == {"nominal"}
    assert set(ss["in_range"].modes.values()) == {"train"}
    one = ss["ood_camera_pose"].modes
    assert one["camera_pose"] == "ood" and sum(m == "ood" for m in one.values()) == 1
    combos = [s for s in ss.values() if s.kind == "combo"]
    assert len(combos) == 13 and all(sum(m == "ood" for m in s.modes.values()) == 3 for s in combos)
    assert all(m == "ood" for m in ss["ood_all"].modes.values())
    assert ss["ood_target_shape"].sim_args == ["--split", "heldout_shape"] and ss["distractors"].sim_args[-1] == "2"


# ------------------------------------------------------------------------------------------------ lấy mẫu
def test_sample_deterministic_and_inside_band(pallet):
    for f in pallet.factors:
        b = bands(f)
        for seed in range(100000, 100040):
            for mode, intervals in (("train", b.train), ("ood", b.ood)):
                v = sample(f, mode, seed)
                assert v == sample(f, mode, seed)
                assert any(lo - 1e-6 <= v <= hi + 1e-6 for lo, hi in intervals), (f.name, mode, v)
        assert sample(f, "nominal", 1) == f.nominal


def test_two_sided_ood_uses_both_tails(pallet):
    f = factor(pallet, "part_friction")
    vals = [sample(f, "ood", s) for s in range(2000)]
    assert any(v < 0.7 for v in vals) and any(v > 1.2 for v in vals)


def test_perturb_file_and_cli(pallet, tmp_path):
    s = next(x for x in suites(pallet) if x.name == "ood_camera_pose")
    d = ep.perturb_file(pallet, s)
    assert d["protocol"] == "humanoid_pallet@1" and d["suite"] == "ood_camera_pose"
    cam = d["factors"]["camera_pose"]
    assert cam["where"] == "sim" and cam["mode"] == "ood" and cam["bands"] == [[0.8, 1.0]]
    assert d["factors"]["image_noise"] == {**d["factors"]["image_noise"], "mode": "nominal", "value": 0.0}
    out = tmp_path / "p.json"
    assert ep.main(["--perturb-file", "humanoid_pallet", "in_range", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert all(v["mode"] == "train" for v in data["factors"].values())
    assert ep.main(["--perturb-file", "humanoid_pallet", "nope", str(out)]) == 2


# ------------------------------------------------------------------------------------------------ ước lượng
def test_estimate_levels(pallet):
    ss = suites(pallet)
    scr = estimate(pallet, ss, "screening")
    assert scr["suites"] == 36 and scr["episodes"] == 720 and scr["hours"] < 24
    con = estimate(pallet, ss, "confirm", ["ood_camera_pose", "combo3_x"])
    assert con["suites"] == 2 and con["episodes"] == 162  # nominal + suite có thật
    with pytest.raises(ValueError):
        estimate(pallet, ss, "deep")


def test_unknown_task():
    with pytest.raises(ep.ProtocolNotFoundError):
        load_protocol("cube_in_box")
