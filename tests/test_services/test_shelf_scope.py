"""Luật phạm vi huấn luyện của shelf picking (đề xuất của Đạt): giống bản kiểm ở frontend (lib/shelfScope.ts)."""

from src.services.shelf_scope import check_ranges

ALL = ("visual", "spatial", "geometry", "physical")


def ranges(**over):
    return {g: over.get(g, (25.0, 75.0)) for g in ALL}


def test_presets_are_valid():
    for lo, hi in ((35, 65), (25, 75), (20, 80)):
        assert check_ranges({g: (lo, hi) for g in ALL}) == []


def test_final_test_band_is_locked():
    errors = check_ranges(ranges(visual=(5, 75), physical=(25, 95)))
    assert any("biên dưới 5" in e for e in errors) and any("biên trên 95" in e for e in errors)


def test_train_width_and_ood_minimum():
    assert any("rộng ít nhất" in e for e in check_ranges(ranges(spatial=(40, 45))))
    assert any("OOD Validation" in e for e in check_ranges(ranges(geometry=(12, 88))))  # chỉ còn 4 đơn vị OOD


def test_missing_or_unknown_groups():
    assert check_ranges({"visual": (25, 75)})[0].startswith("thiếu nhóm")
    assert check_ranges({**ranges(), "colour": (25, 75)})[0].startswith("nhóm không có")
