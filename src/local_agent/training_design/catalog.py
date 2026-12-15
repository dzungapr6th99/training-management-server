"""Versioned interpretations of the actual shelf simulator's map-v1 axes."""

# shelf_local_sim.py/apply_scope: intensity=2**((visual-50)/50),
# temperature=3000+45*visual. This is not a pixel-brightness guarantee.
CONDITIONS = {
    "dark": ("visual", [15, 40], "Ánh sáng thiên tối: visual 15–40, độ rọi khoảng 0,62–0,87× mức danh định; đồng thời nhiệt độ màu 3675–4800 K. Auto-exposure có thể bù độ sáng ảnh."),
    "bright": ("visual", [60, 85], "Ánh sáng thiên sáng: visual 60–85, độ rọi khoảng 1,15–1,62×; nhiệt độ màu cũng thay đổi, không chỉ độ sáng."),
    "neutral_light": ("visual", [40, 60], "Ánh sáng gần mức danh định: visual 40–60; vẫn đi cùng thay đổi nhiệt độ màu."),
    "crowded": ("spatial", [60, 85], "Cảnh chật/nhiều che khuất: spatial 60–85; đổi độ lệch vị trí và khả năng có món phía sau, chưa đổi mọi hướng vật."),
    "sparse": ("spatial", [15, 40], "Cảnh ít chật: spatial 15–40; không bảo đảm hoàn toàn không che khuất."),
    "position_jitter": ("spatial", [60, 85], "Vị trí vật lệch ngẫu nhiên nhiều hơn: spatial 60–85; khả năng có vật phía sau/che khuất cũng tăng. Không đặt được hướng lệch hay khoảng cách chính xác độc lập."),
    "slippery": ("physical", [15, 40], "Ít ma sát: physical 15–40, ma sát 0,39–0,54; khối lượng cũng giảm theo trục này, chưa điều khiển độc lập."),
    "high_friction": ("physical", [60, 85], "Ma sát cao hơn: physical 60–85, ma sát 0,66–0,81; khối lượng cũng tăng theo trục này, chưa điều khiển độc lập."),
    "heavy": ("physical", [60, 85], "Vật thiên nặng: physical 60–85, khối lượng khoảng 1,15–1,62×; ma sát cũng tăng theo, chưa tách riêng khối lượng."),
    "geometry": (None, None, "Kích thước kệ/vật chưa được sim shelf áp dụng; không thể dùng bộ lọc hiện tại để hứa thay đổi kích thước."),
    "background": (None, None, "Màu nền/vật chưa có bộ lọc độc lập; ánh sáng tối không đồng nghĩa màu nền tối. Bạn muốn thay ánh sáng hay màu nền?"),
}

# The selector needs meanings, not the simulator's numeric formulas or saved scenes.
CONDITION_INTENTS = {
    "dark": "Ánh sáng tối, thiếu sáng, dim lighting.",
    "bright": "Ánh sáng sáng hơn, bright lighting.",
    "neutral_light": "Ánh sáng bình thường, normal lighting.",
    "crowded": "Nhiều vật che khuất/chật, clutter/occlusion.",
    "sparse": "Ít che khuất, cảnh thoáng, less clutter.",
    "position_jitter": "Vị trí vật lệch ngẫu nhiên nhiều hơn, random position jitter.",
    "slippery": "Ma sát thấp, vật trơn; khối lượng cùng giảm.",
    "high_friction": "Ma sát cao hơn; khối lượng cùng tăng.",
    "heavy": "Vật nặng hơn; ma sát cùng tăng.",
    "geometry": "Đổi kích thước vật/kệ; chưa hỗ trợ.",
    "background": "Đổi màu nền/vật; chưa hỗ trợ.",
}

DEFAULTS = {"steps": 20000, "batch_size": 8, "lr": None, "demos": None, "phase_targets": {},
            "validation_holdout": 0.1, "seed": 0}
PHASE_NAMES = {"reach": "tiếp cận", "squeeze": "kẹp", "extract": "rút"}
ALIASES = {
    "franka_shelf_pick": ["shelf picking", "shelf pick", "lấy hàng từ kệ"],
    "shelfpicking_local_data": ["shelf local", "shelfpicking local", "shelf picking", "shelf pick", "lấy hàng và bàn giao"],
}
