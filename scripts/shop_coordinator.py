"""Coordinator for the shop task: turns a customer's request into one of the four items (or None).

ACT does not read text, so the shop task runs one ACT per item and this picks which one runs. Keyword scoring for now
(no model, ~microseconds); the team's agent can replace `route` later with the same signature. The same function can
feed a VLA a fixed command ("pick the soda") instead of the customer's words (plan 4j).

    python shop_coordinator.py --selftest       every item name x every template (training and held-out) must route
    python shop_coordinator.py "the soft one"   route one request
"""
from __future__ import annotations

import re
import sys

# word (or phrase) -> item, scored by matches. Bare "can" is not a cue: "can I have ..." and both sodas are cans.
KEYWORDS = {
    "cola": ["cola", "coke", "red"],
    "soda": ["soda", "blue", "slim", "pop"],
    "chips": ["chips", "chip", "crisps", "crisp", "snack", "tube", "pringles"],
    "teddy": ["teddy", "bear", "toy", "plush", "soft", "stuffed"],
}
COMMAND = {"cola": "pick the cola", "soda": "pick the soda", "chips": "pick the chips", "teddy": "pick the teddy bear"}


def route(text: str) -> str | None:
    """The requested item, or None when no item or more than one item scores highest."""
    words = re.findall(r"[a-z']+", text.lower())
    score = {k: sum(w in kw for w in words) for k, kw in KEYWORDS.items()}
    best = max(score.values())
    top = [k for k, v in score.items() if v == best]
    return top[0] if best > 0 and len(top) == 1 else None


def selftest():
    sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
    import dual_orca_shop_plan as S

    bad = []
    for key, it in S.ITEMS.items():
        for name in it["names"]:
            for t in S.TEMPLATES + S.HELD_OUT_TEMPLATES:
                text = t.format(x=name)
                if route(text) != key:
                    bad.append((text, key, route(text)))
    for text, want in [("something to drink, the red one", "cola"), ("the soft one", "teddy"),
                       ("a bag of crisps", "chips"), ("can I have a can", None), ("hello", None)]:
        if route(text) != want:
            bad.append((text, want, route(text)))
    for b in bad:
        print("FAIL", b)
    print(f"selftest: {'ok' if not bad else f'{len(bad)} failures'}")
    return not bad


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(0 if selftest() else 1)
    for a in sys.argv[1:]:
        print(f"{a!r} -> {route(a)}")
