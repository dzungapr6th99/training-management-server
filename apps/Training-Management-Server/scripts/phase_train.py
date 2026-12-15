"""lerobot training with phase-balanced sampling (spec 009 US2, contracts/sim-and-train-scripts.md).

    <train python> phase_train.py --phase-plan=<file> <all lerobot_train flags>

1. Requires lerobot 0.6.1 (the sampler hook depends on how that version builds its sampler); otherwise exits 2.
2. Replaces `lerobot.scripts.lerobot_train.EpisodeAwareSampler` with a factory that returns `PhaseBalancedSampler`
   with the same arguments plus the plan. lerobot's `drop_last=False`, resume offsets and the rest stay unchanged.
3. When the sampler is built (after lerobot validated the config), writes `<output_dir>/phase_report.json`: planned vs.
   achieved share by real phase, plus `lead_in_share`, for epoch 1 and for the run's `steps × batch_size`.
4. Calls lerobot's `main()` with the remaining argv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REQUIRED = "0.6.1"
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _flag(argv: list[str], name: str) -> str | None:
    for i, a in enumerate(argv):
        if a.startswith(f"{name}="):
            return a.split("=", 1)[1]
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
    return None


def split_args(argv: list[str]) -> tuple[str, list[str]]:
    plan, rest, skip = None, [], False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            continue
        if a.startswith("--phase-plan="):
            plan = a.split("=", 1)[1]
        elif a == "--phase-plan":
            plan, skip = argv[i + 1], True
        else:
            rest.append(a)
    if not plan:
        raise SystemExit("phase_train.py: --phase-plan=<file> is required")
    return plan, rest


def make_factory(plan: dict, output_dir: str | None, steps: int, batch_size: int):
    from phase_sampler import PhaseBalancedSampler

    def factory(*args, **kwargs):
        s = PhaseBalancedSampler(*args, plan=plan, batch_size=batch_size, **kwargs)
        if output_dir:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "phase_report.json").write_text(json.dumps(s.report(steps, batch_size), indent=1),
                                                   encoding="utf-8")
        return s

    return factory


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    plan_file, rest = split_args(argv)
    import lerobot

    if getattr(lerobot, "__version__", None) != REQUIRED:
        print(f"phase_train.py needs lerobot {REQUIRED}, found {getattr(lerobot, '__version__', 'unknown')}",
              file=sys.stderr)
        return 2
    plan = json.loads(Path(plan_file).read_text(encoding="utf-8"))
    steps = int(_flag(rest, "--steps") or 0)
    batch = int(_flag(rest, "--batch_size") or plan.get("batch_size") or 1)
    import lerobot.scripts.lerobot_train as lt

    lt.EpisodeAwareSampler = make_factory(plan, _flag(rest, "--output_dir"), steps, batch)
    sys.argv = [sys.argv[0], *rest]
    lt.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
