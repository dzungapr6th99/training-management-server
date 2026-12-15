"""Re-score stored shelf-picking trial records with the fc-v2 rules (spec 009 US0), without the sim.

    python shelf_local_rescore.py --runs-dir <results/shelfpicking_local_data/<v>/<split>/<label>/runs>
                                  [--expert-range FILE] [--to fc-v2]

For every `<name>.jsonl` (not already a `.fc-*` file) it writes `<name>.fc-v2.jsonl` next to it. The original file is
never touched. Records keep every field; `fc`, `fc_detail`, `fc_version`, `success` are replaced and `warnings`,
`notes`, `handover` are added. `sim_version` gets `fc-v2` in place of `fc-v1`, so new and re-scored runs share a key.

An old record lacks some inputs (item poses before the skill, the tote box, the shelf front): the rules reuse the stored
fc-v1 verdict for those classes (FC01, FC05, FC06, extraction), which the v2 change does not alter. A JSON summary goes
to stdout. Pure Python + numpy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shelf_local_fc as lfc  # noqa: E402


def telemetry_of(rec: dict[str, Any]) -> lfc.TrialTelemetry:
    tel = rec.get("telemetry") or {}
    det = rec.get("fc_detail") or {}
    poses1 = {n: (tuple(p["pos"]), tuple(p["quat"])) for n, p in (rec.get("final_poses") or {}).items()} or None
    contacts = (det.get("FC04") or {}).get("pairs")
    reason = rec.get("reason")
    policy = rec.get("n_infer") is not None or reason == "skill timed out"
    skill_timed_out = (reason == "skill timed out") if policy else (rec.get("fc") or {}).get("FC08")
    return lfc.TrialTelemetry(
        target=rec.get("target") or "", stage=rec.get("stage") or "",
        t=tel.get("t"), grip_cmd=tel.get("grip_cmd"), grip_width=tel.get("grip_width"), held=tel.get("held"),
        tip_in_shelf=tel.get("tip_in_shelf"), target_pos=tel.get("target_pos"),
        tip_pos=tel.get("tip_pos"), tip_quat=tel.get("tip_quat"),
        poses0=None, poses1=poses1, contacts=contacts, elapsed_s=rec.get("elapsed_s"),
        limit_s=(det.get("FC08") or {}).get("limit_s"), settle_drift_cm=(det.get("FC07") or {}).get("drift_cm"),
        skill_t0=rec.get("skill_t0"), handover_t=rec.get("handover_t"), skill_timed_out=skill_timed_out,
        extra={"prior": {"fc": rec.get("fc") or {}, "fc_detail": det},
               "target_in_tote": rec.get("target_in_tote"), "extracted_target": rec.get("extracted_target")})


def rescore(rec: dict[str, Any], expert_range: dict[str, Any] | None = None) -> dict[str, Any]:
    if not rec.get("scenario") or rec.get("stage") == "refused" or not rec.get("fc"):
        return rec  # suite_stop lines, refusals, records without classes: unchanged
    th = lfc.Thresholds(**{k: v for k, v in (rec.get("thresholds") or {}).items()
                           if k in lfc.Thresholds.__dataclass_fields__})
    out = lfc.classify(telemetry_of(rec), th, version=lfc.FC_VERSION_V2, expert_range=expert_range)
    new = {**rec, **out, "rescored_from": rec.get("fc_version") or lfc.FC_VERSION}
    if isinstance(new.get("sim_version"), str):
        new["sim_version"] = new["sim_version"].replace(lfc.FC_VERSION, lfc.FC_VERSION_V2)
    return new


def rescore_file(src: Path, expert_range: dict[str, Any] | None) -> dict[str, Any]:
    old, new = [], []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # line still being written
        old.append(rec)
        new.append(rescore(rec, expert_range))
    dst = src.with_name(src.stem + f".{lfc.FC_VERSION_V2}.jsonl")
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new), encoding="utf-8")
    pairs = [(a, b) for a, b in zip(old, new) if a.get("scenario") and a.get("fc")]
    return {
        "file": src.name, "out": dst.name, "n": len(pairs),
        "success_before": sum(1 for a, _ in pairs if a.get("success")),
        "success_after": sum(1 for _, b in pairs if b.get("success")),
        "fc02_to_fc03": sum(1 for a, b in pairs if (a["fc"].get("FC02") and not b["fc"].get("FC02")
                                                    and b["fc"].get("FC03"))),
        "fc08_cleared": sum(1 for a, b in pairs if a["fc"].get("FC08") and b["fc"].get("FC08") is False),
        "fc04_warnings": sum(1 for _, b in pairs if "FC04" in (b.get("warnings") or [])),
        "handover_ok": sum(1 for _, b in pairs if (b.get("handover") or {}).get("ok")),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", required=True, action="append", help="a runs/ folder; repeat for several")
    ap.add_argument("--expert-range", default=None)
    ap.add_argument("--to", default=lfc.FC_VERSION_V2, choices=[lfc.FC_VERSION_V2])
    a = ap.parse_args(argv)
    rng = json.loads(Path(a.expert_range).read_text(encoding="utf-8")) if a.expert_range else None
    files = []
    for d in a.runs_dir:
        for src in sorted(Path(d).glob("*.jsonl")):
            if ".fc-" in src.name or src.name.endswith(".used.json"):
                continue
            files.append(rescore_file(src, rng))
    print(json.dumps({"to": a.to, "files": files,
                      "success_delta": sum(f["success_after"] - f["success_before"] for f in files),
                      "fc02_to_fc03": sum(f["fc02_to_fc03"] for f in files)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
