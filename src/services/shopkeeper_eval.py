"""Read new local FR2 runs and historical Shop2 Jetson logs."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from src.models.flow import Shop2BenchRun, ShopkeeperRun
from src.services.studio_indexer import wilson


def read_runs(root: Path) -> list[ShopkeeperRun]:
    files = sorted(
        [*root.glob("logs/eval_simtest_shop2_*.episodes.jsonl"),
         *root.glob("results/jetson_eval_groot_shop2_*.jsonl")],
        key=lambda path: path.stat().st_mtime, reverse=True,
    )
    runs = []
    for path in files:
        rows = {}
        malformed = 0
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or type(row.get("seed")) is not int or type(row.get("success")) is not bool:
                    raise ValueError("invalid episode")
            except ValueError:
                malformed += 1
                continue
            rows[row["seed"]] = row
        groups = defaultdict(list)
        for row in rows.values():
            groups[(row.get("target") or "—", row.get("side") or "—", row.get("grasp") or "—")].append(row)
        valid = [row for row in rows.values() if row.get("valid", row.get("error") is None)]
        wins = sum(row["success"] for row in valid)
        runs.append(ShopkeeperRun(
            name=path.name, source="local" if path.parent.name == "logs" else "jetson_legacy",
            attempted=len(rows), valid=len(valid), success=wins, invalid=len(rows) - len(valid), malformed=malformed,
            wilson95=wilson(wins, len(valid)) if valid else None,
            reasons=Counter(row["reason"] for row in rows.values() if row.get("reason")),
            groups=[{
                "sku": sku, "side": side, "grasp": grasp,
                "valid": sum(bool(row.get("valid", row.get("error") is None)) for row in group),
                "success": sum(row["success"] and bool(row.get("valid", row.get("error") is None)) for row in group),
                "attempted": len(group),
            } for (sku, side, grasp), group in sorted(groups.items())],
        ))
    return runs


BENCH_FC = {"FC01": "wrong item", "FC02": "missed grasp", "FC03": "target not reached", "FC05": "dropped the item",
            "FC06": "knocked other items", "FC07": "set down badly", "FC08": "timeout / stalled"}
STAGE_KEYS = ("request", "target", "side", "grasp", "task", "success", "valid", "reason", "fc", "fail_step", "cause",
              "stopped_early", "sim_s", "lifted_m", "tilt_deg", "others_moved_m", "phases", "error")


def read_bench_runs(root: Path) -> list[Shop2BenchRun]:
    """`results/shop2_bench_<label>.jsonl` (shop2_sim.py --bench), newest first: summary per suite, item x arm,
    failure class x step, and every case (setup, prompt of each request, outcome, class, step, cause)."""
    runs = []
    for path in sorted(root.glob("results/shop2_bench_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        rows = {}
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("case"), str) and isinstance(row.get("stages"), list):
                rows[row["case"]] = row
        if not rows:
            continue
        rs = list(rows.values())
        valid = [r for r in rs if r.get("valid")]
        wins = sum(bool(r.get("success")) for r in valid)
        suites = defaultdict(list)
        for r in valid:
            suites[r.get("suite") or "?"].append(r)
        cells = defaultdict(lambda: [0, 0])
        fails = Counter()
        for r in valid:
            for s in r["stages"]:
                cells[(s.get("target"), s.get("side"))][0] += 1
                cells[(s.get("target"), s.get("side"))][1] += bool(s.get("success"))
                if s.get("fc"):
                    fails[(s["fc"], s.get("fail_step"))] += 1
        first = rs[0]
        report = path.with_suffix(".md")
        runs.append(Shop2BenchRun(
            name=path.name, profile=first.get("profile"), version=first.get("version"), transport=first.get("transport"),
            benchmark={k: (str(v) if v is not None else None) for k, v in (first.get("benchmark") or {}).items()},
            cases=len(rs), valid=len(valid), success=wins, wilson95=wilson(wins, len(valid)) if valid else None,
            suites=[{"suite": s, "cases": len(v), "success": sum(bool(r.get("success")) for r in v),
                     "early_stops": sum(bool(x.get("stopped_early")) for r in v for x in r["stages"]),
                     "requests": sum(len(r["stages"]) for r in v),
                     "sim_s_mean": round(sum(x.get("sim_s") or 0 for r in v for x in r["stages"])
                                         / max(1, sum(len(r["stages"]) for r in v)), 1)}
                    for s, v in sorted(suites.items())],
            item_arm=[{"item": k[0], "side": k[1], "requests": n, "success": w} for k, (n, w) in sorted(cells.items())],
            failures=[{"fc": fc, "name": BENCH_FC.get(fc, fc), "step": step, "count": n}
                      for (fc, step), n in sorted(fails.items())],
            rows=[{"case": r["case"], "suite": r.get("suite"), "seed": r.get("seed"), "light": r.get("light"),
                   "success": bool(r.get("success")), "valid": bool(r.get("valid")), "requests": r.get("requests"),
                   "requests_done": r.get("requests_done"), "wall_s": r.get("wall_s"),
                   "stages": [{k: s.get(k) for k in STAGE_KEYS} for s in r["stages"]]}
                  for r in sorted(rs, key=lambda r: r["case"])],
            report=str(report.relative_to(root)).replace("\\", "/") if report.is_file() else None,
        ))
    return runs
