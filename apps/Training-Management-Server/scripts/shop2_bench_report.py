"""Report of a shop2 benchmark run (shop2_sim.py --bench): Markdown, no Isaac.

    python shop2_bench_report.py --results run.jsonl [--results more.jsonl] [--out report.md]

Sections: per suite (success, Wilson 95 % range, early stops, time), per item x arm, failure classes x step, then every
case: its setup (seed, light, requests), the prompt of each request, the outcome, failure class, step and cause.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

FC = {"FC01": "wrong item", "FC02": "missed grasp", "FC03": "target not reached", "FC05": "dropped the item",
      "FC06": "knocked other items", "FC07": "set down badly", "FC08": "timeout / stalled"}
STEPS = ("reach", "grasp", "lift", "carry", "place", "release")
NAMES = {"coca_cola": "coca", "pepsi": "pepsi", "lime_soda": "lime soda", "milk_carton": "milk", "snack_box": "snack",
         "yakult": "yakult", "brown_coffee": "coffee", "water_bottle": "water"}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f} %, {100 * lo:.0f}-{100 * hi:.0f})" if n else "-"


def light_text(lt):
    if not lt:
        return "training light"
    return (f"{lt['band']}{' warm' if lt['warm'] else ''}: dome {lt['dome_intensity']} @ {lt['dome_kelvin']} K, "
            f"key {lt['key_intensity']} @ {lt['key_elev_deg']} deg")


def load(paths):
    rows = {}
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["case"]] = r  # a re-run of a case keeps the last row
    return list(rows.values())


def report(rows):
    out = []
    valid = [r for r in rows if r["valid"]]
    first = rows[0] if rows else {}
    out.append(f"# Shop2 benchmark: {first.get('profile')} {first.get('version')} ({first.get('transport')})\n")
    b = first.get("benchmark") or {}
    out.append(f"Benchmark {b.get('task')} {b.get('version')}/{b.get('split')}; {len(rows)} cases, {len(valid)} valid; "
               f"{sum(r['success'] for r in valid)} passed. Range = Wilson 95 %.\n")

    out.append("## Per suite\n\n| Suite | Passed | Early stops | Requests run | Sim time (mean) | Wall time |\n|---|---|---|---|---|---|")
    by_suite = defaultdict(list)
    for r in valid:
        by_suite[r["suite"]].append(r)
    for s, rs in sorted(by_suite.items()):
        st = [x for r in rs for x in r["stages"]]
        out.append(f"| {s} | {rate(sum(r['success'] for r in rs), len(rs))} | "
                   f"{sum(x['stopped_early'] for x in st)}/{len(st)} | {len(st)} of {sum(r['requests'] for r in rs)} | "
                   f"{sum(x['sim_s'] for x in st) / max(1, len(st)):.1f} s | {sum(r['wall_s'] for r in rs) / 60:.0f} min |")

    out.append("\n## Per item and arm (every request)\n\n| Item | Left arm | Right arm | All |\n|---|---|---|---|")
    cell = defaultdict(lambda: [0, 0])
    for r in valid:
        for x in r["stages"]:
            for k in ((x["target"], x["side"]), (x["target"], "all")):
                cell[k][0] += x["success"]
                cell[k][1] += 1
    for item in sorted({x["target"] for r in valid for x in r["stages"]}):
        out.append(f"| {NAMES.get(item, item)} | " + " | ".join(rate(*cell[(item, a)]) for a in ("left", "right", "all"))
                   + " |")

    out.append("\n## By request in a chain\n\n| Request | Passed |\n|---|---|")
    req = defaultdict(lambda: [0, 0])
    for r in valid:
        for x in r["stages"]:
            req[x["request"]][0] += x["success"]
            req[x["request"]][1] += 1
    for k in sorted(req):
        out.append(f"| {k} | {rate(*req[k])} |")

    out.append("\n## Failure class x step\n\n| Class | " + " | ".join(STEPS) + " | Total |\n|---|"
               + "---|" * (len(STEPS) + 1))
    fc = Counter((x["fc"], x["fail_step"]) for r in valid for x in r["stages"] if x["fc"])
    for c in sorted({k for k, _ in fc}):
        out.append(f"| {c} {FC.get(c, '')} | " + " | ".join(str(fc[(c, s)] or "") for s in STEPS)
                   + f" | {sum(v for (k, _), v in fc.items() if k == c)} |")
    bad = [r for r in rows if not r["valid"]]
    if bad:
        out.append("\nInvalid (not counted): " + ", ".join(f"{r['case']} ({r['reason']})" for r in bad))

    out.append("\n## Every case\n")
    for r in sorted(rows, key=lambda r: (r["suite"], int(r["case"].rsplit("-", 1)[-1]))):
        verdict = "PASS" if r["success"] else ("INVALID" if not r["valid"] else "FAIL")
        out.append(f"### {r['case']}: {verdict}\n")
        out.append(f"- Setup: seed {r['seed']}, {r['requests']} request(s), {light_text(r.get('light'))}, "
                   f"policy {r.get('profile')} {r.get('version')} ({r.get('transport')}), {r['wall_s']:.0f} s wall")
        for x in r["stages"]:
            res = "OK" if x["success"] else f"{x['fc']} {FC.get(x['fc'], '')} at step **{x['fail_step']}**: {x['cause']}"
            stop = " (stopped early)" if x["stopped_early"] else ""
            out.append(f"- Request {x['request']}: {NAMES.get(x['target'], x['target'])}, {x['side']} arm, "
                       f"{x['grasp']} grasp. Prompt: \"{x['task']}\"")
            out.append(f"  - Result: {res}{stop}; {x['sim_s']} s sim, lifted "
                       f"{100 * (x['lifted_m'] or 0):.0f} cm, tilt {x['tilt_deg']} deg, others moved "
                       f"{100 * x['others_moved_m']:.1f} cm; steps " + " > ".join(f"{p} {t}s" for p, t in x["phases"]))
            if x.get("error"):
                out.append(f"  - Error: {x['error']}")
        if r["requests_done"] < r["requests"]:
            out.append(f"- Requests {r['requests_done'] + 1}-{r['requests']} not run (request {r['fail_request']} failed)")
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", action="append", required=True, help="results JSONL of shop2_sim.py --bench")
    ap.add_argument("--out", default="", help="Markdown file (default: print)")
    a = ap.parse_args()
    text = report(load(a.results))
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"report -> {a.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
