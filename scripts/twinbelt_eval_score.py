"""Score a policy evaluation of the TwinBelt shop from the item poses of every step (twinbelt_shop_sim.py --port).

  python twinbelt_eval_score.py RESULTS.jsonl [--out SUMMARY.json]

The request names an item type, so any item of that type counts. The episode is judged 1 s after the first item has come to rest on the
front counter (the policy may go on and fetch again afterwards: reported as "again"); without one, at the last step.
Three levels, in order of priority; a lower one never turns a higher one into a failure:
  1. picked  (main, = success): the first item held more than 8 cm above its place for 0.5 s is of the requested type
  2. placed  : it then rests on the front counter; upright: and stands (tilt <= 20 deg)
  3. clean   : upright, and no other item moved more than 2 cm
"""
import argparse
import collections
import glob
import json
import math

import numpy as np

FRONT_Y, OTHERS_M, TILT, HZ = 0.19, 0.02, 20.0, 25


def wilson(k, n, z=1.96):
    if not n:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, m - h), 3), round(min(1.0, m + h), 3)]


def score(f):
    d = np.load(f, allow_pickle=True)
    # evaluate_policy reads the items twice a step when it saves pictures (--frames)
    twice = len(d["pos"]) > 3 and np.array_equal(d["pos"][0:len(d["pos"]) - 1:2], d["pos"][1::2])
    pos, q, keys, want = d["pos"][::1 + twice], d["quat"][::1 + twice], d["item_key"], str(d["key"])
    start = pos[0]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2), -1, 1)))
    live = start[:, 2] > 0.5                           # parked items are under the floor
    from_wing = live & (start[:, 1] < FRONT_Y)
    still = np.zeros(pos.shape[:2], bool)
    still[HZ // 2:] = np.linalg.norm(pos[HZ // 2:] - pos[:-(HZ // 2)], axis=2) < 0.003
    rest = still & (pos[..., 1] >= FRONT_Y) & (pos[..., 2] - start[:, 2] < 0.06) & (pos[..., 2] - start[:, 2] > -0.15) & from_wing
    came = np.argwhere(rest)
    row = {"seed": int(d["seed"]), "target": want, "side": str(d["side"]), "task": str(d["task"]), "steps": len(pos)}
    lifted = [i for i in np.flatnonzero(live) if (pos[:, i, 2] - start[i, 2]).max() > 0.08]
    row["lifted"] = [str(keys[i]) for i in lifted]
    up = (pos[..., 2] - start[:, 2] > 0.08) & live      # a box lying on its side already sits 5 cm higher
    n_up = np.cumsum(up, 0)
    held = np.argwhere(n_up[HZ // 2:] - n_up[:-(HZ // 2)] == HZ // 2)      # above its place for 0.5 s on end
    got = str(keys[held[0][1]]) if len(held) else None
    row.update(picked_item=got, picked=got == want, placed=False, upright=False, clean=False)
    if len(came):
        t, n = int(came[0][0]), int(came[0][1])
        e = min(t + HZ, len(pos) - 1)
        others = [i for i in np.flatnonzero(live) if i != n]
        moved = float(np.linalg.norm(pos[e, others, :2] - start[others, :2], axis=1).max())
        row.update(delivered=str(keys[n]), same_one=n == int(d["n_t"]), time_s=round(t / HZ, 1), tilt_deg=round(float(tilt[e, n]), 1),
                   others_moved_m=round(moved, 3), again=bool(np.linalg.norm(pos[e:, others] - pos[e, others], axis=2).max() > 0.05))
        if row["picked"] and keys[n] == want:
            row.update(placed=True, upright=bool(tilt[e, n] <= TILT))
            row["clean"] = row["upright"] and moved <= OTHERS_M
    else:
        moved = float(np.linalg.norm(pos[-1, live, :2] - start[live, :2], axis=1).max())
        row.update(delivered=None, others_moved_m=round(moved, 3))
    why = (("wrong_type" if got else "knocked_not_lifted" if moved > OTHERS_M else "no_grasp") if not row["picked"]
           else "not_placed" if not row["placed"] else "fell_over" if not row["upright"] else "others_moved" if not row["clean"] else None)
    row.update(success=row["picked"], reason=why)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = sorted((score(f) for f in glob.glob(a.results + ".tracks/*.npz")), key=lambda r: r["seed"])
    for r in rows:
        print(r)
    per = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["target"]][0] += r["success"]
        per[r["target"]][1] += 1
    k = sum(r["success"] for r in rows)
    out = {"episodes": len(rows), "success": k, "rate": round(k / max(1, len(rows)), 3), "wilson95": wilson(k, len(rows)),
           "levels": {x: {"success": sum(r[x] for r in rows), "wilson95": wilson(sum(r[x] for r in rows), len(rows))}
                      for x in ("picked", "placed", "upright", "clean")},
           "per_item": {i: {"success": v[0], "episodes": v[1],
                            **{x: sum(r[x] for r in rows if r["target"] == i) for x in ("placed", "upright", "clean")}} for i, v in sorted(per.items())},
           "reasons": dict(collections.Counter(r["reason"] for r in rows if r["reason"])), "rows": rows}
    print(json.dumps({x: v for x, v in out.items() if x != "rows"}, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
