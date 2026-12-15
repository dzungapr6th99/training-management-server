"""Evaluate a policy on a fixed TwinBelt scene file (<data-root>/eval/*.json, "robot": "twinbelt"), so two models compare fairly.

The web runs it through fr2_bundle_job.py (Eval Shopkeeper, "Chạy bằng bundle"). Scene file: shop2-fr2-cases/1 with, per case, seed, target,
n_t, side, task and the pose of every item. By hand:
  TWINBELT_EVAL_CASES=FILE.json  D:\\Isaac\\isaacsim\\python.bat twinbelt_eval_repeat.py --headless --port N --agent-cameras camera1,camera1_depth
      --results-json NEW.jsonl [--capture DIR --capture-cams head,outside]
  python twinbelt_eval_repeat.py --build OLD.jsonl OLD.log FILE.json     the scenes of an earlier evaluation, from its item tracks and its log

Scoring (twinbelt_eval_score.py; Dung 2026-12-13): main = the right item type picked; secondary = set down on the front counter, upright, no
other item moved. An episode still holding the requested item when the time is up goes on, at most EXTRA_S more.
The camera bodies on the forearms are hidden: the recorded data of shop2_twinbelt_v1_plus_side was made without them.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

import twinbelt_eval_score as S

BUILD = sys.argv[2:] if sys.argv[1:2] == ["--build"] else None
if BUILD:
    sys.argv = [sys.argv[0], "--headless"]

import twinbelt_shop_sim as T  # noqa: E402

Z, X = T.Z, T.X
EXTRA_S = float(os.environ.get("TWINBELT_EVAL_EXTRA_S", "16"))
CRITERIA = {"main": ["item", "grasp", "finish"], "secondary": ["hold", "neighbors", "place"]}


def build(results, log, out):
    layouts = dict(re.findall(r"eval seed (\d+): layout seed (\d+)", Path(log).read_text(encoding="utf-8", errors="replace")))
    cases = []
    for f in sorted(Path(results + ".tracks").glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        _, pos, yaw = X.layout(np.random.default_rng(int(layouts[f.stem])))
        pos, live = np.asarray(pos, float), d["start"][:, 2] > 0.5
        off = float(np.abs(pos[live] - d["start"][live]).max())
        if off > 1e-3 or (pos[~live][:, 2] > 0.5).any() or list(d["item_key"]) != list(Z.ITEM_KEY):
            raise SystemExit(f"scene {f.stem} differs from the earlier one by {off:.4f} m")
        cases.append({"case": f"seed-{f.stem}", "kind": "single", "seed": int(f.stem), "target": str(d["key"]), "n_t": int(d["n_t"]),
                      "side": str(d["side"]), "task": str(d["task"]), "pos": pos.tolist(), "yaw": np.asarray(yaw, float).tolist()})
    doc = {"schema": Z.FR2_SCHEMA, "robot": "twinbelt", "made": f"from {Path(results).name}", "items": sorted({c["target"] for c in cases}),
           "item_key": list(Z.ITEM_KEY), "episode_seconds": 24.0, "scene": {"layout": Z.args.layout, "counter_top_m": Z.args.counter_top},
           "switches": {"SHOP2_LIGHT_RAND": "1"}, "criteria": CRITERIA, "cases": cases}
    Path(out).write_text(json.dumps(doc), encoding="utf-8")
    print(f"[build] {len(cases)} scenes -> {out}", flush=True)


def hide_forearm_cameras():
    from pxr import UsdGeom

    names = []
    for p in Z.stage.Traverse():
        if p.GetPath().pathString.startswith("/World/robot") and p.GetParent().GetName().endswith("_hand_camera_link") and p.IsA(UsdGeom.Gprim):
            UsdGeom.Imageable(p).MakeInvisible()
            names.append(p.GetName())
    print(f"[eval] hidden on the forearms: {names}", flush=True)


def holding():
    ep, p = T.EVAL["ep"], T._item_positions()[0]
    want = np.array([k == ep["key"] for k in Z.ITEM_KEY]) & (np.asarray(ep["pos"])[:, 2] > 0.5)
    return bool((p[want, 2] - np.asarray(ep["pos"])[want, 2] > 0.03).any())


def longer(episode):
    def run(self, task, steps, exec_steps, observe, apply, *, seed):
        n = {"end": steps}

        class Steps(int):                      # `done < expected_steps` and `expected_steps - done` of LocalPolicy.episode
            def __gt__(self, done):
                if done >= n["end"] and done < steps + int(EXTRA_S * Z.HZ) and holding():
                    if n["end"] == steps:
                        print(f"[eval] seed {seed}: still holding the item at {steps / Z.HZ:.0f} s, goes on", flush=True)
                    n["end"] = done + exec_steps
                return done < n["end"]

            def __sub__(self, done):
                return n["end"] - done

        if TRACE_INPUTS:
            observe_sim = observe
            inputs = Path(Z.args.results_json + ".inputs") / str(seed)
            inputs.mkdir(parents=True, exist_ok=True)
            chunk = 0

            def observe():
                nonlocal chunk
                state, images = observe_sim()
                np.savez(inputs / f"{chunk:03d}.npz", state=state, **dict(zip(self.cam_names, images)))
                chunk += 1
                return state, images

        raw, filtered, cmd, actual = [], [], [], []

        def transform_chunk(actions):
            if TRACE_JOINTS:
                raw.extend(actions.copy())
            return LP.smooth_chunk(actions) if SMOOTH_ACTIONS else actions

        if TRACE_JOINTS:
            apply_action = apply

            def apply(action):
                filtered.append(np.array(action, dtype=np.float32, copy=True))
                apply_action(action)
                cmd.append(np.array(Z.tgt, dtype=np.float32, copy=True))
                actual.append(np.array(Z.q_full(), dtype=np.float32, copy=True))

        done = episode(self, task, Steps(steps), exec_steps, observe, apply, seed=seed, transform_chunk=transform_chunk)
        if TRACE_JOINTS and raw:
            folder = Path(Z.args.results_json + ".joints")
            folder.mkdir(exist_ok=True)
            np.savez(folder / f"{seed}.npz", names=np.asarray(Z.ALL), raw=raw, filtered=filtered, cmd=cmd, q=actual,
                     smooth_actions=SMOOTH_ACTIONS,
                     seed=seed, hz=Z.HZ, exec_steps=exec_steps, task=task)
        return steps if done > steps else done   # evaluate_policy expects `steps`
    return run


TRACE_JOINTS = False
TRACE_INPUTS = False
SMOOTH_ACTIONS = False
TALLY = {"n": 0, "picked": 0}


def apply_score(row, t):
    """TwinBelt levels instead of shop2_sim's all-or-nothing end state; fc / secondary as the web's eval store wants them."""
    T.save_item_track()
    s = S.score(Z.args.results_json + f".tracks/{row['seed']}.npz")
    moved = f"{100 * s['others_moved_m']:.0f} cm"
    row.update({k: s.get(k) for k in ("picked", "placed", "upright", "clean", "picked_item", "delivered")}, criteria=CRITERIA,
               success=s["picked"], reason=s["reason"], steps_run=s["steps"])
    for k in ("fc", "fail_step", "cause"):
        row.pop(k, None)
    if not s["picked"]:
        row["fc"], row["fail_step"], row["cause"] = {
            "wrong_type": ("FC01", "grasp", f"picked {s['picked_item']} instead of {row['target']}"),
            "knocked_not_lifted": ("FC02", "grasp", f"touched items (moved up to {moved}) but lifted none"),
            "no_grasp": ("FC03", "reach", "never moved an item")}[s["reason"]]
        return
    extra = []
    if not s["placed"]:
        extra.append(("FC07", "carry", "picked the right item but it does not rest on the front counter"))
    elif not s["upright"]:
        extra.append(("FC07", "release", "the item lies on the front counter"))
    if s["others_moved_m"] > S.OTHERS_M:
        extra.append(("FC06", "unknown", f"another item moved {moved}"))
    row["secondary"] = [{"fc": a, "fail_step": b, "cause": c, "t_s": t} for a, b, c in extra]


def finish(row, failed):
    cap = Z.CAP
    if row.get("error") or row.get("reason") in ("transport_error", "invalid_sim_state"):
        for k in ("fc", "fail_step", "cause"):
            row.pop(k, None)
        row.update(valid=False, success=False, criteria=CRITERIA)
        T.save_item_track()
        _finish(row, failed=False)
        return
    end = cap.k if cap.fail_k is None else cap.fail_k
    apply_score(row, round(end / cap.hz, 2))
    if (not row["success"] or row.get("secondary")) and cap.remaining() == 0 and cap.fail_k is None:
        cap.fail(end)
        Z.settle(cap.remaining())
    _finish(row, failed=not row["success"])
    TALLY["n"] += 1
    TALLY["picked"] += row["success"]
    got = "GẮP ĐÚNG" if row["success"] else "KHÔNG ĐẠT"
    print(f"[eval] cảnh {row['seed']}: {got} | món {row['target']} ({row['side']}) | đã gắp: {row['picked_item']} | lên quầy: {row['placed']}, "
          f"đứng: {row['upright']}, không đụng món khác: {row['clean']} | gắp đúng {TALLY['picked']}/{TALLY['n']}", flush=True)


def prepare():
    """Scenes, scoring and the resume point (rows already in the results file are kept)."""
    if not (Z.args.port and Z.args.results_json and Z.args.capture):
        sys.exit("twinbelt_eval_repeat: --port, --results-json and --capture are needed")
    global TRACE_JOINTS, TRACE_INPUTS, SMOOTH_ACTIONS
    doc = json.loads(Path(os.environ["TWINBELT_EVAL_CASES"]).read_text(encoding="utf-8"))
    TRACE_JOINTS = doc.get("trace_joints") is True
    TRACE_INPUTS = doc.get("trace_inputs") is True
    SMOOTH_ACTIONS = doc.get("smooth_actions") is True
    if SMOOTH_ACTIONS:
        print("[eval] action smoothing enabled: [0.25, 0.5, 0.25], chunk endpoints unchanged", flush=True)
    if doc.get("robot") != "twinbelt" or doc["item_key"] != list(Z.ITEM_KEY):
        sys.exit("twinbelt_eval_repeat: this scene file is not for the TwinBelt robot and these items")
    cases = {c["seed"]: c for c in doc["cases"]}
    limit, res = int(os.environ.get("TWINBELT_EVAL_LIMIT", "0")), Path(Z.args.results_json)
    old = [json.loads(x) for x in res.read_text(encoding="utf-8").splitlines() if x.strip()] if res.is_file() else []
    TALLY.update(n=sum(bool(r["valid"]) for r in old), picked=sum(bool(r["success"]) for r in old))
    have = {r["seed"] for r in old}
    todo = [s for s in sorted(cases) if s not in have][:limit or None]
    print(f"[eval] {len(cases)} scenes, {len(old)} already done, {len(todo)} to run", flush=True)

    def eval_task(seed, target=""):
        c = cases[seed]
        return {"seed": seed, "pos": np.array(c["pos"]), "yaw": np.array(c["yaw"]), "key": c["target"], "n_t": c["n_t"], "side": c["side"],
                "task": c["task"], "grasp": "policy"}

    def evaluate():   # evaluate_policy runs one block of consecutive seeds
        while todo:
            n = next((k for k in range(1, len(todo)) if todo[k] != todo[k - 1] + 1), len(todo))
            Z.args.seed, Z.args.episodes = todo[0], n
            del todo[:n]
            evaluate_block()

    evaluate_block = Z.evaluate_policy
    Z.eval_task, Z.evaluate_policy = eval_task, evaluate


if BUILD:
    build(*BUILD)
    Z.simulation_app.close()
elif __name__ == "__main__":
    import shop2_local_policy as LP

    prepare()
    LP.LocalPolicy.episode = longer(LP.LocalPolicy.episode)
    _finish = Z.CAP.finish
    Z.CAP.finish = finish
    hide_forearm_cameras()
    Z.main()
