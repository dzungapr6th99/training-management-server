"""Run the training-design conversations through the live app, serially."""

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


def check_behavior(row):
    replies = [turn["reply"] for turn in row["turns"]]
    designs = [(reply.get("form_patch") or {}).get("train_design") for reply in replies]
    current = next((d for d in reversed(designs) if d), {})
    topic = row["topic"]
    if topic == "environment_context":
        for index, turn in enumerate(row["turns"]):
            expected = turn["input"].get("expect", {})
            reply = turn["reply"]
            design = (reply.get("form_patch") or {}).get("train_design") or {}
            patch, values = design.get("patch", {}), design.get("values", {})
            action = json.loads(reply["analysis"])["action"]
            if expected.get("allow_empty_dataset") and action == "clarify":
                preview = design.get("preview") or {}
                assert not reply.get("pending_action") and preview.get("ok") is False and preview.get("available") == 0, f"Turn {index}: no real empty-dataset evidence"
                assert preview.get("ranges") == expected["ranges"], f"Turn {index}: wrong interpreted scene ranges"
                assert values.get("steps") == expected["steps"], f"Turn {index}: lost requested steps"
                continue
            if expected.get("clarify") or expected.get("either_bright_or_clarify") and action == "clarify":
                assert action == "clarify" and not reply.get("pending_action"), f"Turn {index}: unknown/unsupported requirement was not clarified"
                if expected.get("checkpoint_lookup"):
                    trace = json.loads(reply["analysis"])
                    assert trace.get("scenario") == "training_design:checkpoint_lookup", "Checkpoint reference was treated as a task"
                    assert "training_design.read_checkpoint_source" in trace.get("tools", []), "Checkpoint lookup was skipped"
                    assert "training_design.resolve_task" not in trace.get("tools", []), "Checkpoint text reached task resolution"
                    assert trace.get("checkpoint_candidates"), "Missing suggestions from real checkpoint catalog"
                    assert set(trace["checkpoint_candidates"]) <= set(row["checkpoint_catalog"]), "Invented checkpoint candidate"
                    assert not design and trace.get("context_selection", {}).get("evicted") == 0, "Unknown ID created/evicted a configuration"
                continue
            assert action == "read" and reply.get("pending_action"), f"Turn {index}: no valid configuration proposal"
            if expected.get("either_bright_or_clarify"):
                expected = {"ranges": {"visual": [60, 85]}}
            for key in ("steps", "init_model_id"):
                if key in expected:
                    assert values.get(key) == expected[key], f"Turn {index}: {key}={values.get(key)} expected {expected[key]}"
            if "filter_enabled" in expected:
                assert patch.get("filter_enabled") is expected["filter_enabled"], f"Turn {index}: stale environment filter"
            for group, limits in expected.get("ranges", {}).items():
                assert (patch.get("filter_ranges") or {}).get(group) == limits, f"Turn {index}: wrong/missing {group} range"
            if "source_ranges" in expected:
                source = row["checkpoint_expectations"][expected["source_ranges"]]
                assert patch.get("filter_ranges") == source["applied_ranges"], f"Turn {index}: checkpoint ranges differ from actual source"
            if "same_as_turn" in expected:
                assert design["id"] == designs[expected["same_as_turn"]]["id"], f"Turn {index}: lost active configuration"
    elif topic == "typo_task":
        assert not replies[0].get("pending_action") and designs[0]["task_id"] is None
        assert current["task_id"] == "shelfpicking_local_data" and current["patch"]["filter_ranges"]["visual"] == [15, 40]
    elif topic in {"unknown_task", "existing_without_data", "unsupported_geometry", "phase_units"}:
        assert not replies[-1].get("pending_action"), "Unsupported/incomplete goal got an executable proposal"
        assert json.loads(replies[-1]["analysis"])["action"] in {"clarify", "unavailable", "unsupported"}
    elif topic == "guided":
        assert [d["stage"] for d in designs] == ["goal", "parameters", "parameters", "sampling", "sampling", "final"], "Section approvals did not continue the conversation correctly"
        assert len({d["id"] for d in designs}) == 1
        assert current["values"]["steps"] == 5000 and current["values"]["batch_size"] == 4
        assert current["values"]["lr"] == 1e-5 and current["values"]["phase_targets"] == {"squeeze": 0.3}, "Requested optimizer or sampling values were lost"
        assert current["patch"]["filter_ranges"]["visual"] == [15, 40]
    elif topic in {"delegate", "run_request_not_approval"}:
        assert current["stage"] == "final" and replies[-1]["pending_action"]["tool"] == "local_train_design"
        assert current["values"]["steps"] == 20000 and current["values"]["batch_size"] == 8 and current["values"]["lr"] is None
    elif topic == "multiple_groups":
        assert current["patch"]["filter_ranges"]["visual"] == [60, 85] and current["patch"]["filter_ranges"]["spatial"] == [60, 85]
        assert current["stage"] == "final", "Explicit delegated defaults did not reach final review"
    elif topic == "coupled_physics":
        assert current["patch"]["filter_ranges"]["physical"] == [15, 40]
        assert current["stage"] == "final", "Explicit delegated defaults did not reach final review"
    elif topic == "test_band_guard":
        assert not replies[-1].get("pending_action") and current["values"]["ranges"]["visual"] == [0, 100], "Invalid test range was silently clamped/approved"
    elif topic == "stale_approval":
        assert replies[0]["pending_action"]["proposal_id"] != replies[1]["pending_action"]["proposal_id"]
        assert designs[1]["values"]["steps"] == 6000 and designs[1]["values"]["batch_size"] == 4
        assert json.loads(replies[-1]["analysis"])["action"] == "clarify" and not replies[-1].get("pending_action")
    elif topic == "reject_keep_draft":
        assert current["id"] == designs[0]["id"] and current["values"]["steps"] == 6000
        assert current["patch"]["filter_ranges"]["visual"] == [15, 40] and current["task_id"] == designs[0]["task_id"]
        assert current["stage"] == "final" and replies[-1].get("pending_action"), "Deictic dataset reference corrupted the draft"
    elif topic == "unrelated_does_not_erase":
        assert json.loads(replies[1]["analysis"])["action"] == "unsupported"
        assert current["id"] == designs[0]["id"] and current["stage"] == "final" and current["patch"]["filter_ranges"]["visual"] == [15, 40]
    elif topic == "real_one_step_approval":
        assert designs[0]["stage"] == "final" and current["stage"] == "submitted"
    row["mechanical_checks"] = "passed against actual HTTP responses; still requires semantic review"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--case", action="append")
    parser.add_argument("--allow-one-step-job", action="store_true")
    parser.add_argument("--suite", type=Path, default=ROOT / "eval/datasets/local_train_design_live.json")
    parser.add_argument("--quiet-replies", action="store_true")
    args = parser.parse_args()
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    out = ROOT / "logs/local-agent/train-design-benchmark" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)

    def request(path, body=None):
        req = urllib.request.Request(args.base + path,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None,
            headers={"Content-Type": "application/json; charset=utf-8"})
        with urllib.request.urlopen(req, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))

    def save(path, value):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

    sources = {"tasks": request("/api/tasks"), "datasets": request("/api/datasets"), "models": request("/api/models"), "jobs_before": request("/api/jobs"),
               "suite": str(args.suite), "suite_sha256": hashlib.sha256(args.suite.read_bytes()).hexdigest(),
               "started_at": datetime.now(UTC).isoformat(),
               "app_source_hashes": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in sorted([*(ROOT / "src/local_agent").rglob("*.py"), ROOT / "src/api/routes.py"])}}
    assert not any(j["type"] == "train" and j["status"] in {"running", "queued"} for j in sources["jobs_before"]), "Training is active"
    sources["checkpoint_sources"] = {}
    for model_id in suite.get("checkpoint_sources", []):
        detail = request("/api/model-detail?" + urllib.parse.urlencode({"id": model_id}))
        model = detail["model"]
        dataset = request("/api/datasets/" + urllib.parse.quote(model["dataset_id"], safe=""))
        jobs = [j for j in sources["jobs_before"] if j["type"] == "train" and j["status"] == "succeeded"
                and j["params"].get("run") == model["run_id"]]
        job = max(jobs, key=lambda j: j["id"]) if jobs else None
        metadata = request("/api/datasets/" + urllib.parse.quote(dataset["id"], safe="") + "/scope")
        raw = ((job or {}).get("params", {}).get("filter") or {}).get("ranges") or metadata.get("ranges", {})
        sources["checkpoint_sources"][model_id] = {"model": model, "training_job": job,
            "dataset_scope": metadata, "scope_response_sha256": hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest(),
            "applied_ranges": {key: value for key, value in raw.items() if key in {"visual", "spatial", "physical"}}}
    save(out / "sources.json", sources)
    rows = []
    for case in suite["cases"]:
        if args.case and case["id"] not in args.case:
            continue
        row = {"id": case["id"], "topic": case["topic"], "question_expectation": case["expected"], "turns": [],
               "checkpoint_expectations": sources["checkpoint_sources"],
               "checkpoint_catalog": [model["id"] for model in sources["models"]],
               "source": "real_app_http", "grade": "unreviewed", "session_id": "train-design-bench-" + uuid4().hex}
        if case.get("requires_job") and not args.allow_one_step_job:
            row.update(grade="not_run", reason="Explicit --allow-one-step-job required")
            save(out / (case["id"] + ".json"), row)
            rows.append(row)
            continue
        history = []
        remembered = {}
        last = None
        final_approval = None
        before = request("/api/jobs")
        if suite.get("read_only") and any(j["status"] in {"running", "queued"} for j in before):
            row.update(grade="not_run", reason="Active job; stopped read-only benchmark to avoid competing for resources")
            save(out / (case["id"] + ".json"), row)
            rows.append(row)
            break
        try:
            for turn in case["turns"]:
                if "chat" in turn:
                    message = "[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /"
                    if history:
                        message += "\n\nLịch sử hội thoại:\n" + "\n".join(history[-6:])
                    message += "\n\nTin nhắn mới của User: " + turn["chat"]
                    last = request("/api/v1/chat", {"message": message, "raw_input": turn["chat"],
                        "session_id": row["session_id"], "copilot_mode": "other"})
                    trace = json.loads(last["analysis"])
                    row["turns"].append({"input": turn, "reply": last})
                    assert trace.get("route") == "local_fallback" and trace.get("used_local_model") and str(trace.get("local_model")).startswith("qwen"), "Not the real Qwen app flow"
                    history.extend(["User: " + turn["chat"], "Agent: " + last["response"]])
                    if turn.get("remember"):
                        remembered[turn["remember"]] = last
                else:
                    stale = turn.get("stale_approve")
                    source = remembered[stale] if stale else last
                    if turn.get("repeat_approval"):
                        body = final_approval
                    else:
                        pending = source.get("pending_action")
                        assert pending and pending["proposal_id"], "Expected a real pending approval"
                        if turn.get("approve_section"):
                            assert pending["tool"] == "local_train_design_section", "Section approval must not run a job"
                        if turn.get("approve_one_step"):
                            assert pending["tool"] == "local_train_design" and pending["args"]["steps"] == 1 and pending["args"]["batch_size"] == 1, "Only one-step job allowed"
                        action = "reject" if turn.get("reject") else "approve"
                        body = {"session_id": row["session_id"], "resume": action + ":" + pending["proposal_id"]}
                        if turn.get("approve_one_step"):
                            final_approval = body
                    last = request("/api/v1/chat/resume", body)
                    row["turns"].append({"input": turn, "reply": last})
                    history.append("Agent: " + last["response"])
                save(out / (case["id"] + ".json"), row)
            after = request("/api/jobs")
            new_ids = sorted({j["id"] for j in after} - {j["id"] for j in before})
            row["new_jobs"] = [j for j in after if j["id"] in new_ids]
            if not case.get("requires_job"):
                assert not new_ids, f"Unexpected job creation: {new_ids}"
            else:
                train_jobs = [j for j in row["new_jobs"] if j["type"] == "train"]
                assert len(train_jobs) == 1 and train_jobs[0]["params"]["steps"] == 1, "Approval created wrong/duplicate training work"
            check_behavior(row)
            row["grade"] = "needs_manual_review"
        except Exception as exc:
            row.update(grade="fail", reason=str(exc) or type(exc).__name__)
        save(out / (case["id"] + ".json"), row)
        rows.append(row)
        print(case["id"] + ": " + row["grade"], flush=True)
        if last and not args.quiet_replies:
            print(last["response"], flush=True)
    save(out / "index.json", {"source": "real_app_http", "cases": [{"id": r["id"], "grade": r["grade"]} for r in rows]})
    print("Artifacts: " + str(out), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
