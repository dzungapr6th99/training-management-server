"""Second batch: lifecycle, interrupted eval and adversarial inputs. Findings are not relabeled as passes."""

import argparse
import subprocess
import sys
import traceback
from datetime import datetime

from tests.fault_injection.cases import adversarial, eval_execution, input_robustness, job_lifecycle
from tests.fault_injection.common import CLIENT_TZ, OUTPUTS, ROOT, Evidence
from tests.fault_injection.run import render_report


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    selected = args.case.upper() if args.case else None
    known = set(job_lifecycle.CASES + eval_execution.CASES + [c[0] for c in adversarial.CASES + input_robustness.CASES])
    if selected and selected not in known:
        parser.error("Unknown second-batch case")
    run_id = args.run_id or "batch2-" + datetime.now(CLIENT_TZ).strftime("%Y%m%d-%H%M%S")
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in run_id):
        parser.error("Invalid run ID")
    out, runtime = OUTPUTS / run_id, ROOT / "data" / "fault-injection" / run_id
    if out.exists() or runtime.exists():
        parser.error("Run already exists")
    out.mkdir(parents=True)
    evidence = Evidence(out, runtime)
    meta = dict(
        run_id=run_id,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
        runtime=str(runtime),
        selected_case=selected,
        runner_error=None,
        batch=2,
    )
    try:
        if not selected or selected.startswith("J"):
            job_lifecycle.run(evidence, selected)
        if not selected or selected.startswith("Q"):
            eval_execution.run(evidence, selected)
        if not selected or selected.startswith("X"):
            adversarial.run(evidence, selected)
        if not selected or selected.startswith("B"):
            input_robustness.run(evidence, selected)
    except Exception:
        meta["runner_error"] = traceback.format_exc()
        print(meta["runner_error"], flush=True)
        (out / "runner-error.txt").write_text(meta["runner_error"], encoding="utf-8")
    evidence.finish(meta)
    render_report(out)
    print(f"Report: {out / 'report.md'}", flush=True)
    return 2 if meta["runner_error"] else int(any(not c["verified"] for c in evidence.records))


if __name__ == "__main__":
    raise SystemExit(main())
