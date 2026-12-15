"""Existing product routers wired to fake storage and optional fake train process, for live UI tests."""

import argparse
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn

from src.services.studio_db import StudioPaths
from src.services.studio_indexer import StudioIndex
from src.services.studio_jobs import StudioJobs, stop_process_tree
from src.services.train_preflight import PreflightConfig
from tests.fault_injection.cases.preflight import CASES
from tests.fault_injection.common import make_app, require_fixture_path
from tests.test_services.test_train_preflight import PreflightLauncher


def build_app(base: Path, case_id: str):
    require_fixture_path(base)
    is_worker = case_id.startswith("P")
    sample_layout = (base / "sample" / "data_root").is_dir()
    paths = StudioPaths(
        db=base / "studio.db",
        data_root=base / "sample" / "data_root" if sample_layout else base,
        assets_root=base / "sample" / "assets_root" if sample_layout else base / "assets",
        train_python=Path(sys.executable),
    )
    app = make_app(
        paths,
        base / "review.db",
        isaac=None if case_id == "E07" else Path(sys.executable),
        scripts=base / "eval-scripts",
        budget=0.00001 if case_id == "E06" else 24.0,
    )
    if is_worker:
        mode = next(c[2] for c in CASES if c[0] == case_id)
        cfg = PreflightConfig(
            budget_hours=0.005 if mode == "budget" else 24.0, timeout_s=0.5 if mode == "timeout" else 30.0
        )
        opts = {"hang": "20"} if mode in ("timeout", "cancel") else ({"exit": "2"} if mode == "error" else {})
        app.state.job_runner = StudioJobs(
            paths,
            StudioIndex(paths),
            launcher=PreflightLauncher(pre=opts),
            gpu_probe=lambda: 0.5 if mode == "vram" else 8.0,
            preflight=cfg,
        )
    else:
        app.state.job_runner.ensure_started = lambda: None

    @app.get("/__fault_injection__", include_in_schema=False)
    def identity():
        return {"fixture_only": True, "case_id": case_id, "storage": str(base), "fake_train": is_worker}

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            runner = app.state.job_runner
            for process in list(runner._procs.values()):
                stop_process_tree(process)
            runner.stop()

    app.router.lifespan_context = lifespan
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", required=True, type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--port", type=int, default=18801)
    args = parser.parse_args()
    uvicorn.run(build_app(args.storage.resolve(), args.case.upper()), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
