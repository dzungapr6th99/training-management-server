"""Demo chung cho các scenario fault injection của spec 004: một lệnh, chọn case + biến thể bằng tham số.

    python -m tests.fault_injection.demo --list
    python -m tests.fault_injection.demo --case X04 --variant invalid
    python -m tests.fault_injection.demo --case X04 --variant valid
    python -m tests.fault_injection.demo --case Q08 --variant cancel --headless --seconds 1

Mỗi lần chạy: dựng fixture + DB giả MỚI dưới `data/fault-injection/demo-<case>-<variant>-<giờ>/` (từ chối đường dẫn khác),
khởi động backend test riêng (router sản phẩm thật trên DB giả) và `apps/ai-frontend` nguyên bản trỏ vào backend đó, gửi
đầu vào qua HTTP, mở màn frontend tương ứng cùng tab JSON response. Lưu `request.json` / `response.json` / `steps.json` /
`fixture.json` trong thư mục chạy; ảnh màn hình chỉ khi có `--screenshot`. Mở frontend cần Node.js, `pnpm install` trong
`apps/ai-frontend` và Playwright (`pip install playwright`, `python -m playwright install chromium`); thiếu thì chạy chỉ backend.

Không launch train GPU hay Isaac: gate1 / submit eval không chạy worker; Q08 chạy runner eval thật với sim / policy giả.
Cổng bận thì dừng; chỉ tắt tiến trình do script tạo. Frontend làm đổi file tracked thì dừng và báo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = ROOT / "data" / "fault-injection"
FAKES = ROOT / "tests" / "eval_fakes"
TASK = "dual_orca_pick"
CONTROL = "fixture_G01/000001"


@dataclass(frozen=True)
class Variant:
    model_id: str
    expected: str
    fail_checks: tuple[str, ...] = ()  # gate1: các check phải `fail`; rỗng = phải passed


@dataclass(frozen=True)
class Case:
    profile: str  # adversarial | robustness | eval_submit | eval_cancel
    title: str
    variants: dict[str, Variant] = field(default_factory=dict)


def _gate1_case(cid: str, profile: str, title: str, fails: tuple[str, ...]) -> Case:
    return Case(profile, title, {
        "invalid": Variant(f"fixture_{cid}/000001", "HTTP 200; passed=false; " + ", ".join(f"{c}=fail" for c in fails)
                           + ("; màn Datasets data_check=fail cùng câu" if "dataset_stats" in fails else ""), fails),
        "valid": Variant(CONTROL, "HTTP 200; passed=true (đối chứng G01)"),
    })


CASES: dict[str, Case] = {
    "X01": _gate1_case("X01", "adversarial", "Độ phân giải camera lệch, không resize", ("image_resolution",)),
    "X02": Case("adversarial", "Nghĩa đóng/mở gripper theo tên cột", {
        "invalid": Variant("fixture_X02/000001",
                           "HTTP 200; joint_convention nêu quy ước theo tên cột, 'chưa có metadata' (không đọc field "
                           "gripper_semantics tự đặt)"),
        "valid": Variant(CONTROL, "HTTP 200; passed=true (đối chứng G01)"),
    }),
    "X03": _gate1_case("X03", "adversarial", "Stats sai schema", ("dataset_stats",)),
    "X04": _gate1_case("X04", "adversarial", "Normalizer std NaN", ("state_variance",)),
    "X05": _gate1_case("X05", "adversarial", "Normalizer std +Inf", ("state_variance",)),
    "X06": _gate1_case("X06", "adversarial", "Normalizer std âm", ("state_variance",)),
    "X07": _gate1_case("X07", "adversarial", "Normalizer thiếu một chiều", ("state_variance",)),
    "X08": _gate1_case("X08", "adversarial", "Normalizer tensor rỗng", ("state_variance",)),
    "X09": _gate1_case("X09", "adversarial", "Normalizer shape khác payload", ("state_variance",)),
    "X10": _gate1_case("X10", "adversarial", "Stats min > max", ("dataset_stats", "joint_convention")),
    "X11": _gate1_case("X11", "adversarial", "Stats min NaN", ("dataset_stats", "joint_convention")),
    "X12": Case("eval_submit", "Model fail cổng 1 xin eval", {
        "invalid": Variant("fixture_X12/000001", "HTTP 400; detail nêu cổng 1 / joint_convention; không tạo job eval"),
        "valid": Variant(CONTROL, "HTTP 200; có id / report_id; tạo đúng 1 job eval (không chạy worker)"),
    }),
    "B01": _gate1_case("B01", "robustness", "Stats min chứa chuỗi", ("dataset_stats", "joint_convention")),
    "B02": _gate1_case("B02", "robustness", "Stats min là scalar", ("dataset_stats", "joint_convention")),
    "B03": _gate1_case("B03", "robustness", "control_hz không phải số", ("joint_convention",)),
    "B04": _gate1_case("B04", "robustness", "URDF limit không phải số", ("joint_convention",)),
    "B05": _gate1_case("B05", "robustness", "Safetensors offset 2**100", ("state_variance",)),
    "Q08": Case("eval_cancel", "Hủy eval: report ngừng running", {
        "cancel": Variant(CONTROL, "job cancelled; report partial, suite chuẩn giữ nguyên"),
        "running": Variant(CONTROL, "đối chứng: job còn chạy; report running"),
    }),
}


# ------------------------------------------------------------------------------------------------ fixture
def require_fixture_path(path: Path) -> Path:
    resolved = Path(path).resolve()
    if resolved == FIXTURE_ROOT.resolve() or not resolved.is_relative_to(FIXTURE_ROOT.resolve()):
        raise SystemExit(f"Demo chỉ nhận đường dẫn dưới {FIXTURE_ROOT}: {resolved}")
    return resolved


def _placeholder_scripts(base: Path) -> Path:
    scripts = base / "eval-scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    for name in ("dual_orca_pick_sim.py", "policy_server.py"):
        (scripts / name).write_text("# test placeholder, never executed\n", encoding="utf-8")
    return scripts


def prepare(profile: str, base: Path) -> dict:
    """Dựng fixture + DB giả mới; trả thông tin fixture (không đọc DB thật)."""
    from tests.fault_injection.cases import adversarial, gate1, input_robustness

    require_fixture_path(base)
    if profile == "robustness":
        paths = input_robustness.build(base)
    elif profile in ("adversarial", "eval_submit"):
        paths = adversarial.build(base)
    else:  # eval_cancel: như cancel_case của bộ Q, chạy qua server riêng
        paths = gate1.build(base)
        _prepare_eval_cancel(base)
    _placeholder_scripts(base)
    return {"db": str(paths.db), "data_root": str(paths.data_root), "assets_root": str(paths.assets_root)}


def _prepare_eval_cancel(base: Path) -> None:
    from src.services.eval_protocol import load_protocol

    scripts = base / "scripts"
    scripts.mkdir()
    shutil.copy2(FAKES / "fake_common.py", scripts / "fake_common.py")
    shutil.copy2(FAKES / "fake_policy_server.py", scripts / "policy_server.py")
    # Suite chuẩn chạy xong ngay; các suite sau chờ 60 s để kịp hủy / xem trạng thái running (sim giả, không Isaac).
    (scripts / "dual_orca_pick_sim.py").write_text(
        "import sys,time,runpy\n"
        f"sys.path.insert(0, {str(FAKES)!r})\n"
        "out=sys.argv[sys.argv.index('--results-json')+1]\n"
        "if not out.endswith('nominal.jsonl'): time.sleep(60)\n"
        "sys.argv += ['--task','dual']\n"
        f"runpy.run_path({str(FAKES / 'fake_sim.py')!r},run_name='__main__')\n",
        encoding="utf-8",
    )
    protocols = base / "protocols"
    protocols.mkdir()
    protocol = load_protocol(TASK)
    protocol.levels.screening_episodes = 2
    protocol.sim.kind = "demo"
    (protocols / f"{TASK}.json").write_text(json.dumps(protocol.model_dump(), ensure_ascii=False), encoding="utf-8")


def _input_files(base: Path, model_id: str) -> list[dict]:
    run = model_id.split("/")[0]
    dataset = "fixture-" + run.removeprefix("fixture_")
    files = [base / "datasets/lerobot" / dataset / "meta" / n for n in ("info.json", "stats.json")]
    pm = base / "outputs" / run / "checkpoints/000001/pretrained_model"
    files += sorted(pm.glob("*.json")) + sorted(pm.glob("*.safetensors"))
    return [{"path": str(p.relative_to(base)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in files if p.is_file()]


# ------------------------------------------------------------------------------------------------ server
def build_app(profile: str, base: Path, case_id: str, variant: str):
    from contextlib import asynccontextmanager

    from src.services.studio_db import StudioPaths
    from src.services.studio_indexer import StudioIndex
    from src.services.studio_jobs import StudioJobs, stop_process_tree
    from tests.fault_injection.common import make_app

    base = require_fixture_path(base)
    paths = StudioPaths(db=base / "studio.db", data_root=base, assets_root=base / "assets",
                        train_python=Path(sys.executable))
    if profile == "eval_cancel":
        runner = StudioJobs(paths, StudioIndex(paths), gpu_probe=lambda: 8.0)  # không đọc GPU thật
        original_env = runner.hf_env
        runner.hf_env = lambda: {**original_env(), "PYTHONPATH": os.pathsep.join((str(ROOT), str(FAKES))),
                                 "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        app = make_app(paths, base / "review.db")
        app.state.job_runner = runner
        from src.main import wire_eval

        wire_eval(app, paths, protocols_dir=base / "protocols", isaac_python=Path(sys.executable),
                  scripts_dir=base / "scripts")
    else:
        app = make_app(paths, base / "review.db", isaac=Path(sys.executable), scripts=base / "eval-scripts")
        app.state.job_runner.ensure_started = lambda: None  # job ở lại hàng chờ: không chạy tiến trình nào

    @app.get("/__fault_injection__", include_in_schema=False)
    def identity():
        return {"fixture_only": True, "case_id": case_id, "variant": variant, "storage": str(base)}

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            jobs = app.state.job_runner
            for process in list(jobs._procs.values()):
                stop_process_tree(process)
            jobs.stop()

    app.router.lifespan_context = lifespan
    return app


def serve(args) -> int:
    import uvicorn

    app = build_app(args.serve_profile, Path(args.serve_storage), args.case, args.variant)
    uvicorn.run(app, host="127.0.0.1", port=args.api_port, log_level="warning")
    return 0


# ------------------------------------------------------------------------------------------------ inject
def _record(response) -> dict:
    try:
        body, kind = response.json(), "json"
    except ValueError:
        body, kind = {"text": response.text}, "text"
    return {"status": response.status_code, "body": body, "body_format": kind,
            "content_type": response.headers.get("content-type")}


def _call(client, steps, method, url, **kw) -> dict:
    response = client.request(method, url, **kw)
    step = {"request": {"method": method, "url": url, **{k: v for k, v in kw.items() if v is not None}},
            "response": _record(response)}
    steps.append(step)
    return step["response"]


def _eval_jobs(client, steps) -> int:
    jobs = _call(client, steps, "GET", "/api/jobs")["body"]
    return sum(1 for j in jobs if isinstance(j, dict) and j.get("type") == "eval")


def inject(client, case_id: str, variant: str) -> tuple[list[dict], str, bool]:
    """Gửi đầu vào qua HTTP; trả (các bước request/response, route frontend, khớp kỳ vọng?)."""
    case, v = CASES[case_id], CASES[case_id].variants[variant]
    who = client.get("/__fault_injection__").json()
    if who.get("fixture_only") is not True or who.get("case_id") != case_id or who.get("variant") != variant:
        raise SystemExit("Từ chối inject: server không phải backend test của đúng case / biến thể")
    steps: list[dict] = []
    if case.profile in ("adversarial", "robustness"):
        r = _call(client, steps, "GET", "/api/gate1", params={"model_id": v.model_id})
        status = {c["name"]: c["status"] for c in r["body"].get("checks", [])} if r["status"] == 200 else {}
        ok = r["status"] == 200 and (
            all(status.get(c) == "fail" for c in v.fail_checks) and r["body"]["passed"] is False
            if v.fail_checks else
            (r["body"]["passed"] is True or case_id == "X02")
        )
        if case_id == "X02" and ok:
            joint = next(c for c in r["body"]["checks"] if c["name"] == "joint_convention")
            ok = "chưa có metadata" in joint["reason"]
        if ok and r["body"].get("dataset_id"):
            # X03: màn Datasets (`data_check`) và cổng 1 (`dataset_stats`) phải cùng kết quả, cùng câu cho một dataset
            ds = _call(client, steps, "GET", f"/api/datasets/{r['body']['dataset_id']}")
            stats = next(c for c in r["body"]["checks"] if c["name"] == "dataset_stats")
            data = (ds["body"] or {}).get("data_check") or {}
            ok = ds["status"] == 200 and data.get("status") == stats["status"] and data.get("reason") == stats["reason"]
        return steps, f"/review/{v.model_id}", ok
    if case.profile == "eval_submit":
        before = _eval_jobs(client, steps)
        r = _call(client, steps, "POST", "/api/jobs/eval", json={"model_id": v.model_id, "task_id": TASK})
        after = _eval_jobs(client, steps)
        if variant == "invalid":
            ok = r["status"] == 400 and "kiểm tra tĩnh" in str(r["body"].get("detail")) and after == before
        else:
            ok = r["status"] == 200 and "report_id" in r["body"] and after == before + 1
        # Frontend có màn gửi eval thì mở màn đó; chưa có thì màn Review của model (thấy cổng 1) + tab JSON response.
        return steps, eval_submit_route() or f"/review/{v.model_id}", ok
    # eval_cancel (Q08)
    r = _call(client, steps, "POST", "/api/jobs/eval", json={"model_id": v.model_id, "task_id": TASK})
    if r["status"] != 200:
        return steps, "/evals/reports", False
    jid, rid = r["body"]["id"], r["body"]["report_id"]
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:  # chờ suite chuẩn xong (qua API, không đọc file)
        rep = client.get(f"/api/eval-reports/{rid}")
        if rep.status_code == 200 and rep.json().get("suites_done", 0) >= 1:
            break
        time.sleep(0.5)
    if variant == "cancel":
        _call(client, steps, "POST", f"/api/jobs/{jid}/cancel")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and client.get(f"/api/jobs/{jid}").json().get("status") not in (
                "cancelled", "failed", "succeeded"):
            time.sleep(0.3)
    job = _call(client, steps, "GET", f"/api/jobs/{jid}")
    rep = _call(client, steps, "GET", f"/api/eval-reports/{rid}")
    if variant == "cancel":
        ok = job["body"].get("status") == "cancelled" and rep["body"].get("status") == "partial" \
            and rep["body"].get("suites_done", 0) >= 1
    else:
        ok = job["body"].get("status") == "running" and rep["body"].get("status") == "running"
    return steps, f"/evals/reports/{rid}", ok


# ------------------------------------------------------------------------------------------------ chạy
FRONTEND_APP = ROOT / "apps" / "ai-frontend" / "src" / "app"
EVAL_SUBMIT_CALL = re.compile(r"""POST\(\s*["']/api/jobs/eval["']""")


def eval_submit_route(app_dir: Path | None = None) -> str | None:
    """Route của màn frontend gửi eval (gọi `api.POST("/api/jobs/eval")`), dò trong `apps/ai-frontend` hiện tại; None nếu
    frontend chưa có màn đó (20/11: chưa có). Khi frontend thêm màn này, demo X12 tự mở màn đó, không cần sửa script."""
    app = app_dir or FRONTEND_APP
    src = app.parent
    if not src.is_dir():
        return None
    for f in sorted(src.rglob("*.tsx")):
        if "node_modules" in f.parts or not EVAL_SUBMIT_CALL.search(f.read_text(encoding="utf-8", errors="ignore")):
            continue
        d = f.parent
        while d != app and app in d.parents and not (d / "page.tsx").is_file():
            d = d.parent
        if (d / "page.tsx").is_file() and (d == app or app in d.parents):
            parts = [TASK if p.startswith("[") else p for p in d.relative_to(app).parts]
            return "/" + "/".join(parts)
    return None


def frontend_missing() -> list[str]:
    """Những thứ còn thiếu để mở frontend (không thuộc requirements.txt của app); rỗng = đủ."""
    missing = []
    if shutil.which("node") is None:
        missing.append("Node.js (https://nodejs.org), rồi chạy lại")
    if not (ROOT / "apps" / "ai-frontend" / "node_modules" / "next").is_dir():
        missing.append("thư viện frontend: `cd apps/ai-frontend` rồi `pnpm install`")
    try:
        import playwright  # noqa: F401
    except ImportError:
        missing.append("Playwright: `pip install playwright` rồi `python -m playwright install chromium`")
    return missing


def _port_free(port: int) -> bool:
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _tracked_changes() -> set[str]:
    out = subprocess.run(["git", "diff", "--name-only"], cwd=ROOT, capture_output=True, text=True, check=False)
    return set(out.stdout.split())


def _wait_http(url: str, process, timeout: float) -> None:
    import httpx

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if process.poll() is not None:
            raise SystemExit(f"Server dừng với mã {process.returncode}; xem servers.log")
        try:
            if httpx.get(url, timeout=2, trust_env=False).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    raise SystemExit(f"Server không sẵn sàng: {url}")


def _stop(process) -> None:
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def _main_step(profile: str, steps: list[dict]) -> dict:
    """Bước để ghi request.json / response.json: gate1 → GET /api/gate1; X12 → POST eval; Q08 → GET report cuối."""
    if profile == "eval_submit":
        return next(s for s in steps if s["request"]["method"] == "POST")
    if profile == "eval_cancel":
        return next((s for s in reversed(steps) if "/api/eval-reports/" in s["request"]["url"]), steps[-1])
    return steps[0]


def _dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _list() -> None:
    print("Case  Biến thể  Hồ sơ        Kỳ vọng")
    for cid, case in CASES.items():
        for name, v in case.variants.items():
            print(f"{cid:5} {name:9} {case.profile:12} {v.expected}  [{case.title}]")


def _browse(args, route: str, response_file: Path, run_dir: Path) -> None:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    url = f"http://127.0.0.1:{args.frontend_port}{route}"
    # Dùng Chromium đã cài của Playwright nếu bản đi kèm package chưa được tải (không cài thêm gì vào môi trường).
    installed = sorted(Path(os.environ.get("LOCALAPPDATA", "")).glob("ms-playwright/chromium-*/chrome-win64/chrome.exe"))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=args.headless, **({"executable_path": str(installed[-1])} if installed else {}))
        context = browser.new_context(viewport={"width": 1440, "height": 1000})
        page = context.new_page()
        response = page.goto(url, wait_until="networkidle", timeout=180_000)
        print(f"Frontend {url}: HTTP {response.status if response else '?'}", flush=True)
        if args.screenshot:
            page.screenshot(path=str(run_dir / "frontend.png"), full_page=True)
        context.new_page().goto(response_file.as_uri())  # tab JSON response backend
        page.bring_to_front()
        started = time.monotonic()
        print("Đóng trình duyệt hoặc Ctrl+C để tắt server test.", flush=True)
        while not page.is_closed() and (not args.seconds or time.monotonic() - started < args.seconds):
            try:
                page.wait_for_timeout(250)
            except PlaywrightError:
                break
        if browser.is_connected():
            browser.close()


def _input_text(cid: str, variant: str) -> str:
    """Mô tả đầu vào lấy từ định nghĩa scenario của bộ fault injection (không viết lại)."""
    from tests.fault_injection.cases import adversarial, input_robustness

    if cid == "Q08":
        return ("Gửi eval fixture G01 qua API, chờ suite chuẩn xong, hủy job (Windows: runner bị kết thúc cưỡng bức)"
                if variant == "cancel" else "Gửi eval fixture G01, đọc report khi job còn chạy (đối chứng)")
    if variant == "valid":
        return "Fixture G01 hợp lệ (đối chứng)"
    faults = {c[0]: c[2] for c in adversarial.CASES} | {c[0]: c[2] for c in input_robustness.CASES}
    return faults[cid]


def _actual(profile: str, steps: list[dict], cid: str = "") -> str:
    """Output backend rút gọn để đối chiếu với kỳ vọng."""
    main = _main_step(profile, steps)
    r, body = main["response"], main["response"]["body"]
    if profile in ("adversarial", "robustness"):
        if r["status"] != 200:
            return f"HTTP {r['status']}"
        fails = [c["name"] for c in body["checks"] if c["status"] == "fail"]
        out = f"HTTP 200; passed={str(body['passed']).lower()}; fail={', '.join(fails) or '—'}"
        ds = next((s["response"]["body"] for s in steps if s["request"]["url"].startswith("/api/datasets/")), None)
        if isinstance(ds, dict) and ds.get("data_check"):
            out += f"; màn Datasets data_check={ds['data_check']['status']} (cùng câu với cổng 1)"
        joint = next((c["reason"] for c in body["checks"] if c["name"] == "joint_convention"), "")
        if cid == "X02" and "chưa có metadata" in joint:  # X02: quy ước gripper theo tên cột
            out += "; joint_convention: " + joint[joint.index("gripper"):joint.index("xác minh") + 8]
        return out
    if profile == "eval_submit":
        counts = [sum(1 for j in s["response"]["body"] if j.get("type") == "eval")
                  for s in steps if s["request"]["url"] == "/api/jobs"]
        what = str(body.get("detail"))[:90] + "…" if "detail" in body else f"id={body.get('id')}"
        return f"HTTP {r['status']}; {what}; job eval {counts[0]}→{counts[-1]}"
    job = next(s for s in reversed(steps)
               if s["request"]["url"].startswith("/api/jobs/") and s["request"]["method"] == "GET")["response"]["body"]
    return (f"job {job.get('status')}; report HTTP {r['status']} status={body.get('status')} "
            f"{body.get('suites_done')}/{body.get('suites_total')}")


def run_case(cid: str, variant_name: str, args, run_dir: Path, browse: bool) -> dict:
    """Một case / biến thể: fixture mới, backend test (+ frontend nếu `browse`), inject qua HTTP, ghi bằng chứng."""
    import httpx

    storage = run_dir / "storage"
    run_dir.mkdir(parents=True)
    case, variant = CASES[cid], CASES[cid].variants[variant_name]
    info = prepare(case.profile, storage)
    _dump(run_dir / "fixture.json", {
        "case": cid, "variant": variant_name, "title": case.title, "profile": case.profile,
        "model_id": variant.model_id, "input": _input_text(cid, variant_name), "expected": variant.expected,
        "storage": str(storage), **info,
        "inputs": _input_files(storage, variant.model_id) if case.profile != "eval_cancel" else [],
        "scope": "DB / dữ liệu giả mới; router sản phẩm thật; không GPU / Isaac",
    })
    tracked_before = _tracked_changes()
    servers = []
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    api = f"http://127.0.0.1:{args.api_port}"
    result = {"case": cid, "variant": variant_name, "title": case.title, "input": _input_text(cid, variant_name),
              "expected": variant.expected, "actual": None, "status": None, "match": False, "route": None,
              "evidence": run_dir.relative_to(ROOT).as_posix(),
              "rerun": f"python -m tests.fault_injection.demo --case {cid} --variant {variant_name}"}
    with (run_dir / "servers.log").open("w", encoding="utf-8") as log:
        try:
            backend = subprocess.Popen(
                [sys.executable, "-m", "tests.fault_injection.demo", "--case", cid, "--variant", variant_name,
                 "--api-port", str(args.api_port), "--serve-profile", case.profile, "--serve-storage", str(storage)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            servers.append(backend)
            _wait_http(api + "/__fault_injection__", backend, 60)
            if browse:
                frontend = subprocess.Popen(
                    [shutil.which("node") or "node", "node_modules/next/dist/bin/next", "dev", "--hostname",
                     "127.0.0.1", "--port", str(args.frontend_port)],
                    cwd=ROOT / "apps" / "ai-frontend", stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
                    env={**os.environ, "BACKEND_URL": api, "NEXT_TELEMETRY_DISABLED": "1"})
                servers.append(frontend)
                _wait_http(f"http://127.0.0.1:{args.frontend_port}/jobs", frontend, 180)
            with httpx.Client(base_url=api, timeout=60, trust_env=False) as client:
                steps, route, ok = inject(client, cid, variant_name)
            _dump(run_dir / "steps.json", steps)
            main_step = _main_step(case.profile, steps)
            _dump(run_dir / "request.json", main_step["request"])
            _dump(run_dir / "response.json", main_step["response"])
            result.update(actual=_actual(case.profile, steps, cid), status=main_step["response"]["status"], match=ok,
                          route=route)
            if case.profile == "eval_submit" and eval_submit_route() is None:
                result["frontend_note"] = "frontend chưa có màn gửi eval, X12 mở màn Review của model + tab JSON"
            changed = _tracked_changes() - tracked_before
            if changed:
                result["stopped"] = f"chạy frontend làm đổi file tracked: {sorted(changed)}"
                return result
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
            if browse:
                _browse(args, route, run_dir / "response.json", run_dir)
        except KeyboardInterrupt:
            pass
        finally:
            for process in reversed(servers):
                _stop(process)
    return result


def _md(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def write_summary(results: list[dict], path: Path, run_dir: Path) -> None:
    """Một báo cáo tổng hợp cho mọi demo (output backend, vì frontend chưa thống nhất)."""
    ok = sum(1 for r in results if r["match"])
    lines = [
        "# Tổng hợp demo spec 004 — output backend",
        "",
        f"Chạy `python -m tests.fault_injection.demo --all` lúc {datetime.now().strftime('%Y-%m-%d %H:%M')}: "
        f"{ok}/{len(results)} biến thể khớp kỳ vọng. Mỗi biến thể dựng fixture + DB giả mới, backend test riêng (router "
        "sản phẩm thật), gửi đầu vào qua HTTP; không mở frontend (frontend chưa thống nhất), không GPU / Isaac. Bằng "
        f"chứng (request / response / steps / fixture) ở `{run_dir.relative_to(ROOT).as_posix()}/<case>-<biến thể>/` "
        "(vùng dữ liệu test, Git bỏ qua). Mô tả đầu vào lấy từ định nghĩa scenario trong `tests/fault_injection/cases/`.",
        "",
        "| Case | Biến thể | Mô tả case | Đầu vào | Kỳ vọng (output backend) | Thực tế (output backend) | Khớp | Chạy lại |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        actual = r.get("actual") or r.get("stopped") or "không chạy được"
        lines.append("| " + " | ".join(_md(x) for x in (
            r["case"], r["variant"], r["title"], r["input"], r["expected"], actual,
            "✅" if r["match"] else "❌", f"`{r['rerun']}`")) + " |")
    notes = sorted({r["frontend_note"] for r in results if r.get("frontend_note")})
    if notes:
        lines += ["", "Giới hạn frontend: " + "; ".join(notes) + "."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="liệt kê case / biến thể / kỳ vọng")
    ap.add_argument("--all", action="store_true",
                    help="chạy mọi case / biến thể (chỉ backend) và ghi một báo cáo tổng hợp (--summary)")
    ap.add_argument("--summary", type=Path, default=None,
                    help="--all: file Markdown tổng hợp (mặc định <thư mục lượt chạy>/summary.md trong data/fault-injection)")
    ap.add_argument("--case", help="mã scenario ổn định, vd X04, B03, Q08")
    ap.add_argument("--variant", help="biến thể: invalid / valid (Q08: cancel / running)")
    ap.add_argument("--api-port", type=int, default=18801)
    ap.add_argument("--frontend-port", type=int, default=13301)
    ap.add_argument("--api-only", action="store_true", help="không mở frontend (kiểm script / backend)")
    ap.add_argument("--headless", action="store_true", help="trình duyệt không hiện cửa sổ (kiểm script)")
    ap.add_argument("--seconds", type=float, default=0, help="tự đóng sau N giây; 0 = tới khi đóng trình duyệt")
    ap.add_argument("--screenshot", action="store_true", help="lưu frontend.png (mặc định không)")
    ap.add_argument("--serve-profile", help=argparse.SUPPRESS)
    ap.add_argument("--serve-storage", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.list:
        _list()
        return 0
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.all:
        if not _port_free(args.api_port):
            print(f"Cổng đang bận: {args.api_port}. Dừng.", file=sys.stderr)
            return 2
        run_dir = require_fixture_path(FIXTURE_ROOT / f"demo-all-{stamp}")
        results = [run_case(cid, v, args, run_dir / f"{cid}-{v}", browse=False)
                   for cid, case in CASES.items() for v in case.variants]
        summary = args.summary or run_dir / "summary.md"
        write_summary(results, summary, run_dir)
        print(f"Tổng hợp: {summary} — {sum(r['match'] for r in results)}/{len(results)} khớp", flush=True)
        return 0 if all(r["match"] for r in results) else 1
    cid = (args.case or "").upper()
    if cid not in CASES:
        ap.error(f"--case phải là một trong {', '.join(CASES)} (xem --list)")
    if args.variant not in CASES[cid].variants:
        ap.error(f"--variant của {cid}: {', '.join(CASES[cid].variants)}")
    if args.serve_profile:
        return serve(args)
    ports = [args.api_port] + ([] if args.api_only else [args.frontend_port])
    busy = [p for p in ports if not _port_free(p)]
    if busy:
        print(f"Cổng đang bận: {busy}. Dừng (không tắt tiến trình không do script tạo).", file=sys.stderr)
        return 2
    browse = not args.api_only
    if browse:
        missing = frontend_missing()
        if missing:
            needed = "".join(f"\n  - {m}" for m in missing)
            print(f"Không mở được frontend, chạy tiếp chỉ backend (như --api-only). Cần cài:{needed}",
                  file=sys.stderr, flush=True)
            browse = False
    run_dir = require_fixture_path(FIXTURE_ROOT / f"demo-{cid}-{args.variant}-{stamp}")
    result = run_case(cid, args.variant, args, run_dir, browse=browse)
    if result.get("stopped"):
        print(f"DỪNG: {result['stopped']}", file=sys.stderr)
        return 3
    return 0 if result["match"] else 1


if __name__ == "__main__":
    sys.exit(main())
