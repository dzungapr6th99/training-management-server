"""Run reproducible API fault cases, or serve their isolated DB for frontend screenshots."""

from __future__ import annotations

import argparse
import json
import subprocess
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

from tests.fault_injection.cases import eval_protocol, gate1, preflight, review_pipeline
from tests.fault_injection.common import CLIENT_TZ, OUTPUTS, ROOT, Evidence, make_app, selected_check

GROUP_NAMES = {
    "gate1": "Dữ liệu và tương thích cổng 1",
    "normalizer": "Bộ chuẩn hóa checkpoint",
    "review_pipeline": "Quyền duyệt và pipeline",
    "preflight": "Preflight và tài nguyên GPU",
    "eval_protocol": "Đầu vào eval protocol",
    "job_lifecycle": "Hàng chờ và vòng đời job",
    "eval_execution": "Eval bị gián đoạn và báo cáo dở dang",
    "adversarial": "Đầu vào bất thường và giới hạn phát hiện",
    "gpu_real": "Chạy thử CUDA với dataset được sao chép",
    "input_robustness": "Đầu vào sai kiểu và khả năng trả lỗi rõ ràng",
}


def render_report(out: Path):
    out = out.resolve()
    report_argument = out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else out.as_posix()
    result = json.loads((out / "results.json").read_text(encoding="utf-8"))
    cases, meta = result["cases"], result["metadata"]
    passed = sum(c["verified"] for c in cases)
    is_gpu = meta.get("batch") == "gpu"
    is_second = meta.get("batch") == 2
    runner = "continue_run" if is_second else "run"
    example_id = "Q08" if is_second else "G03"
    batch_command = f"python -m tests.fault_injection.{runner}"
    example_command = f"{batch_command} --case {example_id}"
    if is_gpu:
        batch_command = cases[0]["extra"]["replay_command"]
        example_command = batch_command
    lines = [
        "# Báo cáo kiểm lỗi backend và frontend",
        "",
        f"Đợt kiểm: `{meta['run_id']}` · Git `{meta['git_commit']}` · branch `{meta['branch']}`.",
        "",
        f"**{passed}/{len(cases)} ca khớp kỳ vọng kiểm tra; {len(cases) - passed} ca cần xem lại.** "
        "Đạt ở đây nghĩa là phản ứng thực tế khớp kỳ vọng, kể cả khi phản ứng là fail, warn hoặc skip.",
        "",
        (
            "Dataset được sao chép từ dữ liệu gốc; mọi output, DB và cache đặt trong vùng test. "
            "Launcher và số đo GPU là thật. Xem source-before.json/source-after.json để đối chiếu dữ liệu gốc. "
            if is_gpu
            else "Dữ liệu do bộ kiểm sinh, độc lập với DB và dataset train thật. Các API, service và worker là code sản phẩm. "
            "Nhóm preflight dùng tiến trình LeRobot giả và số đo GPU tiêm vào để kiểm luồng; không phải số đo train/model thật. "
            "Nhóm eval_execution chạy runner thật với sim/server giả, không phải Isaac hay policy thật. "
            "Checkpoint cổng 1 có config/normalizer, không có policy weights."
        ),
        "",
        "## Cách chạy lại",
        "",
        "Chạy từ gốc repo bằng Python đã có dependency của dự án:",
        "",
        "```powershell",
        batch_command,
        "",
        "# Chỉ chạy lại một ca; thư mục run mới, không ghi đè bằng chứng cũ",
        example_command,
        "```",
        "",
        "Bộ kiểm tạo fixture và DB riêng dưới `data/fault-injection/<run-id>/`. "
        "Định nghĩa ca phân nhóm ở `../../cases/`. Không reindex DB fixture cổng 1 bằng indexer train: đây là mẫu metadata tổng hợp.",
        "",
        "## Bằng chứng và cách đọc",
        "",
        "Mỗi mục có request, HTTP status, JSON gốc, đường dẫn field cần đọc và snapshot API HTML. "
        "Ảnh API được ghi rõ là API, không dùng thay cho ảnh frontend. HTTP 200 của cổng 1 không đồng nghĩa checkpoint đạt: "
        "đọc `passed` và `checks[].status`. `skip` là chưa kiểm được, không phải đã xác nhận an toàn. "
        "Tên field trong mỗi mục tính từ body HTTP; trong file response.json, body đó nằm dưới khóa `body`, "
        "còn `status` ở ngoài cùng là HTTP status.",
        "",
    ]
    if (out / "baseline.junit.xml").is_file():
        suite = ET.parse(out / "baseline.junit.xml").getroot().find("testsuite")
        lines += [
            "## Test tự động hiện có",
            "",
            f"{suite.get('tests')} ca được thu thập; failures={suite.get('failures')}; "
            f"errors={suite.get('errors')}; skipped={suite.get('skipped')}. "
            "[JUnit gốc](baseline.junit.xml). Đây là bộ test nền, tách với các ca API được ghi bằng chứng bên dưới.",
            "",
        ]
    if is_gpu:
        lines += [
            "## Bảo toàn dữ liệu và cấu hình kiểm",
            "",
            "[Hash dữ liệu gốc trước chạy](source-before.json) · [Đối chiếu sau chạy](source-after.json). "
            "H05/H06 inject không lưu checkpoint để tránh lỗi symlink Windows; không dùng kết quả này thay cho H02 mặc định. "
            "Xem actual_commands và injected_no_checkpoint trong case.json.",
            "",
        ]
    for group, label in GROUP_NAMES.items():
        records = [c for c in cases if c["group"] == group]
        if not records:
            continue
        lines += [f"## {label}", ""]
        for case in records:
            cid = case["id"]
            command = (
                "continue_run"
                if cid.startswith(("J", "Q", "X", "B"))
                else ("gpu_run" if cid.startswith("H") else "run")
            )
            replay = case.get("extra", {}).get(
                "replay_command", f"python -m tests.fault_injection.{command} --case {cid}"
            )
            folder = f"evidence/{cid}"
            request, response = case["request"], case["response"]
            body = response["body"]
            excerpt = body
            if isinstance(body, dict) and "checks" in body:
                if "checks[name=" in case["pointer"]:
                    name = case["pointer"].split("checks[name=", 1)[-1].split("]", 1)[0]
                    excerpt = {"passed": body.get("passed"), "check": selected_check(body, name)}
                else:
                    excerpt = {"passed": body.get("passed"), "checks": body["checks"]}
            elif case["group"] == "preflight":
                excerpt = {k: body.get(k) for k in ("id", "status", "exit_code", "result")}
            lines += [
                f"### {cid} · {case['title']}",
                "",
                f"**Đầu vào và lỗi cài:** {case['fault']}.",
                "",
                f"**Kỳ vọng:** {case['expected']}.",
                "",
                f"**Chạy lại:** `{replay}`. "
                "Lệnh dựng lại fixture và thực hiện request bên dưới; P* còn submit job và chờ worker kết thúc.",
                "",
                f'**Xem trực tiếp trên ai-frontend:** `python -m tests.fault_injection.preview --case {cid} --report "{report_argument}"`. '
                "Script tạo DB giả mới, inject HTTP và mở frontend hiện tại cùng tab JSON. "
                "J/Q/H mở bản sao trạng thái đã lưu, không chạy lại GPU hay mô phỏng; lệnh Chạy lại ở trên mới thực thi ca. "
                "Với chức năng chưa có UI (như validation eval), frontend mở trang liên quan, lý do lỗi đọc ở tab JSON.",
                "",
                f"**API:** `{request['method']} {request['url']}`. "
                f"[Request đầy đủ]({folder}/request.json) · [Chi tiết fixture và cấu hình]({folder}/case.json).",
                "",
                f"**Thực tế:** HTTP **{response['status']}**; "
                f"**{'khớp kỳ vọng' if case['verified'] else 'KHÔNG khớp kỳ vọng — cần kiểm tra'}**.",
                "",
                f"**Định dạng HTTP:** {response.get('content_type', 'không lưu header ở lần chạy này')}. "
                "Nếu body_format=text, body.text là bản bọc để lưu nguyên văn response, không phải JSON backend tự trả.",
                "",
                f"**Vị trí trong JSON:** `{case['pointer']}`. "
                "Giá trị và lý do do backend trả, không viết lại thành lỗi giả.",
                "",
                "```json",
                json.dumps(excerpt, ensure_ascii=False, indent=2),
                "```",
                "",
                f"[Response JSON gốc]({folder}/response.json) · [Snapshot API HTML]({folder}/api.html).",
                "",
            ]
            if case["group"] == "preflight":
                extra = case["extra"]
                explanations = {
                    "P01": "Hạ ngân sách kiểm xuống 0.005 GPU-giờ để ép nhánh chặn nhanh; "
                    "fake log updt_s=0.2 và data_s=0.001, 1000 bước. Đây là kiểm logic ngân sách cấu hình được, "
                    "không phải đo job thật vượt mặc định 24 giờ.",
                    "P02": "Ngân sách 24 giờ; log giả đủ 30 bước chạy thử, rồi worker gọi train giả từ đầu. "
                    "Hai lần gọi launcher được lưu trong lifecycle.json.",
                    "P03": "Tiến trình giả in log rồi treo 20 giây; đặt timeout chạy thử 0.5 giây. "
                    "Worker phải dừng tiến trình, ghi mã 5 và không gọi train tiếp.",
                    "P04": "Tiến trình giả in log rồi thoát mã 2 ở giai đoạn chạy thử. "
                    "Đọc result.stage=preflight và result.error, không nhầm với lỗi của train thật.",
                    "P05": "Tiêm số đo VRAM trống 0.5 GiB, thấp hơn ngưỡng 4 GiB. "
                    "Không tạo OOM thật; kiểm nhánh chặn trước khi gọi launcher. Lý do chi tiết hiện nằm trong log, "
                    "result có thể null.",
                    "P06": "Tiến trình chạy thử giả treo 20 giây; gửi POST cancel sau khi launcher đã được gọi. "
                    "Kỳ vọng cancelled và không gọi train thật; mã thoát do cơ chế kết thúc tiến trình, không cố định.",
                    "P07": "Chọn steps=20 không vượt preflight_steps=30. Worker phải gọi thẳng train giả một lần, "
                    "không chạy preflight.",
                }
                lines += [
                    f"**Cách gây lỗi và đọc kết quả:** {explanations[cid]}",
                    "",
                    "**Đầu vào gửi job và cấu hình kiểm:**",
                    "",
                    "```json",
                    json.dumps(
                        {
                            "submit_body": extra["submit_request"],
                            "preflight_config": extra["config"],
                            "injected_gpu_free_gib": extra["gpu_free_gib"],
                            "observed_lifecycle": extra["invariants"],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    "```",
                    "",
                    f"[Request tạo job]({folder}/submit.json) · [Log worker]({folder}/job-log.json) · "
                    f"[Kiểm tra dọn tạm và số lần gọi train]({folder}/lifecycle.json).",
                    "",
                ]
            if case.get("extra", {}).get("finding_type"):
                lines += [
                    f"**Phân loại:** `{case['extra']['finding_type']}`. Kỳ vọng không được hạ xuống theo kết quả quan sát. "
                    "`verified=false` là phản ứng thực tế chưa khớp kỳ vọng; xem JSON/log để phân biệt lỗi sản phẩm, môi trường và sai số hiệu chuẩn.",
                    "",
                ]
            for name in (
                "raw-response.txt",
                "trace.json",
                "checks.json",
                "restart.json",
                "loss.json",
                "gate1-before.json",
                "plan.json",
                "runner.log",
                "resume.json",
                "input-manifest.json",
                "train-summary.json",
                "job-log.json",
                "exception.txt",
            ):
                if (out / folder / name).is_file():
                    lines += [f"[Bằng chứng bổ sung: {name}]({folder}/{name})", ""]
            for picture in sorted((out / folder).glob("*.png")):
                lines += [f"![{cid} · {picture.stem}]({folder}/{picture.name})", ""]
    lines += [
        "## Frontend hiện tại",
        "",
        "Code nền dev chưa hiện các chi tiết preflight được đề xuất trong report 002: `result.error`, "
        "ước lượng/ngân sách, nhãn bị chặn. Checkbox xác nhận GPU vẫn còn. Evals chưa có các màn protocol/report "
        "được đề xuất trong report 003. Có API type không có nghĩa giao diện đã được triển khai. ",
        (
            "Xem ảnh chụp thực tế trong evidence và [text/route frontend](frontend.json)."
            if (out / "frontend.json").is_file()
            else "Lượt này chưa chụp frontend; dùng snapshot API HTML và lệnh preview trong từng mục để mở giao diện hiện tại."
        ),
        "",
        "## Đề xuất và phần tiếp tục",
        "",
        "- OOM: hiện có ngưỡng VRAM trống trước job, chưa có dự đoán peak VRAM theo model/batch hay fallback tự động. "
        "Đề xuất bổ sung sau; không triển khai trong đợt này.",
        (
            "- Đã tái hiện các đầu vào bất thường, lỗi 500 và trạng thái eval; xem các mục không đạt. "
            "Đây là báo cáo kiểm tra, chưa sửa validation hay đồng bộ trạng thái trong source sản phẩm."
            if is_second
            else "- Các ca lệch độ phân giải, đảo nghĩa gripper, stats sai, NaN/Inf/số chiều normalizer và liên kết cổng 1/eval nằm trong đợt 2; xem báo cáo tổng hợp."
        ),
        (
            "- Đợt này dùng GPU thật nhưng chỉ kiểm vận hành train/preflight, không kết luận chất lượng policy hay sim-to-real."
            if is_gpu
            else "- Đợt này không đo GPU thật, không chạy Isaac hay đánh giá chất lượng policy. "
            "Các phép đo trong tiến trình giả chỉ chứng minh xử lý trạng thái, lỗi và dọn tài nguyên."
        ),
        (
            "- Các ca hủy queued/chuyển giai đoạn, restart, gửi lại theo gợi ý và báo cáo dở dang đã có bằng chứng riêng trong đợt 2."
            if is_second
            else "- Các ca vòng đời job/eval được kiểm trong đợt 2; kết quả GPU thật được tách thành báo cáo riêng."
        ),
        "",
    ]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--case", default=None, help="ID ca cần ghi bằng chứng; fixture và request chuẩn bị vẫn được chạy"
    )
    parser.add_argument("--report-only", type=Path)
    parser.add_argument("--serve", type=Path, help="Thư mục runtime/gate1 hoặc runtime/preflight/Pxx đã tạo")
    parser.add_argument("--port", type=int, default=8800)
    args = parser.parse_args()
    if args.report_only:
        render_report(args.report_only)
        return 0
    if args.serve:
        import uvicorn

        from src.services.studio_db import StudioPaths

        base = args.serve.resolve()
        gate = (base / "assets").is_dir()
        paths = StudioPaths(
            db=base / "studio.db",
            data_root=base if gate else base / "sample" / "data_root",
            assets_root=base / "assets" if gate else base / "sample" / "assets_root",
        )
        app = make_app(paths, base / "review.db")
        # Prevent screenshots or accidental form submission from launching a real GPU job.
        app.state.job_runner.ensure_started = lambda: None
        uvicorn.run(app, host="127.0.0.1", port=args.port)
        return 0
    run_id = args.run_id or datetime.now(CLIENT_TZ).strftime("%Y%m%d-%H%M%S")
    if Path(run_id).name != run_id or run_id in (".", "..") or any(c in run_id for c in "\\/:\0"):
        parser.error("run-id phải là tên thư mục đơn")
    out = OUTPUTS / run_id
    runtime = ROOT / "data" / "fault-injection" / run_id
    if out.exists() or runtime.exists():
        parser.error("run-id đã tồn tại; dùng ID mới để giữ nguyên bằng chứng")
    evidence = Evidence(out, runtime)
    out.mkdir(parents=True)
    metadata = dict(
        run_id=run_id,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
        runtime=str(runtime),
        selected_case=args.case,
    )
    # Filtering occurs at capture; group execution is filtered too to avoid running unrelated workers.
    if args.case:
        capture = evidence.capture

        def filtered(client, **kwargs):
            if kwargs["case_id"] == args.case:
                return capture(client, **kwargs)
            # Supporting requests (e.g. create override before reading its history) still run.
            return client.request(
                kwargs.get("method", "GET"),
                kwargs.get("url", "/api/gate1"),
                params=kwargs.get("params"),
                json=kwargs.get("body"),
                headers=kwargs.get("headers"),
            )

        evidence.capture = filtered
    error = None
    try:
        if not args.case or args.case.startswith(("G", "N", "R", "E")):
            paths = gate1.run(evidence)
            if not args.case or args.case.startswith("R"):
                review_pipeline.run(evidence, paths)
            if not args.case or args.case.startswith("E"):
                eval_protocol.run(evidence, paths)
        if not args.case or args.case.startswith("P"):
            original = preflight.CASES
            try:
                preflight.CASES = [c for c in original if not args.case or c[0] == args.case]
                preflight.run(evidence)
            finally:
                preflight.CASES = original
    except Exception:
        error = traceback.format_exc()
        (out / "runner-error.txt").write_text(error, encoding="utf-8")
        print(error, flush=True)
    metadata["runner_error"] = error
    evidence.finish(metadata)
    render_report(out)
    print(f"Report: {out / 'report.md'}", flush=True)
    return int(bool(error) or not evidence.records or any(not r["verified"] for r in evidence.records))


if __name__ == "__main__":
    raise SystemExit(main())
