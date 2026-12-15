"""Exercise the migrated Studio endpoints against a distinct src catalog."""

import ast
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.main import app
from src.models.auth import AuthError, Identity
from src.services.access_service import AccessService
from src.services.studio_indexer import read_model_dir

# ADR-015: src/ chuẩn hóa tải dataset qua POST /api/datasets/upload (kiểm v3 + stats + split + synthetic),
# không giữ endpoint trùng PUT /api/datasets/{did}/upload của bản cũ.
INTENTIONAL_EXCLUSIONS = {
    ("/api/datasets/{}/upload", "put"),
}


def test_studio_operations_have_src_routes():
    root = Path(__file__).resolve().parents[2]
    source = root / "apps/Training-Management-Server/backend/app/main.py"
    names = {"get", "post", "put", "delete"}
    paths = app.openapi()["paths"]
    actual = {(re.sub(r"\{[^}]+\}", "{}", path), verb) for path, operations in paths.items() for verb in operations}
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        for dec in getattr(node, "decorator_list", []):
            if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr in names:
                path = dec.args[0].value
                norm = (re.sub(r"\{[^}]+\}", "{}", path), dec.func.attr)
                if norm in INTENTIONAL_EXCLUSIONS:
                    continue
                assert norm in actual, (dec.func.attr, path)


async def test_presets_devices_and_download(pair):
    presets = await pair.new.get("/api/train-configs")
    assert presets.status_code == 200, presets.text
    by_id = {c["id"]: c for c in presets.json()["configs"]}
    assert {"act", "turbovla", "groot", "smolvla", "pi0", "pi05", "xiaomi_robotics_0"} <= set(by_id)
    assert by_id["act"]["runner"] == "lerobot"
    assert by_id["turbovla"]["runner"] == "lerobot"
    act_preview = await pair.new.post("/api/jobs/train/preview", json={
        "dataset_id": "yellowarm_pallet_l1", "model_type": "act", "mode_id": "standard_act",
    })
    assert act_preview.status_code == 200, act_preview.text
    assert "--policy.dim_feedforward=3200" in act_preview.json()["cmd"]

    # Mode defaults apply when steps/batch_size are omitted
    preview = await pair.new.post(
        "/api/jobs/train/preview",
        json={
            "model_type": "groot",
            "dataset_id": "yellowarm_pallet_l1",
            "mode_id": "a100_80",
        },
    )
    assert preview.status_code == 200, preview.text
    pdata = preview.json()
    assert pdata["params"]["model"] == "groot"
    assert pdata["params"]["steps"] == 20000 and pdata["params"]["batch_size"] == 32

    assert (
        await pair.new.post(
            "/api/devices",
            json={"id": "bench", "name": "Bench", "url": "http://localhost:8080", "token": "fixture"},
        )
    ).status_code == 200
    records = (await pair.new.get("/api/devices")).json()
    assert records[0]["has_token"] and "token" not in records[0]
    assert (await pair.new.delete("/api/devices/bench")).status_code == 200

    checkpoint = (await pair.new.get("/api/models")).json()[0]["id"]
    archive = await pair.new.get("/api/model-download", params={"id": checkpoint})
    assert archive.status_code == 200, archive.text[:100] if archive.status_code != 200 else ""
    assert int(archive.headers["content-length"]) == len(archive.content)
    with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
        assert z.testzip() is None and any(name.endswith("config.json") for name in z.namelist())

    dataset = (await pair.new.get("/api/datasets")).json()[0]["id"]
    archive = await pair.new.get("/api/dataset-download", params={"id": dataset})
    assert archive.status_code == 200, archive.text[:100] if archive.status_code != 200 else ""
    assert int(archive.headers["content-length"]) == len(archive.content)
    with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
        assert z.testzip() is None and any(name.endswith("meta/info.json") for name in z.namelist())
    assert (await pair.new.get("/api/dataset-download", params={"id": "khong-co"})).status_code == 404


async def test_openpi_rejects_existing_recipe_checkpoint(pair, tmp_path, monkeypatch):
    repo = tmp_path / "openpi"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/train.py").touch()
    monkeypatch.setenv("STUDIO_OPENPI_REPO", str(repo))
    run_name = "existing_openpi"
    checkpoint = app.state.studio_paths.outputs / "pi0_libero" / run_name
    checkpoint.mkdir(parents=True)
    body = {"model_type": "pi0", "dataset_id": "yellowarm_pallet_l1", "run_name": run_name}
    preview = await pair.new.post("/api/jobs/train/preview", json=body)
    assert preview.status_code == 200, preview.text
    assert "--overwrite" not in preview.text
    result = await pair.new.post("/api/jobs/train", json=body)
    assert result.status_code == 400, result.text
    assert f"pi0_libero/{run_name}" in result.text


async def test_groot_preview_uses_cached_official_checkpoint(pair, tmp_path, monkeypatch):
    monkeypatch.delenv("STUDIO_GROOT_BASE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    snapshot = tmp_path / "hub/models--nvidia--GR00T-N1.7-3B/snapshots/test"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    response = await pair.new.post("/api/jobs/train/preview", json={
        "dataset_id": "yellowarm_pallet_l1",
        "model_type": "groot",
    })
    assert response.status_code == 200, response.text
    assert "/models--nvidia--GR00T-N1.7-3B/snapshots/test" in response.json()["cmd_str"]
    assert "HOME=/root" not in response.json()["cmd_str"]


async def test_groot_preview_uses_selected_custom_checkpoint(pair, monkeypatch):
    root = app.state.studio_paths.require_root()
    custom = root / "outputs/custom-gr00t/checkpoint-10"
    custom.mkdir(parents=True)
    (custom / "config.json").write_text("{}", encoding="utf-8")
    (custom / "model.safetensors").write_bytes(b"fixture")
    monkeypatch.setattr(app.state.job_runner, "_parent_checkpoint", lambda *_: {"path": custom.relative_to(root).as_posix()})
    # Checkpoint GR00T tùy chỉnh chỉ train local được (policy_commands: GPU Runner không có checkpoint đó), mà route
    # `/api/jobs/train/preview` từ 4d75bc0 luôn là target "runner": xem trước lệnh local qua service.
    preview = app.state.job_runner.preview_train(
        dataset_id="yellowarm_pallet_l1", model_type="groot", init_model_id="custom-gr00t/10", target="local",
    )
    assert "--base-model-path" in preview["cmd_str"]
    assert "/outputs/custom-gr00t/checkpoint-10" in preview["cmd_str"]


async def test_groot_weight_import_checks_archive_and_does_not_overwrite(pair, tmp_path, monkeypatch):
    monkeypatch.setattr(app.state.dataset_uploader, "paths", app.state.studio_paths)
    monkeypatch.delenv("STUDIO_GROOT_BASE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    def archive(weight):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as writer:
            writer.writestr("GR00T/config.json", '{"architectures":["Gr00tN1d7"]}')
            writer.writestr(f"GR00T/{weight}", b"fixture")
        return buffer.getvalue()

    endpoint = "/api/foundation-models/groot"
    assert not (await pair.new.get("/api/train-configs")).json()["groot_weights"]["groot"]
    assert (await pair.new.put(endpoint, content=archive("../bad.safetensors"))).status_code == 400
    payload = archive("model.safetensors")
    params = {"upload_id": "75332c12-c753-48bd-8d93-9440be082236", "total": len(payload)}
    first = await pair.new.put(endpoint, params=params, content=payload[:40])
    assert first.status_code == 201, first.text
    assert first.json() == {"received": 40, "complete": False}
    duplicate = await pair.new.put(endpoint, params=params, content=payload[:40])
    assert duplicate.json() == first.json()
    final = await pair.new.put(endpoint, params={**params, "offset": 40}, content=payload[40:])
    assert final.status_code == 201, final.text
    assert final.json() == {"received": len(payload), "complete": True}
    installed = app.state.studio_paths.models / "GR00T-N1.7-3B"
    assert (installed / "model.safetensors").read_bytes() == b"fixture"
    assert (await pair.new.get("/api/train-configs")).json()["groot_weights"]["groot"]
    assert (await pair.new.put(endpoint, content=archive("model.safetensors"))).status_code == 409


async def test_cosmos_import_keeps_existing_cache_and_registers_snapshot(pair, tmp_path, monkeypatch):
    monkeypatch.setattr(app.state.dataset_uploader, "paths", app.state.studio_paths)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    cache = tmp_path / "hub/models--nvidia--Cosmos-Reason2-2B"
    old = cache / "snapshots/existing"
    old.mkdir(parents=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("config.json", '{"architectures":["Qwen3VLForConditionalGeneration"]}')
        for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "model.safetensors"):
            archive.writestr(name, b"fixture")
    result = await pair.new.put("/api/foundation-models/groot?component=cosmos", content=buffer.getvalue())
    assert result.status_code == 201, result.text
    revision = (cache / "refs/main").read_text(encoding="ascii")
    assert (cache / "snapshots" / revision / "model.safetensors").read_bytes() == b"fixture"
    assert old.is_dir()
    status = "/api/train-configs"
    assert (await pair.new.get(status)).json()["groot_weights"]["cosmos"]
    (cache / "snapshots" / revision / "model.safetensors").unlink()
    assert not (await pair.new.get(status)).json()["groot_weights"]["cosmos"]


async def test_train_modes_support_both_local_and_colab(pair, tmp_path):
    """Chọn mode_id / modules / params chạy được cho cả target='local' lẫn target='colab' (A100)."""
    # Colab target với mode_id + modules (SmolVLA full fine-tune) chạy ngay cả khi máy local thiếu base SmolVLA 16-D
    colab_resp = await pair.new.post(
        "/api/jobs/train",
        json={
            "dataset_id": "yellowarm_pallet_l1",
            "model_type": "smolvla",
            "mode_id": "vision_expert",
            "modules": {"vision": True, "vlm": False, "expert": True},
            "params": {"chunk_size": 40},
            "run_name": "colab_smolvla_a100",
            "target": "colab",
        },
    )
    assert colab_resp.status_code == 200, colab_resp.text
    colab_job = (await pair.new.get(f"/api/jobs/{colab_resp.json()['id']}")).json()
    assert colab_job["status"] == "queued"
    assert colab_job["params"]["target"] == "colab"
    assert colab_job["params"]["mode"] == "vision_expert"
    assert colab_job["params"]["steps"] == 40000
    assert "--policy.freeze_vision_encoder=false" in colab_job["params"]["cli_args"]
    assert "--policy.train_expert_only=true" in colab_job["params"]["cli_args"]
    assert "--policy.chunk_size=40" in colab_job["params"]["cli_args"]

    # Kiểm tra colab_worker dựng đúng lệnh từ cli_args của mode đã chọn
    import scripts.colab_worker as cw

    smol_base = tmp_path / "smolvla_base"
    smol_base.mkdir()
    cmd, _ = cw.build_train_command(
        colab_job,
        tmp_path,
        tmp_path / "ds",
        parent_ckpt=None,
        phase_train_script=None,
        num_workers=4,
        smolvla_base=smol_base,
    )
    assert "--policy.freeze_vision_encoder=false" in cmd
    assert "--policy.train_expert_only=true" in cmd
    assert "--policy.chunk_size=40" in cmd
    assert "--steps=40000" in cmd

    # Hủy job colab vừa xếp hàng để dọn sạch trạng thái
    assert (await pair.new.post(f"/api/jobs/{colab_job['id']}/cancel")).status_code == 200


def _make_valid_bundle(robot_id: str = "extra_arm") -> tuple[bytes, str]:
    payload = b"onnx-weights"
    digest = hashlib.sha256(payload).hexdigest()
    manifest = {
        "schema": 3,
        "id": "pick_policy",
        "version": "v1",
        "family": "act",
        "robot_id": robot_id,
        "control_hz": 30.0,
        "exec_steps": 16,
        "sha256": {"policy.onnx": digest},
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("policy.onnx", payload)
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


def test_device_permissions_vla_paths_and_multirobot(tmp_path, monkeypatch):
    """Phân quyền Engineer/Admin trên /api/devices + /api/bundles, đường dẫn /api/vla/* và hỗ trợ đa robot robotIds."""
    from src.main import wire_training
    from tests.studio_sample import make_db, make_sample_tree

    class FakeCloudflare:
        mode = "cloudflare"

        def resolve(self, headers):
            email = headers.get("x-test-email")
            if not email:
                raise AuthError("Chưa đăng nhập")
            return Identity(
                mode="cloudflare",
                email=email,
                role="reviewer" if email == "admin@lab.vn" else "engineer",
                admin=email == "admin@lab.vn",
            )

    tree = make_sample_tree(tmp_path / "tree")
    db = make_db(tmp_path / "studio.db")
    saved_paths = app.state.studio_paths
    saved_id = app.state.identity
    saved_guard = getattr(app.state, "access_guard", None)

    calls: list[tuple[str, str]] = []

    def fake_call(device, method, path, body=None, timeout=30):
        calls.append((method, path))
        if path == "/api/vla/target":
            return {"robotId": "primary_arm", "robotIds": ["primary_arm", "extra_arm"], "bundleMaxBytes": 10_000_000}
        if path == "/api/vla/bundles/0" and method == "PUT":
            from src.models.devices import RemoteDeviceError

            raise RemoteDeviceError("not found", 404)
        return {"ok": True, "path": path, "body": body}

    wire_training(app, tree.paths(db))
    app.state.identity = FakeCloudflare()
    app.state.access_guard = AccessService(tmp_path / "access.db")
    # Spec 010: người đăng nhập chưa thuộc nhóm nào là khách, chỉ đọc. Engineer là thành viên nhóm mặc định "lab".
    app.state.access_guard.ensure_defaults(members={"eng@lab.vn": "member"})
    monkeypatch.setattr("src.services.studio_devices.call", fake_call)
    monkeypatch.setattr(app.state.devices, "call", staticmethod(fake_call))

    class FakeConn:
        def putrequest(self, method, url):
            calls.append((method, url))

        def putheader(self, k, v):
            pass

        def endheaders(self):
            pass

        def send(self, chunk):
            pass

        def getresponse(self):
            class R:
                status = 200

                def read(self):
                    return b'{"id": 7, "profileId": "pick_policy@v1"}'

            return R()

        def close(self):
            pass

    monkeypatch.setattr("src.services.studio_devices._connect", lambda device, timeout: (FakeConn(), ""))

    eng = {"x-test-email": "eng@lab.vn"}
    adm = {"x-test-email": "admin@lab.vn"}

    try:
        c = TestClient(app)
        owner = app.state.identity.resolve(adm)
        app.state.access_guard.claim(owner, "model", "private-model")
        assert c.get("/api/model-download", headers=eng, params={"id": "private-model"}).status_code == 403

        # Mọi người đọc được danh sách thiết bị & bundle
        assert c.get("/api/devices").status_code == 200
        assert c.get("/api/bundles").status_code == 200

        # Engineer tạo và sửa được thiết bị, nhưng KHÔNG được xóa thiết bị
        assert (
            c.post("/api/devices", headers=eng, json={"id": "jetson1", "name": "Jetson", "url": "http://10.0.0.2:8080"})
            .status_code
            == 200
        )
        assert c.delete("/api/devices/jetson1", headers=eng).status_code == 403

        # Kiểm tra các lệnh proxy tới robot-agent đều gọi đúng prefix /api/vla/*
        assert c.get("/api/devices/jetson1/models").status_code == 200
        assert c.put("/api/devices/jetson1/models/3", headers=eng, json={"isEnabled": True}).status_code == 200
        assert c.post("/api/devices/jetson1/command", headers=eng, json={"profile_id": "p@1", "task": "pick"}).status_code == 200
        assert c.post("/api/devices/jetson1/stop", headers=eng).status_code == 200
        assert c.delete("/api/devices/jetson1/models/3", headers=eng).status_code == 200
        assert [p for _, p in calls] == [
            "/api/vla/bundles",
            "/api/vla/bundles/3",
            "/api/vla/commands",
            "/api/vla/stop",
            "/api/vla/bundles/3",
        ]

        # Engineer tải bundle lên; force=True bị chặn 403 với Engineer nhưng Admin chạy được
        raw_zip, sha = _make_valid_bundle(robot_id="extra_arm")
        assert c.put("/api/bundles/pick_policy_v1.zip", headers=eng, content=raw_zip).status_code == 200
        assert (
            c.post("/api/devices/jetson1/models", headers=eng, json={"bundle": "pick_policy_v1.zip", "force": True})
            .status_code
            == 403
        )
        deploy_url = "/api/devices/jetson1/models"
        body = {"bundle": "pick_policy_v1.zip"}
        assert c.post(deploy_url, headers=adm, json={**body, "force": True}).status_code == 422
        forced = {**body, "force": True, "reason": "Đã duyệt cảnh báo độ trễ"}
        assert c.post(deploy_url, headers=adm, json=forced).status_code == 409

        # Record a real exporter completion; the upload alone carries no trusted model ID.
        devices = app.state.devices
        dest = devices.bundle_path(body["bundle"])
        staging = dest.with_name(".export-test.zip")
        dest.rename(staging)
        model_id = "test-run/000002"
        params = {"model_id": model_id, "bundle_file": dest.name, "staging_name": staging.name}
        runner = app.state.job_runner
        monkeypatch.setattr(runner, "ensure_started", lambda: None)
        jid = runner.submit("export_bundle", "test-export", [], params, gpu=False)
        runner._finish({"id": jid, "type": "export_bundle", "params": json.dumps(params), "name": "test-export"},
                       0, "succeeded", 1)
        verdict = SimpleNamespace(verdict="pass", bundle_version="v1")
        decision = SimpleNamespace(decision="reject")
        monkeypatch.setattr(devices.gate2, "list_runs", lambda mid: [verdict] if mid == model_id else [])
        monkeypatch.setattr(devices.reviews, "history", lambda mid: [decision] if mid == model_id else [])
        assert c.post(deploy_url, headers=eng, json=body).status_code == 409
        decision.decision = "approve"
        assert c.post(deploy_url, headers=eng, json=body).status_code == 200
        verdict.verdict = "fail"
        assert c.post(deploy_url, headers=adm, json=forced).status_code == 409
        verdict.verdict = "warn"
        assert c.post(deploy_url, headers=eng, json=body).status_code == 409
        assert c.post(deploy_url, headers=adm, json=forced).status_code == 200
        audit = app.state.access_guard.list_audit(owner, kind="device", target="jetson1")
        assert audit[0].detail["reason"] == forced["reason"]
        verdict.bundle_version = "v2"
        assert c.post(deploy_url, headers=adm, json=forced).status_code == 409

        # Admin xóa được thiết bị
        assert c.delete("/api/devices/jetson1", headers=adm).status_code == 200
    finally:
        wire_training(app, saved_paths)
        app.state.identity = saved_id
        app.state.access_guard = saved_guard


def test_read_model_dir_supports_native_groot(tmp_path):
    ckpt = tmp_path / "checkpoint-5000"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"model_type": "gr00t_n1d7", "action_horizon": 16}), encoding="utf-8")
    (ckpt / "processor_config.json").write_text(
        json.dumps(
            {"processor_kwargs": {"modality_configs": {"new_embodiment": {"video": {"modality_keys": ["head"]}}}}}
        ),
        encoding="utf-8",
    )
    (ckpt / "statistics.json").write_text(
        json.dumps(
            {
                "new_embodiment": {
                    "state": {"joints": {"min": [0.0] * 18}},
                    "action": {"joints": {"min": [0.0] * 18}},
                }
            }
        ),
        encoding="utf-8",
    )
    (ckpt / "model.safetensors").write_bytes(b"123456")
    info = read_model_dir(ckpt)
    assert info == {
        "model_type": "groot",
        "state_dim": 18,
        "action_dim": 18,
        "cameras": ["camera1"],
        "chunk_size": 16,
        "extra_dim": None,
        "n_action_steps": None,
        "size_bytes": 6,
    }

async def test_demo_rejects_migrated_operations_before_queueing(pair, monkeypatch):
    from src.api import deps

    monkeypatch.setattr(deps, "get_settings", lambda: SimpleNamespace(demo_mode=True))
    before = (await pair.new.get("/api/jobs")).json()
    for endpoint, body in [
        ("/api/jobs/1/resume", {}),
        ("/api/jobs/export-bundle", {"model_id": "model", "bundle_id": "bundle", "version": "v1"}),
        ("/api/jobs/prepare-groot", {"dataset_id": "data"}),
    ]:
        assert (await pair.new.post(endpoint, json=body)).status_code == 403
    assert (await pair.new.get("/api/model-download", params={"id": "model"})).status_code == 403
    assert (await pair.new.get("/api/dataset-download", params={"id": "data"})).status_code == 403
    assert (await pair.new.get("/api/jobs")).json() == before
