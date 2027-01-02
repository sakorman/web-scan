import io
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from webscan.api import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path, run_worker=False)) as client:
        yield client


def photo(color, size=(64, 48)):
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, "JPEG")
    return out.getvalue()


def prepared(client):
    sid = client.post("/api/sessions", json={"name": "My room"}).json()["id"]
    for color in [(i * 20, 50, 200 - i * 12) for i in range(12)]:
        response = client.post(
            f"/api/sessions/{sid}/frames",
            files={"file": ("x.jpg", photo(color), "image/jpeg")},
        )
        assert response.status_code == 200, response.text
    assert client.post(f"/api/sessions/{sid}/finalize").status_code == 200
    return sid


def test_duplicate_upload_and_frozen_input(client):
    sid = prepared(client)
    assert len(client.get(f"/api/sessions/{sid}").json()["frames"]) == 12
    assert (
        client.post(
            f"/api/sessions/{sid}/frames", files={"file": ("x.jpg", photo("yellow"))}
        ).status_code
        == 409
    )
    assert client.post(f"/api/sessions/{sid}/finalize").status_code == 200


def test_mixed_dimensions_allow_recovery_before_first_reconstruction(client):
    sid = client.post("/api/sessions", json={}).json()["id"]
    url = f"/api/sessions/{sid}"

    def upload(index, size):
        image = photo((index * 15, 90, 50), size)
        return client.post(f"{url}/frames", files={"file": ("photo.jpg", image, "image/jpeg")})

    for index in range(12):
        assert upload(index, (480, 640) if index == 11 else (640, 480)).status_code == 200
    rejected = client.post(f"{url}/finalize", params={"camera_mode": "shared"})
    assert rejected.status_code == 422 and "自动模式" in rejected.json()["detail"]
    assert client.get(url).json()["status"] == "capturing"
    assert not (client.app.state.store.session_dir(sid) / "manifest.json").exists()
    assert upload(12, (640, 480)).status_code == 200
    assert client.post(f"{url}/finalize", params={"camera_mode": "auto"}).status_code == 200
    assert len(client.get(url).json()["frames"]) == 13
    job = {"session_id": sid, "backend": "reference"}
    assert client.post("/api/jobs", json={**job, "camera_mode": "shared"}).status_code == 422
    accepted = client.post("/api/jobs", json={**job, "camera_mode": "auto"})
    assert accepted.status_code == 201 and accepted.json()["status"] == "queued"


def test_duplicate_and_invalid_images(client):
    sid = client.post("/api/sessions", json={}).json()["id"]
    payload = {"file": ("x.jpg", photo("red"))}
    a = client.post(f"/api/sessions/{sid}/frames", files=payload).json()
    b = client.post(f"/api/sessions/{sid}/frames", files=payload).json()
    assert a["id"] == b["id"] and b["duplicate"]
    assert (
        client.post(
            f"/api/sessions/{sid}/frames", files={"file": ("x.jpg", b"not a jpeg")}
        ).status_code
        == 422
    )
    assert client.post(f"/api/sessions/{sid}/finalize").status_code == 422


def test_job_idempotency_cancel_and_no_premature_artifacts(client):
    sid = prepared(client)

    def create():
        return client.post("/api/jobs", json={"session_id": sid}).json()

    with ThreadPoolExecutor(3) as pool:
        jobs = list(pool.map(lambda _: create(), range(3)))
    assert len({j["id"] for j in jobs}) == 1
    jid = jobs[0]["id"]
    assert client.get(f"/api/jobs/{jid}/artifacts/gaussians.ply").status_code == 409
    assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "cancelled"
    assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "cancelled"
    assert create()["id"] != jid


@pytest.mark.parametrize("running", [False, True])
def test_active_job_rejects_changed_config(client, running):
    sid = prepared(client)
    request = {"session_id": sid, "steps": 120, "max_points": 192}
    original = client.post("/api/jobs", json=request)
    assert original.status_code == 201
    jid = original.json()["id"]
    if running:
        assert client.app.state.store.claim_next_job() == jid

    duplicate = client.post("/api/jobs", json={**request, "resolution": 96})
    assert duplicate.status_code == 201 and duplicate.json()["id"] == jid
    changed = {**request, "steps": 240}
    conflict = client.post("/api/jobs", json=changed)
    assert conflict.status_code == 409
    jobs = client.get(f"/api/sessions/{sid}").json()["jobs"]
    assert [(j["id"], j["config"]["steps"]) for j in jobs] == [(jid, 120)]

    assert client.post(f"/api/jobs/{jid}/cancel").status_code == 200
    retry = client.post("/api/jobs", json=changed)
    assert retry.status_code == 201
    assert retry.json()["id"] != jid and retry.json()["config"]["steps"] == 240


def test_cpu_holdout_uses_reserved_photos_only_for_scoring(client):
    from webscan.worker import run

    session = client.post("/api/fixtures").json()
    sid = session["id"]
    store = client.app.state.store

    def reconstruct(mode):
        response = client.post("/api/jobs", json={
            "session_id": sid, "backend": "reference", "steps": 10,
            "resolution": 32, "max_points": 32, "evaluation_mode": mode,
        })
        assert response.status_code == 201
        jid = response.json()["id"]
        run(store.root, jid)
        job = client.get(f"/api/jobs/{jid}").json()
        assert job["status"] == "succeeded"
        return job["report"], (store.job_dir(jid) / "artifacts" / "gaussians.ply").read_bytes()

    names = sorted(f["id"] + ".jpg" for f in session["frames"])
    all_views, _ = reconstruct("all")
    assert set(all_views["training_images"]) == set(names)
    assert all_views["evaluation_views"] == 0 and all_views["evaluation"] is None

    before, model = reconstruct("holdout")
    assert before["evaluation_mode"] == "holdout"
    assert before["training_views"] == 8 and before["evaluation_views"] == 2
    assert set(before["training_images"]) == set(names) - set(names[::8])
    assert sorted(row["name"] for row in before["holdout_scores"]) == names[::8]
    for name in names[::8]:
        Image.new("RGB", (128, 128), "white").save(store.session_dir(sid) / "images" / name)
    after, same_model = reconstruct("holdout")
    assert same_model == model
    assert after["evaluation"]["psnr"] < before["evaluation"]["psnr"]
    assert after["evaluation"]["ssim"] < before["evaluation"]["ssim"]


def test_resource_guards(client):
    assert client.get("/api/jobs/invalid").status_code == 404
    assert (
        client.post(
            "/api/sessions", json={}, headers={"origin": "https://evil.example"}
        ).status_code
        == 403
    )
    assert (
        client.get("/api/health", headers={"host": "evil.example"}).status_code == 400
    )
    sid = prepared(client)
    assert (
        client.post(
            "/api/jobs", json={"session_id": sid, "resolution": 256}
        ).status_code
        == 422
    )
    assert (
        client.post("/api/jobs", json={"session_id": sid, "steps": 100000}).status_code
        == 422
    )
    assert client.get(f"/api/sessions/{sid}/frames/{'a' * 32}").status_code == 404


def test_data_survives_app_restart(tmp_path):
    with TestClient(create_app(tmp_path, run_worker=False)) as first:
        sid = prepared(first)
    with TestClient(create_app(tmp_path, run_worker=False)) as second:
        assert len(second.get(f"/api/sessions/{sid}").json()["frames"]) == 12
        assert second.get(f"/api/sessions/{sid}").json()["status"] == "ready"


def test_remove_preserves_files_and_can_be_restored(client):
    sid = prepared(client)
    first = client.get(f"/api/sessions/{sid}").json()["frames"][0]["id"]
    expected = client.get(f"/api/sessions/{sid}/frames/{first}").content
    assert client.delete(f"/api/sessions/{sid}").json()["files_preserved"] is True
    assert sid not in [s["id"] for s in client.get("/api/sessions").json()]
    assert client.get(f"/api/sessions/{sid}").status_code == 404
    assert client.post(f"/api/sessions/{sid}/finalize").status_code == 404
    assert client.post(f"/api/sessions/{sid}/restore").json()["status"] == "ready"
    assert client.get(f"/api/sessions/{sid}/frames/{first}").content == expected


def test_remove_rejects_active_reconstruction(client):
    sid = prepared(client)
    client.post("/api/jobs", json={"session_id": sid})
    assert client.delete(f"/api/sessions/{sid}").status_code == 409


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_invalid_sensor_metadata_cannot_break_session_reads(client, constant):
    sid = client.post("/api/sessions", json={}).json()["id"]
    response = client.post(
        f"/api/sessions/{sid}/frames",
        files={"file": ("frame.jpg", photo("red"), "image/jpeg")},
        data={"metadata": '{"sensor":{"timestamp":' + constant + "}}"},
    )
    assert response.status_code == 422
    session = client.get(f"/api/sessions/{sid}")
    assert session.status_code == 200
    assert session.json()["frames"] == []


def test_capture_requires_twelve_distinct_photos(client):
    sid = client.post("/api/sessions", json={"name": "room"}).json()["id"]
    for i in range(11):
        client.post(
            f"/api/sessions/{sid}/frames",
            files={"file": ("f.jpg", photo((i * 20, 70, 40)))},
        )
    response = client.post(f"/api/sessions/{sid}/finalize")
    assert response.status_code == 422
    assert "还需 1 张" in response.json()["detail"]
    assert client.get(f"/api/sessions/{sid}").json()["status"] == "capturing"
    client.post(
        f"/api/sessions/{sid}/frames", files={"file": ("f.jpg", photo("white"))}
    )
    assert client.post(f"/api/sessions/{sid}/finalize").status_code == 200


def test_parallel_arrival_keeps_capture_order_in_preview_and_frozen_manifest(client):
    import json

    sid = client.post("/api/sessions", json={"name": "ordered video"}).json()["id"]
    batch = "a" * 32
    for i in [3, 1, 0, 2, 8, 6, 4, 5, 7, 11, 10, 9]:
        response = client.post(
            f"/api/sessions/{sid}/frames",
            files={"file": ("frame.jpg", photo((i * 20, 70, 40)))},
            data={"metadata": json.dumps({"upload_batch": batch, "capture_index": i})},
        )
        assert response.status_code == 200
    result = client.get(f"/api/sessions/{sid}").json()
    assert [f["metadata"]["capture_index"] for f in result["frames"]] == list(range(12))
    assert client.post(f"/api/sessions/{sid}/finalize").status_code == 200
    manifest = json.loads(
        (client.app.state.store.session_dir(sid) / "manifest.json").read_text()
    )
    assert [
        json.loads(f["metadata"])["capture_index"] for f in manifest["frames"]
    ] == list(range(12))


def test_duplicate_session_preserves_original_photos_for_supplement_after_failure(client):
    sid = prepared(client)
    first_job = client.post("/api/jobs", json={"session_id": sid, "backend": "reference"}).json()["id"]
    store = client.app.state.store
    assert store.claim_next_job() == first_job
    store.update(
        first_job,
        stage="failed",
        progress=0,
        message="仅 5/12 张照片成功定位；请补拍相邻视角。",
        status="failed",
    )

    # Original session remains frozen and keeps its failed job record.
    assert (
        client.post(
            f"/api/sessions/{sid}/frames",
            files={"file": ("extra.jpg", photo("magenta"), "image/jpeg")},
        ).status_code
        == 409
    )

    cloned_res = client.post(f"/api/sessions/{sid}/duplicate")
    assert cloned_res.status_code == 201
    cloned = cloned_res.json()
    assert cloned["id"] != sid
    assert cloned["status"] == "capturing"
    assert cloned["kind"] == "photos"
    assert cloned["name"].endswith("· 补拍")
    assert len(cloned["frames"]) == 12
    assert not (store.session_dir(cloned["id"]) / "manifest.json").exists()

    # Duplicate upload is still deduplicated; a new 13th photo is accepted and persists on reload.
    dup = client.post(
        f"/api/sessions/{cloned['id']}/frames",
        files={"file": ("dup.jpg", photo((0, 50, 200)), "image/jpeg")},
    )
    assert dup.status_code == 200 and dup.json()["duplicate"] is True

    added = client.post(
        f"/api/sessions/{cloned['id']}/frames",
        files={"file": ("extra.jpg", photo("magenta"), "image/jpeg")},
    )
    assert added.status_code == 200 and added.json()["duplicate"] is False

    reloaded = client.get(f"/api/sessions/{cloned['id']}").json()
    assert len(reloaded["frames"]) == 13
    assert client.post(f"/api/sessions/{cloned['id']}/finalize").status_code == 200
    assert client.post("/api/jobs", json={"session_id": cloned["id"], "backend": "reference"}).status_code == 201

    # Original failed session still retains its 12 frames and failure message.
    original = client.get(f"/api/sessions/{sid}").json()
    assert len(original["frames"]) == 12
    assert original["jobs"][0]["message"] == "仅 5/12 张照片成功定位；请补拍相邻视角。"

    # Fixture sessions and deleted sessions cannot be duplicated as photo captures.
    fixture_sid = client.post("/api/fixtures").json()["id"]
    assert client.post(f"/api/sessions/{fixture_sid}/duplicate").status_code == 409
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert client.post(f"/api/sessions/{sid}/duplicate").status_code == 404


def test_worker_preserves_sfm_localization_count_failure_message(client, monkeypatch):
    import subprocess
    from pathlib import Path
    from webscan import sfm as sfm_mod
    from webscan.worker import run

    sid = prepared(client)
    jid = client.post("/api/jobs", json={"session_id": sid, "backend": "reference"}).json()["id"]
    store = client.app.state.store

    def fake_estimate(*args, **kwargs):
        raise RuntimeError("仅 5/12 张照片成功定位；请补拍相邻视角。")

    monkeypatch.setattr(sfm_mod, "estimate_scene", fake_estimate)

    def fake_subprocess_run(cmd, **kwargs):
        work_idx = cmd.index("--work") + 1
        data_idx = cmd.index("--data") + 1
        job_idx = cmd.index("--job") + 1
        sfm_work = Path(cmd[work_idx])
        sfm_work.mkdir(parents=True, exist_ok=True)
        try:
            monkeypatch.setattr(
                "sys.argv",
                [
                    "webscan.sfm",
                    "--images",
                    cmd[cmd.index("--images") + 1],
                    "--work",
                    str(sfm_work),
                    "--data",
                    cmd[data_idx],
                    "--job",
                    cmd[job_idx],
                ],
            )
            sfm_mod.main()
            return subprocess.CompletedProcess(cmd, 0)
        except RuntimeError:
            return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr("subprocess.run", fake_subprocess_run)
    with pytest.raises(RuntimeError, match="仅 5/12 张照片成功定位"):
        run(store.root, jid)
    failed = client.get(f"/api/jobs/{jid}").json()
    assert failed["status"] == "failed"
    assert failed["message"] == "仅 5/12 张照片成功定位；请补拍相邻视角。"
