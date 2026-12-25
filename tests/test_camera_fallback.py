import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from webscan.image_metadata import camera_exif_identity
from webscan.reconstruction import (
    camera_model_for_mode,
    estimate_scene,
    prefer_shared_attempt,
    resolve_camera_mode,
    shared_retry_reason,
)


def attempt(registered, points, reprojection, total=26):
    return {
        "input_images": total,
        "registered_images": registered,
        "sparse_points": points,
        "reprojection_error": reprojection,
    }


def test_shared_retry_requires_uniform_images_and_low_auto_coverage():
    primary = attempt(20, 1806, 0.953)
    assert shared_retry_reason("auto", [(1600, 1067)] * 26, primary) is None
    assert (
        shared_retry_reason("auto", [(1600, 1067), (1200, 900)], primary)
        == "mixed_image_dimensions"
    )
    assert (
        shared_retry_reason("shared", [(1600, 1067)] * 26, primary)
        == "manual_camera_mode"
    )
    assert (
        shared_retry_reason("auto", [(1600, 1067)] * 26, attempt(24, 2200, 0.95))
        == "auto_coverage_sufficient"
    )


def test_shared_retry_rejects_known_mixed_35mm_focal_lengths():
    primary = attempt(20, 1806, 0.953)
    image_sizes = [(1600, 1067)] * 26
    assert (
        shared_retry_reason("auto", image_sizes, primary, [24] * 13 + [48] * 13)
        == "mixed_35mm_focal_lengths"
    )
    # Missing EXIF does not invent a lens distinction; the existing geometric
    # selection gates remain responsible for that case.
    assert shared_retry_reason("auto", image_sizes, primary, [24, None] * 13) is None
    assert (
        shared_retry_reason("auto", image_sizes, attempt(24, 2200, 0.95), [24, 48])
        == "auto_coverage_sufficient"
    )


def test_shared_retry_needs_better_coverage_points_and_bounded_error():
    primary = attempt(20, 1806, 0.953)
    assert prefer_shared_attempt(primary, attempt(26, 2497, 0.962))
    assert not prefer_shared_attempt(primary, attempt(26, 1700, 0.962))
    assert not prefer_shared_attempt(primary, attempt(20, 2497, 0.962))
    assert not prefer_shared_attempt(primary, attempt(26, 2497, 1.06))


def test_camera_model_keeps_auto_conservative_and_uses_shared_lens_capacity():
    assert camera_model_for_mode("auto") == "SIMPLE_RADIAL"
    assert camera_model_for_mode("auto", image_count=96) == "SIMPLE_RADIAL"
    assert camera_model_for_mode("shared") == "RADIAL"
    assert camera_model_for_mode("shared", image_count=26) == "RADIAL"
    assert camera_model_for_mode("shared", image_count=47) == "RADIAL"
    assert camera_model_for_mode("shared", image_count=48) == "OPENCV"
    assert camera_model_for_mode("shared", image_count=96) == "OPENCV"
    with pytest.raises(ValueError, match="不支持的相机模式"):
        camera_model_for_mode("per-photo")


def _jpeg_with_exif(*, make=None, model=None, lens=None, focal35=None, focal_mm=None):
    image = Image.new("RGB", (64, 48), (40, 80, 120))
    exif = Image.Exif()
    if make is not None:
        exif[271] = make
    if model is not None:
        exif[272] = model
    ifd = {}
    if lens is not None:
        ifd[42036] = lens
    if focal35 is not None:
        ifd[41989] = focal35
    if focal_mm is not None:
        ifd[37386] = focal_mm
    if ifd:
        exif[34665] = ifd
    buf = io.BytesIO()
    image.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    return Image.open(buf)


def test_camera_exif_identity_requires_body_and_focal_length():
    with _jpeg_with_exif(make="Apple\x00", model="iPhone 15 ", lens="Main 24mm", focal35=24, focal_mm=6.765) as img:
        assert camera_exif_identity(img) == {
            "make": "Apple",
            "model": "iPhone 15",
            "lens_model": "Main 24mm",
            "focal_length_35mm": 24,
            "focal_length_mm": 6.765,
        }
    with _jpeg_with_exif(make="Apple", model="iPhone 15") as no_focal:
        assert camera_exif_identity(no_focal) is None
    with _jpeg_with_exif(focal35=24) as no_body:
        assert camera_exif_identity(no_body) is None


def test_resolve_camera_mode_promotes_only_provable_single_camera_captures():
    def frame(meta, width=1600, height=1067):
        return {"width": width, "height": height, "metadata": meta}

    video_frames = [
        frame({"source": "video", "upload_batch": "a" * 32, "original_name": "room.mp4"})
        for _ in range(12)
    ]
    assert resolve_camera_mode("auto", {"frames": video_frames}) == ("shared", "single_video_stream")
    assert resolve_camera_mode("shared", {"frames": video_frames}) == ("shared", "manual_camera_mode")

    two_videos = video_frames[:6] + [
        frame({"source": "video", "upload_batch": "b" * 32, "original_name": "room2.mp4"})
        for _ in range(6)
    ]
    assert resolve_camera_mode("auto", {"frames": two_videos}) == ("auto", "multiple_video_batches")

    cam_frames = [frame({"source": "camera"}) for _ in range(12)]
    assert resolve_camera_mode("auto", {"frames": cam_frames}) == ("shared", "single_camera_capture")

    sample_frames = [frame('{"source": "ETH3D pipes"}') for _ in range(14)]
    assert resolve_camera_mode(
        "auto",
        {"frames": sample_frames},
        {"name": "ETH3D pipes", "single_camera": True},
    ) == ("shared", "single_camera_dataset")

    exif_cam = {"make": "Nikon", "model": "D3X", "focal_length_35mm": 20}
    import_exif = [
        frame({"source": "import", "camera": exif_cam, "normalization": {"source_width": 6048, "source_height": 4032}})
        for _ in range(12)
    ]
    assert resolve_camera_mode("auto", {"frames": import_exif}) == ("shared", "matching_camera_exif")

    mixed_norm = [
        *import_exif[:6],
        frame({"source": "import", "camera": exif_cam, "normalization": {"source_width": 4000, "source_height": 3000}}),
    ]
    assert resolve_camera_mode("auto", {"frames": mixed_norm}) == ("auto", "mixed_source_dimensions")

    stripped_import = [frame({"source": "import"}) for _ in range(12)]
    assert resolve_camera_mode("auto", {"frames": stripped_import}) == ("auto", "unknown_or_mixed_photo_sources")

    mixed_exif = [
        *import_exif[:6],
        frame({
            "source": "import",
            "camera": {"make": "Sony", "model": "A7", "focal_length_35mm": 20},
            "normalization": {"source_width": 6048, "source_height": 4032},
        }),
    ]
    assert resolve_camera_mode("auto", {"frames": mixed_exif}) == ("auto", "mixed_camera_exif")


def test_estimate_scene_direct_single_camera_and_zoom_fallback(tmp_path, monkeypatch):
    import sys

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for i in range(4):
        Image.new("RGB", (64, 48), (i * 40, 80, 120)).save(images_dir / f"000{i}.jpg", "JPEG")

    calls = []

    class FakeModel:
        def __init__(self, reg, pts):
            self._reg = reg
            self._pts = pts
            self.cameras = {1: SimpleNamespace(model=SimpleNamespace(name="RADIAL"), width=64, height=48, params=np.array([50.0, 32.0, 24.0, 0.0, 0.0]))}
            self.images = {i + 1: SimpleNamespace(name=f"000{i}.jpg", camera_id=1) for i in range(reg)}

        def num_reg_images(self):
            return self._reg

        def compute_mean_reprojection_error(self):
            return 0.6

        def write(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    fake_recon = SimpleNamespace(
        points3D={
            k: SimpleNamespace(
                xyz=np.array([0.1 * k, 0.0, 1.0]),
                color=np.array([100, 120, 140]),
                track=SimpleNamespace(length=lambda: 2),
                error=0.5,
            )
            for k in range(1, 15)
        },
        images={
            i + 1: SimpleNamespace(
                name=f"000{i}.jpg",
                camera_id=1,
                cam_from_world=lambda: SimpleNamespace(matrix=lambda: np.eye(4)[:3]),
            )
            for i in range(4)
        },
        cameras={1: SimpleNamespace(width=64, height=48, calibration_matrix=lambda: np.eye(3))},
    )
    fake_colmap = SimpleNamespace(
        Reconstruction=lambda *_a: fake_recon,
        undistort_images=lambda **_kw: None,
    )
    monkeypatch.setitem(sys.modules, "pycolmap", fake_colmap)
    monkeypatch.setattr("webscan.reconstruction._polish_global_bundle", lambda *_a: None)
    monkeypatch.setattr("webscan.reconstruction.sparse_view_coverage", lambda *_a: None)
    monkeypatch.setattr("webscan.reconstruction.view_reprojection_coverage", lambda *_a: None)

    def fake_map(images, work, progress, image_names, *, camera_mode, matching_mode, sequential_overlap, feature_source=None):
        Path(work).mkdir(parents=True, exist_ok=True)
        calls.append((camera_mode, feature_source is not None))
        base_work = Path(work).name if Path(work).name.startswith("w") else Path(work).parent.name
        reg = 2 if (base_work == "w2" and camera_mode == "shared") else 4
        return {
            "camera_mode": camera_mode,
            "camera_model": camera_model_for_mode(camera_mode),
            "matching": {"ransac_seed": 42},
            "model": FakeModel(reg, 200),
            "summary": {
                "input_images": 4,
                "registered_images": reg,
                "sparse_points": 200,
                "reprojection_error": 0.6,
                "unregistered_images": [],
            },
        }

    monkeypatch.setattr("webscan.reconstruction._map_scene", fake_map)
    scene = estimate_scene(
        images_dir, tmp_path / "w1", lambda *_a: None,
        camera_mode="auto", auto_single_camera_reason="single_video_stream",
    )
    assert calls == [("shared", False)]
    assert scene["camera_mode"] == "auto"
    assert scene["camera_mode_effective"] == "shared"
    assert scene["camera_model"] == "RADIAL"
    assert scene["camera_mode_retry"]["attempted"] is False
    assert scene["camera_mode_retry"]["reason"] == "single_video_stream"

    # Now simulate optical zoom causing shared pass to register only 2/4 (< 90%) -> fallback to auto
    calls.clear()
    (tmp_path / "w2").mkdir()
    (tmp_path / "w2" / "database.db").write_bytes(b"")
    scene2 = estimate_scene(
        images_dir, tmp_path / "w2", lambda *_a: None,
        camera_mode="auto", auto_single_camera_reason="single_video_stream",
    )
    assert calls == [("shared", False), ("auto", True)]
    assert scene2["camera_mode_effective"] == "auto"
    assert scene2["camera_mode_retry"]["attempted"] is True
    assert scene2["camera_mode_retry"]["selected"] is True
    assert scene2["camera_mode_retry"]["reason"] == "auto_fallback_selected"


def test_ingest_finalize_round_trip_resolves_shared_only_for_matching_exif(tmp_path):
    import json
    from fastapi.testclient import TestClient
    from webscan.api import create_app

    def raw_jpeg(color=(50, 90, 140), *, make=None, model=None, focal35=None):
        image = Image.new("RGB", (64, 48), color)
        exif = Image.Exif()
        if make is not None:
            exif[271] = make
        if model is not None:
            exif[272] = model
        if focal35 is not None:
            exif[34665] = {41989: focal35}
        buf = io.BytesIO()
        image.save(buf, format="JPEG", exif=exif.tobytes())
        return buf.getvalue()

    with TestClient(create_app(tmp_path, run_worker=False)) as client:
        store = client.app.state.store
        sid = client.post("/api/sessions", json={"name": "Single DSLR"}).json()["id"]
        for idx in range(12):
            r = client.post(
                f"/api/sessions/{sid}/frames",
                files={"file": (f"p{idx}.jpg", raw_jpeg((idx * 15, 70, 130), make="Nikon", model="D3X", focal35=20), "image/jpeg")},
                data={"metadata": json.dumps({"source": "import"})},
            )
            assert r.status_code == 200
        assert client.post(f"/api/sessions/{sid}/finalize").status_code == 200
        manifest = json.loads((store.session_dir(sid) / "manifest.json").read_text())
        assert resolve_camera_mode("auto", manifest) == ("shared", "matching_camera_exif")

        sid2 = client.post("/api/sessions", json={"name": "No EXIF"}).json()["id"]
        for idx in range(12):
            r = client.post(
                f"/api/sessions/{sid2}/frames",
                files={"file": (f"n{idx}.jpg", raw_jpeg((idx * 15, 90, 160)), "image/jpeg")},
                data={"metadata": json.dumps({"source": "import"})},
            )
            assert r.status_code == 200
        assert client.post(f"/api/sessions/{sid2}/finalize").status_code == 200
        manifest2 = json.loads((store.session_dir(sid2) / "manifest.json").read_text())
        assert resolve_camera_mode("auto", manifest2) == ("auto", "unknown_or_mixed_photo_sources")
