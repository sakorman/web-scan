import io
import json
import math
import struct
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageCms, ImageOps

from webscan import api
from webscan.api import create_app
from webscan.image_metadata import convert_to_srgb, focal_length_35mm, focal_length_exif


def jpeg(focal=35, orientation=1):
    rng = np.random.default_rng(7)
    image = Image.fromarray(rng.integers(0, 256, (96, 128, 3), dtype="uint8"))
    exif = Image.Exif()
    exif[34665] = {41989: focal}
    exif[274] = orientation
    exif[271] = "Test maker"
    exif[272] = "Test model"
    exif[315] = "Private author"
    exif[34853] = {1: "N", 2: (30.0, 0.0, 0.0)}
    result = io.BytesIO()
    image.save(result, "JPEG", exif=exif)
    return result.getvalue()


def jpeg_size(size, focal=35):
    image = Image.new("RGB", size, "#245da8")
    exif = Image.Exif()
    exif[34665] = {41989: focal}
    result = io.BytesIO()
    image.save(result, "JPEG", quality=90, exif=exif)
    return result.getvalue()


def test_upload_16bit_grayscale_png_preserves_bands_and_distinct_views(tmp_path):
    levels = np.array([32, 80, 144, 224], dtype=np.uint8)
    bands = np.tile(np.repeat(levels, 128), (512, 1))
    with TestClient(create_app(tmp_path, run_worker=False)) as client:
        sid = client.post("/api/sessions", json={}).json()["id"]
        frames = f"/api/sessions/{sid}/frames"
        ids = []
        for pixels, expected in [(bands, levels), (bands[:, ::-1], levels[::-1])]:
            raw = io.BytesIO()
            Image.fromarray(pixels.astype(np.uint16) * 257).save(raw, "PNG")
            response = client.post(frames, files={"file": ("gray16.png", raw.getvalue())})
            assert response.status_code == 200
            frame = response.json()
            assert not frame["duplicate"]
            ids.append(frame["id"])
            saved = client.get(f"{frames}/{frame['id']}")
            with Image.open(io.BytesIO(saved.content)) as image:
                assert [image.getpixel((x, 256))[0] for x in (64, 192, 320, 448)] == expected.tolist()
        assert ids[0] != ids[1]
        raw = io.BytesIO()
        Image.fromarray(bands).save(raw, "PNG")
        control = client.post(frames, files={"file": ("gray8.png", raw.getvalue())}).json()
        assert control["duplicate"] and control["id"] == ids[0]


def test_upload_preserves_focal_prior_without_other_exif_or_pixel_changes(tmp_path):
    raw = jpeg(35, orientation=6)
    with Image.open(io.BytesIO(raw)) as source:
        pixels = ImageOps.exif_transpose(source).convert("RGB")
        expected = io.BytesIO()
        pixels.save(expected, "JPEG", quality=94)
    app = create_app(tmp_path, run_worker=False)
    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={}).json()["id"]
        response = client.post(
            f"/api/sessions/{sid}/frames", files={"file": ("photo.jpg", raw)}
        )
        assert response.status_code == 200
        frame = response.json()
        assert (frame["width"], frame["height"]) == (96, 128)
        saved = client.get(f"/api/sessions/{sid}/frames/{frame['id']}").content
        with (
            Image.open(io.BytesIO(saved)) as output,
            Image.open(io.BytesIO(expected.getvalue())) as baseline,
        ):
            assert output.getexif().get_ifd(34665) == {41989: 35}
            assert set(output.getexif()) == {34665}
            assert np.array_equal(np.asarray(output), np.asarray(baseline))
            assert focal_length_35mm(output) == 35
        duplicate = client.post(
            f"/api/sessions/{sid}/frames", files={"file": ("photo.jpg", raw)}
        ).json()
        assert duplicate["id"] == frame["id"] and duplicate["duplicate"]


def test_upload_safely_normalizes_larger_source_and_records_transform(
    tmp_path, monkeypatch
):
    # Use a scaled boundary so this checks the high-resolution branch without
    # allocating a production-sized photo during every unit-test run.
    monkeypatch.setattr(api, "MAX_SOURCE_PIXELS", 10_000)
    monkeypatch.setattr(api, "NORMALIZED_IMAGE_MAX_DIMENSION", 100)
    monkeypatch.setattr(api.Image, "MAX_IMAGE_PIXELS", 10_000)
    raw = jpeg_size((120, 80), focal=28)
    app = create_app(tmp_path, run_worker=False)
    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={}).json()["id"]
        response = client.post(
            f"/api/sessions/{sid}/frames",
            data={"metadata": json.dumps({"capture_index": 3})},
            files={"file": ("large.jpg", raw)},
        )
        assert response.status_code == 200
        frame = response.json()
        assert (frame["width"], frame["height"]) == (100, 67)
        saved = client.get(f"/api/sessions/{sid}/frames/{frame['id']}").content
        with Image.open(io.BytesIO(saved)) as output:
            assert output.size == (100, 67)
            assert focal_length_35mm(output) == 28
        recorded = client.get(f"/api/sessions/{sid}").json()["frames"][0]["metadata"]
        assert recorded["capture_index"] == 3
        assert recorded["normalization"] == {
            "source_width": 120,
            "source_height": 80,
            "source_pixels": 9600,
            "normalized_width": 100,
            "normalized_height": 67,
            "resized": True,
        }


def test_upload_rejects_source_over_safe_pixel_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MAX_SOURCE_PIXELS", 10_000)
    monkeypatch.setattr(api.Image, "MAX_IMAGE_PIXELS", 10_000)
    app = create_app(tmp_path, run_worker=False)
    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={}).json()["id"]
        response = client.post(
            f"/api/sessions/{sid}/frames",
            files={"file": ("oversize.jpg", jpeg_size((125, 81)))},
        )
    assert response.status_code == 422
    assert "原始图片超过 4800 万像素" in response.json()["detail"]


@pytest.mark.parametrize(
    "value", [None, 0, -1, 65536, 20.5, float("nan"), float("inf"), "20", True]
)
def test_invalid_focal_hint_is_omitted(value):
    class Exif(dict):
        def get_ifd(self, key):
            return {41989: value}

    class Source:
        def getexif(self):
            return Exif()

    assert focal_length_exif(Source()) == b""
    assert focal_length_35mm(Source()) is None


def test_missing_or_broken_optional_metadata_is_omitted():
    assert focal_length_exif(Image.new("RGB", (64, 64))) == b""

    class Source:
        def getexif(self):
            raise ValueError("bad EXIF")

    assert focal_length_exif(Source()) == b""


def test_colmap_recognizes_focal_hint_after_normalization(tmp_path):
    # COLMAP and Torch have incompatible OpenMP runtimes on some platforms.
    images = tmp_path / "images"
    images.mkdir()
    with Image.open(io.BytesIO(jpeg(20))) as source:
        clean = source.convert("RGB")
        clean.save(images / "without.jpg", "JPEG", quality=94)
        clean.save(
            images / "with.jpg", "JPEG", quality=94, exif=focal_length_exif(source)
        )
    script = """
import json,sys
from pathlib import Path
import pycolmap
root=Path(sys.argv[1])
pycolmap.extract_features(root/'database.db',root/'images',device=pycolmap.Device.cpu,extraction_options={'num_threads':1})
with pycolmap.Database.open(root/'database.db') as db:
 print(json.dumps([{ 'focal':float(c.params[0]),'prior':c.has_prior_focal_length} for c in db.read_all_cameras()]))
"""
    run = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    cameras = json.loads(run.stdout.strip().splitlines()[-1])
    assert len(cameras) == 2
    prior = next(c for c in cameras if c["prior"])
    fallback = next(c for c in cameras if not c["prior"])
    assert prior["focal"] == pytest.approx(20 / 43.27 * math.hypot(128, 96))
    assert fallback["focal"] == pytest.approx(1.2 * 128)


def _display_p3_icc_bytes():
    """Build a minimal ICC v2.1 Display P3 profile so tests stay OS-independent."""

    def s15f16(value):
        return int(round(value * 65536))

    def xyz_tag(x, y, z):
        return b"XYZ " + b"\x00" * 4 + struct.pack(">iii", s15f16(x), s15f16(y), s15f16(z))

    t = np.linspace(0.0, 1.0, 1024)
    lin = np.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4)
    vals = np.clip(np.round(lin * 65535), 0, 65535).astype(">u2").tobytes()
    trc_tag = b"curv" + b"\x00" * 4 + struct.pack(">I", 1024) + vals
    desc_bytes = b"Display P3\x00"
    desc_tag = b"desc" + b"\x00" * 4 + struct.pack(">I", len(desc_bytes)) + desc_bytes + b"\x00" * 67
    cprt_tag = b"text" + b"\x00" * 4 + b"Public Domain\x00"
    tags = [
        (b"desc", desc_tag),
        (b"cprt", cprt_tag),
        (b"wtpt", xyz_tag(0.950455, 1.0, 1.089058)),
        (b"rXYZ", xyz_tag(0.515121, 0.241196, -0.001053)),
        (b"gXYZ", xyz_tag(0.291977, 0.692245, 0.041885)),
        (b"bXYZ", xyz_tag(0.157104, 0.066574, 0.784073)),
        (b"rTRC", trc_tag),
        (b"gTRC", trc_tag),
        (b"bTRC", trc_tag),
    ]
    offset = 128 + 4 + 12 * len(tags)
    tag_table = [struct.pack(">I", len(tags))]
    data_chunks = []
    for sig, payload in tags:
        padded = payload + (b"\x00" * ((4 - len(payload) % 4) % 4))
        tag_table.append(struct.pack(">4sII", sig, offset, len(payload)))
        data_chunks.append(padded)
        offset += len(padded)
    header = struct.pack(
        ">I4sI4s4s4s6H4s4sI4s4sQI3i4s44s",
        offset,
        b"lcms",
        0x02100000,
        b"mntr",
        b"RGB ",
        b"XYZ ",
        2026,
        1,
        1,
        0,
        0,
        0,
        b"acsp",
        b"APPL",
        0,
        b"\x00" * 4,
        b"\x00" * 4,
        0,
        0,
        s15f16(0.9642),
        s15f16(1.0),
        s15f16(0.8249),
        b"\x00" * 4,
        b"\x00" * 44,
    )
    return header + b"".join(tag_table) + b"".join(data_chunks)


def test_upload_converts_display_p3_icc_to_match_srgb_reference(tmp_path):
    srgb_profile = ImageCms.createProfile("sRGB")
    srgb_bytes = ImageCms.ImageCmsProfile(srgb_profile).tobytes()
    p3_bytes = _display_p3_icc_bytes()
    p3_profile = ImageCms.ImageCmsProfile(io.BytesIO(p3_bytes))

    arr = np.full((512, 512, 3), (120, 75, 45), dtype=np.uint8)
    arr[128:384, 128:384] = (43, 174, 135)
    srgb_img = Image.fromarray(arr)

    buf_srgb = io.BytesIO()
    srgb_img.save(buf_srgb, "PNG", icc_profile=srgb_bytes)

    p3_img = ImageCms.profileToProfile(srgb_img, srgb_profile, p3_profile, outputMode="RGB")
    assert p3_img.getpixel((256, 256))[0] > 75
    buf_p3 = io.BytesIO()
    p3_img.save(buf_p3, "PNG", icc_profile=p3_bytes)

    with TestClient(create_app(tmp_path, run_worker=False)) as client:
        sid = client.post("/api/sessions", json={}).json()["id"]
        res_srgb = client.post(
            f"/api/sessions/{sid}/frames",
            files={"file": ("srgb.png", buf_srgb.getvalue(), "image/png")},
        )
        res_p3 = client.post(
            f"/api/sessions/{sid}/frames",
            files={"file": ("display-p3.png", buf_p3.getvalue(), "image/png")},
        )
        assert res_srgb.status_code == 200 and res_p3.status_code == 200
        out_srgb = Image.open(
            io.BytesIO(client.get(f"/api/sessions/{sid}/frames/{res_srgb.json()['id']}").content)
        )
        out_p3 = Image.open(
            io.BytesIO(client.get(f"/api/sessions/{sid}/frames/{res_p3.json()['id']}").content)
        )
        rgb_srgb = out_srgb.getpixel((256, 256))
        rgb_p3 = out_p3.getpixel((256, 256))
        for ch_srgb, ch_p3, ch_ref in zip(rgb_srgb, rgb_p3, (43, 174, 135)):
            assert abs(ch_srgb - ch_ref) <= 3
            assert abs(ch_p3 - ch_ref) <= 3
            assert abs(ch_srgb - ch_p3) <= 3


def test_convert_to_srgb_ignores_invalid_icc_profile():
    img = Image.new("RGB", (32, 32), (43, 174, 135))
    converted = convert_to_srgb(img, b"corrupt-icc-profile")
    assert converted.mode == "RGB"
    assert converted.getpixel((16, 16)) == (43, 174, 135)
