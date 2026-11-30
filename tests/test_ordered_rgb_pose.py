"""Geometry regressions for the optional ordered monocular pose experiment."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from scripts.ordered_rgb_pose import export, initialize, solve
from scripts.rgb_local_bundle import refine


def synthetic_views():
    rng = np.random.default_rng(36)
    xyz = rng.uniform((-1, -0.7, 3), (1, 0.7, 7), size=(130, 3))
    K = np.array([[220.0, 0, 159.5], [0, 220.0, 119.5], [0, 0, 1.0]])
    frames, poses = [], {}
    for i in range(5):
        pose = np.column_stack((np.eye(3), [-0.14 * i, 0.01 * i * i, 0]))
        poses[i] = pose
        projection = (xyz @ pose[:, :3].T + pose[:, 3]) @ K.T
        frames.append(dict(enumerate(projection[:, :2] / projection[:, 2:])))
    return frames, poses, dict(enumerate(xyz)), K


def test_ordered_solve_and_export(tmp_path):
    frames, _, _, K = synthetic_views()
    cv2.setRNGSeed(42)
    poses, landmarks, _ = solve(frames, K)
    assert len(poses) == 5
    paths = []
    image = np.zeros((240, 320, 3), np.uint8)
    for i in range(5):
        path = tmp_path / f"{i:03}.jpg"
        assert cv2.imwrite(str(path), image)
        paths.append(path)
    out = tmp_path / "result"
    out.mkdir()
    count = export(paths, frames, poses, landmarks, image.shape[:2], K, out)
    sparse = out / "sparse"
    assert (sparse / "cameras.txt").read_text().split()[4:] == [
        "220.0",
        "220.0",
        "160.0",
        "120.0",
    ]
    lines = (sparse / "images.txt").read_text().splitlines()
    observations = {}
    for header, row in zip(lines[::2], lines[1::2]):
        image_id = int(header.split()[0])
        observations[image_id] = np.fromstring(row, sep=" ").reshape(-1, 3)
    point_lines = (sparse / "points3D.txt").read_text().splitlines()
    assert len(observations) == 5 and len(point_lines) == count >= 120
    for row in point_lines:
        fields = row.split()
        point_id = int(fields[0])
        xyz = np.float64(fields[1:4])
        for image_id, index in np.int64(fields[8:]).reshape(-1, 2):
            u, v, observed_id = observations[image_id][index]
            assert observed_id == point_id
            projected = K @ (poses[image_id - 1] @ np.append(xyz, 1))
            np.testing.assert_allclose(
                [u, v], projected[:2] / projected[2] + 0.5, atol=0.01
            )


def test_local_bundle_reduces_error_and_preserves_anchors():
    frames, poses, points, K = synthetic_views()
    fixed = [poses[i].copy() for i in (0, 1)]
    poses[4][:, 3] += [0.022, -0.014, 0.01]
    points = {
        k: p + [0.006 * np.sin(k), 0.004 * np.cos(k), 0.008] for k, p in points.items()
    }

    def mse():
        errors = []
        for i, pose in poses.items():
            projected = (
                np.array(list(points.values())) @ pose[:, :3].T + pose[:, 3]
            ) @ K.T
            errors.append(
                projected[:, :2] / projected[:, 2:] - list(frames[i].values())
            )
        return np.square(errors).mean()

    before = mse()
    refine(frames, poses, points, 4, [0, 1], K)
    assert mse() < before * 0.05
    for i in (0, 1):
        np.testing.assert_array_equal(poses[i], fixed[i])


def test_no_parallax_refuses_initialization():
    frames, _, _, K = synthetic_views()
    with pytest.raises(ValueError, match="parallax"):
        initialize([frames[0]] * 3, K)
