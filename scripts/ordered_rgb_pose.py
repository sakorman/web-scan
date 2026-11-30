"""Experimental ordered RGB-only pose and sparse map reconstruction.

Images must share fixed pinhole intrinsics and dimensions. Outputs the text
COLMAP interchange format for Web Scan's posed-capture importer.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from scripts.rgb_local_bundle import refine


def follow_cpu(a, b, xy):
    opts = {"winSize": (15, 15), "maxLevel": 3}
    dest, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, xy, None, **opts)
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(b, a, dest, None, **opts)
    return dest, ok.ravel().astype(bool) & back_ok.ravel().astype(bool) & (
        np.linalg.norm(back - xy, axis=1) <= 1
    )


def attach_anchors(image, live, history, next_id, sift):
    keys, descriptors = sift.detectAndCompute(image, None)
    if descriptors is None:
        return next_id, None
    coords = np.float32([k.pt for k in keys])
    # Associate SIFT detections with already tracked pixel positions.
    ids = np.full(len(coords), -1, np.int64)
    used = set()
    for old_xy, old_desc, old_ids in reversed(history[-5:]):
        neighbors = cv2.BFMatcher().knnMatch(descriptors, old_desc, k=2)
        pairs = [
            row[0]
            for row in neighbors
            if len(row) == 2 and row[0].distance < 0.75 * row[1].distance
        ]
        if len(pairs) < 12:
            continue
        q = [p.queryIdx for p in pairs]
        t = [p.trainIdx for p in pairs]
        _, mask = cv2.findFundamentalMat(
            coords[q], old_xy[t], cv2.USAC_MAGSAC, 1.5, 0.999
        )
        if mask is None:
            continue
        for m, good in zip(pairs, mask.ravel()):
            tid = int(old_ids[m.trainIdx])
            if good and ids[m.queryIdx] == -1 and tid not in used:
                ids[m.queryIdx] = tid
                used.add(tid)
    if live:
        labels = list(live)
        matches = cv2.BFMatcher(crossCheck=True).match(
            coords, np.float32(list(live.values()))
        )
        for match in matches:
            if (
                match.distance <= 2
                and ids[match.queryIdx] < 0
                and labels[match.trainIdx] not in used
            ):
                ids[match.queryIdx] = labels[match.trainIdx]
                used.add(labels[match.trainIdx])
    for j, xy in enumerate(coords):
        if ids[j] == -1:
            ids[j] = next_id
            next_id += 1
        live[int(ids[j])] = xy
    return next_id, (coords, descriptors, ids)


def track(paths, flow):
    sift = cv2.SIFT_create(nfeatures=1400)
    frames, anchors = [], []
    live = {}
    previous = None
    next_id = 0
    shape = None
    anchor_indices = []
    for i, path in enumerate(paths):
        gray = cv2.imread(
            str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION
        )
        if gray is None or (shape is not None and gray.shape != shape):
            raise ValueError(f"Unreadable image or different dimensions: {path.name}")
        shape = gray.shape
        current = flow.prepare(gray) if flow else gray
        if live:
            labels = np.fromiter(live, dtype=np.int64)
            xy = np.float32(list(live.values()))
            dest, ok = (flow.follow if flow else follow_cpu)(previous, current, xy)
            ok &= (
                (dest[:, 0] >= 1)
                & (dest[:, 1] >= 1)
                & (dest[:, 0] < shape[1] - 1)
                & (dest[:, 1] < shape[0] - 1)
            )
            live = dict(zip(labels[ok].tolist(), dest[ok]))
        if i % 4 == 0 or len(live) < 350 or i == len(paths) - 1:
            next_id, anchor = attach_anchors(gray, live, anchors, next_id, sift)
            if anchor is not None:
                anchors.append(anchor)
                anchor_indices.append(i)
        frames.append(live.copy())
        previous = current
    return frames, shape, anchor_indices


def shared(a, b):
    return sorted(a.keys() & b.keys())


def pixels(frame, ids):
    return np.asarray([frame[k] for k in ids], dtype=np.float64)


def camera_center(pose):
    return -pose[:, :3].T @ pose[:, 3]


def triangulate(a, b, pa, pb, K):
    homogeneous = cv2.triangulatePoints(K @ pa, K @ pb, a.T, b.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = homogeneous[:, :3] / homogeneous[:, 3:]
        va = xyz - camera_center(pa)
        vb = xyz - camera_center(pb)
        angle = np.linalg.norm(np.cross(va, vb), axis=1) / (
            np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1)
        )
        valid = np.isfinite(xyz).all(axis=1) & (angle > np.sin(np.deg2rad(1.5)))
        for pose, ref in ((pa, a), (pb, b)):
            local = xyz @ pose[:, :3].T + pose[:, 3]
            proj = local @ K.T
            valid &= (local[:, 2] > 0) & (
                np.linalg.norm(proj[:, :2] / proj[:, 2:] - ref, axis=1) < 2.5
            )
    return xyz, valid


def initialize(frames, K):
    best = None
    for i in range(min(7, len(frames) - 1)):
        for j in range(i + 1, min(i + 7, len(frames))):
            ids = shared(frames[i], frames[j])
            if len(ids) < 24:
                continue
            a, b = pixels(frames[i], ids), pixels(frames[j], ids)
            E, mask = cv2.findEssentialMat(
                a, b, K, method=cv2.RANSAC, prob=0.999, threshold=1.0
            )
            if E is None or E.shape != (3, 3):
                continue
            _, R, t, mask = cv2.recoverPose(E, a, b, K, mask=mask)
            first, second = np.eye(3, 4), np.column_stack((R, t))
            xyz, valid = triangulate(a, b, first, second, K)
            valid &= mask.ravel().astype(bool)
            count = int(valid.sum())
            if count >= 24 and (best is None or count > best[0]):
                best = (
                    count,
                    {i: first, j: second},
                    dict(zip(np.asarray(ids)[valid], xyz[valid])),
                )
    if best is None:
        raise ValueError("No initial pair with sufficient triangulation parallax")
    return best[1:]


def register(frame, points, ids, K):
    xyz, xy = pixels(points, ids), pixels(frame, ids)
    ok, r, t, inliers = cv2.solvePnPRansac(
        xyz,
        xy,
        K,
        None,
        iterationsCount=250,
        reprojectionError=3.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 12 or len(inliers) < len(ids) * 0.3:
        return None
    ii = inliers.ravel()
    r, t = cv2.solvePnPRefineLM(xyz[ii], xy[ii], K, None, r, t)
    R = cv2.Rodrigues(r)[0]
    if np.mean((xyz[ii] @ R.T + t.ravel())[:, 2] > 0) < 0.95:
        return None
    return np.column_stack((R, t))


def solve(frames, K):
    poses, points = initialize(frames, K)
    seed = sorted(poses)
    missing = set(range(len(frames))) - poses.keys()
    while missing:
        support = {i: shared(points, frames[i]) for i in missing}
        pose = None
        for i in sorted(missing, key=lambda k: (-len(support[k]), k)):
            ids = support[i]
            if len(ids) < 12:
                break
            pose = register(frames[i], points, ids, K)
            if pose is not None:
                break
        if pose is None:
            break
        # Use registered nearby views first; prefer a wider baseline among them.
        neighbors = sorted(poses, key=lambda j: (abs(i - j), j))[:8]
        for j in sorted(
            neighbors,
            key=lambda j: (
                -np.linalg.norm(camera_center(pose) - camera_center(poses[j]))
            ),
        ):
            ids = sorted((frames[i].keys() & frames[j].keys()) - points.keys())
            if not ids:
                continue
            xyz, ok = triangulate(
                pixels(frames[j], ids), pixels(frames[i], ids), poses[j], pose, K
            )
            points.update(zip(np.array(ids)[ok], xyz[ok]))
        poses[i] = pose
        refine(frames, poses, points, i, seed, K)
        missing.remove(i)
    return poses, points, seed


def export(paths, frames, poses, points, shape, K, folder):
    sparse, images = folder / "sparse", folder / "images"
    images.mkdir()
    sparse.mkdir()
    h, w = shape
    # OpenCV numbers pixel centers from zero. COLMAP's first center is (0.5,0.5).
    (sparse / "cameras.txt").write_text(
        f"1 PINHOLE {w} {h} {K[0, 0]} {K[1, 1]} {K[0, 2] + 0.5} {K[1, 2] + 0.5}\n"
    )
    tracks, rows, colors, errors = {}, {}, {}, {}
    for i, pose in sorted(poses.items()):
        path = paths[i]
        try:
            os.link(path, images / path.name)
        except OSError:
            shutil.copyfile(path, images / path.name)
        rgb = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        ids = shared(points, frames[i])
        xyz, xy = pixels(points, ids), pixels(frames[i], ids)
        local = xyz @ pose[:, :3].T + pose[:, 3]
        uv = local @ K.T
        err = np.linalg.norm(uv[:, :2] / np.maximum(uv[:, 2:], 1e-12) - xy, axis=1)
        rows[i] = []
        for k, (x, y), e in zip(ids, xy, err):
            if e > 3:
                continue
            rows[i].append((k, x + 0.5, y + 0.5))
            tracks.setdefault(k, []).append(i)
            colors.setdefault(
                k,
                rgb[
                    int(np.clip(round(y), 0, h - 1)),
                    int(np.clip(round(x), 0, w - 1)),
                    ::-1,
                ],
            )
            errors[k] = errors.get(k, 0.0) + e
    kept = {k: [] for k, v in tracks.items() if len(v) >= 2}
    with (sparse / "images.txt").open("w") as handle:
        for i, pose in sorted(poses.items()):
            rotation = cv2.Rodrigues(pose[:, :3])[0].ravel()
            angle = np.linalg.norm(rotation)
            q = np.cos(angle / 2)
            x, y, z = rotation * (0.5 * np.sinc(angle / (2 * np.pi)))
            print(i + 1, q, x, y, z, *pose[:, 3], 1, paths[i].name, file=handle)
            obs = []
            for k, u, v in rows[i]:
                if k in kept:
                    kept[k].append(f"{i + 1} {len(obs)}")
                    obs.append(f"{u:.4f} {v:.4f} {k + 1}")
            print(" ".join(obs), file=handle)
    with (sparse / "points3D.txt").open("w") as handle:
        for k, refs in kept.items():
            print(
                k + 1, *points[k], *colors[k], errors[k] / len(refs), *refs, file=handle
            )
    return len(kept)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images", type=Path, required=True, help="JPEGs in lexical capture order"
    )
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument(
        "--intrinsics",
        nargs=4,
        type=float,
        required=True,
        metavar=("FX", "FY", "CX", "CY"),
        help="pinhole intrinsics in original OpenCV pixel coordinates",
    )
    parser.add_argument("--flow", choices=("metal", "cpu"), default="metal")
    parser.add_argument(
        "--descriptor-recovery",
        action="store_true",
        help="try a wider CPU descriptor graph after incomplete tracking",
    )
    args = parser.parse_args()
    paths = sorted(
        p
        for p in args.images.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg"} and p.is_file()
    )
    fx, fy, cx, cy = args.intrinsics
    if len(paths) < 3 or not np.isfinite(args.intrinsics).all() or min(fx, fy) <= 0:
        parser.error("Need at least three ordered photos and finite pinhole intrinsics")
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    if args.out.exists():
        parser.error("Output directory already exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    start = time.perf_counter()
    flow = None
    if args.flow == "metal":
        from scripts.rgb_metal_flow import MetalFlow

        flow = MetalFlow()
    frames, shape, anchors = track(paths, flow)
    tracked = time.perf_counter()
    poses, points, seed = {}, {}, []
    selected = "flow"
    try:
        poses, points, seed = solve(frames, K)
    except ValueError:
        if not args.descriptor_recovery:
            raise
    first_registered = len(poses)
    recovery_seconds = 0.0
    if args.descriptor_recovery and len(poses) < len(paths):
        from scripts.rgb_descriptor_tracks import descriptor_tracks

        recovery_start = time.perf_counter()
        alternate = descriptor_tracks(paths)
        try:
            candidate, landmarks, pair = solve(alternate, K)
        except ValueError:
            candidate = {}
        if len(candidate) > len(poses):
            frames, poses, points, seed = alternate, candidate, landmarks, pair
            selected = "descriptor_graph"
        recovery_seconds = time.perf_counter() - recovery_start
    solved = time.perf_counter()
    if len(poses) < 3:
        raise ValueError("Fewer than three cameras registered")
    with TemporaryDirectory(dir=args.out.parent) as temp:
        folder = Path(temp) / "model"
        folder.mkdir()
        count = export(paths, frames, poses, points, shape, K, folder)
        report = {
            "backend": args.flow,
            "input_images": len(paths),
            "registered_images": len(poses),
            "unregistered_images": [
                p.name for i, p in enumerate(paths) if i not in poses
            ],
            "seed_pair": seed,
            "descriptor_frames": anchors,
            "sparse_points": count,
            "selected": selected,
            "flow_registered": first_registered,
            "recovery_seconds": recovery_seconds,
            "intrinsics": args.intrinsics,
            "tracking_seconds": tracked - start,
            "mapping_seconds": solved - tracked,
            "total_seconds": time.perf_counter() - start,
        }
        (folder / "pose-report.json").write_text(json.dumps(report, indent=2) + "\n")
        if not count:
            raise ValueError("No triangulated tracks survived export")
        # Reserve the target exclusively before publishing the finished directory.
        args.out.mkdir()
        folder.replace(args.out)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
