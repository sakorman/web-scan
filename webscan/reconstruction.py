from __future__ import annotations

import json
import os
import pickle
import platform
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np


AUTO_SHARED_RETRY_COVERAGE = 0.9
MAX_SHARED_RETRY_REPROJECTION_RATIO = 1.1
MIN_SPARSE_VIEW_SUPPORT = 64
SPARSE_VIEW_SUPPORT_FRACTION = 0.4
MAX_SPARSE_VIEW_SUPPORT_FLOOR = 300
CAMERA_SPACING_OUTLIER_RATIO = 2.5
CAMERA_DIRECTION_NARROW_P90_DEGREES = 20.0
IMAGE_DETAIL_OUTLIER_RATIO = 0.25
IMAGE_DETAIL_MAX_LONG_EDGE = 512
REPROJECTION_OUTLIER_RATIO = 1.3
MIN_REPROJECTION_OBSERVATIONS = 12
SHARED_OPENCV_MIN_IMAGES = 48
DENSE_MPS_MATCH_MIN_IMAGES = 48
DENSE_MPS_MATCH_MIN_DESCRIPTORS = 48_000
DENSE_MPS_MATCH_TOP_K = 36
DENSE_MPS_MATCH_CANDIDATES = 4


def camera_model_for_mode(camera_mode, image_count=None):
    """Choose the least complex intrinsics model appropriate for this mode.

    Automatic imports may combine photos from different devices, so they keep
    COLMAP's one-parameter SIMPLE_RADIAL initialization.  The shared mode keeps
    RADIAL on sparse view sets (<48 images) to avoid overfitting fx/fy and
    tangential terms, and enables OPENCV on denser single-camera sequences
    (>=48 images) where aspect and decentering are well constrained.
    """
    if camera_mode == "auto":
        return "SIMPLE_RADIAL"
    if camera_mode == "shared":
        if image_count is not None and image_count >= SHARED_OPENCV_MIN_IMAGES:
            return "OPENCV"
        return "RADIAL"
    raise ValueError(f"不支持的相机模式：{camera_mode}")


def extract_threads():
    """Use up to 6 CPU threads for SIFT extraction inside an isolated subprocess."""
    return min(6, max(4, os.cpu_count() or 4))


def match_map_threads():
    """Use up to 8 CPU threads for matching/mapping without inflating SIFT pyramid memory."""
    return min(8, max(4, os.cpu_count() or 4))


def _run_extract_features(
    database_path: Path,
    image_path: Path,
    camera_mode: str,
    image_names: list[str],
    num_threads: int | None = None,
):
    """Run COLMAP CPU SIFT extraction with fixed image order and thread bound."""
    import pycolmap

    mode = (
        pycolmap.CameraMode.SINGLE
        if camera_mode == "shared"
        else pycolmap.CameraMode.AUTO
    )
    threads = extract_threads() if num_threads is None else num_threads
    pycolmap.extract_features(
        database_path=database_path,
        image_path=image_path,
        camera_mode=mode,
        image_names=image_names,
        device=pycolmap.Device.cpu,
        extraction_options={
            "max_image_size": 1600,
            "sift": {"max_num_features": 8192},
            "num_threads": threads,
        },
    )


def _extract_features_isolated(
    database_path: Path,
    image_path: Path,
    camera_mode: str,
    image_names: list[str],
):
    """Isolate SIFT extraction in a short-lived process so pyramid arenas do not stack with matching."""
    threads = extract_threads()
    names_file = database_path.parent / "extract-names.json"
    names_file.write_text(json.dumps(image_names))
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "webscan.reconstruction",
                "--extract-db",
                str(database_path),
                "--images",
                str(image_path),
                "--camera-mode",
                camera_mode,
                "--image-names",
                str(names_file),
                "--num-threads",
                str(threads),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        names_file.unlink(missing_ok=True)
    if proc.returncode:
        detail = (proc.stderr or proc.stdout).strip()[-400:]
        raise RuntimeError(f"特征提取失败：{detail or f'exit {proc.returncode}'}")


def _polish_global_bundle(reconstruction):
    """Run one final exact global BA pass after relaxed intermediate stops."""
    import pycolmap

    ba_options = pycolmap.BundleAdjustmentOptions()
    ba_options.print_summary = False
    ba_options.min_num_residuals_for_cpu_multi_threading = 10000
    ba_options.solver_options.function_tolerance = 0.0
    ba_options.solver_options.max_num_iterations = 50
    ba_options.solver_options.num_threads = match_map_threads()
    pycolmap.bundle_adjustment(reconstruction, ba_options)


def _can_use_dense_mps_matching(image_count: int | None) -> bool:
    return (
        image_count is not None
        and image_count >= DENSE_MPS_MATCH_MIN_IMAGES
        and platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and os.environ.get("WEBSCAN_MPS_MATCH") != "0"
    )


def _apply_guided_from_cache(
    database: Path,
    cache_path: Path,
    pairs_out: Path,
    *,
    min_cos: float = 0.755,
    max_ratio: float = 0.80,
    max_err_sq: float = 16.0,
) -> int:
    """Filter saved top-k descriptor candidates against each verified Fundamental matrix."""
    import pycolmap

    with cache_path.open("rb") as handle:
        saved_cache = pickle.load(handle)
    db = pycolmap.Database.open(str(database))
    try:
        names = {im.image_id: im.name for im in db.read_all_images()}
        to_refine = []
        for a, b in sorted(saved_cache.keys()):
            tvg = db.read_two_view_geometry(a, b)
            if len(tvg.inlier_matches) >= 15 and tvg.F is not None:
                to_refine.append((a, b, tvg.F.astype(np.float32)))
        if not to_refine:
            return 0

        homog = {}
        for iid in names:
            kps = db.read_keypoints(iid)[:, :2].astype(np.float32)
            homog[iid] = np.column_stack((kps, np.ones(len(kps), dtype=np.float32)))

        ratio_sq = max_ratio * max_ratio
        passed_pairs: list[tuple[int, int]] = []
        with pycolmap.DatabaseTransaction(db):
            db.clear_matches()
            db.clear_two_view_geometries()
            for a, b, F in to_refine:
                rv, ri, cv, ci = saved_cache[(a, b)]
                rv = rv.astype(np.float32)
                cv = cv.astype(np.float32)
                x1, x2 = homog[a], homog[b]
                Fx1 = x1 @ F.T
                Ftx2 = x2 @ F
                d1 = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2
                d2 = Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2

                x2_r = x2[ri]
                ep_r = (Fx1[:, None, :] * x2_r).sum(axis=2)
                valid_r = (ep_r ** 2 / (d1[:, None] + d2[ri] + 1e-12)) <= max_err_sq
                rv_m = np.where(valid_r, rv, -2.0)
                j1_pos = np.argmax(rv_m, axis=1)
                r_ar = np.arange(len(x1))
                c1 = rv_m[r_ar, j1_pos]
                j1 = ri[r_ar, j1_pos]
                rv_m2 = rv_m.copy()
                rv_m2[r_ar, j1_pos] = -2.0
                c2 = np.maximum(np.max(rv_m2, axis=1), -1.0)
                ok1 = (c1 >= min_cos) & ((1.0 - c1) <= ratio_sq * (1.0 - c2))

                x1_c = x1[ci]
                ep_c = (x1_c * Ftx2[None, :, :]).sum(axis=2)
                valid_c = (ep_c ** 2 / (d1[ci] + d2[None, :] + 1e-12)) <= max_err_sq
                cv_m = np.where(valid_c, cv, -2.0)
                i2_pos = np.argmax(cv_m, axis=0)
                c_ar = np.arange(len(x2))
                bc1 = cv_m[i2_pos, c_ar]
                i2 = ci[i2_pos, c_ar]
                cv_m2 = cv_m.copy()
                cv_m2[i2_pos, c_ar] = -2.0
                bc2 = np.maximum(np.max(cv_m2, axis=0), -1.0)
                ok2 = (bc1 >= min_cos) & ((1.0 - bc1) <= ratio_sq * (1.0 - bc2))

                idx1 = np.flatnonzero(ok1)
                cand2 = j1[idx1]
                mut = ok2[cand2] & (i2[cand2] == idx1)
                if np.any(mut):
                    db.write_matches(
                        a, b, np.column_stack((idx1[mut], cand2[mut])).astype(np.uint32)
                    )
                    passed_pairs.append((a, b))
    finally:
        db.close()

    pairs_out.write_text("".join(f"{names[a]} {names[b]}\n" for a, b in passed_pairs))
    return len(passed_pairs)


def _has_sufficient_descriptors(
    database: Path, min_descriptors: int = DENSE_MPS_MATCH_MIN_DESCRIPTORS
) -> bool:
    """Avoid PyTorch MPS startup overhead when total SIFT features are small enough for CPU."""
    if not database.is_file():
        return True
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute("SELECT COALESCE(SUM(rows), 0) FROM descriptors").fetchone()
    except sqlite3.Error:
        return True
    return int(row[0] if row else 0) >= min_descriptors


def _match_dense_mps_vlad(
    database: Path,
    *,
    top_k: int = DENSE_MPS_MATCH_TOP_K,
    k_cand: int = DENSE_MPS_MATCH_CANDIDATES,
) -> dict | None:
    if not _has_sufficient_descriptors(database):
        return None
    import pycolmap

    pairs1 = database.parent / "mps-pairs-initial.txt"
    pairs2 = database.parent / "mps-pairs-guided.txt"
    cache_p = database.parent / "mps-topk.pkl"
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "webscan.mps_match",
                "--db",
                str(database),
                "--pairs-out",
                str(pairs1),
                "--cache-out",
                str(cache_p),
                "--top-k",
                str(top_k),
                "--k-cand",
                str(k_cand),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return None
        ver_opts = pycolmap.TwoViewGeometryOptions(
            ransac=pycolmap.RANSACOptions(random_seed=42)
        )
        if pairs1.is_file() and pairs1.stat().st_size > 0:
            pycolmap.verify_matches(database, pairs1, ver_opts)
        if cache_p.is_file():
            refined = _apply_guided_from_cache(database, cache_p, pairs2)
            if refined > 0 and pairs2.is_file() and pairs2.stat().st_size > 0:
                pycolmap.verify_matches(database, pairs2, ver_opts)
        return {
            "mode": "vlad_mps_guided",
            "top_k": top_k,
            "k_cand": k_cand,
            "ransac_seed": 42,
        }
    finally:
        for artifact in (pairs1, pairs2, cache_p):
            artifact.unlink(missing_ok=True)


def match_images(database, *, mode="exhaustive", sequential_overlap=10, image_count=None):
    """Run the chosen COLMAP pairing strategy with the project's fixed checks.

    Sequential matching is intentionally opt-in here.  Its input order is part
    of the reconstruction contract, while ordinary photo uploads may be a
    gallery assembled in an arbitrary order.
    """
    if mode not in {"exhaustive", "sequential"}:
        raise ValueError(f"不支持的匹配方式：{mode}")
    if mode == "sequential" and (
        not isinstance(sequential_overlap, int) or not 1 <= sequential_overlap <= 50
    ):
        raise ValueError("顺序匹配重叠范围需为 1–50")

    if mode == "exhaustive" and _can_use_dense_mps_matching(image_count):
        mps_result = _match_dense_mps_vlad(Path(database))
        if mps_result is not None:
            return mps_result

    import pycolmap

    threads = match_map_threads()
    matching_options = {"num_threads": threads, "guided_matching": True}
    verification_options = {"ransac": {"random_seed": 42}}
    if mode == "exhaustive":
        pycolmap.match_exhaustive(
            database_path=database,
            device=pycolmap.Device.cpu,
            matching_options=matching_options,
            verification_options=verification_options,
        )
        return {"mode": mode, "ransac_seed": 42}
    if mode == "sequential":
        pairing_options = pycolmap.SequentialPairingOptions(
            overlap=sequential_overlap,
            quadratic_overlap=True,
            loop_detection=False,
            num_threads=threads,
        )
        pycolmap.match_sequential(
            database_path=database,
            device=pycolmap.Device.cpu,
            matching_options=matching_options,
            pairing_options=pairing_options,
            verification_options=verification_options,
        )
        return {
            "mode": mode,
            "overlap": sequential_overlap,
            "quadratic_overlap": True,
            "loop_detection": False,
            "ransac_seed": 42,
        }


def normalize_scene(points, views):
    center = np.median(points, axis=0)
    radius = float(np.percentile(np.linalg.norm(points - center, axis=1), 90))
    radius = max(radius, 1e-4)
    for view in views:
        matrix = np.array(view["view"], dtype=np.float32)
        matrix[:3, 3] = (matrix[:3, :3] @ center + matrix[:3, 3]) / radius
        view["view"] = matrix.tolist()
    return (points - center) / radius, {
        "center": center.tolist(),
        "scale": radius,
        "units": "relative",
    }


def sparse_view_coverage(reconstruction, valid_point_ids):
    """Summarize sparse-track support for each registered photo.

    A registered image can still be weakly connected to the sparse model.  The
    result is deliberately a capture diagnostic, not a reconstruction-quality
    score: a photo with a low count may be valid for a small or textureless
    part of the scene, while a high count cannot prove every surface is seen.
    """
    support = []
    valid_point_ids = set(valid_point_ids)
    for image in reconstruction.images.values():
        observations = sum(
            point.has_point3D() and point.point3D_id in valid_point_ids
            for point in image.points2D
        )
        support.append({"image_name": image.name, "observations": observations})
    support.sort(key=lambda item: item["image_name"])
    if not support:
        return None
    median = float(np.median([item["observations"] for item in support]))
    floor = min(
        MAX_SPARSE_VIEW_SUPPORT_FLOOR,
        max(MIN_SPARSE_VIEW_SUPPORT, round(median * SPARSE_VIEW_SUPPORT_FRACTION)),
    )
    weak = [item for item in support if item["observations"] < floor]
    return {
        "method": "valid_sparse_track_observations",
        "valid_sparse_points": len(valid_point_ids),
        "registered_views": len(support),
        "median_observations": round(median, 1),
        "support_floor": floor,
        "weak_views": weak,
    }


def view_reprojection_coverage(reconstruction, valid_point_ids):
    """Find views whose valid sparse observations have relatively high residuals.

    The residual is recomputed from each stored 2D observation and its final
    COLMAP 3D point. It is a within-capture review hint, not a pose-confidence
    score: repeated texture, rolling shutter, an imperfect camera model and a
    small number of observations can all raise it without making a photo bad.
    """
    valid_point_ids = set(valid_point_ids)
    rows = []
    for image in reconstruction.images.values():
        errors = []
        for observation in image.points2D:
            if (
                not observation.has_point3D()
                or observation.point3D_id not in valid_point_ids
            ):
                continue
            if observation.point3D_id not in reconstruction.points3D:
                continue
            point = reconstruction.points3D[observation.point3D_id]
            try:
                projected = image.project_point(point.xyz)
            except (RuntimeError, TypeError, ValueError):
                continue
            if projected is None:
                continue
            error = float(
                np.linalg.norm(
                    np.asarray(observation.xy, dtype=np.float64)
                    - np.asarray(projected, dtype=np.float64)
                )
            )
            if np.isfinite(error):
                errors.append(error)
        if len(errors) >= MIN_REPROJECTION_OBSERVATIONS:
            rows.append(
                {
                    "image_name": image.name,
                    "observations": len(errors),
                    "mean_reprojection_error_px": float(np.mean(errors)),
                }
            )
    rows.sort(key=lambda item: item["image_name"])
    if len(rows) < 3:
        return None
    median = float(np.median([item["mean_reprojection_error_px"] for item in rows]))
    if not np.isfinite(median) or median <= np.finfo(np.float64).eps:
        return None
    threshold = median * REPROJECTION_OUTLIER_RATIO
    high = [
        {
            "image_name": item["image_name"],
            "observations": item["observations"],
            "mean_reprojection_error_px": round(
                item["mean_reprojection_error_px"], 4
            ),
        }
        for item in rows
        if item["mean_reprojection_error_px"] > threshold
    ]
    return {
        "method": "per_view_sparse_reprojection_residual",
        "units": "pixels",
        "registered_views": len(reconstruction.images),
        "measured_views": len(rows),
        "minimum_observations": MIN_REPROJECTION_OBSERVATIONS,
        "median_reprojection_error_px": round(median, 4),
        "outlier_ratio": REPROJECTION_OUTLIER_RATIO,
        "outlier_threshold_px": round(threshold, 4),
        "high_error_views": high,
    }


def camera_spacing_coverage(views):
    """Summarize unusually isolated registered camera positions.

    Poses are already normalized with the sparse scene, so the values are only
    comparable inside one reconstruction.  This intentionally says nothing
    about the input order: galleries and imported photo sets may be unordered.
    """
    positions = []
    for view in views:
        matrix = np.asarray(view["view"], dtype=np.float64)
        position = -matrix[:3, :3].T @ matrix[:3, 3]
        positions.append((view["image_name"], position))
    positions.sort(key=lambda item: item[0])
    if len(positions) < 3:
        return None
    names = [name for name, _ in positions]
    centers = np.array([position for _, position in positions], dtype=np.float64)
    distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    median = float(np.median(nearest))
    if median <= np.finfo(np.float64).eps:
        return {
            "method": "nearest_registered_camera_spacing",
            "units": "scene_normalized",
            "registered_views": len(positions),
            "median_nearest_distance": 0.0,
            "spacing_floor": None,
            "isolated_views": [],
            "reason": "coincident_camera_centers",
        }
    floor = median * CAMERA_SPACING_OUTLIER_RATIO
    isolated = [
        {"image_name": name, "nearest_distance": round(float(distance), 6)}
        for name, distance in zip(names, nearest)
        if distance > floor
    ]
    return {
        "method": "nearest_registered_camera_spacing",
        "units": "scene_normalized",
        "registered_views": len(positions),
        "median_nearest_distance": round(median, 6),
        "spacing_floor": round(floor, 6),
        "isolated_views": isolated,
    }


def camera_direction_coverage(views):
    """Summarize the spread of registered optical-axis directions.

    The third camera axis points forward in COLMAP's right-down-forward
    convention.  This is a relative capture hint only: varied headings do not
    prove that every surface is visible, while near-parallel headings can still
    be valid for a planar target.  A narrow spread simply suggests adding side
    or reverse views before expecting a room-scale model to be complete.
    """
    directions = []
    for view in views:
        matrix = np.asarray(view["view"], dtype=np.float64)
        forward = matrix[:3, :3].T @ np.array([0.0, 0.0, 1.0])
        length = float(np.linalg.norm(forward))
        if not np.isfinite(forward).all() or length <= np.finfo(np.float64).eps:
            continue
        directions.append(forward / length)
    if len(directions) < 3:
        return None
    axes = np.array(directions, dtype=np.float64)
    cosine = np.clip(axes @ axes.T, -1.0, 1.0)
    angles = np.degrees(np.arccos(cosine))
    pairwise = angles[np.triu_indices(len(axes), 1)]
    median = float(np.median(pairwise))
    p90 = float(np.percentile(pairwise, 90))
    return {
        "method": "forward_direction_pairwise_angles",
        "units": "degrees",
        "registered_views": len(directions),
        "median_pairwise_angle_degrees": round(median, 1),
        "p90_pairwise_angle_degrees": round(p90, 1),
        "max_pairwise_angle_degrees": round(float(np.max(pairwise)), 1),
        "narrow_coverage": p90 < CAMERA_DIRECTION_NARROW_P90_DEGREES,
        "narrow_p90_threshold_degrees": CAMERA_DIRECTION_NARROW_P90_DEGREES,
    }


def image_detail_coverage(views):
    """Find registered photos with unusually little visible image detail.

    This is a relative, within-capture measurement.  Squared central
    difference energy falls for defocus and motion blur, but it also falls on
    a blank wall, a dark frame, or a uniformly lit surface.  It therefore
    supplies a review hint rather than a blur label or an automatic filter.
    """
    from PIL import Image

    scores = []
    for view in views:
        try:
            with Image.open(view["image"]) as image:
                width, height = image.size
                scale = min(1.0, IMAGE_DETAIL_MAX_LONG_EDGE / max(width, height))
                resized = image.convert("L").resize(
                    (max(3, round(width * scale)), max(3, round(height * scale))),
                    Image.Resampling.BILINEAR,
                )
                gray = np.asarray(resized, dtype=np.float32) / 255.0
        except (OSError, KeyError):
            continue
        dx = gray[1:-1, 2:] - gray[1:-1, :-2]
        dy = gray[2:, 1:-1] - gray[:-2, 1:-1]
        score = float(np.mean(dx * dx + dy * dy))
        if np.isfinite(score):
            scores.append({"image_name": view["image_name"], "detail_score": score})
    if len(scores) < 4:
        return None
    scores.sort(key=lambda item: item["image_name"])
    median = float(np.median([item["detail_score"] for item in scores]))
    if median <= np.finfo(np.float64).eps:
        return {
            "method": "downsampled_central_gradient_energy",
            "registered_views": len(scores),
            "reason": "no_measurable_image_detail",
            "low_detail_views": [],
        }
    floor = median * IMAGE_DETAIL_OUTLIER_RATIO
    low = [
        {
            "image_name": item["image_name"],
            "detail_score": round(item["detail_score"], 6),
        }
        for item in scores
        if item["detail_score"] < floor
    ]
    return {
        "method": "downsampled_central_gradient_energy",
        "units": "relative_normalized_intensity_squared",
        "registered_views": len(scores),
        "max_long_edge": IMAGE_DETAIL_MAX_LONG_EDGE,
        "median_detail_score": round(median, 6),
        "detail_floor": round(floor, 6),
        "low_detail_views": low,
    }


def capture_review_priority(sparse_coverage, image_detail):
    """Return views supported by two independent, relative review hints.

    Sparse-track support and image-detail energy each have benign explanations
    on their own. Their intersection prioritises a manual source-photo check,
    but must never filter a photo, alter poses, or imply that it is defective.
    """
    if not sparse_coverage or not image_detail:
        return None
    weak = {
        item["image_name"]: item["observations"]
        for item in sparse_coverage.get("weak_views", [])
    }
    low = {
        item["image_name"]: item["detail_score"]
        for item in image_detail.get("low_detail_views", [])
    }
    priority = [
        {
            "image_name": name,
            "observations": weak[name],
            "detail_score": low[name],
        }
        for name in sorted(weak.keys() & low.keys())
    ]
    return {
        "method": "intersection_of_weak_sparse_support_and_low_image_detail",
        "weak_sparse_views": len(weak),
        "low_detail_views": len(low),
        "priority_views": priority,
    }


def resolve_camera_mode(camera_mode, manifest, provenance=None):
    """Promote ``auto`` to shared RADIAL only when metadata proves a fixed single camera."""
    if camera_mode != "auto":
        return camera_mode, "manual_camera_mode"
    frames = manifest.get("frames") or []
    if len(frames) < 3:
        return "auto", "too_few_frames"
    if len({(frame.get("width"), frame.get("height")) for frame in frames}) != 1:
        return "auto", "mixed_image_dimensions"
    metas = []
    for frame in frames:
        raw_meta = frame.get("metadata")
        if isinstance(raw_meta, str):
            try:
                raw_meta = json.loads(raw_meta)
            except ValueError:
                raw_meta = {}
        metas.append(raw_meta if isinstance(raw_meta, dict) else {})
    norms = [meta.get("normalization") for meta in metas]
    if any(isinstance(norm, dict) for norm in norms):
        if not all(isinstance(norm, dict) for norm in norms):
            return "auto", "incomplete_normalization_metadata"
        if len({(norm.get("source_width"), norm.get("source_height")) for norm in norms}) != 1:
            return "auto", "mixed_source_dimensions"
    cameras = [meta.get("camera") if isinstance(meta.get("camera"), dict) else None for meta in metas]
    known_focals = {cam["focal_length_35mm"] for cam in cameras if cam and cam.get("focal_length_35mm")}
    if len(known_focals) > 1:
        return "auto", "mixed_35mm_focal_lengths"
    sources = [meta.get("source") for meta in metas]
    if all(source == "video" for source in sources):
        batches = {meta.get("upload_batch") for meta in metas}
        names = {meta.get("original_name") for meta in metas if meta.get("original_name")}
        if len(batches) == 1 and next(iter(batches)) and len(names) <= 1:
            return "shared", "single_video_stream"
        return "auto", "multiple_video_batches"
    if all(source == "camera" for source in sources):
        return "shared", "single_camera_capture"
    if isinstance(provenance, dict) and provenance.get("single_camera") is True:
        dataset_name = provenance.get("name")
        if dataset_name and all(source == dataset_name for source in sources):
            return "shared", "single_camera_dataset"
    if all(source == "import" for source in sources) and all(cameras):
        identities = {json.dumps(cam, sort_keys=True) for cam in cameras}
        if len(identities) == 1:
            return "shared", "matching_camera_exif"
        return "auto", "mixed_camera_exif"
    return "auto", "unknown_or_mixed_photo_sources"


def shared_retry_reason(camera_mode, image_sizes, attempt, focal_lengths=()):
    """Return why an automatic shared-intrinsics retry is or is not safe."""
    if camera_mode != "auto":
        return "manual_camera_mode"
    if len(set(image_sizes)) != 1:
        return "mixed_image_dimensions"
    coverage = attempt["registered_images"] / max(attempt["input_images"], 1)
    if coverage >= AUTO_SHARED_RETRY_COVERAGE:
        return "auto_coverage_sufficient"
    known_focals = {focal for focal in focal_lengths if focal is not None}
    if len(known_focals) > 1:
        return "mixed_35mm_focal_lengths"
    return None


def prefer_shared_attempt(primary, candidate):
    """Keep the automatic camera model unless shared intrinsics clearly help."""
    primary_error = primary.get("reprojection_error")
    candidate_error = candidate.get("reprojection_error")
    return (
        candidate["registered_images"] > primary["registered_images"]
        and candidate["sparse_points"] > primary["sparse_points"]
        and primary_error is not None
        and candidate_error is not None
        and candidate_error
        <= primary_error * MAX_SHARED_RETRY_REPROJECTION_RATIO
    )


def _image_metadata(image_paths):
    from PIL import Image

    from .image_metadata import focal_length_35mm

    sizes, focal_lengths = [], []
    for path in image_paths:
        with Image.open(path) as image:
            sizes.append(image.size)
            focal_lengths.append(focal_length_35mm(image))
    return sizes, focal_lengths


def _reuse_retry_features(source, target, expected_images):
    """Transfer SIFT for the same frozen files within a single camera retry."""
    try:
        with closing(sqlite3.connect(target.resolve().as_uri(), uri=True)) as db, db:
            db.execute("ATTACH DATABASE ? AS prior", (source.resolve().as_uri() + "?mode=ro",))
            for table in ("keypoints", "descriptors"):
                copied = db.execute(f"""
                    INSERT INTO main.{table}(image_id, rows, cols, data)
                    SELECT dst.image_id, f.rows, f.cols, f.data
                    FROM main.images AS dst
                    JOIN prior.images AS src ON src.name = dst.name
                    JOIN prior.{table} AS f ON f.image_id = src.image_id
                """).rowcount
                if copied != expected_images:
                    db.rollback()
                    return False
            # COLMAP pair IDs encode the image IDs and the order of the two feature columns.
            # Keep remapped features, but let the matcher rebuild pairs when IDs differ.
            image_ids = db.execute("SELECT image_id, name FROM main.images ORDER BY image_id").fetchall()
            prior_ids = db.execute("SELECT image_id, name FROM prior.images ORDER BY image_id").fetchall()
            if image_ids == prior_ids:
                db.execute("""
                    INSERT INTO main.matches(pair_id, rows, cols, data)
                    SELECT pair_id, rows, cols, data FROM prior.matches
                """)
    except sqlite3.Error:
        # An incomplete transfer rolls back both tables. COLMAP can extract anew.
        return False
    return True


def _map_scene(
    images,
    work,
    progress,
    image_names,
    *,
    camera_mode,
    matching_mode,
    sequential_overlap,
    feature_source=None,
):
    """Build one sparse COLMAP model without committing it as the chosen model."""
    import pycolmap

    started = time.monotonic()
    work.mkdir(parents=True, exist_ok=True)
    db = work / "database.db"
    mode = (
        pycolmap.CameraMode.SINGLE
        if camera_mode == "shared"
        else pycolmap.CameraMode.AUTO
    )
    camera_model = camera_model_for_mode(camera_mode, image_count=len(image_names))
    with pycolmap.Database.open(db):
        pass
    pycolmap.import_images(
        database_path=db,
        image_path=images,
        camera_mode=mode,
        image_names=image_names,
        options={"camera_model": camera_model},
    )
    reused = feature_source is not None and _reuse_retry_features(
        feature_source, db, len(image_names)
    )
    if not reused:
        progress("sfm", 0.08, "提取照片特征")
        _extract_features_isolated(db, images, camera_mode, image_names)
    progress("sfm", 0.17, "匹配视角与几何验证")
    matching = match_images(
        db,
        mode=matching_mode,
        sequential_overlap=sequential_overlap,
        image_count=len(image_names),
    )
    sparse = work / "sparse"
    sparse.mkdir(exist_ok=True)
    progress("sfm", 0.26, "恢复相机位姿与稀疏三维结构")
    maps = pycolmap.incremental_mapping(
        database_path=db,
        image_path=images,
        output_path=sparse,
        options={
            "num_threads": match_map_threads(),
            "min_model_size": 3,
            "ba_min_num_residuals_for_cpu_multi_threading": 10000,
            # Stop intermediate global BA rounds at 5e-5; estimate_scene polishes the winner.
            "ba_global_function_tolerance": 5e-5,
        },
    )
    if not maps:
        return {
            "camera_mode": camera_mode,
            "camera_model": camera_model,
            "matching": matching,
            "model": None,
            "summary": {
                "input_images": len(image_names),
                "registered_images": 0,
                "features_reused": reused,
                "sparse_points": 0,
                "reprojection_error": None,
                "unregistered_images": image_names,
                "seconds": round(time.monotonic() - started, 4),
            },
        }
    best = max(maps.values(), key=lambda model: model.num_reg_images())
    registered = {image.name for image in best.images.values()}
    summary = {
        "input_images": len(image_names),
        "registered_images": best.num_reg_images(),
        "features_reused": reused,
        "sparse_points": best.num_points3D(),
        "reprojection_error": best.compute_mean_reprojection_error(),
        "unregistered_images": sorted(set(image_names) - registered),
        "seconds": round(time.monotonic() - started, 4),
    }
    return {
        "camera_mode": camera_mode,
        "camera_model": camera_model,
        "matching": matching,
        "model": best,
        "summary": summary,
    }


def estimate_scene(
    images: Path,
    work: Path,
    progress,
    camera_mode="auto",
    matching_mode="exhaustive",
    sequential_overlap=10,
    auto_single_camera_reason: str | None = None,
):
    import pycolmap

    if camera_mode not in {"auto", "shared"}:
        raise ValueError(f"不支持的相机模式：{camera_mode}")
    image_paths = sorted(images.glob("*.jpg"))
    # Assign image IDs before parallel feature extraction can reorder writes.
    image_names = [path.name for path in image_paths]
    if len(image_names) < 3:
        raise RuntimeError("至少需要 3 张 JPEG 照片才能恢复三维场景。")

    if camera_mode == "auto" and auto_single_camera_reason:
        primary = _map_scene(
            images,
            work,
            progress,
            image_names,
            camera_mode="shared",
            matching_mode=matching_mode,
            sequential_overlap=sequential_overlap,
        )
        image_sizes, focal_lengths = _image_metadata(image_paths)
        total_images = len(image_names)
        coverage = (
            primary["summary"]["registered_images"] / max(total_images, 1)
            if primary["model"] is not None
            else 0.0
        )
        retry = {
            "attempted": False,
            "selected": False,
            "reason": auto_single_camera_reason,
            "focal_length_35mm": sorted({focal for focal in focal_lengths if focal}),
            "auto": None,
            "shared": primary["summary"],
        }
        selected = primary
        if primary["model"] is None or coverage < AUTO_SHARED_RETRY_COVERAGE:
            fallback_root = work / "auto-fallback"
            progress("sfm", 0.28, "共享内参定位不足，回退自动相机内参")

            def fallback_progress(stage, fraction, message):
                progress(stage, 0.28 + fraction * 0.08, f"自动内参回退：{message}")

            try:
                fallback = _map_scene(
                    images,
                    fallback_root,
                    fallback_progress,
                    image_names,
                    camera_mode="auto",
                    feature_source=work / "database.db"
                    if (work / "database.db").is_file()
                    else None,
                    matching_mode=matching_mode,
                    sequential_overlap=sequential_overlap,
                )
                retry.update(attempted=True, auto=fallback["summary"])
                if fallback["model"] is not None and (
                    primary["model"] is None
                    or fallback["summary"]["registered_images"]
                    > primary["summary"]["registered_images"]
                ):
                    selected = fallback
                    retry.update(selected=True, reason="auto_fallback_selected")
            except RuntimeError as error:
                retry.update(attempted=True, auto={"error": str(error)[:240]})
        if selected["model"] is None:
            raise RuntimeError(
                "照片之间没有建立可靠的三维关联。请增加重叠视角、平移拍摄，并避免反光和纯色表面。"
            )
    else:
        primary = _map_scene(
            images,
            work,
            progress,
            image_names,
            camera_mode=camera_mode,
            matching_mode=matching_mode,
            sequential_overlap=sequential_overlap,
        )
        if primary["model"] is None:
            raise RuntimeError(
                "照片之间没有建立可靠的三维关联。请增加重叠视角、平移拍摄，并避免反光和纯色表面。"
            )
        selected = primary
        image_sizes, focal_lengths = _image_metadata(image_paths)
        retry = {
            "attempted": False,
            "selected": False,
            "reason": shared_retry_reason(
                camera_mode, image_sizes, primary["summary"], focal_lengths
            ),
            "focal_length_35mm": sorted({focal for focal in focal_lengths if focal}),
            "auto": primary["summary"],
        }
        if retry["reason"] is None:
            retry_root = work / "shared-retry"
            progress("sfm", 0.28, "自动定位不足，尝试同镜头内参")

            def retry_progress(stage, fraction, message):
                progress(stage, 0.28 + fraction * 0.08, f"同镜头重试：{message}")

            try:
                candidate = _map_scene(
                    images,
                    retry_root,
                    retry_progress,
                    image_names,
                    camera_mode="shared",
                    feature_source=work / "database.db",
                    matching_mode=matching_mode,
                    sequential_overlap=sequential_overlap,
                )
                retry.update(attempted=True, shared=candidate["summary"])
                if candidate["model"] is not None and prefer_shared_attempt(
                    primary["summary"], candidate["summary"]
                ):
                    selected = candidate
                    retry.update(selected=True, reason="shared_model_selected")
                else:
                    retry["reason"] = "shared_candidate_not_better"
            except RuntimeError as error:
                retry.update(
                    attempted=True,
                    reason="shared_retry_failed",
                    shared={"error": str(error)[:240]},
                )
    best = selected["model"]
    summary = selected["summary"]
    total = summary["input_images"]
    if best.num_reg_images() < 3 or best.num_reg_images() / total < 0.5:
        raise RuntimeError(
            f"仅 {best.num_reg_images()}/{total} 张照片成功定位；请补拍相邻视角。"
        )
    _polish_global_bundle(best)
    polished_error = best.compute_mean_reprojection_error()
    chosen = work / "chosen"
    chosen.mkdir(exist_ok=True)
    best.write(chosen)
    for extra_root in (work / "shared-retry", work / "auto-fallback"):
        if extra_root.exists():
            shutil.rmtree(extra_root)
    undistorted = work / "undistorted"
    progress("sfm", 0.36, "去畸变并准备训练照片")
    pycolmap.undistort_images(
        output_path=undistorted,
        input_path=chosen,
        image_path=images,
        undistort_options={"max_image_size": 1600},
    )
    result = pycolmap.Reconstruction(undistorted / "sparse")
    # Keep COLMAP's point order for the downstream initializer.  The coverage
    # diagnostic needs a membership set, but the training seed must not depend
    # on hash iteration order.
    valid_points = [
        (point_id, point)
        for point_id, point in result.points3D.items()
        if point.track.length() >= 2 and point.error < 4
    ]
    valid_point_ids = {point_id for point_id, _ in valid_points}
    points = [point for _, point in valid_points]
    if len(points) < 12:
        raise RuntimeError("有效三维点不足，请围绕目标缓慢移动并增加纹理与光照。")
    coverage = sparse_view_coverage(result, valid_point_ids)
    reprojection = view_reprojection_coverage(result, valid_point_ids)
    xyz = np.array([p.xyz for p in points], dtype=np.float32)
    rgb = np.array([p.color for p in points], dtype=np.float32) / 255
    views = []
    original_cameras = {
        image.name: best.cameras[image.camera_id]
        for image in best.images.values()
    }
    for image in sorted(result.images.values(), key=lambda image: image.name):
        transform = image.cam_from_world()
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3] = transform.matrix()
        cam = result.cameras[image.camera_id]
        original = original_cameras[image.name]
        views.append(
            {
                "image": str(undistorted / "images" / image.name),
                "view": matrix.tolist(),
                "K": cam.calibration_matrix().tolist(),
                "width": cam.width,
                "height": cam.height,
                "image_name": image.name,
                "original_camera": {
                    "model": original.model.name,
                    "width": original.width,
                    "height": original.height,
                    "params": original.params.tolist(),
                },
            }
        )
    xyz, transform = normalize_scene(xyz, views)
    spacing = camera_spacing_coverage(views)
    directions = camera_direction_coverage(views)
    image_detail = image_detail_coverage(views)
    priority = capture_review_priority(coverage, image_detail)
    return {
        "points": xyz,
        "colors": rgb,
        "views": views,
        "normalization": transform,
        "registered_images": len(views),
        "input_images": total,
        "pose_source": "COLMAP",
        "camera_mode": camera_mode,
        "camera_mode_effective": selected["camera_mode"],
        "camera_model": selected["camera_model"],
        "camera_mode_retry": retry,
        "matching_seed": selected["matching"]["ransac_seed"],
        "matching": selected["matching"],
        "sparse_points": summary["sparse_points"],
        "reprojection_error": polished_error,
        "unregistered_images": summary["unregistered_images"],
        "sparse_view_coverage": coverage,
        "view_reprojection_coverage": reprojection,
        "camera_spacing_coverage": spacing,
        "camera_direction_coverage": directions,
        "image_detail_coverage": image_detail,
        "capture_review_priority": priority,
    }


def look_at(position):
    position = np.asarray(position, dtype=np.float32)
    forward = -position / np.linalg.norm(position)
    right = np.cross(forward, np.array([0.0, -1.0, 0.0], dtype=np.float32))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = np.stack([right, down, forward])
    matrix[:3, 3] = -matrix[:3, :3] @ position
    return matrix


def create_fixture(path: Path):
    """Generate original calibrated Gaussian observations; never masquerades as photo SfM."""
    import torch
    from PIL import Image

    from .gaussian import logit, render_reference

    torch.set_num_threads(4)
    path.mkdir(parents=True, exist_ok=True)
    points, colors = [], []
    for ring in range(24):
        a = ring * 2 * np.pi / 24
        for tube in range(8):
            b = tube * 2 * np.pi / 8
            points.append(
                [
                    (0.65 + 0.22 * np.cos(b)) * np.cos(a),
                    0.22 * np.sin(b),
                    (0.65 + 0.22 * np.cos(b)) * np.sin(a),
                ]
            )
            colors.append(
                [
                    0.15 + 0.3 * (1 + np.sin(a)) / 2,
                    0.55 + 0.4 * (1 + np.cos(b)) / 2,
                    0.6 + 0.35 * (1 + np.cos(a)) / 2,
                ]
            )
    xyz, rgb = np.array(points, np.float32), np.array(colors, np.float32)
    means = torch.from_numpy(xyz)
    scales = torch.full((len(xyz), 3), np.log(0.082))
    quats = torch.tensor([[1.0, 0, 0, 0]]).repeat(len(xyz), 1)
    opacity, color = logit(torch.full((len(xyz),), 0.85)), logit(rgb)
    K = np.array([[135, 0, 64], [0, 135, 64], [0, 0, 1]], np.float32)
    views = []
    for i in range(10):
        angle = i * 2 * np.pi / 10
        view = look_at([2.8 * np.sin(angle), -1.8, 2.8 * np.cos(angle)])
        with torch.no_grad():
            image = render_reference(
                means,
                scales,
                quats,
                opacity,
                color,
                torch.from_numpy(view),
                torch.from_numpy(K),
                128,
                128,
            )
        name = f"fixture-{i:03}.jpg"
        Image.fromarray((image.numpy() * 255).astype("uint8")).save(
            path / name, quality=95
        )
        views.append({"name": name, "view": view.tolist(), "K": K.tolist()})
    rng = np.random.default_rng(2)
    return {
        "points": (xyz + rng.normal(0, 0.012, xyz.shape)).tolist(),
        "colors": np.clip(rgb * 0.85, 0, 1).tolist(),
        "views": views,
        "pose_source": "calibrated synthetic fixture",
        "units": "relative",
    }


def fixture_scene(images, metadata):
    source = json.loads(metadata.read_text())
    views = [{**v, "image": str(images / v["name"])} for v in source["views"]]
    return {
        **source,
        "points": np.array(source["points"], np.float32),
        "colors": np.array(source["colors"], np.float32),
        "views": views,
        "registered_images": len(views),
        "input_images": len(views),
        "normalization": {"center": [0, 0, 0], "scale": 1, "units": "relative"},
    }


def _extract_cli():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--extract-db", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--camera-mode", choices=("auto", "shared"), required=True)
    parser.add_argument("--image-names", type=Path, required=True)
    parser.add_argument("--num-threads", type=int, required=True)
    args = parser.parse_args()
    _run_extract_features(
        args.extract_db,
        args.images,
        args.camera_mode,
        json.loads(args.image_names.read_text()),
        num_threads=args.num_threads,
    )


if __name__ == "__main__":
    _extract_cli()
