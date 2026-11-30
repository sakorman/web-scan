"""Small-window bundle adjustment with fixed intrinsics and two fixed cameras."""

import cv2
import numpy as np


def refine(frames, poses, points, current, seed, K):
    window = sorted(poses, key=lambda i: (abs(i - current), i))[:6]
    fixed = set(seed) & set(window)
    for i in sorted(window, key=lambda i: -abs(i - current)):
        if len(fixed) >= 2:
            break
        fixed.add(i)
    free = [i for i in window if i not in fixed]
    if not free:
        return

    # Keep currently plausible observations connected to a moving camera.
    point_ids = sorted(points.keys() & set().union(*(frames[i] for i in free)))
    labels = {k: j for j, k in enumerate(point_ids)}
    xyz = np.array([points[k] for k in point_ids])
    if not len(xyz):
        return
    measurements = []
    for i in window:
        ids = sorted(frames[i].keys() & labels.keys())
        if not ids:
            continue
        ix = np.array([labels[k] for k in ids])
        xy = np.array([frames[i][k] for k in ids])
        local = xyz[ix] @ poses[i][:, :3].T + poses[i][:, 3]
        uvw = local @ K.T
        valid = (local[:, 2] > 0) & (
            np.linalg.norm(uvw[:, :2] / np.maximum(uvw[:, 2:], 1e-10) - xy, axis=1) < 5
        )
        measurements.append((i, ix[valid], xy[valid]))
    counts = np.bincount(
        np.concatenate([ix for _, ix, _ in measurements]), minlength=len(xyz)
    )
    measurements = [
        (i, ix[counts[ix] >= 2], xy[counts[ix] >= 2]) for i, ix, xy in measurements
    ]
    blocks = {i: slice(j * 6, (j + 1) * 6) for j, i in enumerate(free)}
    size = len(free) * 6
    trial_poses = {i: poses[i].copy() for i in window}

    def residuals(cameras, locations):
        for i, ix, xy in measurements:
            rot, t = cameras[i][:, :3], cameras[i][:, 3]
            local = locations[ix] @ rot.T + t
            z = np.maximum(local[:, 2:3], 1e-9)
            error = local[:, :2] / z * (K[0, 0], K[1, 1]) + K[:2, 2] - xy
            yield i, ix, local, error

    def cost(cameras, locations):
        total = 0.0
        for _, _, local, error in residuals(cameras, locations):
            if np.any(local[:, 2] <= 0):
                return np.inf
            r = np.linalg.norm(error, axis=1)
            total += np.where(r <= 2.0, r * r / 2, 2.0 * r - 2.0).sum()
        return total

    damping = 0.001
    best = cost(trial_poses, xyz)
    for _ in range(5):
        h = np.zeros((size, size))
        b = np.zeros(size)
        cross = np.zeros((len(xyz), size, 3))
        hp = np.zeros((len(xyz), 3, 3))
        bp = np.zeros((len(xyz), 3))
        for i, ix, local, err in residuals(trial_poses, xyz):
            x, y, z = local.T
            proj = np.zeros((len(ix), 2, 3))
            proj[:, 0, 0] = K[0, 0] / z
            proj[:, 1, 1] = K[1, 1] / z
            proj[:, 0, 2] = -proj[:, 0, 0] * x / z
            proj[:, 1, 2] = -proj[:, 1, 1] * y / z
            weight = np.sqrt(
                np.minimum(1, 2 / np.maximum(np.linalg.norm(err, axis=1), 1e-9))
            )
            proj *= weight[:, None, None]
            err = err * weight[:, None]
            jp = proj @ trial_poses[i][:, :3]
            hp[ix] += jp.transpose(0, 2, 1) @ jp
            bp[ix] += np.einsum("nji,nj->ni", jp, err)
            if i in blocks:
                sl = blocks[i]
                jr = np.cross(local[:, None, :], proj)
                jc = np.concatenate((jr, proj), axis=2)
                jc_flat = jc.reshape(-1, 6)
                h[sl, sl] += jc_flat.T @ jc_flat
                b[sl] += jc_flat.T @ err.ravel()
                cross[ix, sl] = jc.transpose(0, 2, 1) @ jp
        h.flat[:: size + 1] += damping * np.maximum(h.diagonal(), 1e-6)
        for axis in range(3):
            hp[:, axis, axis] += damping * np.maximum(hp[:, axis, axis], 1e-6)
        inverse = np.linalg.inv(hp)
        reduced = cross @ inverse
        schur = h - np.einsum("nai,nbi->ab", reduced, cross)
        dc = np.linalg.solve(schur, -b + np.einsum("nai,ni->a", reduced, bp))
        dp = -np.einsum("nij,nj->ni", inverse, bp + np.einsum("nai,a->ni", cross, dc))
        update = dict(trial_poses)
        for i in free:
            w, dt = np.split(dc[blocks[i]], 2)
            rotated = cv2.Rodrigues(w)[0] @ trial_poses[i]
            rotated[:, 3] += dt
            update[i] = rotated
        score = cost(update, xyz + dp)
        if score < best:
            best, trial_poses, xyz = score, update, xyz + dp
            damping *= 0.3
        else:
            damping *= 10
    poses.update(trial_poses)
    points.update(zip(point_ids, xyz))
