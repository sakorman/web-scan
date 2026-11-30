"""Build alternate multi-view tracks across gaps in an ordered RGB capture."""

import cv2
import numpy as np


def descriptor_tracks(paths):
    detector = cv2.SIFT_create(nfeatures=3500)
    matcher = cv2.BFMatcher()
    xy, descriptors, offsets = [], [], []
    parents, seen = [], []
    for i, path in enumerate(paths):
        image = cv2.imread(
            str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION
        )
        keys, descriptor = detector.detectAndCompute(image, None)
        coords = np.float32([k.pt for k in keys]).reshape(-1, 2)
        xy.append(coords)
        descriptors.append(descriptor)
        offset = len(parents)
        offsets.append(offset)
        parents.extend(range(offset, offset + len(keys)))
        seen.extend({i} for _ in keys)

    def root(k):
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    # Process short baselines first. Wider pairs bridge brief motion blur or overlap gaps.
    for gap in (1, 2, 3, 4, 6, 8, 12, 16):
        for i in range(len(paths) - gap):
            j = i + gap
            if descriptors[i] is None or descriptors[j] is None or len(xy[j]) < 2:
                continue
            neighbors = matcher.knnMatch(descriptors[i], descriptors[j], k=2)
            matches = [m for m, n in neighbors if m.distance < 0.78 * n.distance]
            if len(matches) < 12:
                continue
            a = np.array([m.queryIdx for m in matches])
            b = np.array([m.trainIdx for m in matches])
            _, mask = cv2.findFundamentalMat(
                xy[i][a], xy[j][b], cv2.USAC_MAGSAC, 1.5, 0.999
            )
            if mask is None:
                continue
            for m in sorted(
                (m for m, ok in zip(matches, mask.ravel()) if ok),
                key=lambda m: m.distance,
            ):
                left = root(offsets[i] + m.queryIdx)
                right = root(offsets[j] + m.trainIdx)
                if left == right or not seen[left].isdisjoint(seen[right]):
                    continue
                if len(seen[left]) < len(seen[right]):
                    left, right = right, left
                parents[right] = left
                seen[left].update(seen[right])
                seen[right].clear()
    frames = []
    for offset, coords in zip(offsets, xy):
        frame = {}
        for k, point in enumerate(coords):
            label = root(offset + k)
            if len(seen[label]) >= 2:
                frame[label] = point
        frames.append(frame)
    return frames
