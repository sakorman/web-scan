"""Isolated Apple Metal (MPS) descriptor matcher for dense >=48-image SfM.

Runs in a separate Python subprocess so PyTorch and pycolmap never share a
process with duplicate OpenMP libraries.  Uses order-agnostic VLAD visual
similarity pairing followed by top-k Metal GPU SIFT matching; the parent
process then completes C++ RANSAC verification and zero-recompute epipolar
guided refinement.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

MIN_RAW_MATCHES = 15
DEFAULT_TOP_K = 36
DEFAULT_CLUSTERS = 32
DEFAULT_CANDIDATES = 4
DEFAULT_MIN_COS = 0.755
DEFAULT_MAX_RATIO = 0.80


def pair_id(a: int, b: int) -> int:
    return a * 2147483647 + b if a < b else b * 2147483647 + a


def vlad_pairs(
    descs: dict[int, np.ndarray],
    top_k: int = DEFAULT_TOP_K,
    n_clusters: int = DEFAULT_CLUSTERS,
    seed: int = 42,
) -> list[tuple[int, int]]:
    """Select undirected candidate pairs using order-agnostic RootSIFT VLAD."""
    img_ids = sorted(descs.keys())
    if len(img_ids) < 2:
        return []
    k_eff = min(top_k, len(img_ids) - 1)
    if k_eff >= len(img_ids) - 1:
        return [
            (img_ids[i], img_ids[j])
            for i in range(len(img_ids))
            for j in range(i + 1, len(img_ids))
        ]

    rng = np.random.default_rng(seed)
    normed: dict[int, np.ndarray] = {}
    samples: list[np.ndarray] = []
    for iid in img_ids:
        d = descs[iid].astype(np.float32)
        if len(d):
            d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-8
            samples.append(d[rng.choice(len(d), size=min(40, len(d)), replace=False)])
        normed[iid] = d

    if not samples:
        return []
    pool = np.vstack(samples)
    k_cl = min(n_clusters, len(pool))
    centers = pool[rng.choice(len(pool), size=k_cl, replace=False)].copy()
    for _ in range(8):
        assign = np.argmax(pool @ centers.T, axis=1)
        for cluster_idx in range(k_cl):
            mask = assign == cluster_idx
            if np.any(mask):
                centroid = pool[mask].mean(axis=0)
                centers[cluster_idx] = centroid / (np.linalg.norm(centroid) + 1e-8)

    vlads: list[np.ndarray] = []
    dim = pool.shape[1]
    for iid in img_ids:
        d = normed[iid]
        v = np.zeros((k_cl, dim), dtype=np.float32)
        if len(d):
            assign = np.argmax(d @ centers.T, axis=1)
            for cluster_idx in range(k_cl):
                mask = assign == cluster_idx
                if np.any(mask):
                    v[cluster_idx] = (d[mask] - centers[cluster_idx]).sum(axis=0)
        flat = v.ravel()
        flat = np.sign(flat) * np.sqrt(np.abs(flat))
        flat /= np.linalg.norm(flat) + 1e-8
        vlads.append(flat)

    emb = np.stack(vlads)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    pairs: set[tuple[int, int]] = set()
    for row_idx, iid in enumerate(img_ids):
        for col_idx in np.argpartition(sim[row_idx], -k_eff)[-k_eff:]:
            other = img_ids[int(col_idx)]
            pairs.add((iid, other) if iid < other else (other, iid))
    return sorted(pairs)


def _read_db_descriptors(db_path: Path) -> tuple[dict[int, str], dict[int, np.ndarray]]:
    con = sqlite3.connect(str(db_path))
    try:
        names = {
            row[0]: row[1]
            for row in con.execute("SELECT image_id, name FROM images ORDER BY image_id")
        }
        descs = {
            iid: np.frombuffer(blob, dtype=np.uint8).reshape(rows, cols).copy()
            for iid, rows, cols, blob in con.execute(
                "SELECT image_id, rows, cols, data FROM descriptors ORDER BY image_id"
            )
        }
    finally:
        con.close()
    return names, descs


def run_mps_matching(
    db_path: Path,
    pairs_out: Path,
    cache_out: Path,
    *,
    top_k: int = DEFAULT_TOP_K,
    k_cand: int = DEFAULT_CANDIDATES,
    min_cos: float = DEFAULT_MIN_COS,
    max_ratio: float = DEFAULT_MAX_RATIO,
) -> dict | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.backends.mps.is_available():
        return None

    started = time.perf_counter()
    names, descs = _read_db_descriptors(db_path)
    pairs = vlad_pairs(descs, top_k=top_k)
    if not pairs:
        return None

    device = torch.device("mps")
    descs_gpu: dict[int, torch.Tensor] = {}
    aranges: dict[int, torch.Tensor] = {}
    for iid, desc in descs.items():
        if len(desc):
            tensor = torch.from_numpy(desc.astype(np.float32)).to(device)
            descs_gpu[iid] = (tensor / (tensor.norm(dim=1, keepdim=True) + 1e-8)).half()
            aranges[iid] = torch.arange(len(desc), device=device)

    ratio_sq = max_ratio * max_ratio
    saved_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    matches: dict[tuple[int, int], np.ndarray] = {}

    batch = 128
    for start in range(0, len(pairs), batch):
        sub = pairs[start : start + batch]
        buf_gpu: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
        idx1_list: list[torch.Tensor] = []
        idx2_list: list[torch.Tensor] = []
        pair_col: list[torch.Tensor] = []

        for k, (a, b) in enumerate(sub):
            da = descs_gpu.get(a)
            db = descs_gpu.get(b)
            if da is None or db is None:
                buf_gpu.append(None)
                continue
            k_c = min(k_cand, da.shape[0], db.shape[0])
            if k_c < 2:
                buf_gpu.append(None)
                continue
            sim = da @ db.T
            r_vals, r_idx = [], []
            for _ in range(k_c):
                val, idx = sim.max(dim=1)
                r_vals.append(val)
                r_idx.append(idx)
                sim.scatter_(1, idx.unsqueeze(1), -2.0)
            rv = torch.stack(r_vals, dim=1)
            ri = torch.stack(r_idx, dim=1)
            sim.scatter_(1, ri, rv)

            c_vals, c_idx = [], []
            for _ in range(k_c):
                val, idx = sim.max(dim=0)
                c_vals.append(val)
                c_idx.append(idx)
                sim.scatter_(0, idx.unsqueeze(0), -2.0)
            cv = torch.stack(c_vals, dim=0)
            ci = torch.stack(c_idx, dim=0)

            ok1 = (rv[:, 0] >= min_cos) & (
                (1.0 - rv[:, 0]) <= ratio_sq * (1.0 - torch.clamp(rv[:, 1], min=-1.0))
            )
            ok2 = (cv[0] >= min_cos) & (
                (1.0 - cv[0]) <= ratio_sq * (1.0 - torch.clamp(cv[1], min=-1.0))
            )
            cand2 = ri[:, 0]
            mut = ok1 & ok2[cand2] & (ci[0, cand2] == aranges[a])
            sel1 = torch.nonzero(mut, as_tuple=False).squeeze(1)
            if sel1.numel():
                idx1_list.append(sel1)
                idx2_list.append(cand2[sel1])
                pair_col.append(torch.full((sel1.numel(),), k, dtype=torch.int32, device=device))
            buf_gpu.append(
                (
                    rv,
                    ri.to(torch.uint16),
                    cv.T.contiguous(),
                    ci.T.to(torch.uint16).contiguous(),
                )
            )

        keep: list[int] = []
        if idx1_list:
            packed = (
                torch.stack(
                    [
                        torch.cat(pair_col),
                        torch.cat(idx1_list).to(torch.int32),
                        torch.cat(idx2_list).to(torch.int32),
                    ],
                    dim=1,
                )
                .cpu()
                .numpy()
            )
            if len(packed):
                p_ids = packed[:, 0]
                cuts = np.flatnonzero(p_ids[1:] != p_ids[:-1]) + 1
                starts = np.concatenate(([0], cuts))
                ends = np.concatenate((cuts, [len(packed)]))
                for s_idx, e_idx in zip(starts, ends):
                    sub_idx = int(p_ids[s_idx])
                    pair_matches = packed[s_idx:e_idx, 1:].astype(np.uint32)
                    matches[sub[sub_idx]] = pair_matches
                    if len(pair_matches) >= MIN_RAW_MATCHES and buf_gpu[sub_idx] is not None:
                        keep.append(sub_idx)

        if keep:
            rv_cat = torch.cat([buf_gpu[idx][0] for idx in keep], dim=0).cpu().numpy()
            ri_cat = torch.cat([buf_gpu[idx][1] for idx in keep], dim=0).cpu().numpy()
            cv_cat = torch.cat([buf_gpu[idx][2] for idx in keep], dim=0).cpu().numpy()
            ci_cat = torch.cat([buf_gpu[idx][3] for idx in keep], dim=0).cpu().numpy()
            off_r = 0
            off_c = 0
            for idx in keep:
                a, b = sub[idx]
                nr = len(descs[a])
                nc = len(descs[b])
                saved_cache[(a, b)] = (
                    rv_cat[off_r : off_r + nr],
                    ri_cat[off_r : off_r + nr],
                    cv_cat[off_c : off_c + nc].T,
                    ci_cat[off_c : off_c + nc].T,
                )
                off_r += nr
                off_c += nc
    torch.mps.synchronize()

    valid_pairs = [(a, b) for (a, b), m in matches.items() if len(m) >= MIN_RAW_MATCHES]
    con = sqlite3.connect(str(db_path))
    try:
        with con:
            con.execute("DELETE FROM matches")
            con.execute("DELETE FROM two_view_geometries")
            con.executemany(
                "INSERT INTO matches(pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
                [
                    (
                        pair_id(a, b),
                        len(matches[(a, b)]),
                        2,
                        np.ascontiguousarray(matches[(a, b)], dtype=np.uint32).tobytes(),
                    )
                    for a, b in valid_pairs
                ],
            )
    finally:
        con.close()

    pairs_out.write_text("".join(f"{names[a]} {names[b]}\n" for a, b in valid_pairs))
    with cache_out.open("wb") as handle:
        pickle.dump(saved_cache, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return {
        "pairs": len(pairs),
        "valid_pairs": len(valid_pairs),
        "seconds": round(time.perf_counter() - started, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Metal MPS dense SIFT matcher")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--pairs-out", type=Path, required=True)
    parser.add_argument("--cache-out", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--k-cand", type=int, default=DEFAULT_CANDIDATES)
    args = parser.parse_args(argv)

    summary = run_mps_matching(
        args.db,
        args.pairs_out,
        args.cache_out,
        top_k=args.top_k,
        k_cand=args.k_cand,
    )
    if summary is None:
        return 2
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
