import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def write_candidate_pcd(path, xyz, point_ids, label_id, instance_id):
    xyz = np.asarray(xyz, dtype=np.float64)
    point_ids = np.asarray(point_ids, dtype=np.int64)
    if xyz.shape != (len(point_ids), 3):
        raise ValueError("PCD XYZ and point ID lengths do not match")
    if not np.isfinite(xyz).all():
        raise ValueError("PCD contains NaN or infinite coordinates")

    path = Path(path)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z point_id label_id instance_id\n"
        "SIZE 4 4 4 4 4 4\n"
        "TYPE F F F I I I\n"
        "COUNT 1 1 1 1 1 1\n"
        f"WIDTH {len(point_ids)}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {len(point_ids)}\n"
        "DATA ascii\n"
    )
    rows = np.column_stack((
        xyz,
        point_ids,
        np.full(len(point_ids), int(label_id), dtype=np.int64),
        np.full(len(point_ids), int(instance_id), dtype=np.int64),
    ))
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(header)
        np.savetxt(stream, rows, fmt=("%.10f", "%.10f", "%.10f", "%d", "%d", "%d"))


def read_pcd(path):
    path = Path(path)
    header = {}
    with path.open("r", encoding="ascii") as stream:
        for line in stream:
            parts = line.strip().split()
            if not parts or parts[0].startswith("#"):
                continue
            header[parts[0].upper()] = parts[1:]
            if parts[0].upper() == "DATA":
                break
        if header.get("FIELDS") != ["x", "y", "z"]:
            raise ValueError("Only PCD files with FIELDS x y z are supported")
        if header.get("DATA") != ["ascii"]:
            raise ValueError("Only ASCII PCD files are supported")
        xyz = np.loadtxt(stream, dtype=np.float64, ndmin=2)

    point_count = int(header["POINTS"][0])
    if xyz.shape != (point_count, 3):
        raise ValueError(f"Expected {point_count} points, found {xyz.shape[0]}")
    if not np.isfinite(xyz).all():
        raise ValueError("PCD contains NaN or infinite coordinates")
    return xyz


def read_xyz(path):
    xyz = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if xyz.shape[1] != 3:
        raise ValueError("XYZ/text files must contain exactly 3 columns")
    if not np.isfinite(xyz).all():
        raise ValueError("Point file contains NaN or infinite coordinates")
    return xyz


def plane_residual(xyz, model):
    point, normal = model
    return np.abs((xyz - point) @ normal)


def get_active_point_ids(point_count, candidate, mode):
    all_ids = np.arange(point_count, dtype=np.int64)
    if candidate is None or mode == "完整显示":
        return all_ids

    candidate_ids = np.asarray(sorted(candidate.inlier_point_ids), dtype=np.int64)
    if mode == "仅显示筛选点":
        return candidate_ids
    if mode == "排除筛选点":
        return all_ids[~np.isin(all_ids, candidate_ids)]
    raise ValueError(f"Unknown candidate operation mode: {mode}")


def filter_candidate_render_ids(render_ids, candidate, mode):
    render_ids = np.asarray(render_ids, dtype=np.int64)
    if candidate is None or mode == "完整显示":
        return render_ids

    candidate_ids = np.asarray(sorted(candidate.inlier_point_ids), dtype=np.int64)
    if mode == "仅显示筛选点":
        return render_ids[np.isin(render_ids, candidate_ids)]
    if mode == "排除筛选点":
        return render_ids[~np.isin(render_ids, candidate_ids)]
    raise ValueError(f"Unknown candidate display mode: {mode}")


def line_residual(xyz, model):
    point, direction = model
    delta = xyz - point
    cross = np.cross(delta, direction)
    return np.linalg.norm(cross, axis=1)


def fit_plane_ransac(xyz, ids, tolerance=0.02, max_trials=200, seed=0):
    ids = np.asarray(sorted(set(int(i) for i in ids)), dtype=np.int64)
    selected_points = xyz[ids]
    if len(ids) < 3:
        raise ValueError("A plane fit needs at least 3 points")

    rng = np.random.default_rng(seed)
    best_model = None
    best_inliers = np.empty(0, dtype=np.int64)

    max_seed = min(len(ids), 20_000)
    seed_points = selected_points if len(ids) <= max_seed else selected_points[
        rng.choice(len(ids), size=max_seed, replace=False)
    ]

    for _ in range(max_trials):
        choice = rng.choice(len(seed_points), size=3, replace=False)
        selected = seed_points[choice]
        v1 = selected[1] - selected[0]
        v2 = selected[2] - selected[0]
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal = normal / norm
        point = selected[0]
        residual = plane_residual(seed_points, (point, normal))
        inlier = residual <= tolerance
        if np.count_nonzero(inlier) > len(best_inliers):
            best_model = (point, normal)
            best_inliers = inlier

    if best_model is None:
        raise ValueError("Unable to find three non-collinear seed points")

    point = seed_points[best_inliers].mean(axis=0)
    centered = seed_points[best_inliers] - point
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    normal /= np.linalg.norm(normal)

    residual = plane_residual(xyz, (point, normal))
    inliers = np.flatnonzero(residual <= tolerance)
    return (point, normal), inliers


def fit_line_ransac(xyz, ids, tolerance=0.02, max_trials=200, seed=0):
    ids = np.asarray(sorted(set(int(i) for i in ids)), dtype=np.int64)
    selected_points = xyz[ids]
    if len(ids) < 2:
        raise ValueError("A line fit needs at least 2 points")

    rng = np.random.default_rng(seed)
    best_model = None
    best_inliers = np.empty(0, dtype=np.int64)

    max_seed = min(len(ids), 20_000)
    seed_points = selected_points if len(ids) <= max_seed else selected_points[
        rng.choice(len(ids), size=max_seed, replace=False)
    ]

    for _ in range(max_trials):
        choice = rng.choice(len(seed_points), size=2, replace=False)
        point = seed_points[choice[0]]
        direction = seed_points[choice[1]] - point
        norm = np.linalg.norm(direction)
        if norm < 1e-9:
            continue
        direction /= norm
        residual = line_residual(seed_points, (point, direction))
        inlier = residual <= tolerance
        if np.count_nonzero(inlier) > len(best_inliers):
            best_model = (point, direction)
            best_inliers = inlier

    if best_model is None:
        raise ValueError("Unable to find two distinct seed points")

    seed_inliers = seed_points[best_inliers]
    point = seed_inliers.mean(axis=0)
    centered = seed_inliers - point
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    direction /= np.linalg.norm(direction)

    residual = line_residual(xyz, (point, direction))
    inliers = np.flatnonzero(residual <= tolerance)
    return (point, direction), inliers


@dataclass
class Candidate:
    candidate_id: str
    mode: str
    source_point_ids: list = field(default_factory=list)
    inlier_point_ids: set = field(default_factory=set)
    deleted_point_ids: set = field(default_factory=set)
    supplemented_point_ids: set = field(default_factory=set)
    model: dict = field(default_factory=dict)
    status: str = "draft"
    label_name: str = "unlabeled"
    label_id: int = -1
    instance_id: int = -1


class CandidateStore:
    def __init__(self, scene_id, xyz):
        self.scene_id = scene_id
        self.xyz = xyz
        self.candidates = []

    def fit(self, ids, mode, tolerance, candidate_id=None):
        ids = np.asarray(sorted(set(int(i) for i in ids)), dtype=np.int64)
        if len(ids) == 0:
            raise ValueError("Select at least one point")
        if candidate_id is None:
            candidate_id = f"{mode}_{len(self.candidates) + 1:03d}"

        if mode == "none":
            inliers = ids
            model_record = {
                "point": None,
                "normal": None,
                "direction": None,
                "tolerance": float(tolerance),
                "fit_applied": False,
            }
        elif mode == "plane":
            model, inliers = fit_plane_ransac(self.xyz, ids, tolerance=tolerance)
            point, normal = model
            if len(inliers) == 0:
                raise ValueError("No selected points fit within the tolerance")
            residual = plane_residual(self.xyz[inliers], model)
            model_record = {
                "point": point.tolist(),
                "normal": normal.tolist(),
                "mean_residual": float(residual.mean()),
                "max_residual": float(residual.max()),
                "tolerance": float(tolerance),
            }
        else:
            model, inliers = fit_line_ransac(self.xyz, ids, tolerance=tolerance)
            point, direction = model
            if len(inliers) == 0:
                raise ValueError("No selected points fit within the tolerance")
            residual = line_residual(self.xyz[inliers], model)
            model_record = {
                "point": point.tolist(),
                "direction": direction.tolist(),
                "mean_residual": float(residual.mean()),
                "max_residual": float(residual.max()),
                "tolerance": float(tolerance),
            }

        inlier_set = set(int(i) for i in inliers)
        candidate = Candidate(
            candidate_id=candidate_id,
            mode=mode,
            source_point_ids=ids.tolist(),
            inlier_point_ids=inlier_set,
            model=model_record,
        )
        self.candidates.append(candidate)
        return candidate

    def delete(self, candidate, ids):
        ids = set(int(i) for i in ids)
        candidate.deleted_point_ids.update(ids)
        candidate.inlier_point_ids.difference_update(ids)

    def supplement(self, candidate, ids, tolerance):
        ids = np.asarray(sorted(set(int(i) for i in ids)), dtype=np.int64)
        if len(ids) == 0:
            raise ValueError("Select at least one point")
        point = np.asarray(candidate.model["point"])
        if candidate.mode == "plane":
            normal = np.asarray(candidate.model["normal"])
            residual = plane_residual(self.xyz[ids], (point, normal))
        else:
            direction = np.asarray(candidate.model["direction"])
            residual = line_residual(self.xyz[ids], (point, direction))
        new_ids = set(int(i) for i in ids[residual <= tolerance])
        candidate.supplemented_point_ids.update(new_ids)
        candidate.inlier_point_ids.update(new_ids)

    def set_label(self, candidate, label_name, label_id, instance_id):
        candidate.label_name = str(label_name).strip() or "unlabeled"
        candidate.label_id = int(label_id)
        candidate.instance_id = int(instance_id)

    def confirm(self, candidate):
        candidate.status = "confirmed"

    def remove_candidate(self, candidate):
        if candidate not in self.candidates:
            raise ValueError("Candidate is not in this store")
        self.candidates.remove(candidate)

    def save_candidate(self, candidate, output_dir):
        if candidate not in self.candidates:
            raise ValueError("Candidate is not in this store")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        ids = np.asarray(sorted(candidate.inlier_point_ids), dtype=np.int64)
        write_candidate_pcd(
            output_dir / f"{candidate.candidate_id}.pcd",
            self.xyz[ids],
            ids,
            candidate.label_id,
            candidate.instance_id,
        )
        return len(ids)

    def save(self, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for candidate in self.candidates:
            if candidate.status != "confirmed":
                continue
            ids = np.asarray(sorted(candidate.inlier_point_ids), dtype=np.int64)
            write_candidate_pcd(
                output_dir / f"{candidate.candidate_id}.pcd",
                self.xyz[ids],
                ids,
                candidate.label_id,
                candidate.instance_id,
            )

        records = []
        for candidate in self.candidates:
            records.append({
                "candidate_id": candidate.candidate_id,
                "scene_id": self.scene_id,
                "mode": candidate.mode,
                "status": candidate.status,
                "source_point_ids": candidate.source_point_ids,
                "inlier_point_ids": sorted(candidate.inlier_point_ids),
                "deleted_point_ids": sorted(candidate.deleted_point_ids),
                "supplemented_point_ids": sorted(candidate.supplemented_point_ids),
                "model": candidate.model,
                "label_name": candidate.label_name,
                "label_id": candidate.label_id,
                "instance_id": candidate.instance_id,
            })
        manifest = {
            "scene_id": self.scene_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "point_count": int(len(self.xyz)),
            "candidate_count": len(self.candidates),
            "confirmed_count": sum(c.status == "confirmed" for c in self.candidates),
            "candidates": records,
        }
        (output_dir / "candidate_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return manifest
