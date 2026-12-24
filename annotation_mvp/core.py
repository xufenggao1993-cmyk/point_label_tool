import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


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
    effective_bounds: dict = field(default_factory=dict)
    effective_point_ids: set = field(default_factory=set)
    original_inlier_point_ids: set = field(default_factory=set)
    kept_point_ids: set = field(default_factory=set)
    removed_point_ids: set = field(default_factory=set)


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

        if mode == "plane":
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
        if len(inliers) > 0:
            inlier_xyz = self.xyz[inliers]
            effective_bounds = {
                "x_min": float(inlier_xyz[:, 0].min()),
                "x_max": float(inlier_xyz[:, 0].max()),
                "y_min": float(inlier_xyz[:, 1].min()),
                "y_max": float(inlier_xyz[:, 1].max()),
                "z_min": float(inlier_xyz[:, 2].min()),
                "z_max": float(inlier_xyz[:, 2].max()),
            }
        else:
            effective_bounds = {}
        candidate = Candidate(
            candidate_id=candidate_id,
            mode=mode,
            source_point_ids=ids.tolist(),
            inlier_point_ids=inlier_set,
            effective_point_ids=set(inlier_set),
            effective_bounds=effective_bounds,
            original_inlier_point_ids=set(inlier_set),
            model=model_record,
        )
        self.candidates.append(candidate)
        return candidate

    def keep_only(self, candidate, ids):
        ids = set(int(i) for i in ids).intersection(candidate.inlier_point_ids)
        removed = candidate.inlier_point_ids.difference(ids)
        candidate.kept_point_ids.update(ids)
        candidate.removed_point_ids.update(removed)
        candidate.deleted_point_ids.update(removed)
        candidate.inlier_point_ids = set(ids)
        candidate.effective_point_ids = set(ids)

    def restore_original(self, candidate):
        candidate.inlier_point_ids = set(candidate.original_inlier_point_ids)
        candidate.effective_point_ids = set(candidate.original_inlier_point_ids)
        candidate.kept_point_ids.clear()
        candidate.removed_point_ids.clear()
        candidate.deleted_point_ids.clear()

    def delete(self, candidate, ids):
        ids = set(int(i) for i in ids).intersection(candidate.inlier_point_ids)
        candidate.deleted_point_ids.update(ids)
        candidate.removed_point_ids.update(ids)
        candidate.inlier_point_ids.difference_update(ids)
        candidate.effective_point_ids.difference_update(ids)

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

    def set_effective_bounds(self, candidate, bounds):
        if set(bounds) != {"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"}:
            raise ValueError("Effective bounds require x/y/z minimum and maximum values")
        if any(float(bounds[key]) != float(bounds[key]) for key in bounds):
            raise ValueError("Effective bounds contain invalid values")
        for axis in ("x", "y", "z"):
            if float(bounds[f"{axis}_min"]) > float(bounds[f"{axis}_max"]):
                raise ValueError(f"Invalid {axis} effective bound")

        ids = np.asarray(sorted(candidate.inlier_point_ids), dtype=np.int64)
        if len(ids) == 0:
            effective_ids = np.empty(0, dtype=np.int64)
        else:
            points = self.xyz[ids]
            keep = (
                (points[:, 0] >= bounds["x_min"]) & (points[:, 0] <= bounds["x_max"]) &
                (points[:, 1] >= bounds["y_min"]) & (points[:, 1] <= bounds["y_max"]) &
                (points[:, 2] >= bounds["z_min"]) & (points[:, 2] <= bounds["z_max"])
            )
            effective_ids = ids[keep]

        candidate.effective_bounds = {key: float(value) for key, value in bounds.items()}
        candidate.effective_point_ids = set(int(i) for i in effective_ids)
        candidate.inlier_point_ids = set(int(i) for i in effective_ids)

    def confirm(self, candidate):
        candidate.status = "confirmed"

    def save(self, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for candidate in self.candidates:
            if candidate.status != "confirmed":
                continue
            ids = np.asarray(sorted(candidate.inlier_point_ids), dtype=np.int64)
            np.savez_compressed(
                output_dir / f"{candidate.candidate_id}.npz",
                xyz=self.xyz[ids],
                point_id=ids,
                label_name=np.asarray([candidate.label_name], dtype="U128"),
                label_id=np.full(len(ids), candidate.label_id, dtype=np.int32),
                instance_id=np.full(len(ids), candidate.instance_id, dtype=np.int32),
                candidate_status=np.asarray([candidate.status], dtype="U16"),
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
                "effective_bounds": candidate.effective_bounds,
                "effective_point_ids": sorted(candidate.effective_point_ids),
                "original_inlier_point_ids": sorted(candidate.original_inlier_point_ids),
                "kept_point_ids": sorted(candidate.kept_point_ids),
                "removed_point_ids": sorted(candidate.removed_point_ids),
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
