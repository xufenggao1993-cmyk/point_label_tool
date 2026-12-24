import tempfile
from pathlib import Path

import numpy as np

from core import CandidateStore, fit_line_ransac, fit_plane_ransac


def test_plane_fit():
    rng = np.random.default_rng(7)
    xyz = rng.normal(0.0, 0.002, size=(500, 3))
    xyz[:, 2] = 2.0 + rng.normal(0.0, 0.003, size=500)
    ids = np.arange(len(xyz))
    model, inliers = fit_plane_ransac(xyz, ids, tolerance=0.01)
    assert len(inliers) > 450
    assert abs(model[0][2] - 2.0) < 0.02


def test_plane_fit_uses_selected_model_and_global_inliers():
    selected_xyz = np.column_stack((
        np.linspace(-1.0, 1.0, 300),
        np.linspace(-1.0, 1.0, 300),
        np.full(300, 2.0),
    ))
    global_xyz = np.vstack((
        selected_xyz,
        np.array([[10.0, 10.0, 2.005], [11.0, 9.0, 1.995]]),
        np.array([[10.0, 10.0, 3.0], [11.0, 9.0, 0.0]]),
    ))
    ids = np.arange(len(selected_xyz))
    model, inliers = fit_plane_ransac(global_xyz, ids, tolerance=0.01)
    assert abs(model[0][2] - 2.0) < 0.02
    assert 300 in inliers
    assert 301 in inliers
    assert 302 not in inliers
    assert 303 not in inliers


def test_line_fit():
    rng = np.random.default_rng(8)
    t = np.linspace(-2.0, 2.0, 400)
    xyz = np.column_stack((t, 0.5 * t + 1.0, 2.0 + rng.normal(0.0, 0.003, 400)))
    ids = np.arange(len(xyz))
    model, inliers = fit_line_ransac(xyz, ids, tolerance=0.01)
    assert len(inliers) > 350


def test_candidate_iterative_keep_delete_and_restore():
    xyz = np.column_stack((
        np.arange(100, dtype=np.float64) * 0.01,
        np.zeros(100),
        np.ones(100),
    ))
    store = CandidateStore("test_iterative", xyz)
    candidate = store.fit(np.arange(100), "line", tolerance=0.01)
    original = set(candidate.original_inlier_point_ids)

    store.keep_only(candidate, np.arange(20, 40))
    assert candidate.inlier_point_ids == set(np.arange(20, 40))

    store.delete(candidate, np.arange(30, 35))
    assert candidate.inlier_point_ids == set(np.arange(20, 30)).union(np.arange(35, 40))

    store.restore_original(candidate)
    assert candidate.inlier_point_ids == original
    assert not candidate.deleted_point_ids


def test_candidate_edit_and_save():
    rng = np.random.default_rng(9)
    xyz = rng.normal(0.0, 0.002, size=(1000, 3))
    xyz[:, 2] = 2.0
    store = CandidateStore("test_scene", xyz)
    candidate = store.fit(np.arange(800), "plane", tolerance=0.01)
    store.delete(candidate, np.arange(100, 120))
    assert len(candidate.deleted_point_ids) == 20
    assert 100 not in candidate.inlier_point_ids
    store.supplement(candidate, np.arange(800, 900), tolerance=0.01)
    assert 100 not in candidate.inlier_point_ids
    assert len(candidate.inlier_point_ids) >= 900
    store.set_effective_bounds(candidate, {
        "x_min": -1.0,
        "x_max": 1.0,
        "y_min": -1.0,
        "y_max": 1.0,
        "z_min": 1.99,
        "z_max": 2.01,
    })
    store.set_label(candidate, "ceiling", 1, 7)
    store.confirm(candidate)

    with tempfile.TemporaryDirectory() as temp_dir:
        manifest = store.save(temp_dir)
        assert manifest["confirmed_count"] == 1
        files = list(Path(temp_dir).glob("*.npz"))
        assert len(files) == 1
        data = np.load(files[0], allow_pickle=False)
        assert np.all(data["label_id"] == 1)
        assert np.all(data["instance_id"] == 7)


if __name__ == "__main__":
    test_plane_fit()
    test_line_fit()
    test_candidate_edit_and_save()
    print("annotation MVP core tests passed")
