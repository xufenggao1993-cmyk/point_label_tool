import tempfile
from pathlib import Path

import numpy as np

from core import (
    Candidate,
    CandidateStore,
    filter_candidate_render_ids,
    get_active_point_ids,
    fit_line_ransac,
    fit_plane_ransac,
)


def test_candidate_intersection_is_isolated_and_save_is_per_candidate():
    import tempfile

    xyz = np.arange(300, dtype=np.float64).reshape(100, 3)
    store = CandidateStore("intersection_scene", xyz)
    candidate_a = Candidate(
        candidate_id="candidate_a",
        mode="none",
        inlier_point_ids={1, 2, 3, 4},
    )
    candidate_b = Candidate(
        candidate_id="candidate_b",
        mode="none",
        inlier_point_ids={3, 4, 5, 6},
    )
    store.candidates.extend([candidate_a, candidate_b])

    store.delete(candidate_a, np.array([3, 4]))
    assert candidate_a.inlier_point_ids == {1, 2}
    assert candidate_b.inlier_point_ids == {3, 4, 5, 6}

    candidate_a.status = "confirmed"
    with tempfile.TemporaryDirectory() as temp_dir:
        count = store.save_candidate(candidate_a, temp_dir)
        assert count == 2
        pcd_path = __import__('pathlib').Path(temp_dir) / "candidate_a.pcd"
        assert pcd_path.exists()
        data = np.loadtxt(pcd_path, dtype=np.float64, skiprows=11, ndmin=2)
        assert np.array_equal(data[:, 3].astype(np.int64), np.array([1, 2]))

    store.remove_candidate(candidate_a)
    assert store.candidates == [candidate_b]
    assert candidate_b.inlier_point_ids == {3, 4, 5, 6}


def test_none_fit_mode_keeps_selected_points():
    rng = np.random.default_rng(12)
    xyz = rng.normal(0.0, 1.0, size=(100, 3))
    store = CandidateStore("none_scene", xyz)
    ids = np.arange(10, 30)
    candidate = store.fit(ids, "none", tolerance=0.02)
    assert candidate.mode == "none"
    assert candidate.inlier_point_ids == set(ids.tolist())
    assert candidate.model["fit_applied"] is False
    assert candidate.model["point"] is None


def test_candidate_operation_modes():
    candidate = Candidate(
        candidate_id="plane_001",
        mode="plane",
        inlier_point_ids={1, 3, 5},
    )
    assert np.array_equal(
        get_active_point_ids(8, candidate, "完整显示"),
        np.arange(8),
    )
    assert np.array_equal(
        get_active_point_ids(8, candidate, "仅显示筛选点"),
        np.array([1, 3, 5]),
    )
    assert np.array_equal(
        get_active_point_ids(8, candidate, "排除筛选点"),
        np.array([0, 2, 4, 6, 7]),
    )


def test_candidate_display_modes():
    candidate = Candidate(
        candidate_id="plane_001",
        mode="plane",
        inlier_point_ids={1, 3, 5},
    )
    render_ids = np.arange(8)
    assert np.array_equal(
        filter_candidate_render_ids(render_ids, candidate, "仅显示筛选点"),
        np.array([1, 3, 5]),
    )
    assert np.array_equal(
        filter_candidate_render_ids(render_ids, candidate, "排除筛选点"),
        np.array([0, 2, 4, 6, 7]),
    )
    assert np.array_equal(
        filter_candidate_render_ids(render_ids, candidate, "完整显示"),
        render_ids,
    )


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
    store.set_label(candidate, "ceiling", 1, 7)
    store.confirm(candidate)

    with tempfile.TemporaryDirectory() as temp_dir:
        manifest = store.save(temp_dir)
        assert manifest["confirmed_count"] == 1
        files = list(Path(temp_dir).glob("*.pcd"))
        assert len(files) == 1
        data = np.loadtxt(files[0], dtype=np.float64, skiprows=11, ndmin=2)
        assert np.all(data[:, 4].astype(np.int64) == 1)
        assert np.all(data[:, 5].astype(np.int64) == 7)


if __name__ == "__main__":
    test_plane_fit()
    test_line_fit()
    test_candidate_edit_and_save()
    print("annotation MVP core tests passed")
