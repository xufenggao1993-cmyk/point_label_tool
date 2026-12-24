# Point Cloud Candidate Annotation MVP

Interactive desktop MVP for selecting a region, fitting a plane or 3D line,
editing the candidate region, confirming it, and exporting the selected points.

## Requirements

The local environment needs:

- Python 3
- numpy
- scipy
- matplotlib
- PyQt5

## Run

```bash
cd /data/pointnet2_learning
python3 annotation_mvp/app.py pcd/2026-12-04_16_21_30_origin.pcd
```

## Workflow

1. Open a PCD or three-column XYZ/TXT file.
2. The default view is `XY`. Choose `3D`, `XY`, `XZ`, or `YZ` as needed.
3. In `3D` view, drag with the mouse to rotate and use the navigation toolbar to pan or zoom.
   Select a 2D projection for polygon-based fitting.
4. Choose `plane` or `line` fit mode.
5. Set the residual tolerance in meters.
6. In a 2D plot, draw a polygon around the target region.
7. Choose `fit` and apply it.
   Press `Esc` or use `Cancel polygon / clear selection` to cancel a polygon.
8. Select the candidate in the candidate list.
9. Draw another polygon and choose `delete` or `supplement`.
10. Confirm the candidate.
11. Repeat for independent candidate regions.
12. Choose a save directory to export confirmed candidates.

## Operations

- `fit`: fit a plane or line to the selected polygon and find geometric inliers.
- `delete`: remove selected point IDs from the candidate without changing source data.
- `supplement`: add geometric inliers consistent with the candidate model.

## Output

The selected output directory contains:

- `<candidate_id>.npz`: XYZ and original point IDs for each confirmed candidate.
- `candidate_manifest.json`: candidate status, source IDs, inlier IDs, deleted IDs,
  supplemented IDs, and fitted model parameters.

Unknown, inlier, deleted, and supplemented sets remain separate in the manifest.
The source PCD is never modified.

## Notes

- This MVP does not run neural networks.
- This MVP does not modify formal training labels automatically.
- RANSAC fitting is implemented for candidate generation and local refinement.
- Matplotlib rendering uses a downsampled view for large point clouds; operations
  use the original point IDs and coordinates.
