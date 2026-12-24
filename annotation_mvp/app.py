import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.path import Path as MatplotlibPath
from matplotlib.widgets import PolygonSelector
from mpl_toolkits.mplot3d import Axes3D  # Registers the '3d' projection.
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

try:
    from .core import CandidateStore, read_pcd, read_xyz
except ImportError:
    from core import CandidateStore, read_pcd, read_xyz


class AnnotationWindow(QMainWindow):
    def __init__(self, input_path=None):
        super().__init__()
        self.setWindowTitle("Point Cloud Candidate Annotation MVP")
        self.resize(1280, 820)

        self.xyz = None
        self.store = None
        self.projection = "xy"
        self.operation = "fit"
        self.current_candidate = None
        self.selector = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        controls = QVBoxLayout()
        layout.addLayout(controls, 1)

        open_button = QPushButton("Open PCD / XYZ")
        open_button.clicked.connect(self.open_file)
        controls.addWidget(open_button)

        controls.addWidget(QLabel("Projection"))
        self.projection_box = QComboBox()
        self.projection_box.addItems(["3D", "XY", "XZ", "YZ"])
        self.projection_box.setCurrentText("XY")
        self.projection_box.currentTextChanged.connect(self.change_projection)
        controls.addWidget(self.projection_box)

        controls.addWidget(QLabel("Fit mode"))
        self.mode_box = QComboBox()
        self.mode_box.addItems(["plane", "line"])
        controls.addWidget(self.mode_box)

        controls.addWidget(QLabel("Tolerance (m)"))
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(0.001, 1.0)
        self.tolerance.setDecimals(4)
        self.tolerance.setSingleStep(0.005)
        self.tolerance.setValue(0.02)
        controls.addWidget(self.tolerance)

        controls.addWidget(QLabel("Z minimum (m)"))
        self.z_min = QDoubleSpinBox()
        self.z_min.setRange(-1_000_000.0, 1_000_000.0)
        self.z_min.setDecimals(4)
        self.z_min.setSingleStep(0.01)
        controls.addWidget(self.z_min)

        controls.addWidget(QLabel("Z maximum (m)"))
        self.z_max = QDoubleSpinBox()
        self.z_max.setRange(-1_000_000.0, 1_000_000.0)
        self.z_max.setDecimals(4)
        self.z_max.setSingleStep(0.01)
        controls.addWidget(self.z_max)

        controls.addWidget(QLabel("Effective X minimum / maximum (m)"))
        effective_x_layout = QHBoxLayout()
        self.effective_x_min = QDoubleSpinBox()
        self.effective_x_min.setRange(-1_000_000.0, 1_000_000.0)
        self.effective_x_min.setDecimals(4)
        self.effective_x_max = QDoubleSpinBox()
        self.effective_x_max.setRange(-1_000_000.0, 1_000_000.0)
        self.effective_x_max.setDecimals(4)
        effective_x_layout.addWidget(self.effective_x_min)
        effective_x_layout.addWidget(self.effective_x_max)
        controls.addLayout(effective_x_layout)

        controls.addWidget(QLabel("Effective Y minimum / maximum (m)"))
        effective_y_layout = QHBoxLayout()
        self.effective_y_min = QDoubleSpinBox()
        self.effective_y_min.setRange(-1_000_000.0, 1_000_000.0)
        self.effective_y_min.setDecimals(4)
        self.effective_y_max = QDoubleSpinBox()
        self.effective_y_max.setRange(-1_000_000.0, 1_000_000.0)
        self.effective_y_max.setDecimals(4)
        effective_y_layout.addWidget(self.effective_y_min)
        effective_y_layout.addWidget(self.effective_y_max)
        controls.addLayout(effective_y_layout)

        controls.addWidget(QLabel("Effective Z minimum / maximum (m)"))
        effective_z_layout = QHBoxLayout()
        self.effective_z_min = QDoubleSpinBox()
        self.effective_z_min.setRange(-1_000_000.0, 1_000_000.0)
        self.effective_z_min.setDecimals(4)
        self.effective_z_max = QDoubleSpinBox()
        self.effective_z_max.setRange(-1_000_000.0, 1_000_000.0)
        self.effective_z_max.setDecimals(4)
        effective_z_layout.addWidget(self.effective_z_min)
        effective_z_layout.addWidget(self.effective_z_max)
        controls.addLayout(effective_z_layout)

        apply_bounds_button = QPushButton("Apply effective bounds")
        apply_bounds_button.clicked.connect(self.apply_effective_bounds)
        controls.addWidget(apply_bounds_button)

        controls.addWidget(QLabel("Label name"))
        self.label_name = QLineEdit("unlabeled")
        controls.addWidget(self.label_name)

        controls.addWidget(QLabel("Label ID / Instance ID"))
        label_layout = QHBoxLayout()
        self.label_id = QSpinBox()
        self.label_id.setRange(-1, 100000)
        self.label_id.setValue(-1)
        self.instance_id = QSpinBox()
        self.instance_id.setRange(-1, 100000)
        self.instance_id.setValue(-1)
        label_layout.addWidget(self.label_id)
        label_layout.addWidget(self.instance_id)
        controls.addLayout(label_layout)

        apply_label_button = QPushButton("Apply label to candidate")
        apply_label_button.clicked.connect(self.apply_candidate_label)
        controls.addWidget(apply_label_button)

        controls.addWidget(QLabel("Operation"))
        self.operation_box = QComboBox()
        self.operation_box.addItems(["fit", "keep", "delete", "supplement", "restore"])
        self.operation_box.currentTextChanged.connect(self.change_operation)
        controls.addWidget(self.operation_box)

        start_selection_button = QPushButton("Start polygon selection")
        start_selection_button.clicked.connect(self.start_polygon_selection)
        controls.addWidget(start_selection_button)

        zoom_layout = QHBoxLayout()
        zoom_in_button = QPushButton("Zoom in")
        zoom_in_button.clicked.connect(lambda: self.zoom_view(0.8))
        zoom_out_button = QPushButton("Zoom out")
        zoom_out_button.clicked.connect(lambda: self.zoom_view(1.25))
        zoom_layout.addWidget(zoom_in_button)
        zoom_layout.addWidget(zoom_out_button)
        controls.addLayout(zoom_layout)

        fit_button = QPushButton("Use selected polygon")
        fit_button.clicked.connect(self.apply_operation)
        controls.addWidget(fit_button)

        cancel_button = QPushButton("Cancel polygon / clear selection")
        cancel_button.clicked.connect(self.clear_selection)
        controls.addWidget(cancel_button)

        controls.addWidget(QLabel("Candidates"))
        self.candidates = QListWidget()
        self.candidates.currentRowChanged.connect(self.select_candidate)
        controls.addWidget(self.candidates, 1)

        confirm_button = QPushButton("Confirm selected candidate")
        confirm_button.clicked.connect(self.confirm_candidate)
        controls.addWidget(confirm_button)

        save_button = QPushButton("Save confirmed candidates")
        save_button.clicked.connect(self.save_candidates)
        controls.addWidget(save_button)

        view_layout = QVBoxLayout()
        layout.addLayout(view_layout, 4)

        self.figure = Figure(figsize=(9, 8), constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.canvas.mpl_connect("scroll_event", self.on_scroll)
        view_layout.addWidget(self.canvas, 1)
        toolbar = NavigationToolbar2QT(self.canvas, self)
        toolbar.setIconSize(toolbar.iconSize())
        view_layout.addWidget(toolbar, 0)
        self.toolbar = toolbar

        reset_button = QPushButton("Reset view")
        reset_button.clicked.connect(lambda: toolbar.home())
        view_layout.addWidget(reset_button, 0)

        self.status_text = QLabel("Open a PCD or XYZ file")
        controls.addWidget(self.status_text)

        if input_path:
            self.load_file(input_path)

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open point cloud", "", "Point clouds (*.pcd *.txt *.xyz)"
        )
        if path:
            self.load_file(path)

    def load_file(self, path):
        try:
            path = Path(path)
            if path.suffix.lower() == ".pcd":
                xyz = read_pcd(path)
            else:
                xyz = read_xyz(path)
            self.xyz = xyz
            z_low = float(np.min(xyz[:, 2]))
            z_high = float(np.max(xyz[:, 2]))
            self.z_min.setValue(z_low)
            self.z_max.setValue(z_high)
            self.effective_x_min.setValue(float(np.min(xyz[:, 0])))
            self.effective_x_max.setValue(float(np.max(xyz[:, 0])))
            self.effective_y_min.setValue(float(np.min(xyz[:, 1])))
            self.effective_y_max.setValue(float(np.max(xyz[:, 1])))
            self.effective_z_min.setValue(z_low)
            self.effective_z_max.setValue(z_high)
            scene_id = path.stem
            self.store = CandidateStore(scene_id, xyz)
            self.status_text.setText(
                f"Loaded {len(xyz):,} points; choose a 2D view and start polygon selection"
            )
            self.current_candidate = None
            self.candidates.clear()
            self.draw()
        except Exception as exc:
            QMessageBox.critical(self, "Load failed", str(exc))

    def projection_axes(self):
        projection = str(self.projection).strip().lower()
        if projection == "xy":
            return 0, 1, "X", "Y", "XY"
        if projection == "xz":
            return 0, 2, "X", "Z", "XZ"
        return 1, 2, "Y", "Z", "YZ"

    def change_projection(self, text):
        self.exit_navigation_mode()
        self.projection = str(text).strip().lower()
        self.clear_selection()
        self.draw()

    def change_operation(self, text):
        self.operation = text

    def exit_navigation_mode(self):
        if hasattr(self, "toolbar") and self.toolbar is not None:
            toolbar = self.toolbar
            try:
                if getattr(toolbar, "_idPress", None) is not None:
                    toolbar.canvas.mpl_disconnect(toolbar._idPress)
                    toolbar._idPress = None
                if getattr(toolbar, "_idRelease", None) is not None:
                    toolbar.canvas.mpl_disconnect(toolbar._idRelease)
                    toolbar._idRelease = None
                toolbar._active = None
                toolbar.mode = ""
                toolbar.canvas.widgetlock.release(toolbar)
                for axis in toolbar.canvas.figure.get_axes():
                    axis.set_navigate_mode(None)
                if hasattr(toolbar, "set_message"):
                    toolbar.set_message("")
                if hasattr(toolbar, "_update_buttons_checked"):
                    toolbar._update_buttons_checked()
            except Exception:
                pass

    def start_polygon_selection(self):
        if self.xyz is None:
            QMessageBox.warning(self, "No point cloud", "Open a point cloud first")
            return
        if str(self.projection).strip().lower() == "3d":
            self.projection = "xy"
            self.projection_box.setCurrentText("XY")
        self.exit_navigation_mode()
        self.clear_selection()
        self.draw()
        if self.selector is not None:
            self.status_text.setText(
                "Polygon mode active: left-click vertices, Enter confirms, Esc cancels"
            )

    def select_candidate(self, row):
        if row < 0 or not self.store:
            self.current_candidate = None
        else:
            self.current_candidate = self.store.candidates[row]
            bounds = self.current_candidate.effective_bounds
            if bounds:
                self.effective_x_min.setValue(float(bounds["x_min"]))
                self.effective_x_max.setValue(float(bounds["x_max"]))
                self.effective_y_min.setValue(float(bounds["y_min"]))
                self.effective_y_max.setValue(float(bounds["y_max"]))
                self.effective_z_min.setValue(float(bounds["z_min"]))
                self.effective_z_max.setValue(float(bounds["z_max"]))
            self.label_name.setText(self.current_candidate.label_name)
            self.label_id.setValue(self.current_candidate.label_id)
            self.instance_id.setValue(self.current_candidate.instance_id)
        self.draw()

    def on_key_press(self, event):
        if event.key == "escape":
            self.clear_selection()

    def on_scroll(self, event):
        if event.inaxes is None:
            return
        if str(self.projection).strip().lower() == "3d":
            return
        factor = 0.8 if event.button == "up" else 1.25
        self.zoom_view(factor, event.xdata, event.ydata)

    def zoom_view(self, factor, center_x=None, center_y=None):
        if not self.figure.axes:
            return
        ax = self.figure.axes[0]
        if str(self.projection).strip().lower() == "3d":
            return
        x_min, x_max = ax.get_xlim()
        y_min, y_max = ax.get_ylim()
        if center_x is None:
            center_x = (x_min + x_max) / 2.0
        if center_y is None:
            center_y = (y_min + y_max) / 2.0
        x_width = (x_max - x_min) * factor
        y_width = (y_max - y_min) * factor
        ax.set_xlim(center_x - x_width / 2.0, center_x + x_width / 2.0)
        ax.set_ylim(center_y - y_width / 2.0, center_y + y_width / 2.0)
        self.canvas.draw_idle()

    def clear_selection(self):
        self.exit_navigation_mode()
        self.selected_ids = np.empty(0, dtype=np.int64)
        if self.selector is not None:
            try:
                self.selector.disconnect_events()
            except AttributeError:
                pass
            self.selector.set_active(False)
            for artist in getattr(self.selector, "artists", []):
                artist.set_visible(False)
            if hasattr(self.selector, "line"):
                self.selector.line.set_visible(False)
            self.selector = None
        if self.status_text is not None:
            self.status_text.setText("Polygon selection cleared")
        self.canvas.draw_idle()

    def draw(self):
        if self.figure is None:
            return
        self.figure.clear()

        if self.xyz is None:
            ax = self.figure.add_subplot(111)
            ax.set_title("Open a point cloud")
            self.canvas.draw()
            return

        render_limit = 40_000
        step = max(1, len(self.xyz) // render_limit)
        render_ids = np.arange(0, len(self.xyz), step, dtype=np.int64)

        if str(self.projection).strip().lower() == "3d":
            ax = self.figure.add_subplot(111, projection="3d")
            colors = np.full((len(render_ids), 4), (0.42, 0.42, 0.42, 0.35))
            inlier_union = set()
            for candidate in (self.store.candidates if self.store else []):
                inlier_union.update(candidate.inlier_point_ids)
                for point_id in candidate.deleted_point_ids:
                    inlier_union.discard(point_id)
            if inlier_union:
                union_ids = np.asarray(sorted(inlier_union), dtype=np.int64)
                hit = np.isin(render_ids, union_ids)
                colors[hit] = (1.0, 0.65, 0.0, 0.75)
            if self.current_candidate:
                candidate_ids = np.asarray(sorted(self.current_candidate.inlier_point_ids), dtype=np.int64)
                hit = np.isin(render_ids, candidate_ids)
                colors[hit] = (0.95, 0.20, 0.20, 0.90)
            ax.scatter(
                self.xyz[render_ids, 0],
                self.xyz[render_ids, 1],
                self.xyz[render_ids, 2],
                c=colors,
                s=1,
                linewidths=0,
            )
            for candidate in (self.store.candidates if self.store else []):
                if not candidate.inlier_point_ids:
                    continue
                inlier_ids = np.asarray(sorted(candidate.inlier_point_ids), dtype=np.int64)
                if candidate.mode == "plane":
                    point = np.asarray(candidate.model["point"], dtype=np.float64)
                    normal = np.asarray(candidate.model["normal"], dtype=np.float64)
                    points = self.xyz[inlier_ids]
                    reference = np.array([1.0, 0.0, 0.0])
                    if abs(normal @ reference) > 0.9:
                        reference = np.array([0.0, 1.0, 0.0])
                    axis_a = reference - np.dot(reference, normal) * normal
                    axis_a /= np.linalg.norm(axis_a)
                    axis_b = np.cross(normal, axis_a)
                    axis_b /= np.linalg.norm(axis_b)
                    coordinates = points - point
                    extent_a = coordinates @ axis_a
                    extent_b = coordinates @ axis_b
                    a_values = np.linspace(extent_a.min(), extent_a.max(), 16)
                    b_values = np.linspace(extent_b.min(), extent_b.max(), 16)
                    aa, bb = np.meshgrid(a_values, b_values)
                    patch = point + aa[..., None] * axis_a + bb[..., None] * axis_b
                    ax.plot_surface(
                        patch[..., 0], patch[..., 1], patch[..., 2],
                        alpha=0.25, color="red", linewidth=0,
                    )
                else:
                    point = np.asarray(candidate.model["point"], dtype=np.float64)
                    direction = np.asarray(candidate.model["direction"], dtype=np.float64)
                    points = self.xyz[inlier_ids]
                    projections = (points - point) @ direction
                    low = projections.min()
                    high = projections.max()
                    segment = np.vstack((point + low * direction, point + high * direction))
                    ax.plot(segment[:, 0], segment[:, 1], segment[:, 2], "r-", linewidth=3)
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.set_title("3D view - drag to rotate")
            self.selector = None
            self.canvas.draw()
            return

        ax = self.figure.add_subplot(111)
        ax.set_title("Polygon selection active: left-click vertices, Enter confirms, Esc cancels")
        index_a, index_b, label_a, label_b, title = self.projection_axes()
        colors = np.full((len(render_ids), 4), (0.42, 0.42, 0.42, 0.35))
        for candidate in (self.store.candidates if self.store else []):
            candidate_ids = np.asarray(sorted(candidate.inlier_point_ids), dtype=np.int64)
            hit = np.isin(render_ids, candidate_ids)
            colors[hit] = (1.0, 0.65, 0.0, 0.75)

        if self.current_candidate:
            candidate_ids = np.asarray(sorted(self.current_candidate.inlier_point_ids), dtype=np.int64)
            hit = np.isin(render_ids, candidate_ids)
            colors[hit] = (0.95, 0.20, 0.20, 0.90)

        ax.scatter(
            self.xyz[render_ids, index_a],
            self.xyz[render_ids, index_b],
            c=colors,
            s=2,
            linewidths=0,
        )
        ax.set_xlabel(label_a)
        ax.set_ylabel(label_b)
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        ax.margins(0.02)

        self.selector = PolygonSelector(ax, self.on_polygon_selected)
        self.canvas.draw_idle()

    def on_polygon_selected(self, vertices):
        if self.xyz is None:
            return
        polygon = np.asarray(vertices)
        index_a, index_b, _, _, _ = self.projection_axes()
        points = self.xyz[:, [index_a, index_b]]
        path = MatplotlibPath(polygon)
        in_polygon = path.contains_points(points, radius=1e-9)
        z_low = float(self.z_min.value())
        z_high = float(self.z_max.value())
        in_z_range = (self.xyz[:, 2] >= z_low) & (self.xyz[:, 2] <= z_high)
        self.selected_ids = np.flatnonzero(in_polygon & in_z_range)
        self.status_text.setText(
            f"Selected {len(self.selected_ids):,} points. Operation: {self.operation}"
        )

    def apply_operation(self):
        if self.xyz is None:
            QMessageBox.warning(self, "No point cloud", "Open a point cloud first")
            return
        ids = getattr(self, "selected_ids", np.empty(0, dtype=np.int64))
        try:
            tolerance = float(self.tolerance.value())
            if self.operation == "fit":
                candidate = self.store.fit(
                    ids,
                    mode=self.mode_box.currentText(),
                    tolerance=tolerance,
                )
                self.current_candidate = candidate
                item = QListWidgetItem(
                    f"{candidate.candidate_id} | {candidate.mode} | "
                    f"{len(candidate.inlier_point_ids):,} points"
                )
                self.candidates.addItem(item)
                self.candidates.setCurrentRow(len(self.store.candidates) - 1)
            elif self.operation == "keep":
                if self.current_candidate is None:
                    raise ValueError("Select a candidate to keep from")
                self.store.keep_only(self.current_candidate, ids)
            elif self.operation == "delete":
                if self.current_candidate is None:
                    raise ValueError("Select a candidate to delete from")
                self.store.delete(self.current_candidate, ids)
            elif self.operation == "restore":
                if self.current_candidate is None:
                    raise ValueError("Select a candidate to restore")
                self.store.restore_original(self.current_candidate)
            elif self.operation == "supplement":
                if self.current_candidate is None:
                    raise ValueError("Select a candidate to supplement")
                self.store.supplement(self.current_candidate, ids, tolerance)
            candidate_count = 0 if self.current_candidate is None else len(self.current_candidate.inlier_point_ids)
            model_message = ""
            if self.current_candidate is not None:
                mean_residual = self.current_candidate.model.get("mean_residual")
                max_residual = self.current_candidate.model.get("max_residual")
                if mean_residual is not None:
                    model_message = (
                        f"; residual mean={mean_residual:.4f} m, max={max_residual:.4f} m"
                    )
            self.status_text.setText(
                f"Selected {len(ids):,} points; current candidate has "
                f"{candidate_count:,} points{model_message}"
            )
            self.draw()
            self.refresh_candidate_list()
        except Exception as exc:
            QMessageBox.warning(self, "Operation failed", str(exc))

    def refresh_candidate_list(self):
        if not self.store:
            return
        row = self.candidates.currentRow()
        self.candidates.blockSignals(True)
        self.candidates.clear()
        for candidate in self.store.candidates:
            item = QListWidgetItem(
                f"{candidate.candidate_id} | {candidate.mode} | "
                f"{candidate.status} | {len(candidate.inlier_point_ids):,} points"
            )
            self.candidates.addItem(item)
        self.candidates.blockSignals(False)
        if 0 <= row < self.candidates.count():
            self.candidates.setCurrentRow(row)

    def apply_effective_bounds(self):
        if self.current_candidate is None:
            QMessageBox.warning(self, "No candidate", "Select a candidate first")
            return
        bounds = {
            "x_min": float(self.effective_x_min.value()),
            "x_max": float(self.effective_x_max.value()),
            "y_min": float(self.effective_y_min.value()),
            "y_max": float(self.effective_y_max.value()),
            "z_min": float(self.effective_z_min.value()),
            "z_max": float(self.effective_z_max.value()),
        }
        try:
            self.store.set_effective_bounds(self.current_candidate, bounds)
            self.status_text.setText(
                f"Effective bounds applied: {len(self.current_candidate.inlier_point_ids):,} points"
            )
            self.refresh_candidate_list()
            self.draw()
        except Exception as exc:
            QMessageBox.warning(self, "Bounds failed", str(exc))

    def apply_candidate_label(self):
        if self.current_candidate is None:
            QMessageBox.warning(self, "No candidate", "Select a candidate first")
            return
        self.store.set_label(
            self.current_candidate,
            self.label_name.text(),
            int(self.label_id.value()),
            int(self.instance_id.value()),
        )
        self.status_text.setText(
            f"Label applied: {self.current_candidate.label_name}, "
            f"ID={self.current_candidate.label_id}, "
            f"instance={self.current_candidate.instance_id}"
        )
        self.refresh_candidate_list()

    def confirm_candidate(self):
        if self.current_candidate is None:
            QMessageBox.warning(self, "No candidate", "Select a candidate first")
            return
        self.store.confirm(self.current_candidate)
        self.status_text.setText(f"Confirmed {self.current_candidate.candidate_id}")
        self.refresh_candidate_list()
        self.draw()

    def save_candidates(self):
        if not self.store:
            return
        directory = QFileDialog.getExistingDirectory(self, "Save candidate directory")
        if not directory:
            return
        try:
            manifest = self.store.save(directory)
            QMessageBox.information(
                self,
                "Saved",
                f"Saved {manifest['confirmed_count']} confirmed candidate(s)",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))


def main():
    parser = argparse.ArgumentParser(description="Interactive candidate fitting MVP")
    parser.add_argument("input", nargs="?", help="PCD or XYZ/text point cloud")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    window = AnnotationWindow(args.input)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
