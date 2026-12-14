"""Standalone-inference production auto-mirror (rv_topview_auto_v1).

This is the minimal self-contained subset required by cine-lge-align. It
preserves the contour extraction, rigid candidates, top-view camera, metric,
and confidence threshold used by standalone_inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyvista as pv
import SimpleITK as sitk
from scipy.spatial import cKDTree


AUTO_MIRROR_CONFIDENCE_THRESHOLD = 0.05
AUTO_MIRROR_TEMPLATE_BINS = 12
AUTO_MIRROR_MIN_RV_SLICES = 2
AUTO_MIRROR_SOURCE = "rv_topview_auto_v1"
SCALE = 0.014467
OFFSET = np.zeros(3, dtype=np.float64)
NORM_TOP_CAMERA_POSITION = [
    (0.6206287314762191, -0.8323725809982682, -5.525099835545793),
    (0.3755530905565364, -0.10349126494400263, 0.07629029356987682),
    (-0.1802627417710753, 0.9743551637668214, -0.13467501167664836),
]


@dataclass
class SliceContours:
    epi: list[np.ndarray]
    endo: list[np.ndarray]
    rv: list[np.ndarray]
    lv: list[np.ndarray]
    data_type: str
    data_type_info: dict


@dataclass(frozen=True)
class RegistrationResult:
    rigid: np.ndarray
    inverse_rigid: np.ndarray
    scale: float
    offset: np.ndarray
    mode: str
    score: float


def _normalize(vector, name="vector"):
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-10:
        raise ValueError(f"cannot normalize near-zero {name}")
    return vector / norm


def _fit_principal_axis(points, name="long axis", positive_component=2):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError(f"At least two 3D points are required for {name}")
    centroid = np.mean(points, axis=0)
    _, _, vh = np.linalg.svd(points - centroid, full_matrices=False)
    axis = _normalize(vh[0], name)
    if positive_component is not None and axis[int(positive_component)] < 0:
        axis = -axis
    return axis, centroid


def _project_to_plane(vector, axis):
    axis = _normalize(axis, "axis")
    return np.asarray(vector, dtype=np.float64) - np.dot(vector, axis) * axis


def _read_obj_vertices(path):
    vertices = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                vertices.append([float(value) for value in line.split()[1:4]])
    return np.asarray(vertices, dtype=np.float64)


def _extract_template_points(path, cell_labels):
    mesh = pv.read(path)
    if "Component_ID_Cell" not in mesh.cell_data:
        raise ValueError(f"template is missing Component_ID_Cell: {path}")
    labels = np.asarray(mesh.cell_data["Component_ID_Cell"])
    return np.asarray(
        mesh.extract_cells(np.flatnonzero(np.isin(labels, cell_labels))).extract_surface().points,
        dtype=np.float64,
    )


class RigidRegistrar:
    def __init__(self, asset_root: Path):
        asset_root = Path(asset_root)
        required = [asset_root / name for name in ("centerline.obj", "BIV_ED_mean.vtp", "tem_norm.vtp")]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"missing standalone mirror assets: {missing}")
        centerline = _read_obj_vertices(required[0]) * SCALE
        self.temp_axis, self.temp_centroid = _fit_principal_axis(centerline, "template long axis")
        self.template_rv_raw = _extract_template_points(required[1], [3, 4])
        self.template_norm = {
            "lv": _extract_template_points(required[2], [1, 2]),
            "rv": _extract_template_points(required[2], [3, 4]),
        }
        self.temp_rv_vec = np.asarray([0.993, 0.120, 0.0], dtype=np.float64)

    def _coarse(self, contours: SliceContours):
        lv_centers, rv_vectors, weights = [], [], []
        for lv_points, rv_points in zip(contours.lv, contours.rv):
            if len(lv_points) <= 10:
                continue
            lv_center = np.mean(lv_points, axis=0)
            lv_centers.append(lv_center)
            if len(rv_points) > 10:
                rv_vectors.append(np.mean(rv_points, axis=0) - lv_center)
                weights.append(len(lv_points))
        lv_centers = np.asarray(lv_centers)
        if len(lv_centers) < 2:
            raise ValueError("Fewer than two valid LV slices for rigid registration")
        subject_axis, subject_centroid = _fit_principal_axis(lv_centers, "long axis")
        if np.dot(subject_axis, lv_centers[-1] - lv_centers[0]) < 0:
            subject_axis *= -1
        if contours.data_type == "atob":
            subject_axis *= -1

        cross = np.cross(subject_axis, self.temp_axis)
        sin_angle = np.linalg.norm(cross)
        cos_angle = float(np.dot(subject_axis, self.temp_axis))
        if sin_angle < 1e-6:
            rotation1 = np.eye(3) if cos_angle >= 0 else _axis_rotation(np.asarray([1.0, 0.0, 0.0]), np.pi)
        else:
            skew = _skew(cross)
            rotation1 = np.eye(3) + skew + skew @ skew * ((1.0 - cos_angle) / (sin_angle ** 2))
        if not rv_vectors:
            raise ValueError("No valid RV contours for rotation disambiguation")
        straight = np.asarray(rv_vectors) @ rotation1.T
        projected = np.asarray([_project_to_plane(vector, self.temp_axis) for vector in straight])
        mean_rv = np.average(projected, axis=0, weights=np.asarray(weights))
        mean_rv /= np.linalg.norm(mean_rv) + 1e-12
        target = _project_to_plane(self.temp_rv_vec, self.temp_axis)
        target /= np.linalg.norm(target) + 1e-12
        angle = np.arctan2(np.dot(np.cross(mean_rv, target), self.temp_axis), np.dot(mean_rv, target))
        rotation = _axis_rotation(self.temp_axis, angle) @ rotation1
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = self.temp_centroid - rotation @ subject_centroid
        return matrix

    def _refine(self, contours, coarse):
        rv_world = _stack([points for points in contours.rv if len(points) > 5])
        lv_centers = np.asarray([np.mean(points, axis=0) for points in contours.lv if len(points) > 5])
        if len(rv_world) < 10 or len(lv_centers) < 2:
            return coarse
        _, subject_center = _fit_principal_axis(lv_centers, "long axis")
        subject_rv = _transform_points(rv_world, coarse)
        subject_centered = subject_rv - np.mean(subject_rv, axis=0)
        target_centered = self.template_rv_raw - np.mean(self.template_rv_raw, axis=0)
        angle = _constrained_icp_angle(subject_centered, target_centered, self.temp_axis)
        rotation = _axis_rotation(self.temp_axis, angle) @ coarse[:3, :3]
        result = np.eye(4)
        result[:3, :3] = rotation
        result[:3, 3] = self.temp_centroid - rotation @ subject_center
        return result

    def _score(self, contours, rigid):
        scores = []
        for parts, target in ((contours.lv, self.template_norm["lv"]), (contours.rv, self.template_norm["rv"])):
            observed = _world_to_norm(_stack(parts), rigid)
            if len(observed) == 0:
                return float("inf")
            forward = cKDTree(target).query(observed, k=1)[0]
            backward = cKDTree(observed).query(target, k=1)[0]
            scores.append(float(np.mean(forward) + np.mean(backward)))
        return float(np.mean(scores))

    def register(self, contours, mode):
        if mode not in {"normal", "mirrored"}:
            raise ValueError(f"unsupported mirror mode: {mode}")
        matrix = self._refine(contours, self._coarse(contours))
        if mode == "mirrored":
            reflection = np.eye(4)
            reflection[1, 1] = -1.0
            reflection[:3, 3] = self.temp_centroid - reflection[:3, :3] @ self.temp_centroid
            matrix = reflection @ matrix
        matrix = np.round(matrix, decimals=6)
        score = self._score(contours, matrix)
        if not np.isfinite(score):
            raise ValueError(f"non-finite registration score for mirror={mode}")
        return RegistrationResult(matrix, np.linalg.inv(matrix), SCALE, OFFSET.copy(), mode, score)


def _validate_labels(mask):
    labels = set(np.unique(mask).astype(int).tolist())
    unexpected = sorted(labels - {0, 1, 2, 3, 4})
    if unexpected:
        raise ValueError(f"unexpected mask labels: {unexpected}")
    effective = set(labels)
    if 4 in effective:
        effective.add(2)
    missing = sorted({1, 2, 3} - effective)
    if missing:
        raise ValueError(f"required mask labels are absent: {missing}")


def _contour_points(binary_yx, slice_index, image):
    contours, _ = cv2.findContours(binary_yx.T.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    parts, last_degenerate = [], False
    for contour in contours:
        points = np.squeeze(contour, axis=1) if contour.ndim == 3 else np.squeeze(contour)
        last_degenerate = points.ndim != 2 or points.shape[0] < 2
        if last_degenerate:
            continue
        parts.append(points[:, [1, 0]])
    if contours and last_degenerate:
        return np.empty((0, 3), dtype=np.float64)
    if not parts:
        return np.empty((0, 3), dtype=np.float64)
    xy = np.vstack(parts).astype(np.float64)
    indices = np.column_stack([xy[:, 0], xy[:, 1], np.full(len(xy), slice_index)])
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    return origin + (indices * spacing) @ direction.T


def _infer_data_type(mask, min_area=30, epsilon=1e-6):
    areas, centers, valid_z = [], [], []
    for z, plane in enumerate(mask):
        y, x = np.where(plane == 3)
        if len(x) >= min_area:
            areas.append(int(len(x)))
            centers.append([float(z), float(np.mean(y)), float(np.mean(x))])
            valid_z.append(z)
    if len(areas) < 2:
        raise ValueError("fewer than two valid LV-cavity slices")
    areas_array, centers_array = np.asarray(areas, dtype=np.float64), np.asarray(centers, dtype=np.float64)
    center = np.mean(centers_array, axis=0)
    _, _, vh = np.linalg.svd(centers_array - center, full_matrices=False)
    axis = vh[0]
    if np.dot(axis, centers_array[-1] - centers_array[0]) < 0:
        axis *= -1
    projection = (centers_array - center) @ axis
    correlation = 0.0 if min(np.std(areas_array), np.std(projection)) < 1e-12 else float(np.corrcoef(areas_array, projection)[0, 1])
    if not np.isfinite(correlation):
        correlation = 0.0
    detected = "btoa" if correlation <= epsilon else "atob"
    return detected, {"n": len(areas), "valid_zs": valid_z, "corr": correlation}


def extract_contours(mask_path):
    image = sitk.ReadImage(str(mask_path))
    mask = sitk.GetArrayFromImage(image).astype(np.int32)
    _validate_labels(mask)
    epi, endo, rv, lv = [], [], [], []
    for z, plane in enumerate(mask):
        epi_points = _contour_points(np.isin(plane, [2, 4]) * 255, z, image)
        endo_points = _contour_points((plane == 3) * 255, z, image)
        rv_points = _contour_points((plane == 1) * 255, z, image)
        epi.append(epi_points); endo.append(endo_points); rv.append(rv_points)
        parts = [points for points in (epi_points, endo_points) if len(points)]
        lv.append(np.vstack(parts) if parts else np.empty((0, 3), dtype=np.float64))
    data_type, info = _infer_data_type(mask)
    return SliceContours(epi, endo, rv, lv, data_type, info)


def _stack(parts):
    valid = [np.asarray(points) for points in parts if points is not None and len(points)]
    return np.vstack(valid) if valid else np.empty((0, 3), dtype=np.float64)


def _transform_points(points, matrix):
    return np.asarray(points, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def _world_to_norm(points, rigid):
    return (_transform_points(points, rigid) + OFFSET) * SCALE


def _skew(axis):
    x, y, z = np.asarray(axis, dtype=np.float64)
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _axis_rotation(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    if not np.isclose(np.linalg.norm(axis), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("rotation axis must already be unit length")
    skew = _skew(axis)
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def _constrained_icp_angle(source, target, axis, max_iterations=30):
    arbitrary = np.asarray([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.asarray([0.0, 1.0, 0.0])
    basis_u = np.cross(axis, arbitrary); basis_u /= np.linalg.norm(basis_u)
    basis_v = np.cross(axis, basis_u)
    projection = np.column_stack([basis_u, basis_v])
    target_2d, tree = target @ projection, cKDTree(target @ projection)
    current, total = source.copy(), 0.0
    for iteration in range(max_iterations):
        source_2d = current @ projection
        distances, indices = tree.query(source_2d)
        threshold = np.max(distances) + 0.1 if iteration == 0 else np.mean(distances) * 3.0
        valid = distances < threshold
        if np.count_nonzero(valid) < 10:
            break
        covariance = source_2d[valid].T @ target_2d[indices[valid]]
        u, _, vt = np.linalg.svd(covariance)
        rotation_2d = vt.T @ u.T
        delta = float(np.arctan2(rotation_2d[1, 0], rotation_2d[0, 0]))
        total += delta
        current = current @ _axis_rotation(axis, delta).T
    return total


def _topview_basis():
    position, focal, up = [np.asarray(item, dtype=np.float64) for item in NORM_TOP_CAMERA_POSITION]
    direction = _normalize(focal - position, "camera direction")
    up = _normalize(up - direction * np.dot(up, direction), "camera up")
    right = _normalize(np.cross(direction, up), "camera right")
    return np.column_stack([right, up])


def _template_trajectory(registrar, basis, bins):
    template, axis, center = registrar.template_norm["rv"], registrar.temp_axis, registrar.temp_centroid
    longitudinal = (template - center) @ axis
    edges = np.linspace(float(np.min(longitudinal)), float(np.max(longitudinal)), bins + 1)
    points = []
    for index in range(bins):
        selected = template[(longitudinal >= edges[index]) & (longitudinal <= edges[index + 1] if index == bins - 1 else longitudinal < edges[index + 1])]
        if len(selected):
            points.append(np.mean(selected, axis=0) @ basis)
    if len(points) < 2:
        raise ValueError("template RV does not provide two valid top-view bins")
    return np.asarray(points)


def _resample_path(path, count):
    path = np.asarray(path, dtype=np.float64)
    if len(path) == count:
        return path
    if len(path) < AUTO_MIRROR_MIN_RV_SLICES:
        raise ValueError(f"Only {len(path)} RV-bearing slices; require at least {AUTO_MIRROR_MIN_RV_SLICES}")
    positions = np.linspace(0.0, float(len(path) - 1), count)
    return np.column_stack([np.interp(positions, np.arange(len(path), dtype=np.float64), path[:, axis]) for axis in range(path.shape[1])])


def _patient_trajectory(contours, registration, basis, axis, template_count):
    centers = []
    for points in contours.rv:
        if len(points):
            center = np.mean(_world_to_norm(points, registration.rigid), axis=0)
            centers.append([*(center @ basis), float(center @ axis)])
    if len(centers) < AUTO_MIRROR_MIN_RV_SLICES:
        raise ValueError(f"Only {len(centers)} RV-bearing slices; require at least {AUTO_MIRROR_MIN_RV_SLICES}")
    ordered = np.asarray(centers)[np.argsort(np.asarray(centers)[:, 2])]
    return _resample_path(ordered[:, :2], template_count), len(ordered)


def _trajectory_errors(patient, template):
    raw = float(np.mean(np.linalg.norm(patient - template, axis=1)))
    patient_centered = patient - np.mean(patient, axis=0)
    template_centered = template - np.mean(template, axis=0)
    shape = float(np.mean(np.linalg.norm(patient_centered - template_centered, axis=1)))
    denominator = float(np.sum(patient_centered * patient_centered))
    scalar = float(np.sum(patient_centered * template_centered) / denominator) if denominator > 1e-12 else 1.0
    scale_fit = float(np.mean(np.linalg.norm(scalar * patient_centered - template_centered, axis=1)))
    return {"projection_error": raw, "shape_error": shape, "scale_fit_error": scale_fit}


def score_topview_candidates(contours, registrar, template_bins=AUTO_MIRROR_TEMPLATE_BINS):
    basis = _topview_basis()
    template = _template_trajectory(registrar, basis, template_bins)
    candidates, valid_slices = {}, None
    for mode in ("normal", "mirrored"):
        registration = registrar.register(contours, mode)
        trajectory, count = _patient_trajectory(contours, registration, basis, registrar.temp_axis, len(template))
        valid_slices = count if valid_slices is None else valid_slices
        candidates[mode] = {**_trajectory_errors(trajectory, template), "registration_score": float(registration.score)}
    return {"valid_rv_slices": int(valid_slices or 0), "template_bins": int(template_bins), "candidates": candidates}


def infer_auto_mirror(mask_path, asset_root, confidence_threshold=AUTO_MIRROR_CONFIDENCE_THRESHOLD):
    """Return the exact standalone production decision for one LGE mask."""
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1")
    try:
        contours = extract_contours(mask_path)
        scoring = score_topview_candidates(contours, RigidRegistrar(Path(asset_root)))
    except ValueError as error:
        return {
            "status": "insufficient_evidence", "accepted": False, "mirror": None,
            "confidence": None, "normalized_margin": None,
            "threshold": float(confidence_threshold), "template_bins": AUTO_MIRROR_TEMPLATE_BINS,
            "min_rv_slices": AUTO_MIRROR_MIN_RV_SLICES, "camera": "legacy_norm_top",
            "metric": "mean_centered_rv_centroid_trajectory_distance",
            "source": AUTO_MIRROR_SOURCE, "reason": str(error),
        }
    normal = float(scoring["candidates"]["normal"]["shape_error"])
    mirrored = float(scoring["candidates"]["mirrored"]["shape_error"])
    selected = "normal" if normal <= mirrored else "mirrored"
    margin = abs(normal - mirrored) / max(normal, mirrored, 1e-12)
    accepted = bool(margin >= confidence_threshold)
    return {
        "status": "accepted" if accepted else "low_confidence",
        "accepted": accepted, "mirror": selected, "confidence": float(margin),
        "normalized_margin": float(margin), "threshold": float(confidence_threshold),
        "score_normal": normal, "score_mirrored": mirrored,
        "valid_rv_slices": scoring["valid_rv_slices"],
        "template_bins": scoring["template_bins"], "min_rv_slices": AUTO_MIRROR_MIN_RV_SLICES,
        "camera": "legacy_norm_top", "metric": "mean_centered_rv_centroid_trajectory_distance",
        "candidates": scoring["candidates"], "source": AUTO_MIRROR_SOURCE,
        "reason": None if accepted else f"Normalized score margin {margin:.6f} is below the {confidence_threshold:.6f} threshold",
    }
