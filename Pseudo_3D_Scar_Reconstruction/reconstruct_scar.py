"""Standalone 3-D stage audit of layered scar refinement and LV mapping.

Pipeline
--------
1. Read ``cine_lab_dense_from_refined_label.vtk`` and orient CINE slice normal to Z.
2. Collapse each approximate scar layer to its median-Z plane and densify it in
   XY using an adaptive Gaussian splat based on within-layer point spacing.
3. Extend every side without scar in the neighbouring physical slice by
   4.25 mm, split intervals between consecutive scar slices at their mapped-Z
   midpoints, then retain the original linear interpolation and Gaussian
   refinement.
4. Map the refined 3-D scar cloud to ``SurfaceLabel == 2`` nodes of the case's
   ``*_3dscar_gd.vtk`` using the reference normal-guided cylinder search.

The principal refinement stages are shown in a 2x3 diagnostic figure. This
file is intentionally self-contained: it does not import or execute 9.1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
import nibabel as nib
import numpy as np
import pyvista as pv
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    gaussian_filter,
    label as connected_components,
)
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from path_config import DATA_ROOT, OUTPUT_ROOT, RECON_DATA_ROOT


CINE_NAME = "CINE_SAX.nii.gz"
REFINED_LABEL_NAME = "LGE_SAX_ED_label_refined.nii.gz"
LEGACY_LABEL_NAME = "reg_DE_SAX_manualmyops.nii.gz"
DENSE_LGE_SCAR_NAME = "LGE_3D_Scar_dense_layered_from_refined_label.vtk"
LAYERED_SCAR_NAME = "cine_lab_dense_from_refined_label.vtk"
TARGET_SUFFIX = "3dscar_gd.vtk"
OUTPUT_NAME = "lv_endocardial_scar.vtk"
SCAR_ARRAY = "EndocardialScar"
SURFACE_ARRAY = "SurfaceLabel"
LV_ENDO_VALUE = 2
# DEFAULT_CASE = "IMMC098_20180517"
# DEFAULT_CASE = "IMMC003_20160202"
# DEFAULT_CASE = "IMMC097_20180517"
DEFAULT_CASE = "IMMC010_20160503"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", default=DEFAULT_CASE,
        help=f"Single case to process (default: {DEFAULT_CASE})",
    )
    parser.add_argument("--resolution", type=float, default=0.5, help="Refinement grid spacing in mm")
    parser.add_argument(
        "--densify-radius-factor",
        type=float,
        default=1.5,
        help="Nearest-neighbour support radius factor for the original stable densification (default: 1.5)",
    )
    parser.add_argument(
        "--boundary-smoothing",
        type=float,
        default=1.0,
        help="Gaussian smoothing scale for each extracted 2-D boundary in mm (default: 1)",
    )
    parser.add_argument(
        "--random-density",
        type=float,
        default=4.0,
        help="Uniform random visualization samples per square mm inside each layer (default: 4)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=2025,
        help="Random seed for reproducible within-layer sampling (default: 2025)",
    )
    parser.add_argument(
        "--sigma-z",
        type=float,
        default=6.0,
        help="Gaussian diffusion sigma along CINE slice-normal Z in mm (default: 6.0)",
    )
    parser.add_argument(
        "--slice-half-thickness",
        type=float,
        default=4.25,
        help="Physical support added above/below each scar layer before Gaussian filtering (default: 4.25 mm)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Probability threshold for the final refined scar cloud (default: 0.1)",
    )
    parser.add_argument(
        "--edge-z-extension",
        type=float,
        default=None,
        help=(
            "Optional raised-cosine fade distance in mm beyond the outermost "
            "scar-layer centres after Gaussian filtering. Omit to retain the "
            "original unbounded-edge behaviour"
        ),
    )
    parser.add_argument(
        "--auto-edge-z-extension",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Estimate separate lower/upper taper lengths from mapped LGE layer "
            "centre spacing"
        ),
    )
    parser.add_argument(
        "--lge-slice-spacing",
        type=float,
        default=10.5,
        help=(
            "Fallback LGE centre-to-centre spacing when mapped spacing cannot "
            "be estimated, in mm (default: 10.5)"
        ),
    )
    parser.add_argument(
        "--cylinder-length",
        type=float,
        default=15.0,
        help="Outward normal-cylinder search length in mm (default: 15)",
    )
    parser.add_argument(
        "--output-name",
        default=OUTPUT_NAME,
        help=f"Output filename in Output/<case>/ (default: {OUTPUT_NAME})",
    )
    parser.add_argument(
        "--save-vtk",
        action="store_true",
        help="Explicitly save the mapped VTK; default: visualization only",
    )
    parser.add_argument(
        "--no-visuals", action="store_true",
        help="Run the single case without opening interactive PyVista windows",
    )
    parser.add_argument(
        "--no-interactive", action="store_true",
        help="Render and save the 2x3 figure off-screen instead of opening a window",
    )
    return parser.parse_args()


def find_case(case_name: str) -> Path:
    folder = DATA_ROOT / case_name
    if not folder.is_dir():
        raise FileNotFoundError(f"Case folder does not exist: {folder}")
    return folder


def unique_target_mesh(case_folder: Path) -> Path:
    matches = sorted(
        path for path in case_folder.iterdir()
        if path.is_file() and path.name.endswith(TARGET_SUFFIX)
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one *{TARGET_SUFFIX}, found {len(matches)} in {case_folder}"
        )
    return matches[0]


def cine_orientation(affine: np.ndarray) -> np.ndarray:
    """Return an LPS-world-to-CINE-oriented basis with slice normal as +Z."""
    direction_i = np.asarray(affine[:3, 0], dtype=float)
    direction_j = np.asarray(affine[:3, 1], dtype=float)
    direction_i[:2] *= -1.0
    direction_j[:2] *= -1.0
    axis_x = direction_i / np.linalg.norm(direction_i)
    axis_z = np.cross(direction_i, direction_j)
    axis_z /= np.linalg.norm(axis_z)
    axis_y = np.cross(axis_z, axis_x)
    axis_y /= np.linalg.norm(axis_y)
    return np.column_stack((axis_x, axis_y, axis_z))


def average_unique_edge_length(mesh: pv.PolyData) -> float:
    edges = mesh.extract_all_edges()
    if edges.n_lines == 0:
        raise ValueError("Target mesh contains no valid edges")
    connectivity = np.asarray(edges.lines).reshape(-1, 3)[:, 1:]
    vectors = edges.points[connectivity[:, 0]] - edges.points[connectivity[:, 1]]
    lengths = np.linalg.norm(vectors, axis=1)
    lengths = lengths[np.isfinite(lengths) & (lengths > 0)]
    if not lengths.size:
        raise ValueError("Target mesh contains no positive finite edge lengths")
    return float(np.mean(lengths))


def layer_spacing(points_xy: np.ndarray, fallback: float) -> float:
    if len(points_xy) < 2:
        return fallback
    distances, _ = cKDTree(points_xy).query(points_xy, k=2)
    nearest = distances[:, 1]
    nearest = nearest[np.isfinite(nearest) & (nearest > 1e-6)]
    return float(np.median(nearest)) if nearest.size else fallback


def boundary_points_from_mask(
    mask: np.ndarray, xs: np.ndarray, ys: np.ndarray, z_value: float
) -> list[np.ndarray]:
    """Extract smooth closed 0.5-isocontours from one densified component mask."""
    boundaries = []
    for contour in find_contours(mask.astype(np.float32), level=0.5):
        # find_contours returns continuous array coordinates (axis-0, axis-1).
        x = np.interp(contour[:, 0], np.arange(len(xs)), xs)
        y = np.interp(contour[:, 1], np.arange(len(ys)), ys)
        boundaries.append(np.column_stack((x, y, np.full(len(x), z_value))))
    return boundaries


def reference_label_path(case_name: str) -> tuple[Path, float]:
    """Prefer label 4 when available; otherwise use legacy scar label 2221."""
    refined = RECON_DATA_ROOT / case_name / REFINED_LABEL_NAME
    if refined.is_file():
        return refined, 4.0
    mapped_refined = DATA_ROOT / case_name / REFINED_LABEL_NAME
    if mapped_refined.is_file():
        return mapped_refined, 4.0
    legacy = RECON_DATA_ROOT / case_name / LEGACY_LABEL_NAME
    if legacy.is_file():
        return legacy, 2221.0
    raise FileNotFoundError(
        f"Neither {REFINED_LABEL_NAME} nor {LEGACY_LABEL_NAME} exists for {case_name}"
    )


def dense_lge_topology(
    case_name: str, dense_lge_path: Path, expected_points: int
) -> tuple[np.ndarray, np.ndarray, dict[int, int], Path]:
    """Assign each dense LGE scar point to a 2-D GT connected component."""
    label_path, scar_value = reference_label_path(case_name)
    image = nib.load(str(label_path))
    data = np.asanyarray(image.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected a 3-D reference label, got {data.shape}")
    scar_mask = np.isclose(data, scar_value, atol=0.05, rtol=0.0)
    if not np.any(scar_mask):
        raise ValueError(f"Reference label contains no scar value {scar_value:g}")

    dense_lge = pv.read(str(dense_lge_path))
    if dense_lge.n_points != expected_points:
        raise ValueError(
            "Dense LGE/CINE scar point-count mismatch: "
            f"{dense_lge.n_points}/{expected_points}"
        )
    points_ras = np.asarray(dense_lge.points, dtype=float).copy()
    points_ras[:, :2] *= -1.0
    points_ijk = nib.affines.apply_affine(np.linalg.inv(image.affine), points_ras)
    point_slices = np.rint(points_ijk[:, 2]).astype(int)
    if np.any((point_slices < 0) | (point_slices >= data.shape[2])):
        raise ValueError("Some original scar points lie outside the reference slice range")

    component_ids = np.zeros(dense_lge.n_points, dtype=np.int32)
    component_counts: dict[int, int] = {}
    structure = np.ones((3, 3), dtype=np.uint8)
    inplane_vectors = np.asarray(image.affine[:3, :2], dtype=float)
    for k in np.unique(point_slices):
        labelled, count = connected_components(scar_mask[:, :, k], structure=structure)
        component_counts[int(k)] = int(count)
        if count == 0:
            raise ValueError(f"Mapped scar points correspond to reference slice {k} without scar")
        scar_pixels = np.argwhere(labelled > 0)
        # Use physical in-plane distances, important for anisotropic pixels.
        scar_xy_mm = scar_pixels @ inplane_vectors.T
        selected = np.flatnonzero(point_slices == k)
        point_xy_mm = points_ijk[selected, :2] @ inplane_vectors.T
        _, nearest = cKDTree(scar_xy_mm).query(point_xy_mm, k=1)
        component_ids[selected] = labelled[
            scar_pixels[nearest, 0], scar_pixels[nearest, 1]
        ]
        present = set(np.unique(component_ids[selected]).tolist())
        expected = set(range(1, count + 1))
        if present != expected:
            raise ValueError(
                f"Reference slice {k} has components {sorted(expected)}, but scar points cover {sorted(present)}"
            )
    return point_slices, component_ids, component_counts, label_path


def construct_refined_cloud(
    points_oriented: np.ndarray,
    layer_labels: np.ndarray,
    slice_indices: np.ndarray,
    component_ids: np.ndarray,
    component_counts: dict[int, int],
    resolution: float,
    radius_factor: float,
    boundary_smoothing_mm: float,
    random_density: float,
    random_seed: int,
    sigma_xy_mm: float | tuple[float, float],
    sigma_z_mm: float,
    slice_half_thickness_mm: float,
    threshold: float,
    edge_z_extension_mm: float | None = None,
    auto_edge_z_extension: bool = False,
    fallback_lge_spacing_mm: float = 10.5,
) -> tuple[
    list[tuple[int, np.ndarray]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
]:
    valid = layer_labels > 0
    points = points_oriented[valid]
    layers = layer_labels[valid]
    original_slices = slice_indices[valid]
    components = component_ids[valid]
    if not len(points):
        raise ValueError("Layered scar VTK contains no positive Scar_Layer points")

    sigma_xy = np.asarray(sigma_xy_mm, dtype=float)
    if sigma_xy.ndim == 0:
        sigma_x_mm = sigma_y_mm = float(sigma_xy)
    elif sigma_xy.size == 2:
        sigma_x_mm, sigma_y_mm = (float(value) for value in sigma_xy.ravel())
    else:
        raise ValueError("sigma_xy_mm must be a scalar or a (sigma_x, sigma_y) pair")
    if sigma_x_mm <= 0 or sigma_y_mm <= 0:
        raise ValueError("Gaussian sigma X and Y must be positive")

    unique_layers = np.unique(layers)
    layer_info = []
    for layer in unique_layers:
        selected = layers == layer
        layer_points = points[selected]
        layer_slice_values = original_slices[selected]
        layer_components = components[selected]
        if np.any(layer_slice_values < 0):
            raise ValueError(f"Layer {layer} contains invalid LGE_Slice_Index values")
        slice_index = int(np.rint(np.median(layer_slice_values)))
        if not np.all(layer_slice_values == slice_index):
            raise ValueError(f"Layer {layer} maps to more than one original LGE slice")
        expected_components = set(range(1, component_counts[slice_index] + 1))
        present_components = set(np.unique(layer_components).tolist())
        if present_components != expected_components:
            raise ValueError(
                f"Slice {slice_index}: expected topology components {sorted(expected_components)}, "
                f"got {sorted(present_components)}"
            )
        layer_info.append(
            (
                slice_index,
                float(np.median(layer_points[:, 2])),
                layer_points[:, :2],
                layer_components,
                int(layer),
            )
        )
    layer_info.sort(key=lambda item: item[0])

    lower_edge_extension = edge_z_extension_mm
    upper_edge_extension = edge_z_extension_mm
    if auto_edge_z_extension:
        if len(layer_info) >= 2:
            source_indices = np.asarray([item[0] for item in layer_info], dtype=float)
            mapped_z = np.asarray([item[1] for item in layer_info], dtype=float)
            index_steps = np.diff(source_indices)
            z_steps = np.diff(mapped_z)
            if np.any(index_steps <= 0) or np.any(np.abs(z_steps) <= 1e-6):
                raise ValueError("Cannot estimate mapped LGE spacing from layer centres")
            step_signs = np.sign(z_steps)
            if not np.all(step_signs == step_signs[0]):
                raise ValueError("Mapped LGE layer centres are not monotonic in oriented Z")
            # A terminal positive layer can be locally distorted after mapping
            # into CINE space (occasionally two adjacent medians are almost
            # coincident).  A terminal-pair estimate would then collapse one
            # cosine window.  Use the median physical centre spacing per LGE
            # index step across all available positive layers.  This remains
            # case-specific while being robust to a bad terminal pair.
            mapped_spacings = np.abs(z_steps / index_steps)
            robust_spacing = float(np.median(mapped_spacings))
            if not np.isfinite(robust_spacing) or robust_spacing <= 1e-6:
                robust_spacing = fallback_lge_spacing_mm
            lower_edge_extension = robust_spacing
            upper_edge_extension = robust_spacing
        else:
            lower_edge_extension = fallback_lge_spacing_mm
            upper_edge_extension = fallback_lge_spacing_mm

        print(
            "  Edge taper from mapped LGE spacing: "
            f"lower={lower_edge_extension:.4f} mm, "
            f"upper={upper_edge_extension:.4f} mm"
        )

    margin = max(3.0 * sigma_x_mm, 3.0 * sigma_y_mm, 2.0 * resolution)
    x_min = min(np.min(item[2][:, 0]) for item in layer_info) - margin
    x_max = max(np.max(item[2][:, 0]) for item in layer_info) + margin
    y_min = min(np.min(item[2][:, 1]) for item in layer_info) - margin
    y_max = max(np.max(item[2][:, 1]) for item in layer_info) + margin
    z_min = min(item[1] for item in layer_info) - 3.0 * sigma_z_mm
    z_max = max(item[1] for item in layer_info) + 3.0 * sigma_z_mm
    xs = np.arange(x_min, x_max + 0.5 * resolution, resolution)
    ys = np.arange(y_min, y_max + 0.5 * resolution, resolution)
    zs = np.arange(z_min, z_max + 0.5 * resolution, resolution)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    query_xy = np.column_stack((xx.ravel(), yy.ravel()))
    volume = np.zeros((len(xs), len(ys), len(zs)), dtype=np.float32)
    rng = np.random.default_rng(random_seed)

    # Adjacent scar-bearing physical slices share the interval between their
    # centres equally.  On a side without scar in the neighbouring physical
    # slice (including a gap inside the stack), copy only one half of the
    # 8.5-mm slice thickness.  Thus we connect consecutive scar slices without
    # incorrectly bridging across a slice that contains no scar.
    layer_centres = np.asarray([item[1] for item in layer_info], dtype=float)
    source_slices = np.asarray([item[0] for item in layer_info], dtype=int)
    if len(layer_centres) == 1:
        support_bounds = [
            (
                layer_centres[0] - slice_half_thickness_mm,
                layer_centres[0] + slice_half_thickness_mm,
            )
        ]
    else:
        centre_steps = np.diff(layer_centres)
        if np.any(np.abs(centre_steps) <= 1e-6) or not np.all(
            np.sign(centre_steps) == np.sign(centre_steps[0])
        ):
            raise ValueError("Scar-layer centres must be strictly monotonic in oriented Z")
        direction = float(np.sign(centre_steps[0]))
        midpoints = 0.5 * (layer_centres[:-1] + layer_centres[1:])
        support_bounds = []
        for layer_index, centre in enumerate(layer_centres):
            first_boundary = (
                midpoints[layer_index - 1]
                if layer_index > 0
                and source_slices[layer_index] - source_slices[layer_index - 1] == 1
                else centre - direction * slice_half_thickness_mm
            )
            second_boundary = (
                midpoints[layer_index]
                if layer_index < len(layer_centres) - 1
                and source_slices[layer_index + 1] - source_slices[layer_index] == 1
                else centre + direction * slice_half_thickness_mm
            )
            support_bounds.append(
                (min(first_boundary, second_boundary), max(first_boundary, second_boundary))
            )
    print(
        "  Connected copy support widths: "
        + ", ".join(
            f"L{int(info[4])}={upper - lower:.4f} mm"
            for info, (lower, upper) in zip(layer_info, support_bounds)
        )
    )

    layer_planes: list[tuple[int, int, np.ndarray]] = []
    random_layer_clouds: list[np.ndarray] = []
    random_layer_labels: list[np.ndarray] = []
    boundary_clouds: list[tuple[int, np.ndarray]] = []
    for layer_position, (
        original_slice, z_value, points_xy, point_components, layer_value
    ) in enumerate(layer_info):
        plane = np.zeros((len(xs), len(ys)), dtype=np.float32)
        for component_id in range(1, component_counts[original_slice] + 1):
            component_points = points_xy[point_components == component_id]
            spacing = layer_spacing(component_points, fallback=resolution)
            support_radius = max(resolution, spacing * radius_factor)
            distances, _ = cKDTree(component_points).query(query_xy, k=1)
            raw_support = (distances <= support_radius).reshape(len(xs), len(ys))
            closing_iterations = max(
                1, int(np.ceil(support_radius / resolution * 0.5))
            )
            closed_support = binary_closing(
                raw_support, iterations=closing_iterations
            )
            component_mask = closed_support if np.any(closed_support) else raw_support
            component_mask = binary_fill_holes(component_mask)
            smoothed = gaussian_filter(
                component_mask.astype(np.float32),
                sigma=boundary_smoothing_mm / resolution,
                mode="constant",
                cval=0.0,
            )
            peak = float(np.max(smoothed))
            cutoff = 0.5 if peak >= 0.5 else 0.5 * peak
            component_mask = smoothed >= cutoff
            if cutoff < 0.5:
                print(
                    f"  [tiny-component compatibility] LGE slice "
                    f"{original_slice}, component {component_id}, "
                    f"peak={peak:.4f}"
                )
            if not np.any(component_mask):
                continue
            component_boundary = boundary_points_from_mask(
                component_mask, xs, ys, z_value
            )
            if not component_boundary:
                print(
                    f"  [component without contour skipped] LGE slice "
                    f"{original_slice}, component {component_id}"
                )
                continue
            boundary_clouds.extend(
                (layer_value, curve) for curve in component_boundary
            )
            plane = np.maximum(plane, component_mask.astype(np.float32))
        z_index = int(np.argmin(np.abs(zs - z_value)))

        # Uniform random points are for a faithful, non-grid-like visualization
        # of the dense planar region. The full binary plane, not these random
        # samples, is used by interpolation and Gaussian refinement below.
        inside_indices = np.argwhere(plane > 0)
        if not len(inside_indices):
            print(
                f"  [empty layer skipped] LGE slice {original_slice}, "
                f"Scar_Layer {layer_value}"
            )
            continue
        area_mm2 = len(inside_indices) * resolution**2
        sample_count = max(len(points_xy), int(np.ceil(area_mm2 * random_density)))
        chosen = inside_indices[rng.integers(0, len(inside_indices), size=sample_count)]
        jitter = rng.uniform(-0.5 * resolution, 0.5 * resolution, size=(sample_count, 2))
        sampled_xy = np.column_stack((xs[chosen[:, 0]], ys[chosen[:, 1]])) + jitter
        sampled_z = np.full((sample_count, 1), z_value)
        random_layer_clouds.append(np.column_stack((sampled_xy, sampled_z)))
        random_layer_labels.append(
            np.full(sample_count, layer_value, dtype=np.int32)
        )
        support_lower, support_upper = support_bounds[layer_position]
        supported_z = np.flatnonzero(
            (zs >= support_lower - 1e-6) & (zs <= support_upper + 1e-6)
        )
        if not len(supported_z):
            supported_z = np.asarray([z_index])
        for supported_index in supported_z:
            volume[:, :, supported_index] = np.maximum(
                volume[:, :, supported_index], plane
            )
        layer_planes.append((original_slice, z_index, plane))

    def volume_points(field: np.ndarray, cutoff: float) -> tuple[np.ndarray, np.ndarray]:
        indices = np.argwhere(field > cutoff)
        points = np.column_stack(
            (xs[indices[:, 0]], ys[indices[:, 1]], zs[indices[:, 2]])
        )
        return points, field[indices[:, 0], indices[:, 1], indices[:, 2]]

    # Reproducible uniformly random visualization of the smooth planar regions.
    densified_layer_cloud = np.vstack(random_layer_clouds)
    densified_layer_labels = np.concatenate(random_layer_labels)

    # Stage 1: adaptive copied supports. Exposed sides extend by 4.25 mm,
    # while consecutive scar slices meet at adjacent-centre midpoints.
    support_cloud, support_values = volume_points(volume, 0.05)

    # Stage 2: retain the original 9.1 linear interpolation of the two planar
    # masks on the shared XY grid. It is written over the already connected
    # copy field and is orientation agnostic in oriented Z.
    for first, second in zip(layer_planes[:-1], layer_planes[1:]):
        slice_a, z_a, plane_a = first
        slice_b, z_b, plane_b = second
        if slice_b - slice_a != 1 or abs(z_b - z_a) <= 1:
            continue
        z_step = 1 if z_b > z_a else -1
        for z_index in range(z_a + z_step, z_b, z_step):
            weight = (z_index - z_a) / (z_b - z_a)
            interpolated = (1.0 - weight) * plane_a + weight * plane_b
            volume[:, :, z_index] = np.maximum(
                volume[:, :, z_index], interpolated
            )

    interpolated_cloud, interpolation_values = volume_points(volume, 0.05)

    sigma_pixels = np.asarray(
        [sigma_x_mm / resolution, sigma_y_mm / resolution, sigma_z_mm / resolution]
    )
    smooth = gaussian_filter(volume, sigma=sigma_pixels, mode="constant", cval=0.0)
    if lower_edge_extension is not None and upper_edge_extension is not None:
        # Keep Gaussian blending between measured layers. Outside the outermost
        # layer centres, smoothly taper the probability with a compact-support
        # raised-cosine window. Both ends have zero slope, avoiding the flat,
        # discontinuous end face produced by a hard Z mask.
        layer_z = np.asarray([item[1] for item in layer_info], dtype=float)
        lower_edge = float(np.min(layer_z))
        upper_edge = float(np.max(layer_z))
        edge_envelope = np.ones(len(zs), dtype=np.float32)
        if lower_edge_extension == 0 or upper_edge_extension == 0:
            edge_envelope[(zs < lower_edge) | (zs > upper_edge)] = 0.0
        else:
            lower_distance = np.maximum(0.0, lower_edge - zs)
            upper_distance = np.maximum(0.0, zs - upper_edge)
            lower_fading = (lower_distance > 0.0) & (
                lower_distance < lower_edge_extension
            )
            upper_fading = (upper_distance > 0.0) & (
                upper_distance < upper_edge_extension
            )
            edge_envelope[lower_distance >= lower_edge_extension] = 0.0
            edge_envelope[upper_distance >= upper_edge_extension] = 0.0
            edge_envelope[lower_fading] = 0.5 * (
                1.0
                + np.cos(
                    np.pi * lower_distance[lower_fading] / lower_edge_extension
                )
            )
            edge_envelope[upper_fading] = 0.5 * (
                1.0
                + np.cos(
                    np.pi * upper_distance[upper_fading] / upper_edge_extension
                )
            )
        smooth *= edge_envelope[np.newaxis, np.newaxis, :]
    diffusion_cutoff = max(1e-4, 0.1 * threshold)
    diffusion_cloud, diffusion_values = volume_points(smooth, diffusion_cutoff)
    indices = np.argwhere(smooth > threshold)
    if not len(indices):
        raise ValueError(
            "No refined scar voxels remain after Gaussian diffusion and thresholding; "
            f"pre-Gaussian max={float(np.max(volume)):.6f}, "
            f"post-Gaussian max={float(np.max(smooth)):.6f}, threshold={threshold:.6f}"
        )
    cloud = np.column_stack((xs[indices[:, 0]], ys[indices[:, 1]], zs[indices[:, 2]]))
    if lower_edge_extension is not None and upper_edge_extension is not None:
        final_lower_extension = max(0.0, lower_edge - float(np.min(cloud[:, 2])))
        final_upper_extension = max(0.0, float(np.max(cloud[:, 2])) - upper_edge)
        print(
            f"  Final binary scar Z extension at threshold {threshold:g}: "
            f"lower={final_lower_extension:.4f} mm, "
            f"upper={final_upper_extension:.4f} mm"
        )
    return (
        boundary_clouds,
        densified_layer_cloud,
        densified_layer_labels,
        support_cloud,
        support_values,
        interpolated_cloud,
        interpolation_values,
        diffusion_cloud,
        diffusion_values,
        cloud,
        len(unique_layers),
        int(np.prod(volume.shape)),
    )


def lv_endocardial_geometry(
    target: pv.PolyData,
    normal_neighbours: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate smooth outward LV-endo normals from local PCA tangent planes."""
    if SURFACE_ARRAY not in target.point_data:
        raise KeyError(f"Target mesh lacks point-data array {SURFACE_ARRAY}")
    endo_indices = np.flatnonzero(
        np.isclose(np.asarray(target.point_data[SURFACE_ARRAY]), LV_ENDO_VALUE)
    )
    if not len(endo_indices):
        raise ValueError(f"No target points have {SURFACE_ARRAY} == {LV_ENDO_VALUE}")

    endo_points = np.asarray(target.points, dtype=float)[endo_indices]
    if len(endo_points) < 3:
        raise ValueError("At least three LV endocardial points are required")

    # Fit one tangent plane using only nearby LV-endocardial points. The
    # eigenvector with the smallest covariance eigenvalue is perpendicular to
    # that local surface and is substantially smoother than normals computed
    # across the complete multi-surface cardiac mesh.
    neighbour_count = min(max(3, normal_neighbours), len(endo_points))
    neighbour_ids = cKDTree(endo_points).query(
        endo_points, k=neighbour_count
    )[1]
    endo_normals = np.zeros_like(endo_points)
    valid_normals = np.zeros(len(endo_points), dtype=bool)
    for local_index, neighbours in enumerate(neighbour_ids):
        neighbourhood = endo_points[np.atleast_1d(neighbours)]
        centered = neighbourhood - np.mean(neighbourhood, axis=0)
        covariance = centered.T @ centered
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        normal = eigenvectors[:, int(np.argmin(eigenvalues))]
        length = np.linalg.norm(normal)
        if np.all(np.isfinite(normal)) and length > 1e-8:
            endo_normals[local_index] = normal / length
            valid_normals[local_index] = True

    # PCA normals have an arbitrary sign. For the LV endocardium, the direction
    # away from the cavity centre points from blood pool into myocardium.
    cavity_center = np.mean(endo_points, axis=0)
    radial = endo_points - cavity_center
    inward = (
        np.einsum("ij,ij->i", endo_normals, radial) < 0.0
    ) & valid_normals
    endo_normals[inward] *= -1.0
    return endo_indices, endo_points, endo_normals, valid_normals


def map_to_endocardium(
    target: pv.PolyData,
    cloud_oriented: np.ndarray,
    basis: np.ndarray,
    average_edge: float,
    cylinder_length: float,
) -> tuple[np.ndarray, int, int]:
    endo_indices, endo_points, endo_normals, valid_normals = (
        lv_endocardial_geometry(target)
    )
    endo_points = endo_points @ basis
    endo_normals = endo_normals @ basis

    radius = average_edge / 2.0
    broad_radius = float(np.hypot(radius, cylinder_length))
    tree = cKDTree(cloud_oriented)
    candidates = tree.query_ball_point(endo_points, r=broad_radius)
    scar = np.zeros(target.n_points, dtype=np.uint8)
    for local_index, candidate_ids in enumerate(candidates):
        if not candidate_ids or not valid_normals[local_index]:
            continue
        candidate_points = cloud_oriented[np.asarray(candidate_ids, dtype=int)]
        displacement = candidate_points - endo_points[local_index]
        axial = displacement @ endo_normals[local_index]
        radial_squared = np.maximum(
            0.0, np.sum(displacement**2, axis=1) - axial**2
        )
        inside = (
            (axial >= 0.0)
            & (axial <= cylinder_length)
            & (radial_squared <= radius**2)
        )
        if np.any(inside):
            scar[endo_indices[local_index]] = 1
    return scar, int(np.count_nonzero(scar)), len(endo_indices)


def display_sample(points: np.ndarray, maximum: int = 150_000) -> np.ndarray:
    if len(points) <= maximum:
        return points
    indices = np.linspace(0, len(points) - 1, maximum).astype(int)
    return points[indices]


def display_sample_with_values(
    points: np.ndarray, values: np.ndarray, maximum: int = 150_000
) -> tuple[np.ndarray, np.ndarray]:
    if len(points) <= maximum:
        return points, values
    indices = np.linspace(0, len(points) - 1, maximum).astype(int)
    return points[indices], values[indices]


def smooth_closed_curve(points: np.ndarray) -> pv.PolyData:
    """Create a densely sampled closed spline from an ordered contour."""
    closed = np.vstack((points, points[0]))
    sample_count = min(2000, max(120, 3 * len(points)))
    return pv.Spline(closed, sample_count)


def farthest_point_sample(points: np.ndarray, maximum: int) -> np.ndarray:
    """Select a deterministic, spatially well-distributed point subset."""
    if len(points) <= maximum:
        return np.arange(len(points), dtype=int)

    # Start at the candidate farthest from the cloud centre. Each subsequent
    # point maximises its minimum distance to the already selected set.
    center = np.mean(points, axis=0)
    first = int(np.argmax(np.linalg.norm(points - center, axis=1)))
    selected = [first]
    minimum_squared_distance = np.sum((points - points[first]) ** 2, axis=1)
    for _ in range(1, maximum):
        next_index = int(np.argmax(minimum_squared_distance))
        selected.append(next_index)
        squared_distance = np.sum((points - points[next_index]) ** 2, axis=1)
        minimum_squared_distance = np.minimum(
            minimum_squared_distance, squared_distance
        )
    return np.asarray(selected, dtype=int)


def sampled_normal_cylinders(
    target_oriented: pv.PolyData,
    scar_label: np.ndarray,
    average_edge: float,
    cylinder_length: float,
    maximum: int = 8,
) -> tuple[list[pv.PolyData], np.ndarray, np.ndarray]:
    """Build normal-search cylinders sampled inside, away from scar edges."""
    endo_indices, endo_points, endo_normals, valid_normals = (
        lv_endocardial_geometry(target_oriented)
    )
    candidate_local = np.flatnonzero(
        (scar_label[endo_indices] == 1) & valid_normals
    )
    if not len(candidate_local):
        candidate_local = np.flatnonzero(valid_normals)

    # Prefer the interior of the mapped scar. Distance to the nearest non-scar
    # endocardial node is a physical edge-clearance measure. Retain only the
    # deepest 35% (but never fewer than the requested display count), leaving
    # an explicit unsampled margin around the scar boundary.
    non_scar_local = np.flatnonzero(
        (scar_label[endo_indices] == 0) & valid_normals
    )
    if len(non_scar_local) and np.any(scar_label[endo_indices[candidate_local]] == 1):
        edge_clearance = cKDTree(endo_points[non_scar_local]).query(
            endo_points[candidate_local], k=1
        )[0]
        interior_count = min(
            len(candidate_local),
            max(maximum, int(np.ceil(0.35 * len(candidate_local)))),
        )
        deepest = np.argsort(edge_clearance)[-interior_count:]
        candidate_local = candidate_local[deepest]

    sample_ids = farthest_point_sample(endo_points[candidate_local], maximum)
    candidate_local = candidate_local[sample_ids]
    origins = endo_points[candidate_local]
    normals = endo_normals[candidate_local]
    cylinders = [
        pv.Cylinder(
            # PyVista defines a cylinder by its centre. Offset half its length
            # so the base, rather than the midpoint, lies on the endocardium.
            center=origin + 0.5 * cylinder_length * normal,
            direction=normal,
            radius=average_edge / 2.0,
            height=cylinder_length,
            resolution=16,
            capping=True,
        )
        for origin, normal in zip(origins, normals)
    ]
    return cylinders, origins, normals


def save_shared_probability_colorbar(
    output_path: Path, colors: list[str]
) -> None:
    """Save the stage-value colour bar as a standalone SVG."""
    figure = Figure(figsize=(5.2, 0.9))
    FigureCanvasSVG(figure)
    axis = figure.add_axes((0.08, 0.48, 0.84, 0.24))
    colorbar = ColorbarBase(
        axis,
        cmap=ListedColormap(colors),
        norm=Normalize(vmin=0.0, vmax=1.0),
        orientation="horizontal",
        ticks=np.linspace(0.0, 1.0, 6),
    )
    colorbar.set_label("Normalized stage value (d-f)", fontsize=10)
    colorbar.ax.tick_params(labelsize=9)
    figure.savefig(
        output_path,
        format="svg",
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.04,
    )


def show_publication_figure(
    layered_points: np.ndarray,
    layer_labels: np.ndarray,
    boundary_curves: list[tuple[int, np.ndarray]],
    densified_cloud: np.ndarray,
    densified_layer_labels: np.ndarray,
    support_cloud: np.ndarray,
    support_values: np.ndarray,
    interpolated_cloud: np.ndarray,
    interpolation_values: np.ndarray,
    diffusion_cloud: np.ndarray,
    diffusion_values: np.ndarray,
    refined_cloud: np.ndarray,
    target_oriented: pv.PolyData,
    scar_label: np.ndarray,
    average_edge: float,
    cylinder_length: float,
    slice_half_thickness: float,
    visual_resolution: float,
    case_name: str,
    interactive: bool,
) -> None:
    scar_red = "#A83A3A"
    probability_cmap = ["#F3E9DE", "#D9AA8F", "#C2675A", "#8F2635"]
    anatomy_gray = "#A7ADB4"
    text_color = "#20252B"
    layer_palette = (
        "#315B7D", "#B6754D", "#56806A", "#755F86",
        "#A75D68", "#477C7A", "#9A7A49", "#626D78",
    )
    unique_layers = np.unique(layer_labels)
    layer_colors = {
        int(layer): layer_palette[index % len(layer_palette)]
        for index, layer in enumerate(unique_layers)
    }
    plotter = pv.Plotter(
        shape=(2, 3),
        window_size=(2100, 1400),
        border=False,
        off_screen=not interactive,
    )
    plotter.set_background("white")

    def begin_panel(panel: int, title: str, mesh_opacity: float = 0.10) -> None:
        plotter.subplot(panel // 3, panel % 3)
        plotter.add_text(title, font_size=9, color=text_color)
        plotter.add_mesh(
            target_oriented,
            style="wireframe",
            color=anatomy_gray,
            opacity=mesh_opacity,
            line_width=0.8,
        )
        plotter.add_axes(xlabel="X", ylabel="Y", zlabel="Z")
        plotter.view_isometric()

    def add_layered_points(
        points: np.ndarray,
        labels: np.ndarray,
        point_size: float,
        opacity: float,
    ) -> None:
        for layer in unique_layers:
            selected = labels == layer
            if not np.any(selected):
                continue
            plotter.add_mesh(
                pv.PolyData(display_sample(points[selected], maximum=40_000)),
                color=layer_colors[int(layer)],
                point_size=point_size,
                opacity=opacity,
                render_points_as_spheres=True,
            )

    def add_scalar_cloud(
        points: np.ndarray,
        values: np.ndarray,
        scalar_name: str,
        maximum_opacity: float,
        opacity_power: float | None = None,
        opaque_at_value: float = 1.0,
        cmap: object = probability_cmap,
    ) -> None:
        sampled_points, sampled_values = display_sample_with_values(points, values)
        cloud = pv.PolyData(sampled_points)
        cloud.point_data[scalar_name] = sampled_values
        opacity: float | np.ndarray
        if opacity_power is None:
            opacity = maximum_opacity
        else:
            # Low-valued support should not form an opaque grey-white fog over
            # the measured scar.  A quadratic transfer makes weak values
            # almost transparent while retaining strong interpolated/diffused
            # regions at the requested maximum opacity.
            normalized = np.clip(sampled_values / opaque_at_value, 0.0, 1.0)
            opacity = maximum_opacity * normalized**opacity_power
        plotter.add_mesh(
            cloud,
            scalars=scalar_name,
            cmap=cmap,
            clim=(0.0, 1.0),
            point_size=2.4,
            opacity=opacity,
            render_points_as_spheres=True,
            show_scalar_bar=False,
        )

    begin_panel(0, "(a) Original layered scar")
    add_layered_points(layered_points, layer_labels, point_size=3.0, opacity=1.0)

    begin_panel(1, "(c) Within-layer densification")
    add_layered_points(
        densified_cloud,
        densified_layer_labels,
        point_size=3.2,
        opacity=0.52,
    )

    begin_panel(
        2,
        "(d) Connected copy support (4.25-mm outer caps)",
    )
    add_scalar_cloud(support_cloud, support_values, "Connected copy support", 0.52)

    begin_panel(3, "(g) Diffusion threshold result")
    plotter.add_mesh(
        pv.PolyData(display_sample(refined_cloud)),
        color=scar_red,
        point_size=2.5,
        opacity=0.075,
        render_points_as_spheres=True,
    )

    begin_panel(4, f"(h) Outward-normal cylindrical search ({cylinder_length:g} mm)")
    plotter.add_mesh(
        pv.PolyData(display_sample(refined_cloud, 80_000)),
        color=scar_red,
        opacity=0.075,
        point_size=1.8,
        render_points_as_spheres=True,
    )
    cylinders, cylinder_origins, cylinder_normals = sampled_normal_cylinders(
        target_oriented, scar_label, average_edge, cylinder_length
    )
    for cylinder in cylinders:
        plotter.add_mesh(
            cylinder, color="#5B8FA8", opacity=0.20,
            show_edges=True, edge_color="#28536A", line_width=0.8,
        )
    for origin, normal in zip(cylinder_origins, cylinder_normals):
        plotter.add_mesh(
            pv.Arrow(
                start=origin,
                direction=normal,
                scale=1.30 * cylinder_length,
                tip_length=0.18,
                tip_radius=0.065,
                shaft_radius=0.017,
            ),
            color="#173F5F",
            opacity=0.95,
        )
    if len(cylinder_origins):
        plotter.add_mesh(
            pv.PolyData(cylinder_origins),
            color="#00A087",
            point_size=12.0,
            render_points_as_spheres=True,
        )

    begin_panel(5, "(i) Refined scar mapped to LV endocardium")
    # Retain only a restrained trace of the measured layered scar for spatial
    # context; the refined volumetric cloud is intentionally absent here.
    add_layered_points(layered_points, layer_labels, point_size=3.0, opacity=1.0)
    mapped_indices = np.flatnonzero(scar_label == 1)
    if len(mapped_indices):
        plotter.add_mesh(
            pv.PolyData(target_oriented.points[mapped_indices]),
            color="#8F2635",
            point_size=7.0,
            opacity=1.0,
            render_points_as_spheres=True,
        )

    plotter.link_views()
    plotter.reset_camera()

    visual_dir = Path(__file__).resolve().parent / "Visual"
    svg_path = visual_dir / f"{case_name}_scar_reconstruction.svg"
    png_path = visual_dir / f"{case_name}_scar_reconstruction.png"

    def save_figure() -> None:
        visual_dir.mkdir(parents=True, exist_ok=True)
        plotter.save_graphic(str(svg_path))
        plotter.screenshot(str(png_path))
        print(f"Saved SVG: {svg_path}")
        print(f"Saved PNG: {png_path}")

    if interactive:
        plotter.add_key_event("F9", save_figure)
        print(
            "Adjust the linked 2x3 view, press F9 to save, "
            "then close the window."
        )
        plotter.show()
    else:
        plotter.show(auto_close=False)
        save_figure()
        plotter.close()


def process_case(case_folder: Path, args: argparse.Namespace) -> dict[str, object]:
    case_name = case_folder.name
    cine_path = case_folder / CINE_NAME
    dense_lge_path = OUTPUT_ROOT / case_name / DENSE_LGE_SCAR_NAME
    layered_path = OUTPUT_ROOT / case_name / LAYERED_SCAR_NAME
    target_path = unique_target_mesh(case_folder)
    for path in (cine_path, dense_lge_path, layered_path, target_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required file: {path}")

    image = nib.load(str(cine_path))
    basis = cine_orientation(np.asarray(image.affine, dtype=float))
    layered = pv.read(str(layered_path))
    for name in ("Scar_Layer", "LGE_Slice_Index"):
        if name not in layered.point_data:
            raise KeyError(f"Layered scar VTK lacks point-data array {name}")
    target = pv.read(str(target_path))
    average_edge = average_unique_edge_length(target)
    source_oriented = np.asarray(layered.points, dtype=float) @ basis
    layer_labels = np.asarray(layered.point_data["Scar_Layer"], dtype=int)
    positive = layer_labels > 0
    reference_slices, component_ids, component_counts, topology_label_path = dense_lge_topology(
        case_name, dense_lge_path, layered.n_points
    )
    (
        boundary_curves,
        densified_cloud,
        densified_layer_labels,
        support_cloud,
        support_values,
        interpolated_cloud,
        interpolation_values,
        diffusion_cloud,
        diffusion_values,
        cloud,
        layer_count,
        grid_voxels,
    ) = construct_refined_cloud(
        source_oriented,
        layer_labels,
        reference_slices,
        component_ids,
        component_counts,
        args.resolution,
        args.densify_radius_factor,
        args.boundary_smoothing,
        args.random_density,
        args.random_seed,
        average_edge / 2.0,
        args.sigma_z,
        args.slice_half_thickness,
        args.threshold,
        args.edge_z_extension,
        args.auto_edge_z_extension,
        args.lge_slice_spacing,
    )
    # Preserve measured scar evidence attenuated below the refinement threshold.
    mapping_cloud = np.vstack((cloud, source_oriented[positive]))
    scar, hits, endo_count = map_to_endocardium(
        target, mapping_cloud, basis, average_edge, args.cylinder_length
    )
    result = target.copy(deep=True)
    result.point_data[SCAR_ARRAY] = scar
    result.set_active_scalars(SCAR_ARRAY)
    output_path = OUTPUT_ROOT / case_name / args.output_name
    if args.save_vtk:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.save(str(output_path))
    if not args.no_visuals:
        target_oriented = target.copy(deep=True)
        target_oriented.points = np.asarray(target.points, dtype=float) @ basis
        show_publication_figure(
            source_oriented[positive],
            layer_labels[positive],
            boundary_curves,
            densified_cloud,
            densified_layer_labels,
            support_cloud,
            support_values,
            interpolated_cloud,
            interpolation_values,
            diffusion_cloud,
            diffusion_values,
            cloud,
            target_oriented,
            scar,
            average_edge,
            args.cylinder_length,
            args.slice_half_thickness,
            args.resolution,
            case_name,
            not args.no_interactive,
        )
    return {
        "case": case_name,
        "status": "OK",
        "input_scar_points": layered.n_points,
        "topology_reference": str(topology_label_path),
        "topology_components": int(sum(component_counts.values())),
        "topology_by_slice": ", ".join(
            f"slice {k}={count}" for k, count in sorted(component_counts.items())
        ),
        "scar_layers": layer_count,
        "refinement_grid_voxels": grid_voxels,
        "connected_support_voxels": len(support_cloud),
        "interpolated_volume_voxels": len(interpolated_cloud),
        "diffusion_display_voxels": len(diffusion_cloud),
        "refined_cloud_points": len(cloud),
        "mapping_candidate_points": len(mapping_cloud),
        "average_mesh_edge_mm": average_edge,
        "lv_endo_points": endo_count,
        "mapped_scar_points": hits,
        "mapped_fraction": hits / endo_count,
        "output": str(output_path) if args.save_vtk else "",
        "error": "",
    }


def main() -> None:
    args = parse_args()
    positive = (
        "resolution", "densify_radius_factor",
        "boundary_smoothing", "random_density",
        "sigma_z", "slice_half_thickness", "cylinder_length",
    )
    for name in positive:
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if not 0 < args.threshold < 1:
        raise ValueError("--threshold must be between 0 and 1")
    if args.edge_z_extension is not None and args.edge_z_extension < 0:
        raise ValueError("--edge-z-extension must be non-negative")
    if args.auto_edge_z_extension and args.edge_z_extension is not None:
        raise ValueError(
            "--auto-edge-z-extension cannot be combined with --edge-z-extension"
        )
    if args.lge_slice_spacing <= 0:
        raise ValueError("--lge-slice-spacing must be positive")
    if Path(args.output_name).name != args.output_name:
        raise ValueError("--output-name must be a filename, not a path")

    folder = find_case(args.case)
    print(f"Processing single case: {folder.name}")
    row = process_case(folder, args)
    print("\nSingle-case result")
    print(f"  Input sparse points: {row['input_scar_points']}")
    print(f"  Scar layers: {row['scar_layers']}")
    print(f"  GT topology components across slices: {row['topology_components']}")
    print(f"  GT topology by slice: {row['topology_by_slice']}")
    print(f"  GT topology reference: {row['topology_reference']}")
    print(f"  Refinement grid voxels: {row['refinement_grid_voxels']}")
    print(f"  Connected copy-support voxels: {row['connected_support_voxels']}")
    print(f"  Original linear-interpolation voxels: {row['interpolated_volume_voxels']}")
    print(
        "  Voxels added by linear interpolation: "
        f"{row['interpolated_volume_voxels'] - row['connected_support_voxels']}"
    )
    print(f"  Diffusion display voxels: {row['diffusion_display_voxels']}")
    print(f"  Refined cloud points: {row['refined_cloud_points']}")
    print(f"  Average target edge: {row['average_mesh_edge_mm']:.4f} mm")
    print(
        f"  Mapped LV endocardial nodes: {row['mapped_scar_points']}/"
        f"{row['lv_endo_points']} ({row['mapped_fraction']:.2%})"
    )
    if row["output"]:
        print(f"  Saved VTK: {row['output']}")
    else:
        print("  VTK not saved (use --save-vtk to save explicitly)")


if __name__ == "__main__":
    main()
