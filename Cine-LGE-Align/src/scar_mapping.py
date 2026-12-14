"""Conservative scar cleanup in LGE space and mapping to cine space."""

import json
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree


def _read_labelled_mesh(path: Path):
    mesh = pv.read(path)
    if "Component_ID_Cell" not in mesh.cell_data or "original_identity" not in mesh.point_data:
        raise ValueError(f"{path} is missing Component_ID_Cell or original_identity")
    return mesh


def _surface(mesh, component_id):
    cell_ids = np.flatnonzero(np.asarray(mesh.cell_data["Component_ID_Cell"]) == component_id)
    if len(cell_ids) == 0:
        raise ValueError(f"mesh has no component {component_id}")
    surface = mesh.extract_cells(cell_ids).extract_surface()
    identities = np.asarray(surface.point_data["original_identity"], dtype=np.int64)
    return surface, identities


def _cine_lookup(mesh):
    identities = np.asarray(mesh.point_data["original_identity"], dtype=np.int64)
    if len(np.unique(identities)) != len(identities):
        raise ValueError("cine mesh contains duplicate original_identity values")
    return {int(identity): np.asarray(mesh.points)[index] for index, identity in enumerate(identities)}


def _save_cloud(path: Path, points, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    cloud = pv.PolyData(np.asarray(points, dtype=np.float32).reshape(-1, 3))
    for name, values in arrays.items():
        cloud.point_data[name] = np.asarray(values)
    cloud.save(path)


def clean_and_map_scar(
    cine_mesh_path: Path,
    aligned_mesh_path: Path,
    scar_path: Path,
    clean_lge_path: Path,
    rejected_lge_path: Path,
    cine_scar_path: Path,
    qc_path: Path,
    residual_floor_mm=2.0,
    residual_wall_fraction=0.5,
    depth_margin=0.25,
    overwrite=False,
):
    outputs = [clean_lge_path, rejected_lge_path, cine_scar_path, qc_path]
    if all(Path(path).exists() for path in outputs) and not overwrite:
        return {"status": "skipped", "reason": "outputs exist"}
    scar = pv.read(scar_path)
    scar_points = np.asarray(scar.points, dtype=np.float64)
    if len(scar_points) == 0:
        raise ValueError(f"scar point cloud is empty: {scar_path}")
    cine = _read_labelled_mesh(Path(cine_mesh_path))
    aligned = _read_labelled_mesh(Path(aligned_mesh_path))
    endo, endo_ids = _surface(aligned, 1)
    epi, epi_ids = _surface(aligned, 2)
    endo_distance, endo_index = cKDTree(endo.points).query(scar_points)
    epi_distance, epi_index = cKDTree(epi.points).query(scar_points)
    del endo_distance, epi_distance
    point_endo = np.asarray(endo.points)[endo_index]
    point_epi = np.asarray(epi.points)[epi_index]
    wall_vector = point_epi - point_endo
    wall_length2 = np.sum(wall_vector * wall_vector, axis=1)
    wall_thickness = np.sqrt(wall_length2)
    raw_depth = np.sum((scar_points - point_endo) * wall_vector, axis=1) / np.maximum(wall_length2, 1e-8)
    clipped_depth = np.clip(raw_depth, 0.0, 1.0)
    projected = point_endo + clipped_depth[:, None] * wall_vector
    residual = np.linalg.norm(scar_points - projected, axis=1)
    threshold = np.maximum(float(residual_floor_mm), float(residual_wall_fraction) * wall_thickness)
    keep = (
        (wall_thickness > 1e-4)
        & (raw_depth >= -float(depth_margin))
        & (raw_depth <= 1.0 + float(depth_margin))
        & (residual <= threshold)
    )
    rejected = ~keep

    lookup = _cine_lookup(cine)
    try:
        cine_endo = np.asarray([lookup[int(identity)] for identity in endo_ids[endo_index[keep]]])
        cine_epi = np.asarray([lookup[int(identity)] for identity in epi_ids[epi_index[keep]]])
    except KeyError as exc:
        raise ValueError(f"aligned identity is missing from cine mesh: {exc}") from exc
    cine_points = cine_endo + clipped_depth[keep, None] * (cine_epi - cine_endo)

    source_index = np.arange(len(scar_points), dtype=np.int32)
    _save_cloud(
        Path(clean_lge_path), projected[keep], source_index=source_index[keep],
        transmural_depth=clipped_depth[keep].astype(np.float32),
        residual_mm=residual[keep].astype(np.float32),
    )
    _save_cloud(
        Path(rejected_lge_path), scar_points[rejected], source_index=source_index[rejected],
        raw_depth=raw_depth[rejected].astype(np.float32),
        residual_mm=residual[rejected].astype(np.float32),
    )
    _save_cloud(
        Path(cine_scar_path), cine_points, source_index=source_index[keep],
        transmural_depth=clipped_depth[keep].astype(np.float32),
    )
    qc = {
        "case": Path(scar_path).stem,
        "status": "success",
        "input_points": int(len(scar_points)),
        "kept_points": int(keep.sum()),
        "rejected_points": int(rejected.sum()),
        "kept_fraction": float(keep.mean()),
        "parameters": {
            "residual_floor_mm": float(residual_floor_mm),
            "residual_wall_fraction": float(residual_wall_fraction),
            "depth_margin": float(depth_margin),
        },
        "residual_mm": {
            "median": float(np.median(residual)),
            "p95": float(np.percentile(residual, 95)),
            "max": float(np.max(residual)),
        },
        "wall_thickness_mm": {
            "median": float(np.median(wall_thickness)),
            "p95": float(np.percentile(wall_thickness, 95)),
        },
    }
    Path(qc_path).parent.mkdir(parents=True, exist_ok=True)
    Path(qc_path).write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return qc
