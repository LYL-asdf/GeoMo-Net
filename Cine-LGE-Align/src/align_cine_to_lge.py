"""Initial anatomical alignment followed by regularized non-rigid fitting."""

import json
from pathlib import Path

import numpy as np
import pyvista as pv
import torch
from scipy.spatial.transform import Rotation

from .auto_mirror import infer_auto_mirror
from .orientation import get_mask_vector, normalize, project_to_plane


def _initial_alignment(mesh: pv.PolyData, mask_path: Path, mirror: bool):
    target_long, target_septal, centroids = get_mask_vector(mask_path)
    points = np.asarray(mesh.points)
    lv_mask = (mesh.point_data["Ventricle_ID"] == 1) & (mesh.point_data["LV_Components"] == 1)
    septum_mask = (mesh.point_data["Ventricle_ID"] == 2) & (mesh.point_data["RV_Components"] == 1)
    lv_points, septum_points = points[lv_mask], points[septum_mask]
    if len(lv_points) == 0 or len(septum_points) == 0:
        raise ValueError("cine mesh is missing LV endocardium or RV septum labels")

    source_center = lv_points.mean(axis=0)
    _, _, vh = np.linalg.svd(lv_points - source_center)
    source_long = normalize(vh[0])
    projections = (lv_points - source_center) @ source_long
    low, high = projections.min(), projections.max()
    segment = (high - low) / 5.0

    def median_radius(start, end):
        selected = lv_points[(projections >= start) & (projections <= end)]
        vectors = selected - source_center
        if len(vectors) == 0:
            return 0.0
        return float(np.median(np.linalg.norm(vectors - (vectors @ source_long)[:, None] * source_long, axis=1)))

    if median_radius(low, low + segment) < median_radius(high - segment, high):
        source_long = -source_long
    source_septal = normalize(project_to_plane(septum_points.mean(axis=0) - source_center, source_long))
    source_normal = normalize(np.cross(source_long, source_septal))
    reflection = np.eye(3)
    if mirror:
        reflection = np.eye(3) - 2.0 * np.outer(source_normal, source_normal)
    reflected_long = reflection @ source_long
    reflected_septal = reflection @ source_septal

    cross = np.cross(reflected_long, target_long)
    dot = float(np.dot(reflected_long, target_long))
    rotation_a = np.eye(3)
    if np.linalg.norm(cross) > 1e-6:
        rotation_a = Rotation.from_rotvec(normalize(cross) * np.arccos(np.clip(dot, -1.0, 1.0))).as_matrix()
    elif dot < 0:
        helper = np.asarray([1.0, 0.0, 0.0]) if abs(reflected_long[0]) < 0.9 else np.asarray([0.0, 1.0, 0.0])
        rotation_a = Rotation.from_rotvec(normalize(np.cross(reflected_long, helper)) * np.pi).as_matrix()
    rotated_septal = rotation_a @ reflected_septal
    angle = np.arctan2(
        np.dot(target_long, np.cross(rotated_septal, target_septal)),
        np.dot(rotated_septal, target_septal),
    )
    rotation_b = Rotation.from_rotvec(target_long * angle).as_matrix()
    rotation_total = rotation_b @ rotation_a @ reflection
    translation = np.mean(centroids, axis=0) - rotation_total @ source_center
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3], transform[:3, 3] = rotation_total, translation
    aligned = mesh.copy()
    aligned.points = (rotation_total @ points.T).T + translation
    return transform, aligned


def _rotation_matrix(angles):
    cx, cy, cz = torch.cos(angles)
    sx, sy, sz = torch.sin(angles)
    zero, one = torch.zeros_like(cx), torch.ones_like(cx)
    rx = torch.stack([torch.stack([one, zero, zero]), torch.stack([zero, cx, -sx]), torch.stack([zero, sx, cx])])
    ry = torch.stack([torch.stack([cy, zero, sy]), torch.stack([zero, one, zero]), torch.stack([-sy, zero, cy])])
    rz = torch.stack([torch.stack([cz, -sz, zero]), torch.stack([sz, cz, zero]), torch.stack([zero, zero, one])])
    return rx @ ry @ rz


def _component_indices(mesh: pv.PolyData):
    labels = np.asarray(mesh.cell_data["Component_ID_Cell"])
    names = {"endo": 1, "epi": 2, "rv_sep": 3, "rv_fw": 4}
    result = {}
    for name, component_id in names.items():
        cell_ids = np.flatnonzero(labels == component_id)
        surface = mesh.extract_cells(cell_ids).extract_surface()
        result[name] = np.asarray(surface.point_data["original_identity"], dtype=np.int64)
        if len(result[name]) == 0:
            raise ValueError(f"cine mesh component {component_id} ({name}) is empty")
    return result


def _load_targets(path: Path):
    cloud = pv.read(path)
    for name in ("label", "RV_label"):
        if name not in cloud.point_data:
            raise ValueError(f"{path} is missing point array {name}")
    labels = np.asarray(cloud.point_data["label"])
    rv_labels = np.asarray(cloud.point_data["RV_label"])
    points = np.asarray(cloud.points)
    targets = {
        "epi": points[labels == 2],
        "endo": points[labels == 3],
        "rv_sep": points[(labels == 1) & (rv_labels == 1)],
        "rv_fw": points[(labels == 1) & (rv_labels == 2)],
    }
    empty = [name for name, values in targets.items() if len(values) == 0]
    if empty:
        raise ValueError(f"{path} has empty target components: {empty}")
    return targets


def _fit_nonrigid(
    vertices,
    faces,
    targets,
    indices,
    initial_rotation,
    initial_translation,
    device,
    outer_iters=200,
    inner_iters=100,
):
    requested = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {requested}")
    torch_device = torch.device(requested)

    def tensor(values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=torch_device)

    template = tensor(np.asarray(vertices, dtype=np.float32))
    rotation0, translation0 = tensor(initial_rotation), tensor(initial_translation)
    target_tensors = {name: tensor(values) for name, values in targets.items()}
    index_tensors = {name: tensor(values, torch.long) for name, values in indices.items()}
    edges = []
    for face in faces:
        edges.extend(([face[0], face[1]], [face[1], face[2]], [face[2], face[0]]))
    edge_array = np.asarray(edges, dtype=np.int64)
    source, destination = tensor(edge_array[:, 0], torch.long), tensor(edge_array[:, 1], torch.long)
    with torch.no_grad():
        reference_lengths = (template[source] - template[destination]).norm(dim=1)

    displacement = torch.zeros_like(template, requires_grad=True)
    euler = torch.zeros(3, device=torch_device, requires_grad=True)
    translation_delta = torch.zeros(3, device=torch_device, requires_grad=True)
    log_scale = torch.zeros(1, device=torch_device, requires_grad=True)
    optimizer = torch.optim.Adam([displacement, euler, translation_delta, log_scale], lr=5e-3)
    phase1_end = outer_iters // 3

    for outer in range(outer_iters):
        laplacian_weight = 10.0 if outer > phase1_end else 50.0
        with torch.no_grad():
            scale = torch.exp(log_scale)
            rotation = _rotation_matrix(euler) @ rotation0
            world = scale * ((template + displacement) @ rotation.T) + translation0 + translation_delta
            correspondences = {}
            for name, target in target_tensors.items():
                nearest = torch.argmin(torch.cdist(world[index_tensors[name]], target), dim=1)
                correspondences[name] = target[nearest]
        for _ in range(inner_iters):
            optimizer.zero_grad()
            scale = torch.exp(log_scale)
            rotation = _rotation_matrix(euler) @ rotation0
            deformed = template + displacement
            world = scale * (deformed @ rotation.T) + translation0 + translation_delta
            data_loss = sum(
                (world[index_tensors[name]] - values).pow(2).sum(1).mean()
                for name, values in correspondences.items()
            )
            laplacian_loss = laplacian_weight * (displacement[source] - displacement[destination]).pow(2).sum(1).mean()
            displacement_loss = 1e-2 * displacement.pow(2).sum(1).mean()
            current_lengths = (deformed[source] - deformed[destination]).norm(dim=1)
            edge_loss = 2.0 * (current_lengths - reference_lengths).pow(2).mean()
            loss = data_loss + laplacian_loss + displacement_loss + edge_loss
            loss.backward()
            optimizer.step()
        print(f"outer {outer + 1:03d}/{outer_iters}: loss={loss.item():.6g} scale={scale.item():.5f}")

    with torch.no_grad():
        scale = torch.exp(log_scale)
        rotation = _rotation_matrix(euler) @ rotation0
        translation = translation0 + translation_delta
        fitted = (scale * ((template + displacement) @ rotation.T) + translation).cpu().numpy()
    similarity = np.eye(4, dtype=np.float64)
    similarity[:3, :3] = float(scale.cpu()) * rotation.cpu().numpy()
    similarity[:3, 3] = translation.cpu().numpy()
    return fitted, similarity


def resolve_mirror(mask_path: Path, mode: str, asset_root: Path, fallback: str = "error"):
    explicit_modes = {"mirrored": True, "true": True, "normal": False, "false": False}
    if mode in explicit_modes:
        selected = explicit_modes[mode]
        return selected, {
            "mode": mode,
            "accepted": True,
            "mirror": "mirrored" if selected else "normal",
            "selected_mirror": selected,
            "reason": f"explicit orientation={'mirrored' if selected else 'normal'}",
        }
    decision = infer_auto_mirror(mask_path, asset_root)
    decision["fallback"] = None
    if decision.get("accepted"):
        selected = decision.get("mirror") == "mirrored"
    elif fallback == "error":
        raise ValueError(
            "standalone auto-mirror confidence is insufficient; use "
            "--mirror-mode mirrored|normal or --mirror-fallback true|false. "
            f"Details: {decision}"
        )
    else:
        selected = fallback == "true"
        decision["fallback"] = fallback
        decision["fallback_reason"] = decision.get("reason")
    decision["selected_mirror"] = bool(selected)
    return bool(selected), decision


def align_cine_to_lge(
    cine_mesh_path: Path,
    mask_path: Path,
    target_points_path: Path,
    output_mesh_path: Path,
    output_transform_path: Path,
    mirror_log_path: Path,
    case: str,
    mirror_mode="mirrored",
    mirror_asset_root=None,
    mirror_fallback="error",
    device=None,
    outer_iters=200,
    inner_iters=100,
    overwrite=False,
):
    paths = [cine_mesh_path, mask_path, target_points_path]
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"missing alignment inputs: {missing}")
    if Path(output_mesh_path).exists() and Path(output_transform_path).exists() and not overwrite:
        return Path(output_mesh_path)
    mesh = pv.read(cine_mesh_path)
    required_points = {"Ventricle_ID", "LV_Components", "RV_Components", "original_identity"}
    if not required_points.issubset(mesh.point_data.keys()) or "Component_ID_Cell" not in mesh.cell_data:
        raise ValueError(f"{cine_mesh_path} is not a labelled fixed-topology cine mesh")
    if mirror_asset_root is None:
        raise ValueError("mirror_asset_root is required")
    mirror, decision = resolve_mirror(
        Path(mask_path), mirror_mode, Path(mirror_asset_root), fallback=mirror_fallback
    )
    decision["case"] = case
    Path(mirror_log_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(mirror_log_path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(decision, ensure_ascii=False, sort_keys=True) + "\n")

    transform0, _ = _initial_alignment(mesh, Path(mask_path), mirror)
    faces = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]
    fitted_points, similarity = _fit_nonrigid(
        np.asarray(mesh.points),
        faces,
        _load_targets(Path(target_points_path)),
        _component_indices(mesh),
        transform0[:3, :3],
        transform0[:3, 3],
        device,
        outer_iters=outer_iters,
        inner_iters=inner_iters,
    )
    fitted = mesh.copy()
    fitted.points = fitted_points
    component_indices = _component_indices(mesh)
    labelled_ids = np.unique(np.concatenate(list(component_indices.values())))
    fitted = fitted.extract_points(labelled_ids)
    Path(output_mesh_path).parent.mkdir(parents=True, exist_ok=True)
    fitted.save(output_mesh_path)
    np.savetxt(output_transform_path, similarity, fmt="%.8f")
    return Path(output_mesh_path)
