"""Build the fixed-topology labelled cine mesh used by LGE registration."""

from pathlib import Path

import numpy as np
import pyvista as pv


INDEX_FILES = (
    "bridge_fix_index_tofull_sliced.txt",
    "LV-fw_sliced_pts.txt",
    "LV-fw_sliced_face.txt",
    "RV-sp_sliced_pts.txt",
    "RV-sp_sliced_face.txt",
    "RV-endo_sliced_pts.txt",
    "RV-endo_sliced_face.txt",
    "RV-fw_sliced_pts.txt",
    "RV-fw_sliced_face.txt",
    "LV-endo_sliced_pts.txt",
    "LV-endo_sliced_face.txt",
)


def validate_template_indices(index_dir: Path) -> None:
    missing = [name for name in INDEX_FILES if not (index_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing template-index files in {index_dir}: {missing}")


def _load_indices(path: Path) -> np.ndarray:
    return np.atleast_1d(np.loadtxt(path, dtype=np.int64))


def _load_faces(path: Path) -> np.ndarray:
    faces = np.loadtxt(path, dtype=np.int64)
    if faces.ndim == 1:
        faces = faces.reshape(1, -1)
    return faces


def _build_lv_epi(full_mesh_path: Path, index_dir: Path, num_layers: int = 5):
    fw_vertex_ids = _load_indices(index_dir / "LV-fw_sliced_pts.txt")
    fw_faces = _load_faces(index_dir / "LV-fw_sliced_face.txt")
    sp_vertex_ids = _load_indices(index_dir / "RV-sp_sliced_pts.txt")
    sp_faces = _load_faces(index_dir / "RV-sp_sliced_face.txt")

    full_mesh = pv.read(full_mesh_path)
    full_mesh.compute_normals(inplace=True)
    fw_points = np.asarray(full_mesh.points)[fw_vertex_ids]
    sp_points = np.asarray(full_mesh.points)[sp_vertex_ids]
    fw_global_to_local = {int(gid): i for i, gid in enumerate(fw_vertex_ids)}
    sp_global_to_local = {int(gid): i for i, gid in enumerate(sp_vertex_ids)}

    def finalize_faces(raw_faces, mapping, offset):
        faces = np.asarray(raw_faces, dtype=np.int64)
        if faces.shape[1] == 4:
            faces = faces[:, 1:]
        valid = np.all(np.isin(faces, list(mapping)), axis=1)
        faces = faces[valid]
        mapped = np.asarray([[mapping[int(v)] for v in face] for face in faces])
        return np.column_stack([np.full(len(mapped), 3), mapped + offset])

    fw_faces_local = finalize_faces(fw_faces, fw_global_to_local, 0)
    sp_offset = len(fw_points)
    sp_faces_local = finalize_faces(sp_faces, sp_global_to_local, sp_offset)

    bridge = _load_faces(index_dir / "bridge_fix_index_tofull_sliced.txt")
    bridge = np.roll(bridge, -32, axis=0)
    fw_bridge = [fw_global_to_local[int(gid)] for gid in bridge[:, 0]]
    sp_bridge = [sp_global_to_local[int(gid)] for gid in bridge[:, 1]]
    start_points = fw_points[fw_bridge]
    end_points = sp_points[sp_bridge]
    start_normals = np.asarray(full_mesh.point_normals)[fw_vertex_ids][fw_bridge]
    end_normals = np.asarray(full_mesh.point_normals)[sp_vertex_ids][sp_bridge]

    width = len(fw_bridge)
    rows = num_layers + 2
    t_values = np.linspace(0.0, 1.0, rows)
    patch_grid = []
    for p0, p1, n0, n1 in zip(start_points, end_points, start_normals, end_normals):
        vector = p1 - p0
        distance = np.linalg.norm(vector)
        tangent0 = vector - np.dot(vector, n0) * n0
        tangent1 = vector - np.dot(vector, n1) * n1
        if np.linalg.norm(tangent0) > 0:
            tangent0 = tangent0 / np.linalg.norm(tangent0) * distance * 0.5
        if np.linalg.norm(tangent1) > 0:
            tangent1 = tangent1 / np.linalg.norm(tangent1) * distance * 0.5
        line = [
            (2*t**3 - 3*t**2 + 1)*p0
            + (t**3 - 2*t**2 + t)*tangent0
            + (-2*t**3 + 3*t**2)*p1
            + (t**3 - t**2)*tangent1
            for t in t_values
        ]
        patch_grid.append(line)
    patch_grid = np.asarray(patch_grid)
    internal_points = np.vstack([patch_grid[:, row] for row in range(1, rows - 1)])
    all_points = np.vstack([fw_points, sp_points, internal_points]).astype(np.float32)
    patch_offset = len(fw_points) + len(sp_points)

    def vertex_id(row, column):
        if row == 0:
            return fw_bridge[column]
        if row == rows - 1:
            return sp_bridge[column] + sp_offset
        return patch_offset + (row - 1) * width + column

    patch_faces = []
    for row in range(rows - 1):
        for column in range(width - 1):
            v1 = vertex_id(row, column)
            v2 = vertex_id(row, column + 1)
            v3 = vertex_id(row + 1, column)
            v4 = vertex_id(row + 1, column + 1)
            patch_faces.extend(([3, v1, v2, v3], [3, v2, v4, v3]))

    all_faces = np.concatenate(
        [fw_faces_local.ravel(), sp_faces_local.ravel(), np.asarray(patch_faces).ravel()]
    )
    return all_points, all_faces


def _assemble_labelled_mesh(
    full_mesh_path: Path,
    index_dir: Path,
    lv_epi_points: np.ndarray,
    lv_epi_faces: np.ndarray,
) -> pv.PolyData:
    full_mesh = pv.read(full_mesh_path)
    rv_endo_points = _load_indices(index_dir / "RV-endo_sliced_pts.txt")
    rv_endo_faces = _load_faces(index_dir / "RV-endo_sliced_face.txt")
    rv_sp_points = _load_indices(index_dir / "RV-sp_sliced_pts.txt")
    rv_sp_faces = _load_faces(index_dir / "RV-sp_sliced_face.txt")
    rv_fw_points = _load_indices(index_dir / "RV-fw_sliced_pts.txt")
    rv_fw_faces = _load_faces(index_dir / "RV-fw_sliced_face.txt")
    lv_endo_points = _load_indices(index_dir / "LV-endo_sliced_pts.txt")
    lv_endo_faces = _load_faces(index_dir / "LV-endo_sliced_face.txt")

    source_ids = np.unique(
        np.concatenate([rv_endo_points, rv_sp_points, rv_fw_points, lv_endo_points])
    )
    source_points = np.asarray(full_mesh.points)[source_ids]
    global_to_new = {int(gid): i for i, gid in enumerate(source_ids)}

    def map_faces(raw_faces):
        faces = np.asarray(raw_faces)
        if faces.shape[1] == 4:
            faces = faces[:, 1:]
        mapped = np.asarray([[global_to_new[int(v)] for v in face] for face in faces])
        return np.column_stack([np.full(len(mapped), 3), mapped])

    face_groups = [
        map_faces(rv_endo_faces),
        map_faces(rv_sp_faces),
        map_faces(rv_fw_faces),
        map_faces(lv_endo_faces),
    ]
    epi_faces = np.asarray(lv_epi_faces).reshape(-1, 4).copy()
    epi_faces[:, 1:] += len(source_points)
    face_groups.append(epi_faces)

    mesh = pv.PolyData(
        np.vstack([source_points, lv_epi_points]),
        np.vstack(face_groups),
    )
    n_points = mesh.n_points
    ventricle = np.zeros(n_points, dtype=np.int32)
    lv_component = np.zeros(n_points, dtype=np.int32)
    rv_component = np.zeros(n_points, dtype=np.int32)
    for gid in rv_endo_points:
        ventricle[global_to_new[int(gid)]] = 2
    for gid in rv_sp_points:
        idx = global_to_new[int(gid)]
        ventricle[idx], rv_component[idx] = 2, 1
    for gid in rv_fw_points:
        idx = global_to_new[int(gid)]
        ventricle[idx], rv_component[idx] = 2, 2
    for gid in lv_endo_points:
        idx = global_to_new[int(gid)]
        ventricle[idx], lv_component[idx] = 1, 1
    ventricle[len(source_points):] = 1
    lv_component[len(source_points):] = 2
    mesh.point_data["Ventricle_ID"] = ventricle
    mesh.point_data["LV_Components"] = lv_component
    mesh.point_data["RV_Components"] = rv_component
    mesh.point_data["original_identity"] = np.arange(n_points, dtype=np.int32)

    lengths = np.cumsum([len(group) for group in face_groups])
    component = np.zeros(mesh.n_cells, dtype=np.int32)
    component[lengths[0]:lengths[1]] = 3
    component[lengths[1]:lengths[2]] = 4
    component[lengths[2]:lengths[3]] = 1
    component[lengths[3]:lengths[4]] = 2
    mesh.cell_data["Component_ID_Cell"] = component
    return mesh


def build_cine_mesh(
    raw_mesh_path: Path,
    index_dir: Path,
    output_path: Path,
    overwrite: bool = False,
) -> Path:
    """Reproduce the active NUH fixed-topology cine-mesh stage."""
    raw_mesh_path, index_dir, output_path = map(Path, (raw_mesh_path, index_dir, output_path))
    if output_path.exists() and not overwrite:
        return output_path
    if not raw_mesh_path.is_file():
        raise FileNotFoundError(raw_mesh_path)
    validate_template_indices(index_dir)
    lv_epi_points, lv_epi_faces = _build_lv_epi(raw_mesh_path, index_dir, num_layers=5)
    mesh = _assemble_labelled_mesh(raw_mesh_path, index_dir, lv_epi_points, lv_epi_faces)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.save(output_path)
    return output_path
