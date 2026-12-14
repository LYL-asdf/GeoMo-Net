"""Convert registered VTK mesh sequences into Geomo-net input tensors."""

import argparse
import re
from pathlib import Path

import numpy as np
import torch
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from geomo_net.paths import configured_path


def read_mesh(path):
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.Update()
    mesh = reader.GetOutput()
    if not mesh.GetNumberOfPoints():
        raise ValueError(f"{path}: no mesh points found.")
    return mesh


def triangles(mesh, path):
    polygons = mesh.GetPolys()
    offsets = vtk_to_numpy(polygons.GetOffsetsArray())
    if len(offsets) < 2 or np.any(np.diff(offsets) != 3):
        raise ValueError(f"{path}: expected a triangular mesh.")
    return vtk_to_numpy(polygons.GetConnectivityArray()).reshape(-1, 3)


def point_array(mesh, name, required=True):
    array = mesh.GetPointData().GetArray(name)
    if array is None and not required:
        return None
    if array is None or array.GetNumberOfComponents() != 1:
        raise ValueError(f"Expected one scalar per vertex for {name}.")
    values = vtk_to_numpy(array)
    if len(values) != mesh.GetNumberOfPoints() or not np.isfinite(values).all():
        raise ValueError(f"Invalid point data for {name}.")
    return values


def process_case(case_dir):
    references = sorted(case_dir.glob("*_anatomy.vtk")) + sorted(
        case_dir.glob("*_3dscar_gd.vtk")
    )
    if len(references) != 1:
        raise ValueError(f"{case_dir}: expected exactly one anatomy mesh.")

    frames = {}
    for path in case_dir.glob("*.vtk"):
        match = re.search(r"_(\d{3})\.vtk$", path.name)
        if match:
            index = int(match.group(1))
            if index in frames:
                raise ValueError(f"{case_dir}: duplicate frame {index:03d}.")
            frames[index] = path
    indices = sorted(frames)
    if len(indices) != 25 or indices != list(range(indices[0], indices[0] + 25)):
        raise ValueError(f"{case_dir}: expected 25 consecutive numbered frames.")

    reference = read_mesh(references[0])
    faces = triangles(reference, references[0])
    endocardium = point_array(reference, "SurfaceLabel") == 2
    if not endocardium.any():
        raise ValueError(f"{case_dir}: no LV endocardial vertices (SurfaceLabel=2).")

    # Preserve the original directed edges and their multiplicities.
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = edges[endocardium[edges].all(axis=1)]
    if not len(edges):
        raise ValueError(f"{case_dir}: no LV endocardial edges.")
    vertex_map = np.cumsum(endocardium, dtype=np.int64) - 1
    edge_index = torch.from_numpy(vertex_map[edges].T.copy())

    position_frames = []
    for index in indices:
        path = frames[index]
        mesh = read_mesh(path)
        if (
            mesh.GetNumberOfPoints() != reference.GetNumberOfPoints()
            or not np.array_equal(triangles(mesh, path), faces)
        ):
            raise ValueError(f"{path}: mesh connectivity differs from the reference.")
        points = vtk_to_numpy(mesh.GetPoints().GetData())[endocardium]
        if not np.isfinite(points).all():
            raise ValueError(f"{path}: non-finite vertex coordinates.")
        position_frames.append(points)

    positions = torch.from_numpy(np.asarray(position_frames, dtype=np.float32))
    velocity = torch.zeros_like(positions)
    velocity[1:] = positions[1:] - positions[:-1]
    displacement = positions - positions[:1]

    source, target = edge_index
    edge_length = torch.linalg.vector_norm(
        positions[:, source] - positions[:, target], dim=-1
    )
    rest_length = edge_length[:1] + 1e-8
    edge_strain = (edge_length - rest_length) / rest_length
    node_strain = torch.zeros_like(positions[..., 0])
    node_strain.scatter_add_(1, source.expand(len(frames), -1), edge_strain)
    degree = torch.bincount(source, minlength=positions.size(1)).clamp_min(1)
    node_strain = (node_strain / degree).unsqueeze(-1)

    aha = point_array(reference, "AHA17_Label")[endocardium]
    if not np.isin(aha, np.arange(1, 18)).all():
        raise ValueError(f"{case_dir}: AHA labels must be integers from 1 to 17.")
    coordinates = np.stack(
        [
            point_array(reference, name)[endocardium]
            for name in ("Coord_Circumferential", "Coord_Longitudinal")
        ],
        axis=-1,
    )
    case = {
        "patient_id": case_dir.name,
        "features_dyn": torch.cat(
            (positions, velocity, displacement, node_strain), dim=-1
        ),
        "features_stat": torch.from_numpy(coordinates.astype(np.float32)),
        "y_aha_node": torch.from_numpy(aha.astype(np.int64)) - 1,
        "edge_index": edge_index,
    }
    scar = point_array(reference, "Scar_GT_Refined", required=False)
    if scar is not None:
        scar = scar[endocardium]
        if not np.isin(scar, [0, 1]).all():
            raise ValueError(f"{case_dir}: scar labels must be binary.")
        case["y_scar"] = torch.from_numpy(scar.astype(np.int64))
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=configured_path("preprocess_input"),
        help="Directory containing case folders",
    )
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=configured_path("preprocess_output"),
        help="Output .pth file",
    )
    args = parser.parse_args()

    folders = sorted(path for path in args.input_dir.iterdir() if path.is_dir())
    if not folders:
        parser.error("The input directory contains no case folders.")
    cases = [process_case(folder) for folder in folders]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cases, args.output)
    print(f"Saved {len(cases)} case(s) to {args.output}")


if __name__ == "__main__":
    main()
