"""Generate a fictional registered mesh sequence with optional scar labels."""

import argparse
import math
import sys
from pathlib import Path

import vtk


def write_mesh(path, coordinates, faces, point_data):
    points = vtk.vtkPoints()
    for vertex in coordinates:
        points.InsertNextPoint(*vertex)
    polygons = vtk.vtkCellArray()
    for face in faces:
        polygons.InsertNextCell(3)
        for index in face:
            polygons.InsertCellPoint(index)
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(polygons)
    for name, values in point_data.items():
        array = vtk.vtkFloatArray()
        array.SetName(name)
        for value in values:
            array.InsertNextValue(value)
        mesh.GetPointData().AddArray(array)
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(mesh)
    if writer.Write() != 1:
        raise OSError(f"Failed to write {path}.")


def generate_case(root, case_id, seed, labeled):
    folder = root / case_id
    folder.mkdir(parents=True, exist_ok=False)

    sectors, rings = 16, 4
    angles = [
        2 * math.pi * sector / sectors
        for _ in range(rings)
        for sector in range(sectors)
    ]
    heights = [ring / (rings - 1) for ring in range(rings) for _ in range(sectors)]
    faces = []
    for ring in range(rings - 1):
        for sector in range(sectors):
            a = ring * sectors + sector
            b = ring * sectors + (sector + 1) % sectors
            faces.extend(((a, b, a + sectors), (b, b + sectors, a + sectors)))

    def coordinates(frame):
        cycle = 2 * math.pi * frame / 25
        contraction = 0.08 * (1 - math.cos(cycle))
        vertices = []
        for angle, height in zip(angles, heights):
            radius = (0.45 + 0.55 * height) * (1 + seed * 0.01 - contraction)
            twist = 0.12 * height * math.sin(cycle)
            vertices.append(
                (
                    radius * math.cos(angle + twist),
                    radius * math.sin(angle + twist),
                    height * (1 - contraction / 2),
                )
            )
        return vertices

    region_counts = (1, 4, 6, 6)
    first_regions = (17, 13, 7, 1)
    annotations = {
        "SurfaceLabel": [2] * len(angles),
        "Coord_Circumferential": [angle / (2 * math.pi) for angle in angles],
        "Coord_Longitudinal": heights,
        "AHA17_Label": [
            first_regions[ring] + sector * region_counts[ring] // sectors
            for ring in range(rings)
            for sector in range(sectors)
        ],
    }
    if labeled:
        annotations["Scar_GT_Refined"] = [
            int(height > 0 and (index - seed) % sectors < 4)
            for index, height in enumerate(heights)
        ]
    write_mesh(folder / f"{case_id}_anatomy.vtk", coordinates(0), faces, annotations)
    for frame in range(25):
        write_mesh(folder / f"{case_id}_{frame:03d}.vtk", coordinates(frame), faces, {})


def main():
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from geomo_net.paths import configured_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir", nargs="?", type=Path, default=configured_path("synthetic_output")
    )
    parser.add_argument("--case-id", default="synthetic_case")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--unlabeled", action="store_true")
    args = parser.parse_args()
    if Path(args.case_id).name != args.case_id or args.case_id in ("", ".", ".."):
        parser.error("--case-id must be a single directory name.")
    generate_case(args.output_dir, args.case_id, args.seed, labeled=not args.unlabeled)


if __name__ == "__main__":
    main()
