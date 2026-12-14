"""Generate a synthetic mesh pair and exercise scar transfer."""
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pyvista as pv

from path_config import configured_paths
from src.scar_mapping import clean_and_map_scar


def main():
    demo = configured_paths()["demo_root"]
    demo.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=demo))

    endo = pv.Sphere(radius=12, theta_resolution=32, phi_resolution=24).triangulate()
    epi = endo.copy()
    epi.points = endo.points * (16 / 12)
    mesh = endo.merge(epi, merge_points=False)
    radius = np.linalg.norm(mesh.points, axis=1)
    mesh.point_data["original_identity"] = np.arange(mesh.n_points)
    mesh.cell_data["Component_ID_Cell"] = np.where(
        np.linalg.norm(mesh.cell_centers().points, axis=1) < 14, 1, 2
    )
    shift = np.array([7, -4, 3])
    aligned = mesh.copy()
    aligned.points = mesh.points + shift
    inner = mesh.points[(radius < 13) & (mesh.points[:, 0] > 9)]
    source = inner * (14 / 12) + shift
    mesh.save(run / "cine.vtk")
    aligned.save(run / "aligned.vtk")
    pv.PolyData(source).save(run / "scar_lge.vtk")
    mapped = run / "scar_oncine.vtk"
    result = clean_and_map_scar(
        run / "cine.vtk", run / "aligned.vtk", run / "scar_lge.vtk",
        run / "clean_lge.vtk", run / "rejected_lge.vtk", mapped, run / "qc.json",
    )
    assert result["kept_points"] == len(source) > 0, result
    cloud = pv.read(mapped)
    indices = cloud.point_data["source_index"]
    np.testing.assert_allclose(cloud.points, source[indices] - shift, atol=1e-4)
    print(f"Verified {len(indices)} synthetic scar points: {mapped}")


if __name__ == "__main__":
    main()
