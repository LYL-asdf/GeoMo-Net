"""Generate a layered synthetic case and verify endocardial mapping."""
import argparse
import importlib.util
import sys
from pathlib import Path
from tempfile import mkdtemp

import nibabel as nib
import numpy as np
import pyvista as pv

from path_config import ROOT, configured_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Open the PyVista window")
    args = parser.parse_args()
    demo = configured_paths()["demo_root"]
    demo.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=demo))
    case = "SyntheticCase"
    case_data = run / "cine" / case
    case_output = run / "output" / case
    case_data.mkdir(parents=True)
    case_output.mkdir(parents=True)

    affine = np.diag([-1.0, -1.0, 6.0, 1.0])
    affine[:3, 3] = [24, 24, -12]
    label = np.zeros((49, 49, 5), dtype=np.uint8)
    x, y = np.indices(label.shape[:2])
    region = (x - 39) ** 2 + (y - 24) ** 2 <= 16
    for index in (1, 2, 3):
        label[:, :, index][region] = 4
    nib.save(nib.Nifti1Image(label, affine), case_data / "LGE_SAX_ED_label_refined.nii.gz")
    nib.save(nib.Nifti1Image(np.zeros_like(label), affine), case_data / "CINE_SAX.nii.gz")
    voxels = np.argwhere(label == 4)
    points = nib.affines.apply_affine(affine, voxels)
    points[:, :2] *= -1
    cloud = pv.PolyData(points)
    cloud.point_data["Scar_Layer"] = voxels[:, 2].astype(np.int32)
    cloud.point_data["LGE_Slice_Index"] = voxels[:, 2].astype(np.int32)
    cloud.save(case_output / "LGE_3D_Scar_dense_layered_from_refined_label.vtk")
    cloud.save(case_output / "cine_lab_dense_from_refined_label.vtk")

    mesh = pv.Sphere(radius=12, theta_resolution=48, phi_resolution=32)
    mesh.point_data["SurfaceLabel"] = np.full(mesh.n_points, 2, dtype=np.uint8)
    mesh.save(case_data / "synthetic_3dscar_gd.vtk")

    script = ROOT / "reconstruct_scar.py"
    spec = importlib.util.spec_from_file_location("scar_reconstruction", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUTPUT_ROOT = case_output.parent
    module.DATA_ROOT = case_data.parent
    module.RECON_DATA_ROOT = case_data.parent
    sys.argv = [str(script), "--case", case, "--save-vtk"]
    if not args.show:
        sys.argv.append("--no-visuals")
    options = module.parse_args()
    result = module.process_case(case_data, options)
    output = Path(result["output"])
    labels = pv.read(output).point_data[module.SCAR_ARRAY]
    count = int(np.count_nonzero(labels))
    assert 0 < count < len(labels), "Expected both positive and negative nodes"
    print(f"Verified {count}/{len(labels)} synthetic LV scar nodes: {output}")


if __name__ == "__main__":
    main()
