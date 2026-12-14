# Pseudo-3D scar reconstruction

Reconstruct a 3D scar volume from layered LGE points in cine space and label
the left ventricular endocardium.

## Synthetic demo

```sh
python -m pip install -r requirements.txt
python run_demo.py
```

The demo generates a case, checks the labeled VTK, and writes files under
`demo/`. Add `--show` to open PyVista.

## Run on prepared inputs

Set the relative roots in `paths.txt`. Each root contains a subdirectory named
after the case.

| Root | Required files |
| --- | --- |
| `cine_data_root` | `CINE_SAX.nii.gz` and one `*3dscar_gd.vtk` with `SurfaceLabel == 2` on LV endocardial nodes |
| `reference_root` | `LGE_SAX_ED_label_refined.nii.gz` (scar value 4), or `reg_DE_SAX_manualmyops.nii.gz` (2221). The refined mask can also be in `cine_data_root`. |
| `output_root` | `LGE_3D_Scar_dense_layered_from_refined_label.vtk` and `cine_lab_dense_from_refined_label.vtk` |

Keep both point clouds in the same order. The cine cloud must include
`Scar_Layer` and `LGE_Slice_Index`, and the pair must cover the reference mask's
scar components. Use `source_index` to pair cine points from the alignment
repository with their original LGE points before assigning layer and slice IDs.

```sh
python reconstruct_scar.py --case CASE
```

Press **F9** to save PNG and SVG views to `Visual/`. Add `--save-vtk` to save
the mesh with `EndocardialScar` labels under `output_root/<case>/`.
