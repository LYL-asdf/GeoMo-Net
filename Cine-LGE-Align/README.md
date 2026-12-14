# Cine-LGE alignment

Build a cine mesh, register it to LGE anatomy, and transfer LGE scar points
back to cine space. Case data are supplied separately.

## Run

```sh
python -m pip install -r requirements.txt
python run_pipeline.py --case CASE --stage all
```

Edit `paths.txt` to set the data and output directories relative to this
repository. The `--data-root` and `--output-root` options override these defaults.
Use `--stage build`, `align`, or `scar` to run one stage. Omit `--case` to
process all cases under `mesh_raw/`. Use `--overwrite` to replace existing
outputs, or `--device cuda:0` to select a GPU.

## Inputs

| Path under the data root | Contents |
| --- | --- |
| `mesh_raw/<case>/<case>_merge_000.vtk` | Raw cine mesh |
| `get_tem/*.txt` | Shared topology indices |
| `mask_lge/<case>/00.nii.gz` | LGE anatomy mask |
| `points_lge/<case>/frame-00.vtk` | LGE target points with `label` and `RV_label` |
| `points_scar/<case>.vtk` | Optional scar points in LGE physical coordinates |

Use the full case identifier, including the date where applicable. Apply
the NIfTI affine to convert scar voxels to physical coordinates. If the scar
cloud is absent, the pipeline skips scar transfer.

NUH cases default to `--mirror-mode mirrored`. Use `--mirror-mode auto` to
use the bundled orientation templates. Low confidence raises an error unless
you set `--mirror-fallback false` (normal) or `true` (mirrored).

## Outputs

| Path under the output root | Contents |
| --- | --- |
| `mesh_cine/<case>/00.vtk` | Labeled cine-space mesh |
| `mesh_aligned/<case>/00.vtk` and `00_T.txt` | Fitted mesh and initial similarity transform |
| `points_scar_clean_lge/<case>/00.vtk` | Retained points projected onto the fitted myocardial wall |
| `points_scar_rejected_lge/<case>/00.vtk` | Rejected points in their original LGE coordinates |
| `points_scar_oncine/<case>/00.vtk` | Mapped cine points with `source_index` and `transmural_depth` |
| `qc/<case>.json` and `logs/` | Point counts, distance statistics, and run logs |

## Synthetic demo

Run `python run_demo.py` to verify scar transfer using a synthetic, already
aligned mesh pair. The demo writes to a new directory under `demo/` and skips
mesh building and registration.

Run `python tools/validate_auto_mirror.py --help` for the orientation check.
