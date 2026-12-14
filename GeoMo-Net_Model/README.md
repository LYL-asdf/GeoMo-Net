# Geomo-net

Geomo-net predicts left-ventricular endocardial scar from a registered 4D
cardiac mesh sequence. The model encodes explicit geometry and motion features
with graph convolutions and temporal Mamba layers. An anatomical dual head
estimates scar probabilities at the vertices and scar burden in the 17 AHA
segments.

## Run on synthetic data

Run the commands below from the repository root. Use a Python environment with
PyTorch, PyTorch Geometric, `mamba-ssm`, NumPy, and VTK. The training
and prediction commands use CUDA by default. Cross-validation uses scikit-learn.

```bash
python run_demo.py
```

This command generates and preprocesses 12 synthetic cases for the combined
training and validation pool and two independent synthetic test cases. It runs
all 12 training folds with batch size 8, the default 200-epoch limit and early
stopping, then evaluates all folds on the two test cases. Each training fold has
11 cases, so it processes one full batch of eight and a final batch of three.
The run writes its files to a new `demo/run-*/` directory and prints the exact
path. The cross-fold report is `test_results/fold_summary.json` inside it.

For a one-epoch check of the same 12-fold workflow, run
`python run_demo.py --epochs 1`. To generate an individual mesh sequence for
step-by-step use, run `python examples/generate_synthetic_case.py example_mesh`.
Add `--unlabeled` to generate an anatomy mesh without a scar annotation.

## Configure paths

Edit `paths.txt` to set the default input and output locations or generated
file names. Paths in the `[paths]` section are relative to the directory
containing `paths.txt`. Explicit command-line paths are relative to the current
working directory and override the corresponding defaults.

The demo generates its own data and stores it under `demo/run-*/`. The
standalone preprocessing, training, and evaluation commands use your datasets
under `data/` by default and write training and evaluation outputs under
`runs/`. For example, after preparing the default training mesh directory,
run `python preprocess.py`. To prepare validation and test datasets, supply the
appropriate raw directory and output file as positional arguments. Once the
three processed datasets are in place, run `python train.py` and
`python test.py` with the defaults in `paths.txt`.

## Prepare mesh cases

Give `preprocess.py` a directory containing one subdirectory per case. Each case
folder must contain an anatomy mesh named `*_anatomy.vtk` and 25 consecutive
three-digit frame files such as `case_000.vtk` through `case_024.vtk`. The
legacy anatomy filename `*_3dscar_gd.vtk` is also accepted. Use legacy triangular
VTK PolyData with identical vertex correspondence and triangle connectivity
across the anatomy mesh and all frames.

The anatomy mesh carries one scalar per vertex for each field below.

| VTK point array | Role |
| --- | --- |
| `SurfaceLabel` | Value 2 selects LV endocardial vertices. |
| `AHA17_Label` | AHA segment ID from 1 through 17. |
| `Coord_Circumferential` | Circumferential anatomical coordinate. |
| `Coord_Longitudinal` | Longitudinal anatomical coordinate. |
| `Scar_GT_Refined` | Binary scar annotation. Required for training and optional for prediction. |

Supply the anatomical coordinates and AHA assignments on the input mesh.
Preprocessing extracts the endocardial subgraph and derives the explicit
features from the registered sequence.

## Use precomputed features

Train or predict directly from a PyTorch `.pth` file containing a nonempty list
of case dictionaries with the following fields.

| Key | Shape | Contents |
| --- | --- | --- |
| `patient_id` | String | Unique case identifier. |
| `features_dyn` | `[T, N, 10]` | XYZ positions, frame-to-frame XYZ differences, XYZ displacement from the first frame, and one node strain channel, in that order. |
| `features_stat` | `[N, 2]` | Circumferential and longitudinal coordinates. |
| `edge_index` | `[2, E]` | Directed mesh edges with zero-based vertex indices. |
| `y_aha_node` | `[N]` | Zero-based AHA segment indices from 0 through 16. |
| `y_scar` | `[N]` | Optional binary vertex labels for supervised training and evaluation. |

The first-frame motion difference is zero. Node strain is the mean relative
length change of outgoing edges using the first frame as the reference.
Output vertex order follows the input feature order. For VTK preprocessing,
this is the anatomy mesh order after filtering to the endocardium.

## Train and predict

Supply the processed training and validation files with `--train` and `--val`.
Training concatenates them in that order and runs shuffled 12-fold
cross-validation with seed 42. Set `--folds` to use another fold count. The
default batch size is 8. Use `--batch-size 1` for varying topologies. Larger
batches require identical tensor shapes and edge ordering within each batch.
Each fold saves `best_loss.pth` and `best_dice.pth` in its own directory, for
example `fold_01/`.

Use `test.py --model-dir` with the independent test set to evaluate all 12 folds
on the same cases. Use the same `--folds` value as training if you changed it.
Each fold loads its best Dice checkpoint and also includes its best loss
checkpoint when present. Within a fold, the model averages scar logits before
sigmoid and averages the AHA burden estimates.

Each fold writes `predictions.pth` with a per-vertex scar probability and binary
mask, plus 17 predicted segment-level scar burdens for each case. The default
mask threshold is 0.5. Labeled cases produce `metrics.json` for each fold and
`fold_summary.json` across folds. The patient summary averages each patient's
scores across folds, then reports the mean and sample standard deviation
across patients. To predict from explicit checkpoints in a single run, use
`--checkpoint`.
