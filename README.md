Official implementation of GeoMo-Net for contrast-free 3D myocardial infarct reconstruction from cine MRI. The source code will be released upon acceptance.

## Overview

GeoMo-Net is a contrast-free framework for reconstructing personalized 3D myocardial infarct geometry directly from multi-view cine MRI. It combines patient-specific cardiac geometry with myocardial motion on a topology-consistent 4D biventricular mesh and predicts infarct regions at the node level.

## Framework

<p align="center">
  <img src="source/fig_framework_Video_3840px.gif" alt="GeoMo-Net animated framework" width="90%">
  <br>
  <em>(If the GIF fails to display, please refer to <a href="source/fig_framework_Video_3840px.gif"><code>source/fig_framework_Video_3840px.gif</code></a> directly.)</em>
</p>

GeoMo-Net first reconstructs a topology-consistent 4D biventricular mesh from multi-view cine MRI. Geometry-aware features characterize cardiac shape and anatomical location, while motion-aware features describe myocardial deformation throughout the cardiac cycle. The two representations are adaptively fused and modeled spatiotemporally for node-level infarct reconstruction.

## Results

<p align="center">
  <img src="source/fig_bulleye.svg" width="100%">
</p>

Representative cases illustrate infarcts with different locations, scar burdens, and reconstruction accuracies. The reconstructed 3D scars are projected back to the cine MRI for image-space visualization, while bull's-eye maps compare segment-level scar burden with the LGE-derived ground truth.

## Downstream Task: EP Simulation

<p align="center">
  <img src="source/fig_Vm_ECG_overlay.gif" alt="Vm_ECG animated framework" width="60%">
</p>

GeoMo-Net-predicted scars reproduce scar-induced changes in transmembrane potential propagation, including regional conduction delay and block. The corresponding simulated ECGs also recover lead-specific morphological changes observed with the LGE-derived scar models.



# GeoMo-Net

Official implementation of **GeoMo-Net**, a contrast-free framework for personalized 3D myocardial infarct reconstruction from cine MRI.

The paper has been accepted for publication in *Medical Image Analysis*. A preprint is available on [arXiv](https://arxiv.org/abs/2606.01808).

## Overview

GeoMo-Net is a contrast-free framework for reconstructing personalized 3D myocardial infarct geometry directly from multi-view cine MRI. It combines patient-specific cardiac geometry with myocardial motion on a topology-consistent 4D biventricular mesh and predicts infarct regions at the node level.

The 4D biventricular mesh is reconstructed using the publicly available **BIV-ME** pipeline (Dillon et al., 2025). Geometry-aware and motion-aware features are then extracted from the mesh sequence and jointly modeled to predict the infarct distribution on the left ventricular (LV) endocardial surface.

## Framework

<p align="center">
  <img src="source/fig_framework_Video_3840px.gif" alt="GeoMo-Net animated framework" width="90%">
  <br>
  <em>If the GIF does not display correctly, please open <a href="source/fig_framework_Video_3840px.gif"><code>source/fig_framework_Video_3840px.gif</code></a> directly.</em>
</p>

The framework consists of four stages:

1. **4D biventricular mesh reconstruction:** Multi-view cine MRI is processed using the open-source BIV-ME pipeline to obtain topology-consistent biventricular mesh sequences across the cardiac cycle.
2. **Cine-LGE registration:** LGE anatomy is registered to the cine-derived cardiac geometry. LGE scar points are transferred into cine space to provide spatially aligned scar information.
3. **Pseudo-3D scar reconstruction:** Layered LGE scar points are reconstructed into a pseudo-3D scar reference and mapped onto the LV endocardial surface to generate node-wise supervision labels.
4. **GeoMo-Net prediction:** Geometry-aware and motion-aware representations are fused and modeled spatiotemporally to predict node-level infarct probabilities, with additional AHA-17 regional supervision.

The LGE-based registration and scar-mapping stages are used to generate supervision labels during model development. **LGE MRI is not required for GeoMo-Net inference.**

## Repository Structure

```text
GeoMo-Net/
│
├── Cine-LGE-Align/
│   ├── assets/
│   ├── src/
│   ├── tools/
│   ├── path_config.py
│   ├── paths.txt
│   ├── requirements.txt
│   ├── run_pipeline.py
│   ├── run_demo.py
│   └── README.md
│
├── Pseudo_3D_Scar_Reconstruction/
│   ├── path_config.py
│   ├── paths.txt
│   ├── requirements.txt
│   ├── reconstruct_scar.py
│   ├── run_demo.py
│   └── README.md
│
├── GeoMo-Net_Model/
│   ├── examples/
│   ├── geomo_net/
│   │   ├── architecture.py
│   │   ├── data.py
│   │   └── metrics.py
│   ├── paths.txt
│   ├── preprocess.py
│   ├── train.py
│   ├── test.py
│   ├── run_demo.py
│   └── README.md
│
├── source/
│   ├── fig_framework_Video_3840px.gif
│   ├── fig_bulleye.svg
│   ├── fig_Vm_ECG.svg
│   └── fig_Vm_ECG_overlay.gif
│
└── README.md
```

## Main Components

### 1. Cine-LGE-Align

This module prepares a fixed-topology cine mesh for registration, aligns the cine-derived cardiac geometry with LGE anatomy, and transfers LGE scar points into cine coordinates. It includes anatomical initialization, orientation handling, deformable fitting, scar-point filtering, and quality-control outputs.

See [`Cine-LGE-Align/README.md`](Cine-LGE-Align/README.md) for input requirements, configuration, outputs, and usage.

### 2. Pseudo-3D Scar Reconstruction

This module reconstructs a pseudo-3D scar volume from layered LGE points in cine space and generates scar labels on the LV endocardial surface. The procedure includes slice-wise reconstruction, inter-slice interpolation, spatial regularization, and surface projection.

See [`Pseudo_3D_Scar_Reconstruction/README.md`](Pseudo_3D_Scar_Reconstruction/README.md) for input formats, required point-cloud attributes, configuration, and usage.

### 3. GeoMo-Net Model

GeoMo-Net uses a dual-branch graph-based architecture to learn complementary cardiac geometry and motion representations. The geometry branch encodes spatial coordinates and anatomical location, while the motion branch captures myocardial deformation throughout the cardiac cycle. The fused representation is processed by temporal Mamba blocks and an AHA-guided prediction module.

The model provides two outputs:

- Node-wise scar probabilities on the LV endocardial surface.
- Scar-burden estimates for the 17 AHA segments.

See [`GeoMo-Net_Model/README.md`](GeoMo-Net_Model/README.md) for mesh preparation, feature definitions, training, evaluation, and inference.

## Installation and Usage

The three code modules have separate dependencies and usage instructions. Please follow the README in each module before running it.

### Cine-LGE-Align

```bash
cd Cine-LGE-Align
python -m pip install -r requirements.txt
python run_demo.py
```

The synthetic demo verifies scar transfer on an already aligned synthetic mesh pair; it does not run the full real-data mesh-building and registration stages.

For processing prepared cases, configure the data and output directories in `paths.txt`, then run:

```bash
python run_pipeline.py --case CASE --stage all
```

### Pseudo-3D Scar Reconstruction

```bash
cd Pseudo_3D_Scar_Reconstruction
python -m pip install -r requirements.txt
python run_demo.py
```

For prepared inputs, configure the paths in `paths.txt`, then run:

```bash
python reconstruct_scar.py --case CASE
```

### GeoMo-Net Model

The model requires a compatible Python environment with PyTorch, PyTorch Geometric, `mamba-ssm`, NumPy, and VTK. Cross-validation utilities also use scikit-learn. The model module currently provides its own usage instructions rather than a separate `requirements.txt` file.

For a short synthetic workflow check:

```bash
cd GeoMo-Net_Model
python run_demo.py --epochs 1
```

For training and evaluation on prepared datasets, configure the paths in `GeoMo-Net_Model/paths.txt` and follow the instructions in [`GeoMo-Net_Model/README.md`](GeoMo-Net_Model/README.md).

The modules are provided as separate components; preparing real data and passing intermediate outputs between modules requires following the input specifications in their respective READMEs.

## Results

GeoMo-Net was evaluated on 225 paired cine and LGE MRI scans from 129 post-MI patients at the National University Hospital, Singapore. The internal evaluation used an independent patient-level hold-out test set. External evaluation was performed on 27 usable cases from the public CMR-MULTI dataset without additional fine-tuning.

### Internal Evaluation

| Metric | Performance |
|:--|--:|
| Dice | **0.681 ± 0.164** |
| Generalized Dice | 0.721 ± 0.141 |
| Sensitivity | 0.790 ± 0.191 |
| Specificity | 0.836 ± 0.069 |
| Precision | 0.622 ± 0.173 |
| ASSD (mm) | 7.45 ± 3.12 |

### External Evaluation on CMR-MULTI

| Metric | Performance |
|:--|--:|
| Dice | **0.472 ± 0.158** |
| Generalized Dice | 0.517 ± 0.141 |
| Sensitivity | 0.498 ± 0.191 |
| Specificity | 0.752 ± 0.133 |
| Precision | 0.563 ± 0.245 |
| ASSD (mm) | 11.7 ± 3.58 |

<p align="center">
  <img src="source/fig_bulleye.svg" alt="3D myocardial infarct reconstruction and AHA bull's-eye visualization" width="100%">
</p>

Representative cases illustrate infarcts with different locations, scar burdens, and reconstruction accuracies. The reconstructed 3D scars are projected back to cine MRI for image-space visualization, while bull's-eye maps compare segment-level scar burden with the LGE-derived ground truth.

## Downstream Task: EP Simulation

<p align="center">
  <img src="source/fig_Vm_ECG_overlay.gif" alt="Transmembrane potential and ECG simulation comparison" width="60%">
</p>

GeoMo-Net-predicted scars reproduce scar-induced changes in transmembrane potential propagation, including regional conduction delay and block. The corresponding simulated ECGs also recover lead-specific morphological changes observed with the LGE-derived scar models. These experiments provide a proof-of-concept evaluation of the downstream electrophysiological utility of the reconstructed infarct geometry.

## Data Availability

The clinical MRI data and corresponding annotations used in this study are not included in this repository. Users must prepare their own data according to the input specifications provided in each module.

The 4D biventricular mesh reconstruction uses the external BIV-ME pipeline (Dillon et al., 2025), which is not reimplemented in this repository.

## Citation

If you use GeoMo-Net in your research, please cite the paper:

```bibtex
@article{lyu2026geomo,
  title   = {Personalized 3D Myocardial Infarct Geometry Reconstruction from Cine MRI for Cardiac Digital Twins},
  author  = {Lyu, Yilin and Chan, Mark YY and Sia, Ching-Hui and Li, Lei},
  journal = {Medical Image Analysis},
  year    = {2026},
  note    = {Accepted for publication},
  eprint  = {2606.01808},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

The 4D biventricular mesh reconstruction relies on BIV-ME:

> Dillon, J. R., Mauger, C., Zhao, D., Deng, Y., Petersen, S. E., McCulloch, A. D., Young, A. A., & Nash, M. P. (2025). An open-source end-to-end pipeline for generating 3D+t biventricular meshes from cardiac magnetic resonance imaging. *Functional Imaging and Modeling of the Heart*, 372–383.
