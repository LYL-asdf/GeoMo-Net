
# GeoMo-Net

Official implementation of **GeoMo-Net**, a contrast-free framework for personalized 3D myocardial infarct reconstruction from cine MRI.

The paper has been accepted for publication in *Medical Image Analysis*. A preprint is available on [arXiv](https://arxiv.org/abs/2606.01808).

## Overview

GeoMo-Net is a contrast-free framework for reconstructing personalized 3D myocardial infarct geometry directly from multi-view cine MRI. It combines patient-specific cardiac geometry with myocardial motion on a topology-consistent 4D biventricular mesh and predicts infarct regions at the node level.

The 4D biventricular mesh is reconstructed using the open-source **biv-me** pipeline ([Paper](https://www.sciencedirect.com/science/article/pii/S136184152600321X) | [GitHub](https://github.com/UOA-Heart-Mechanics-Research/biv-me)).

> Dillon, Joshua, et al. "biv-me: Open-source software for generating time-varying biventricular meshes from cine cardiovascular magnetic resonance imaging with multi-cohort validation." *Medical Image Analysis* (2026): 104252.

Geometry-aware and motion-aware features are then extracted from the mesh sequence and jointly modeled to predict the infarct distribution on the left ventricular (LV) endocardial surface.

## Framework

<p align="center">
  <img src="source/fig_framework_Video_3840px.gif" alt="GeoMo-Net animated framework" width="90%">
  <br>
  <em>If the GIF does not display correctly, please open <a href="source/fig_framework_Video_3840px.gif"><code>source/fig_framework_Video_3840px.gif</code></a> directly.</em>
</p>

The framework consists of four stages:

1. **4D biventricular mesh reconstruction:** Multi-view cine MRI is processed using biv-me to obtain topology-consistent biventricular mesh sequences across the cardiac cycle.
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

<p align="center">
  <img src="source/Registration.svg" width="70%">
</p>

Overviewofcine-to-LGEregistrationandscarmappingpipeline.

### 2. Pseudo-3D Scar Reconstruction

This module reconstructs a pseudo-3D scar volume from layered LGE points in cine space and generates scar labels on the LV endocardial surface. The procedure includes slice-wise reconstruction, inter-slice interpolation, spatial regularization, and surface projection.

See [`Pseudo_3D_Scar_Reconstruction/README.md`](Pseudo_3D_Scar_Reconstruction/README.md) for input formats, required point-cloud attributes, configuration, and usage.

<p align="center">
  <img src="source/Scar_Mapping.svg" width="70%">
</p>

Overview of the pseudo-3D scar reconstruction and endocardial mapping pipeline. Registered LGE-derived scar points were reconstructed into continuous slice-wise scar regions, followed by inter-slice interpolation and volumetric regularization to obtain a pseudo-3D scar representation in cine space. The reconstructed scar volume was then projected onto the LV endocardial surface using a normal-guided search strategy to generate topology-consistent node-wise scar labels. Colors in (a), (b), and (f) indicate scar regions originating from different LGE short-axis slices.

### 3. GeoMo-Net Model

GeoMo-Net uses a dual-branch graph-based architecture to learn complementary cardiac geometry and motion representations. The geometry branch encodes spatial coordinates and anatomical location, while the motion branch captures myocardial deformation throughout the cardiac cycle. The fused representation is processed by temporal Mamba blocks and an AHA-guided prediction module.

See [`GeoMo-Net_Model/README.md`](GeoMo-Net_Model/README.md) for mesh preparation, feature definitions, training, evaluation, and inference.

<p align="center">
  <img src="source/Net_Archi.svg" width="100%">
</p>

Overall network architecture of GeoMo-Net. ED: end-diastole, GCN: graph convolutional network, FC: fully connected, Q/K/V: query/key/value in the attention module (Vaswani et al., 2017). G<sub>uv</sub> is broadcast along the temporal dimension before network input. B: batch size, N: number of LV endocardial nodes, l: mesh edge length, GT: ground truth.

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

On the independent patient-level internal test set, GeoMo-Net achieved a Dice score of **0.681** for 3D infarct reconstruction. Additional quantitative results, external validation, and ablation studies are reported in the paper.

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

## Citation

Thank you for your interest in GeoMo-Net! 

We appreciate your attention to our work and hope that this repository will be useful to you. If you use any part of this repository in your research, please cite:

```bibtex
@article{preprint/arXiv/lyu2026,
  title={Personalized {3D} Myocardial Infarct Geometry Reconstruction from Cine {MRI} for Cardiac Digital Twins},
  author={Lyu, Yilin and Chan, Mark Y. Y. and Sia, Ching-Hui and Li, Lei},
  journal={arXiv preprint arXiv:2606.01808},
  year={2026}
}
```
