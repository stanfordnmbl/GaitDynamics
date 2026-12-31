
# GaitDynamics: A Foundation Model for Analyzing Gait Dynamics 
By Tian Tan, Tom Van Wouwe, Keenon F. Werling, C. Karen Liu, Scott L. Delp, Jennifer L. Hicks, and Akshay S. Chaudhari

## Summary
GaitDynamics is a generative foundation model for general-purpose gait dynamics prediction.
We illustrate in three diverse tasks with different inputs, outputs, and clinical impacts: i) estimating 
external forces from kinematics, ii) predicting the influence of gait modifications on knee loading without human 
experiments, and iii) predicting comprehensive kinematics and kinetic changes that occur with increasing running 
speeds.

## Environment
[environment.yml](environment.yml) pins the main dependencies for Linux x86-64
using the versions currently installed in the environment that trained the
March 2026 checkpoints. It uses Python 3.9.21, NumPy 1.23.5 and PyTorch
2.4.0+cu118 (CUDA 11.8, cuDNN 9.1.0). A complete snapshot from the training
runs was unavailable, so some transitive dependencies may differ.

From the repository root, run

```bash
conda env create -f environment.yml
conda activate gaitdynamics
python -m unittest discover -s tests -v
```

The tests use synthetic inputs. They do not require checkpoints or a GPU.

## Trained model
GaitDynamics has [a diffusion model](/example_usage/GaitDynamicsDiffusion.pt) and 
[a force refinement model](/example_usage/GaitDynamicsRefinement.pt).
Downstream task 1 uses both models, while downstream task 2 and 3 use only the diffusion model.

## Force and kinematic estimation with GaitDynamics
![NEW](https://img.shields.io/badge/NEW--red) [A Huggingface Demo](https://huggingface.co/spaces/alanttan/GaitDynamics/) and
 [A Google Colab notebook](https://colab.research.google.com/drive/1n6kH3gnwLdQ2DH5krigbkiO06NjDtyxI?usp=sharing)
are provided for estimating ground reaction forces and missing kinematics using flexible combinations of kinematic inputs.
Upload an OpenSim model file (.osim) and kinematic data files (.mot) following the instructions in the notebook.
An [example OpenSim model](example_usage/example_opensim_model.osim) is included.
Supply a tab-separated `.mot` with an `inDegrees=yes` or `inDegrees=no` header,
an `endheader` line and increasing `time` values in seconds. At 100 Hz the loader
requires at least 152 frames for a 150-frame model window.

For local inference, run `git lfs pull` inside the clone. From the directory
containing your inputs and any `Geometry/` assets, run
`python /path/to/GaitDynamics/example_usage/gait_dynamics.py`. The script reads
the checkpoints beside the script and writes predictions beside the inputs.

## Dataset
[AddBiomechanics Dataset](https://addbiomechanics.org/download_data.html)

## Evaluating the downstream tasks

The [research scripts](figures) accept the released checkpoints. Reproducing
the paper also requires the prepared datasets and splits, which are not bundled.
Set `b3d_path` in [machine_specific_config.json](machine_specific_config.json) to
the prepared data root with a trailing slash and keep `use_server` false.
The dataset loader looks for skeleton geometry in `../data/Geometry/` relative
to the repository root.

| Task | Prepared data under `b3d_path` |
| --- | --- |
| 1. Force estimation | `b3d_no_arm/test_cleaned/` |
| 2. Trunk sway | `uhlrich_dset/` |
| 3. Running speed | `hamner_dset/` |

The plot scripts also need `openpyxl` for Excel export. Run the following
commands from the repository root to evaluate task 1 and plot the results.

```bash
python -m pip install openpyxl
mkdir -p figures/results/full figures/exports
git lfs pull
python figures/downstream_task_1_run.py --checkpoint example_usage/GaitDynamicsDiffusion.pt --checkpoint_bl example_usage/GaitDynamicsRefinement.pt
python figures/downstream_task_1_plot.py
```

For task 2 or 3, replace `task_1` in both filenames and omit `--checkpoint_bl`
and its value. Predictions go to `figures/results/` and figures and source data
go to `figures/exports/`. Omitting the checkpoint arguments preserves the original
defaults under `trained_models/` (`train-7680_diffusion.pt` and `train-7680_tf.pt`).

The default task 1 scripts cover the kinematic masking experiment. Other
comparisons require selecting the corresponding runs and plot functions
in the scripts and supplying the relevant baseline checkpoints.

## Demo Videos
**Downstream Task 1: estimating forces using kinematic inputs.**

https://github.com/user-attachments/assets/7a760398-d517-4e56-b20c-e2d316574a27

---

**Downstream Task 2: predicting reduction in knee adduction moment during trunk sway gait without experiments.**

https://github.com/user-attachments/assets/a0d525d4-53e7-4ee6-b830-d4b2825f152c

---

**Downstream Task 3: gait generation at various running speeds.**

https://github.com/user-attachments/assets/69f03b3d-7bb2-4c26-b94d-a28a4ea803d6

## Methods

<p align="center">
  <img src="./figures/readme_fig/fig1.png" alt="Figure 1" style="width:65%; max-width:65%;">
</p>

Data window and training. Each sample is a 2D window: time (1.5 s) × parameters (body center velocity, joint angles,
joint angular velocities, and forces). GaitDynamics comprises a diffusion model and a force refinement model. The
diffusion model learns to denoise windows, whereas the refinement model maps full-body kinematics to forces.

---

![Figure 2](./figures/readme_fig/fig2.png)

Force estimation from partial-body kinematics. The diffusion model first generates unknown kinematics via inpainting. Then full-body kinematics
are passed to the refinement model to estimate forces.

---

![Figure 3](./figures/readme_fig/fig3.png)

Experiment-free prediction of knee adduction moment during walking with large medial–lateral trunk sway. The process is
similar to that in the figure above, with two differences. First, inputs are synthetic medial–lateral trunk sway. Second, an additional loss penalizes large discrepancies between synthetic gait and model generations. Finally, based on the generated kinematics and forces, the knee adduction moment is
computed from the cross product of the force vector and the lever arm vector.

## Acknowledgement

This work was supported in part by the Joe and Clara Tsai Foundation through the Wu Tsai Human Performance Alliance and the U.S. National Institutes of Health (NIH) under Grants P41 EB027060, P2C HD101913, R01 AR077604, R01 EB002524, and R01 AR079431.

## BibTex

```bibtex
@article{tan2025gaitdynamics,
  title={GaitDynamics: A Generative Foundation Model for Analyzing Human Walking and Running},
  author={Tan, Tian and Van Wouwe, Tom and Werling, Keenon and Liu, C Karen and Delp, Scott and Hicks, Jennifer and Chaudhari, Akshay},
  journal={Nature Biomedical Engineering},
  year={2026},
  doi={https://doi.org/10.1038/s41551-025-01565-8}
}
```
