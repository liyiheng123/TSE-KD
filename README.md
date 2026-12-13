# TSE-KD

Core implementation of teacher–student knowledge distillation for solar irradiance forecasting from sky image sequences and historical global horizontal irradiance (GHI).

This repository is exported from the `solar_kd_clean` research workspace. It contains model definitions, distillation objectives, training runners, experiment configurations, frozen protocol inputs, tests and CAM generation scripts. Datasets, pretrained weights, trained checkpoints, prediction archives and generated figures are external assets.

## Model and training workflow

- **Inputs:** four historical sky images and their GHI history. Model inputs retain the original training BGR channel order; visualization scripts convert images to RGB for display.
- **Teacher:** frozen DINOv2 ViT-S/14 image encoder with Transformer temporal encoders for the image and GHI branches.
- **Student:** MobileNetV3-Small image encoder with DSD LMPNet temporal encoders.
- **Latest FPN student:** resize and concatenate MobileNet features at stages 3/8/12, fuse them with a 1×1 convolution, apply 4×4 regional pooling and project the resulting image representation before temporal encoding.
- **Frozen decoder:** initialize the student predictor from the selected teacher predictor, freeze its parameters and keep its dropout in evaluation mode while training the student representation.
- **Training:** supervised regression plus the enabled image affinity, spatial alignment, temporal head OT, head MMD, fusion alignment and prediction alignment terms. Exact weights and enabled terms come from each configuration and its resolved protocol.
- **Evaluation:** select a checkpoint using validation RMSE, then evaluate the selected checkpoint on the test split. Student inference uses the student model without the teacher or training-only loss projectors.

The 30/60/120/240 minute experiments are separate scalar-output models. They are not four output heads of a single model. The 30 and 60 minute labels use HDF5 target columns 2 and 5; the 120 and 240 minute labels use exact joins against the external GHI timestamp CSV.

## Code map

| Location | Purpose |
| --- | --- |
| `src/solar_kd/models.py` | Base visual, GHI, fusion and prediction modules |
| `src/solar_kd/temporal_replacements.py` | Transformer/LMPNet temporal branches, FPN and frozen decoder student |
| `src/solar_kd/pointwise_distillation.py` | Spatial feature capture and alignment |
| `src/solar_kd/pointwise_objective.py` | Combined student training objective |
| `src/solar_kd/tri_distillation.py` | Temporal feature capture and Micro-OT |
| `src/solar_kd/head_distribution.py` | Head distribution alignment |
| `src/solar_kd/data.py` | HDF5 loading and history ordering |
| `src/solar_kd/single_horizon_transfer.py` | Scalar model construction and 30/60 minute targets |
| `src/solar_kd/h120_transfer.py` | External timestamp labels for 120/240 minutes |
| `scripts/train_pointwise_kd.py` | Main FPN/distillation training, smoke checks and evaluation |
| `scripts/train_h240_sequence.py` | Fresh 240 minute teacher → supervised student → FPN KD pipeline |
| `scripts/continue_h120.py` | Continuation training helpers reused by the 240 minute pipeline |
| `paper_experiments/*/run.py` | Baseline runners and shared training dependencies |
| `configs/` | Experiment overrides |
| `tests/` | Model, loss, data and runner tests |

Some shared modules and folders contain `h60` or `h120` in their names for compatibility. Their supported forecasting horizon is determined by the configuration. Historical runners and legacy classes are retained because the current implementation imports them; their presence does not mean every legacy option is part of the latest FPN method.

## Installation

Python 3.10 or newer is required. Install matching PyTorch and torchvision builds for your CUDA environment, then install the project:

```bash
python -m pip install -e '.[test,visualization]'
```

## External assets and configuration

The frozen `paper_experiments/**/protocol.json` files are included because runners inherit model settings, normalization constants, split indices and metadata from them. They are configuration inputs rather than trained model files. They preserve their original contents and checksums.

To execute experiments on a new machine:

1. Provide the Folsom HDF5 dataset with the expected `train`, `val` and `test` groups, image histories, GHI histories and prediction labels.
2. Provide the original GHI timestamp CSV for the 120/240 minute target joins.
3. Provide the DINOv2 and MobileNet pretrained weights, and train or supply the teacher checkpoint required by a KD experiment.
4. Adapt dataset, label CSV, pretrained-weight, teacher-checkpoint, cache and target-archive paths to your environment. Protocols contain paths from the original research environment. Editing a frozen protocol or replacing a referenced asset also requires updating any checksum that validates it.
5. Generate the external target archives and any teacher caches required by the selected runner before its training stage.

`solar_kd.paths` maps project paths from the original workspaces into this checkout. Paths to external datasets and weights still need local configuration. This is a source release; a clean clone by itself does not contain the external assets needed to reproduce training or CAM figures.

## Latest experiment entry points

| Horizon | Runner | Configuration |
| --- | --- | --- |
| 30 min | `scripts/train_pointwise_kd.py` | `configs/folsom_fpn_grid4_frozen_decoder_h30_e20.yaml` |
| 60 min | `scripts/train_pointwise_kd.py` | `configs/folsom_fpn_grid4_frozen_decoder_h60_e20.yaml` |
| 120 min | `scripts/train_pointwise_kd.py` | `configs/folsom_fpn_grid4_frozen_decoder_h120_e20.yaml` |
| 240 min | `scripts/train_h240_sequence.py` | `configs/folsom_single_horizon_fpn_h240_e20.yaml` |

Inspect supported arguments before launching a run:

```bash
python scripts/train_pointwise_kd.py --help
python scripts/train_h240_sequence.py --help
```

After configuring the external inputs, run a smoke check before training. For example:

```bash
python scripts/train_pointwise_kd.py --stage smoke --config configs/folsom_fpn_grid4_frozen_decoder_h30_e20.yaml --gpu 0
python scripts/train_pointwise_kd.py --stage train --config configs/folsom_fpn_grid4_frozen_decoder_h30_e20.yaml --gpu 0
```

Review each output directory before running a historical launcher: frozen experiment paths identify the original runs and may need to be changed for a new experiment.

## CAM visualization

`scripts/generate_latest_gradcam.py` creates four-stage Grad-CAM comparison galleries. `scripts/generate_h30_additional_cam.py` adds Eigen-CAM and regression Score-CAM for the 30 minute models. The scripts use the fixed selections, model checkpoints, prediction archives and prior gallery audit inputs from the research workspace; generated assets are not bundled here.

Eigen-CAM visualizes the dominant feature direction independently of the prediction target. The Score-CAM implementation is an explicitly documented regression adaptation using up to 32 channels, masking the newest image frame while holding older frames and GHI history fixed. Each heatmap is independently normalized, so color intensity is not an absolute importance comparison between models.

## Tests

```bash
python -m pytest -q
```

Tests that reference external research artifacts require those assets. Source-only validation and the results obtained for this export are recorded in `RELEASE_NOTES.md`.

## Third-party source

`src/solar_kd/vendor/dsd_lmpnet.py` comes from [DSD](https://github.com/jyh0526/DSD) at commit `050c40045a834c5b523d6aa76e42ff86f5df4709`. Its source is preserved with provenance in `src/solar_kd/vendor/README.md` and `source_audit.json`. The pinned upstream repository did not include a LICENSE file. No project-wide license is assigned by this export.
