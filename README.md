# Priv-IHGR-Net

## Priv-IHGR-Net: Structured Evidence-Guided Privacy Protection for Trustworthy Gait Recognition

## Overview

Priv-IHGR-Net is a privacy-aware gait recognition framework that uses structured recognition evidence to coordinate local feature protection and controlled explanation disclosure.

The framework integrates hierarchical spatial reliability, temporal attention, and gradient-based identity contribution to derive relative protection priorities across spatial regions and temporal slots.

Privacy-guided feature sanitization (PGFS) selectively attenuates and perturbs local representations, while keyed revocable template projection (KRTP) generates quantized biometric templates for recognition within a protection domain. A risk-adaptive explanation release mechanism controls the spatial and temporal granularity of external diagnostic information.

The repository includes model implementations, training configurations, inference pipelines, and privacy evaluation protocols for CASIA-B and OU-MVLP.

## Main Components

- Hierarchical gait representation with spatial reliability and temporal attention.
- Structured evidence-guided risk estimation.
- Privacy-guided feature sanitization (PGFS).
- Keyed revocable template projection (KRTP).
- Adversarial gait energy image reconstruction training.
- Risk-adaptive explanation release.
- Membership inference and template inversion evaluation.
- Cross-domain linkage and joint-access evaluation.
- Template re-issuance and cumulative exposure analysis.

## Software Environment

The following configuration is recommended for model training, inference, and privacy evaluation.

| Component | Recommended Configuration |
| --- | --- |
| Operating System | Ubuntu 24.04 LTS (64-bit) |
| Python | 3.12 |
| PyTorch | 2.11.0 |
| Torchvision | 0.26.0 |
| CUDA Runtime | 13.0 |
| NVIDIA Driver | 580.65.06 or later |
| GPU | NVIDIA GeForce RTX 4090 (24 GB) |
| Numerical Precision | FP32 |

A CUDA-enabled NVIDIA GPU with a compatible driver is required for GPU-accelerated training and evaluation.

## Installation

### 1. Create the Python Environment

```bash
conda create -n priv-ihgr python=3.12 -y
conda activate priv-ihgr
```

### 2. Install PyTorch

Install PyTorch with CUDA 13.0 support:

```bash
python -m pip install --upgrade pip

python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu130
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Verify the Environment

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Unavailable')"
```

Training, inference, and evaluation use `cuda:0` by default. An alternative GPU can be selected using `--device cuda:1`.

### Reference Experimental Environment

The reference deployment-latency measurements were conducted on an NVIDIA GeForce RTX 3090 GPU using PyTorch 2.1.2, CUDA 12.1, and FP32 precision.

Direct numerical and latency comparisons should follow the corresponding experimental configurations, checkpoints, and evaluation protocols.

## Datasets and recorded protocols

Obtain CASIA-B and OU-MVLP from their respective providers. Set `CASIA_B_ROOT` and `OU_MVLP_ROOT` to the corresponding silhouette directories, and set `PROTOCOL_DIR` to the directory containing the recorded experimental inputs.

```bash
python prepare_data.py --dataset casia-b --root "$CASIA_B_ROOT" \
  --partitions "$PROTOCOL_DIR/casia_b_partitions.csv" --output data/casia-b
python prepare_data.py --dataset ou-mvlp --root "$OU_MVLP_ROOT" \
  --partitions "$PROTOCOL_DIR/ou_mvlp_partitions.csv" --output data/ou-mvlp
```

The partition CSV defines `sequence_id,split`. Use `subject/acquisition/view` for the sequence identifier and `fit`, `holdout`, `val`, or `test` for the split. Preprocessing indexes those recordings and writes `manifest.csv`. It accepts CASIA-B subject archives and nested frame directories, as well as OU-MVLP's original `Silhouette_<view>-<acquisition>/<subject>/` layout.

An existing manifest can be passed directly to the model commands. It must contain `sequence_id,subject,sequence,view,split,path`. Paths resolve relative to the manifest. A path may refer to a frame directory, a frame-array NPY, or an aligned NPZ with `silhouettes` and a Boolean `valid` mask. The input window contains 30 binary silhouettes at 64 by 44 pixels, with trailing zero padding for shorter recordings.

For OU-MVLP, recognition training and evaluation use the full 4,653-identity fitting, 500-identity validation, and 5,154-identity test partitions (Table 4B and Appendix S2). For the eight-view OU-MVLP privacy audits loading the full 4,653-class trained checkpoint, inversion (256 identities) and explanation-release (256 identities, with 128-identity validation calibration) evaluations use dedicated task manifests supplied through `--manifest` (`audit.py model`), while membership inference (512 identities) uses the corresponding recorded observation plan (`--plan`) or score cache (`--cache`) via `audit.py membership`. Pass `--calibrate-thresholds-from-val` to `audit.py model --task explanation` when calibrating disclosure thresholds from a dedicated attack-validation split (never from `test`). `audit.py` records checkpoint class counts, file SHA-256 digests, and per-split subject, view, and role counts in `audit.json`.

## Domain plans

Supply the protected experiments with a YAML domain plan using `--domains`. Store this file separately from the source tree. The plan uses the following fields.

| Field | Value |
| --- | --- |
| `domains` | Mapping from domain labels to quoted, 32-digit hexadecimal seeds |
| `enrollment` | Label of the domain used for validation and same-domain evaluation |
| `training` | Ordered labels for the projection training domains, distinct from the enrollment domain |
| `linkage.fit`, `linkage.val` | Lists of disjoint domain pairs for linker fitting (4 pairs in Table S1C) and validation (2 pairs in Table S1C) |
| `linkage.test` | Fixed audit domain pair (`[k1, k2]`) used for K0-K3, KP-F/KP-X, and J1 cross-domain evaluations |
| `linkage.retired` | Obsolete and replacement domain pair (`[k_old, k_new]`) for the K2 compromised-retired-key audit |
| `linkage.fresh` | Ordered list of fresh independent linkage domain pairs (20 pairs in Table S1C) |
| `linkage.reissuance` | Initial domain followed by successive replacement domains (cycle 0 plus 10 cycles in Table S4E) |

Only the keyed projection variants use `training`. The unlinking objective uses at least two training domains. Linkage entries apply to cross-domain audits; pass `--strict-protocol` to `audit.py model` to enforce the exact 4-fit, 2-val, 20-fresh, and explicit `linkage.retired` domain schedule. Checkpoints and reports record domain fingerprints rather than raw seeds.

## Train and evaluate

```bash
python train.py --config configs/casia_b.yaml --manifest data/casia-b/manifest.csv \
  --domains "$PROTOCOL_DIR/casia_b_domains.yaml" --output runs/casia-b
python evaluate.py --checkpoint runs/casia-b/best.pt --manifest data/casia-b/manifest.csv \
  --domains "$PROTOCOL_DIR/casia_b_domains.yaml" --output runs/casia-b/evaluation.json
```

Use `configs/ou_mvlp.yaml` with the OU-MVLP manifest and domain plan. Following Section 4.5.3 and Table S8D, validation runs every 5 epochs by default (`eval_interval: 5`, configurable via `--eval-interval`) and on the final epoch, selecting `best.pt` by post-warmup validation Rank-1. Each decoder and protector step verifies finite losses and finite parameter gradients before stepping, skips non-finite updates without modifying weights, and writes update counts and late-window validation decoder loss statistics to `training_summary.json`. A Full checkpoint stores the validation disclosure thresholds from the selected epoch. Continue a run with `--resume runs/casia-b/last.pt` and the same manifest and domain plan.

Evaluation excludes matching gallery and probe views. `--export` saves templates and the applicable disclosure payloads for the recorded partition. Use `inference.py --checkpoint`, `--input`, and `--domains` to process a single recording. Pass its registered identifier with `--sequence-id` to retain the experiment's sequence-specific noise stream.

The three reported model seeds are 42, 1024, and 2026. Set the model seed with `--seed` for each run. `train.py --risk-mask` selects a mask and its recorded attenuation factor for retraining. `evaluate.py --risk-mask` changes the mask at the checkpoint's fixed attenuation factor.

## Backbone correspondence and checkpoint compatibility

`models/ihgr_net.py` implements the hierarchical recognition evidence interface, including 1/2/4-strip local features, saliency-guided reliability assessment (SGRA), semantic key-frame aligner (SKA), pooled sequence representations, and training-class attribution logits.

The backbone implementation follows the hierarchical recognition evidence formulation described in *Towards Trustworthy Gait Recognition: Visualizing and Refining Hierarchical Motion Dependencies* (DOI: `10.1007/s40747-026-02381-6`).

When initializing from an existing IHGR-Net checkpoint with `--backbone-checkpoint`, `load_backbone_checkpoint()` checks exact parameter names and tensor shapes and reports any mismatch explicitly. If an upstream IHGR-Net checkpoint uses different parameter names for compatible layers, supply a YAML or JSON mapping file via `--backbone-key-map`.

## Privacy evaluation

```bash
python audit.py model --task linkage --strict-protocol --checkpoint runs/casia-b/best.pt \
  --manifest data/casia-b/manifest.csv --domains "$PROTOCOL_DIR/casia_b_domains.yaml" \
  --pairs "$PROTOCOL_DIR/casia_b_linkage_pairs" --output runs/casia-b/linkage
```

| Task | Inputs and reported quantities |
| --- | --- |
| `explanation` | Recorded pair lists. Offline `Raw` reference uses pre-sanitization finest-level recognition evidence, whereas localized disclosure policies use sanitized local evidence; `Permuted-Gate` uses a dedicated tier-permutation seed (`--permutation-seed`, default `101`). Reports standalone coverage, conditional and effective diagnostic retention on the fixed enrollment domain across all six policies, plus matched J1 three-way comparison (`template_only`, `explanation_only`, `template_and_explanation`) using per-endpoint dual-domain encodings from the same sanitization call when `linkage.test` is present (required under `--strict-protocol`), with subject-cluster bootstrap CIs, paired permutation p-values (`--permutation-unit`, `--permutation-method`), exceedance counts, and Holm correction. Use `--calibrate-thresholds-from-val` to calibrate thresholds strictly from the manifest's `val` split. |
| `linkage` | Recorded pair lists and linkage domain schedule. Fixed-distance `L0`, 16-dimensional block-statistic `L1` (Logistic and GBDT selected on validation AUC across fitting/validation key pairs), symmetric Siamese and bilinear-interaction MLP `L2` over fresh key pairs, key-access `K0` (fixed comparator `L0` reference) and `K1-K3` linkage plus `D1` inversion (`--skip-key-inversion` disables `D1`), and successive re-issuance with cumulative-history `L2`. |
| `known_pairs` | Recorded pair lists and linkage domain schedule. `KP-F` (unprotected/protected pairs) and `KP-X` (cross-domain pairs) mapping adaptation across distinct-subject budgets (`--known-pair-budgets 5 10 20 40`), reporting both linkage and `D1` inversion metrics while explicitly logging fitting and validation pair counts (`--strict-known-budget` disables validation tuning). |
| `inversion` | Fitting, validation, and evaluation recordings. Constant `training_mean` GEI pixel reference only (SSIM, IoU, optional LPIPS; no identity retrieval), independent `D0`/`D1` decoders with pixel metrics and clean-gallery identity recovery, and `clean_gei` retrieval reference. Install `lpips` and pass `--lpips` to include LPIPS. |
| `diagnostics` | Held-out recordings. Attribution deletion and fixed-checkpoint channel-mean local feature deviation (Fig. 10). |
| `latency` | Ordered observation CSV supplied by `--latency-sequences`. CUDA latency, percentiles, and peak allocated memory. The first 30 rows are warm-up observations. |

The `--pairs` directory contains `fit.csv`, `val.csv`, and `test.csv` with `left,right,label` columns. Endpoints are different recordings in the declared partition, with label 1 for the same subject and 0 for different subjects. Provide `--figure-sequences` for GEI and local feature figures. Figure and latency CSVs use a `sequence_id` column in the recorded order.

For membership inference, use `audit.py membership --cache` with a score NPZ. Its fields are `gallery_scores,labels,subjects,split`. The split records auxiliary fitting, auxiliary validation, and target evaluation as `fit`, `val`, and `test`. `--access TA` also reads `templates,centroid_scores`. For scores computed from recordings, use `--plan` with a JSON file whose `fit`, `val`, and `test` entries give `checkpoint`, `manifest`, `observations`, and the applicable `domains` path. Each observation CSV lists `sequence_id,role,label`. Use `--protocol P` or `--protocol S`, select sequence- or subject-level aggregation with `--unit`, and choose the auxiliary attacker family with `--attacker` (`auto` compares logistic and two-layer MLP candidates on validation AUC; `logistic`, `mlp`, and `gbdt` are also supported).

## Pretrained Checkpoints

Pretrained PyTorch checkpoints for CASIA-B (Full model across seeds 42, 1024, and 2026; IHGR-Net backbone at seed 42) and OU-MVLP (Full model at seed 42) are distributed in the [`v1.0.0` release](https://github.com/csgit0101/Priv-IHGR-Net/releases/tag/v1.0.0) as `priv-ihgr-net-checkpoints.zip`, accompanied by `SHA256SUMS.txt`.

```bash
sha256sum -c SHA256SUMS.txt
unzip priv-ihgr-net-checkpoints.zip
```

Extracting the archive places the checkpoint files under `checkpoints/`.

## Data Availability and Third-Party Notices

This repository contains the official source code, model configurations, training and inference scripts, and privacy evaluation pipelines for Priv-IHGR-Net. Restricted benchmark datasets (CASIA-B and OU-MVLP) must be obtained from their respective providers, and experimental domain keys are kept external to the repository as documented above. Dataset preparation, evaluation manifests, and experimental domain plans follow the protocols described in this repository; see the Data Availability Statement for access to recorded evaluation inputs and domain settings. Third-party references and upstream license terms are listed in [Third-party notices](THIRD_PARTY_NOTICES.md).
