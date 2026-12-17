# SeqCoSeg experiments

This repository contains the SeqCoSeg training and evaluation code for the three MRI sequences T1WI, CE-T1WI and T2WI on GCNC and FS-NPC.

| Entry point | Purpose |
| --- | --- |
| [GCNC_train.py](GCNC_train.py) | Train the GCNC decoder from a random initialization and lock the checkpoint at epoch 24. |
| [GCNC_test.py](GCNC_test.py) | Evaluate the GCNC internal validation and external test splits. |
| [FS_train.py](FS_train.py) | Train the FS-NPC decoder for 80 epochs and select the EMA checkpoint by validation Dice after largest connected component filtering. |
| [FS_test.py](FS_test.py) | Evaluate the FS-NPC validation and test splits. |

The two datasets use the same sequence coupling model in [model/](model/). The [src/](src/) directory contains dataset loading, MARS feature preparation, spatial transforms, training losses and evaluation.

| Methodology | Code |
| --- | --- |
| Shared lesion heatmap and reference window | `LesionLocalizationHead` in [model/locator.py](model/locator.py) and `reference_window_start` in [src/preprocess.py](src/preprocess.py) |
| Image-Conditioned Sequence Coupling (ICSC) | `joint_state_scores` computes the scores from `unary_evidence` and `pairwise_interactions` in [model/seqcoseg.py](model/seqcoseg.py) |
| Local State Co-occurrence Supervision (LSCS) | `local_state_frequencies` represents the target Q and `lambda_co` weights the loss in [model/seqcoseg.py](model/seqcoseg.py) |
| Decoding and segmentation loss | `decode_lesion_logits` marginalizes the joint states. `grid_loss` and `native_loss` apply the segmentation objectives in [src/losses.py](src/losses.py). |

## Environment and inputs

The experiment environment uses Python 3.11, PyTorch 2.6.0 (CUDA 12.4) and MONAI 1.5.2. Install the CUDA build of PyTorch and then the remaining dependencies.

    python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    python -m pip install -r requirements.txt

Set the following variables to inputs in your local experiment archive.

| Variables | Input |
| --- | --- |
| GCNC_MANIFEST, FS_MANIFEST | Original split JSON files. Their SHA-256 values are defined in [src/protocol.py](src/protocol.py). |
| GCNC_REFS, FS_REFS | Native label reference directories. Each case has the three native masks and checksum-backed metadata. |
| GCNC_IMAGES, FS_IMAGES | Aligned lossless slab caches. Supply these when the image paths in the manifest must be remapped. |
| GCNC_FEATURES, FS_FEATURES | Frozen MARS feature caches for the axial three-window experiments. |
| FS_EXTRA | Optional legacy feature cache root for FS training windows 3 and 4. These windows can also be generated in FS_FEATURES. |
| MARS_WEIGHTS, GCNC_LOCATOR, FS_LOCATOR | Official MARS encoder and the dataset-specific localization head checkpoints for feature generation. |

Existing GCNC feature archives use batched and targets subdirectories under GCNC_FEATURES. FS archives store three window NPZ files per case under the split directory, with the two supplementary training windows in FS_EXTRA. The preprocessing command below generates all five FS training windows under FS_FEATURES when rebuilding the cache. MRI, reference masks, feature archives and checkpoint files are supplied locally.

## Train

Use the prepared feature caches to fit a fresh decoder. Repeat with seeds 1381, 2026 and 3407 and distinct output directories to reproduce the three-seed experiment.

    python GCNC_train.py --manifest "$GCNC_MANIFEST" --reference-root "$GCNC_REFS" \
        --feature-cache "$GCNC_FEATURES" --seed 1381 --output runs/gcnc/seed1381

    python FS_train.py --manifest "$FS_MANIFEST" --reference-root "$FS_REFS" \
        --feature-cache "$FS_FEATURES" --fs-extra-cache "$FS_EXTRA" \
        --seed 1381 --output runs/fs/seed1381

Omit the supplementary cache argument when all FS training windows are in FS_FEATURES. Use the smoke flag with a separate output directory for a short train/val run. Use the resume flag to continue a run produced by these scripts.

## Validate and test

Use the run directory created above, or provide an archived decoder with the checkpoint argument. The optional sha256 argument verifies an explicit archived checkpoint. The test scripts default to both splits and support val or test individually. With overlays enabled, pass the image cache path if it differs from the path in the manifest.

    python GCNC_test.py --manifest "$GCNC_MANIFEST" --reference-root "$GCNC_REFS" \
        --image-cache "$GCNC_IMAGES" --feature-cache "$GCNC_FEATURES" \
        --run runs/gcnc/seed1381 --split both --visuals 1 --output results/gcnc/seed1381

    python FS_test.py --manifest "$FS_MANIFEST" --reference-root "$FS_REFS" \
        --image-cache "$FS_IMAGES" --feature-cache "$FS_FEATURES" \
        --run runs/fs/seed1381 --split both --visuals 1 --output results/fs/seed1381

Each split produces metrics.json and per_case.csv with Dice and HD95 for each sequence and both postprocessing variants. The paper uses the largest connected component per sequence on the native grid. Macro HD95 averages the three distances per case over cases with all three distances defined. The GCNC split uses the locked 165-case external cohort. The limit argument runs a subset for a quick check.

## Rename an archived checkpoint

The evaluation and preprocessing commands accept both the archived and current parameter names. To export a copy with the current names, use the migration command below with an unused destination path.

    python -m src.checkpoint_migration --kind decoder \
        archived/locked.pt weights/seqcoseg_gcnc_seed1381.pt
    python -m src.checkpoint_migration --kind localization \
        archived/locator.pt weights/lesion_localization_head_gcnc.pt

The decoder saves the unary head under `unary_head.*`, and the localization checkpoint saves its layers under `heatmap_head.*`. Supply the exported files through `--checkpoint` and `--localization-head`, respectively. Use the exported file's SHA-256 when supplying `--sha256`.

## Rebuild MARS features

When starting from the aligned MRI slab caches, run the preprocessing module with the official MARS weight and the corresponding trained lesion locator. It locates the strongest window on the shared heatmap, applies the three axial offsets and extracts the window features with the frozen encoder. FS-NPC applies its archived physical grid resampling before segmentation feature extraction.

    python -m src.preprocess --dataset gcnc --manifest "$GCNC_MANIFEST" \
        --reference-root "$GCNC_REFS" --image-cache "$GCNC_IMAGES" \
        --mars "$MARS_WEIGHTS" --localization-head "$GCNC_LOCATOR" \
        --feature-cache "$GCNC_FEATURES" --splits train val test

    python -m src.preprocess --dataset foshan --manifest "$FS_MANIFEST" \
        --reference-root "$FS_REFS" --image-cache "$FS_IMAGES" \
        --mars "$MARS_WEIGHTS" --localization-head "$FS_LOCATOR" \
        --feature-cache "$FS_FEATURES" --splits train val test

Choose a new feature directory when rebuilding from a different locator. The original code license for reused HSL-Net utilities is included in [src/LICENSE-HSL-Net](src/LICENSE-HSL-Net).
