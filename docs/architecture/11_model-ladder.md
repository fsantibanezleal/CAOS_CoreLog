# The model ladder on DCID: methods, protocol and records

This unit (BL-006) trains and evaluates every method of the SDD's Method ladder (`docs/design/SDD.md`, L-1 to L-8) on the
committed split of the data study ([page 10](10_dcid-data-study.md)). This page states what each run does. Every number
the App, the docs and the report show is read from the records it writes, never retyped (DL-013):

- `data/derived/ladder/runs/<run>.json`: one training manifest per run (`corelog.train-manifest/v1`,
  [schema](../contracts/schemas/train-manifest.schema.json));
- `data/derived/ladder/selection/<method>.json`: the hyperparameters chosen per method, variant and split, each on that
  split's own validation block;
- `data/derived/ladder/results.json`: the ladder record (`corelog.ladder/v1`, [schema](../contracts/schemas/ladder.schema.json));
- `data/derived/ladder/ood.json`: the out-of-distribution scores (L-8), copied into the record;
- `data/derived/ladder/published.json`: the published DCID results (L-7), beside the ladder and outside its statistics.

## 1. Inputs, read once

| step | command (precompute venv, from `data-pipeline/`) | output, in the training or data root |
|---|---|---|
| crop cache | `python -m pipeline.ladder.cache --zip <data root>/dcid/DCID.zip --out <training root>/corelog` | `crops224-<variant>.u8`: every readable image of the four variants, resized once from 512 to 224 px (Pillow bicubic); the damaged archive entry is left out and named |
| R-LIGHT cache | `python -m pipeline.ladder.light` | `crops224-<variant>-light.u8`: every crop of the two base variants under the article's combined lighting change |
| features | `python -m pipeline.ladder.classical features --dino` | colour, GLCM and LBP features (L-1), the shipped baseline's eight features (L-2) and the frozen DINOv2 features (L-5 probe), for the clean crops, the lit crops and the defect sets |
| non-core set | `python -m pipeline.ladder.ood dtd --dtd <data root>/dtd/dtd/images` | `crops224-dtd.u8`: the Describable Textures Dataset (Cimpoi et al. 2014, 5,640 images), centre-cropped and resized |

Roots come from `CORELOG_TRAINING`, `CORELOG_DATA` and `CORELOG_MODELS`; `scripts/run_ladder.sh` and
`scripts/run_classical.sh` run the whole ladder with them. Nothing here runs in CI (ADR-0074).

## 2. Splits and the validation block

Each method runs on the five contiguous-block folds of DCID-512-7 and DCID-512-35 and on DCID's own published split
(`pipeline/ladder/split.py`). A run trains on every training image of its split except its validation block: per class,
the last tenth of the training images of the longest stretch of the source sequence that lies farther than the guard from
every test image, and every training image within the guard of that block. Hyperparameters and the calibration
temperature are chosen on the validation block only; the manifest states, per class, the training, validation and test
counts and how many images the guards took. The gate `tests/ladder/test_split_reader.py` checks, for every fold, class
and the published split, that no training image is within the guard of a validation image, and on the block folds, of a
test image.

## 3. Methods

| id | method | trained how | chosen on the validation block |
|---|---|---|---|
| L-1 | colour moments (RGB, HSV), GLCM (32 levels; distances 1, 2, 4; four angles) and uniform LBP (8/1, 16/2): 64 features | RBF SVM; random forest (500 trees, seeds 0 to 2) | SVM C and the kernel width; the forest's features per split |
| L-2 | the shipped browser baseline: `frontend/src/cv/features.ts` ported line for line, on the crop resized to 24 px | nearest centroid, softmax over the negative squared distance | nothing to choose |
| L-3 | ResNet-50 (torchvision ImageNet weights) | fine-tuned end to end | learning rate |
| L-4 | ConvNeXt-Tiny (timm `convnext_tiny.fb_in1k`) | fine-tuned end to end | learning rate |
| L-5 | DINOv2 ViT-S/14 (timm `vit_small_patch14_dinov2.lvd142m`, 224 px) | a linear probe on frozen features; LoRA (rank 8 on the attention projections) with a trained head | probe C; LoRA learning rate |
| L-6 | MobileNetV3-Large and EfficientNet-B0 (timm ImageNet weights) | fine-tuned end to end | learning rate |
| L-7 | the article's Table 3 (32 px, its own split, trained from scratch) | not run here | none: labelled reference only |
| L-8 | Mahalanobis, energy and k-nearest-neighbour scores on the best family's features | the seed-0 networks of the block folds; five networks trained without one group of lithologies | none |

The fine-tuning recipe is the same for every family (`pipeline/ladder/train.py`, `RECIPE`): 8 epochs, batch 64, AdamW
with weight decay 0.05 on the weight matrices, a linear warm-up over the first 5 percent of the steps then a cosine decay
to zero, bf16 autocast. The augmentation is one affine resample per image: a random quarter turn, a horizontal flip with
probability one half, and a crop of area $`U(0.5, 1)`$ and aspect ratio log-uniform in $`[3/4, 4/3]`$ resized back to
224 px. The learning rate is chosen per family, variant and split on that split's own validation block, seed 0, from
$`\{10^{-4}, 3 \cdot 10^{-4}, 10^{-3}\}`$ (LoRA: $`\{3 \cdot 10^{-4}, 10^{-3}, 3 \cdot 10^{-3}\}`$), by macro-F1; seeds 1 and 2
and the label-permutation null of that split use the same rate. One choice reused across folds would leak: every image
is a test image of exactly one block fold, so one fold's validation block lies on another fold's test side. The
classical methods choose their grid point the same way.

## 4. Test conditions

- **Clean:** the test side of the split.
- **R-LIGHT:** the same test crops under the article's Combination setting (Li et al. 2025, section 5.2 and Fig. 20):
  brightness, contrast and saturation factors uniform in $`[0.5, 1.5]`$ and a hue shift uniform in $`[-0.1, 0.1]`$, in a
  random order per image, drawn once per variant from a fixed seed, rounded to 8 bits and cached, so every method reads
  the same images (`pipeline/ladder/light.py`).
- **R-DEFECT:** the variant's defect set (`noise-512-7` or `noise-512-35`): every image except the 4 and 10 that are
  byte-identical to a base image; the same images for every fold.

## 5. Metrics and statistics

Per run and condition (`pipeline/ladder/metrics.py`): accuracy; macro-F1; per-class recall; the confusion matrix; and
the expected calibration error over $`B = 15`$ equal-width confidence bins,

```math
\mathrm{ECE} = \sum_{b=1}^{B} \frac{|S_b|}{n} \left| \mathrm{acc}(S_b) - \mathrm{conf}(S_b) \right| ,
```

before and after a temperature $`T`$ that minimises the negative log-likelihood of the validation block,
$`T^\star = \arg\min_T -\sum_{i \in V} \log \mathrm{softmax}(z_i / T)_{y_i}`$ (golden-section search on $`\log T`$ over
$`[0.05, 20]`$; a $`T^\star`$ within 1 percent of either end is flagged in the record, since the minimum may lie outside).
The label-permutation null of each split is the same method trained on permuted training labels (seed 0); a method that
beats its null by less than its interval has learned nothing. Across runs, the record gives the mean over folds and seeds
with a 95 percent Student-$`t`$ interval, $`\bar{x} \pm t_{0.975, n-1}\, s / \sqrt{n}`$; the null's interval counts each
split's null run once. Between methods, a paired bootstrap of accuracy (2,000 resamples) and of macro-F1 (1,000) over the
test images, the 2.5 and 97.5 percent quantiles of the difference: every method against each L-1 baseline, and the method
with the highest mean macro-F1 against every other (descriptive, since it is picked on the same test sides). The clean
and lit test sides are the five folds pooled, each image once; the defect set holds the same images in every fold, so
each image's outcome is averaged over the folds before resampling. A pair is computed only when both methods were scored
on the same images in every fold (the two `test_idx` are compared, and the defect scores must number the defect set's
images): the bootstrap pairs them by position. The `comparisons` object has its own schema in `ladder.schema.json`
(per variant and condition: `best`, `against`, `baselines`, `reading`); BS-1 reads `comparisons[DCID-512-7].clean.best`
from it to fix H1b's ladder method. Every schema of the folder has an absolute `$id`, so the ladder schema's reference to
the out-of-distribution schema resolves.

Out-of-distribution scores (higher means more novel; `pipeline/ladder/ood.py`): the Mahalanobis score
$`\min_c (f - \mu_c)^\top \Sigma^{-1} (f - \mu_c)`$ with a tied covariance (Lee et al. 2018); the energy
$`-\log \sum_c e^{z_c}`$ (Liu et al. 2020); the distance to the 50th nearest training feature after L2 normalisation
(Sun et al. 2022). For each, AUROC, AUPR with the novel images positive (step-wise over distinct scores, so ties cannot change it), and the false-positive rate at 95 percent
true-positive rate, on three families: held-out lithologies (DCID-512-35 fold 0; the 35 classes in five groups of seven,
group $`g`$ holding the classes numbered $`n`$ with $`(n - 1) \bmod 5 = g`$; five networks, each trained without one group),
the defect sets, and the DTD textures as non-core images.

## 6. Gates

| requirement | gate |
|---|---|
| DL-004 every run's manifest matches the split | `tests/ladder/test_manifest.py::test_manifest_matches_the_split_and_the_record` |
| DL-005 every method on every fold, seed, variant and condition | `tests/ladder/test_record.py::test_every_method_has_every_fold` |
| DL-006 every metric per run | `tests/ladder/test_record.py::test_every_run_has_every_metric` |
| DL-007 the published results labelled and outside the statistics | `tests/ladder/test_record.py::test_published_reference_is_labelled` |
| DL-008 the out-of-distribution families measured | `tests/ladder/test_record.py::test_ood_families_are_all_measured` |
| the metrics themselves | `tests/ladder/test_metrics.py` (planted cases with known answers) |
