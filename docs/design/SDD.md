# Software design document: CoreLog Vision

Status: validated by Felipe on 2026-12-18 (proposed 2026-12-17; CAOS_MANAGE `plans/corelog/plan.md`, step 4); the
ladder (BL-006) and the proposed methods (BL-007) are built from it.

CoreLog Vision reads drill-core lithology from core-tray photographs: per crop, along the hole, with an honest measure of
how far each answer can be trusted. This document is written after the research (CAOS_MANAGE
`wip/corelog/modelling-research-2026-12-14.md`, re-checked at source in `wip/corelog/dossier-recheck-2026-12-14.md`) and
the data study (`docs/architecture/10_dcid-data-study.md`), and before any model is trained on the full data (ADR-0075).
It covers the modelling work of requirements M1 to M9 (CAOS_MANAGE `plans/corelog/plan.md`); the requirements with their
gates are `docs/design/features/dcid-ladder/requirements.md`.

## Problem and non-goals

Problem: a geologist logs core tray by tray, assigning a lithology to each depth interval; the log feeds the geological
model and every decision downstream of it. The log is slow, and its consistency depends on the logger. CoreLog answers
three questions from tray photographs: which rock is this crop; where along the hole does the rock change; and is this
image something the model has never seen (a rock outside its classes, a damaged photograph, not core at all), so that it
says so instead of guessing. Each answer carries its evaluation on a split that cannot leak, because the public data
puts neighbouring crops of one core on both sides of its own split (`docs/architecture/10_dcid-data-study.md`).

Non-goals, each something a reader could reasonably assume:

- Mineralogy, grade or assay. CoreLog reads visible lithology from RGB photographs; hyperspectral scanners and assays
  answer other questions.
- Geotechnical logging (RQD, fracture frequency, orientation).
- Replacing the geologist's sign-off. CoreLog proposes and flags; a person accepts the log.
- Commercial use. DCID and every model trained on it are licensed CC BY-NC 4.0; CoreLog has no commercial use.
- A claim of accuracy on a mine's own core. DCID comes from South Australian wells; a site needs its own labelled check.

## Executive brief

The executive view is data, kept apart from this document, in English and Spanish, written from the research before
development: the exploration and resource-modelling programme whose drilling volume makes logging a bottleneck, the
quantified reason to act (10,659,000 m drilled in Australia in 2025; a Chilean exploration budget of USD 874.7 million,
51.4 percent of it in-mine), the outcomes CoreLog proves, its positioning against vendor claims that publish no
independent comparison, and its credibility. The file is written when CoreLog adopts the product template and its shell
(BL-011), whose schema 2.1.0 it must pass.

Data file: content/executive.json

## Research basis

The persisted dossier, summarised claim by claim; every source was read on the date of the dossier (2026-12-14), and the
four load-bearing claims were re-read at source on 2026-12-17.

| decision | what the research found | source |
|---|---|---|
| DCID is the real-data base: 35,000 crops of 512 x 512 in 7 classes and 35,000 in 35 classes, labels by depth interval of South Australian wells | Crops cut from SARIG tray scans; every crop of a logged interval takes its label | Li et al. 2025, https://doi.org/10.1016/j.petsci.2025.04.013 |
| DCID's own split is not trusted as held-out core | The article states only "8:2"; the data study shows the split is random over each class's source sequence | Li et al. 2025; `docs/architecture/10_dcid-data-study.md` |
| Every result is reported on a grouped split as well as the published one | Near-duplicates in a test set inflate accuracy (CIFAR: 9 to 14 percent relative drop on a duplicate-free test set) | Barz and Denzler 2020, https://arxiv.org/abs/1902.00423 |
| Grouping follows the source, not the item | Tile-level splits of one subject inflate performance by up to 41 percent | Bussola et al. 2019, https://arxiv.org/abs/1909.06539 |
| Contiguous blocks with a guard, not random folds | Block cross-validation wherever dependence exists, even when none is visible | Roberts et al. 2017, Ecography 40(8), https://doi.org/10.1111/ecog.02881 |
| The fine-tuned CNN family is the reference to beat | ResNeSt-50 fine-tuned reaches 99.60 percent accuracy on 10 core lithologies, on a random image-level split | Fu et al. 2022, https://doi.org/10.1371/journal.pone.0270826 |
| The published DCID numbers are near the ceiling on the 7-class variant and not on the 35-class one, the defect-injected sets or a lighting change | 7 classes, 32 px: 0.996 to 0.997 for the four convolutional networks, 0.987 (ViT-Patch16) and 0.989 (Mixer-B16); 35 classes: 0.979 to 0.986 for the four convolutional networks, 0.963 (ViT-Patch16) and 0.962 (Mixer-B16); with 40 percent defects: 0.970 to 0.992 (7 classes) and 0.912 to 0.960 (35 classes) over the six networks; 0.810 and 0.647 under combined lighting change | Li et al. 2025, Table 3 and section 5.2 |
| Out-of-distribution scores to compare | Class-conditional Mahalanobis on features; energy; nearest-neighbour distance | Lee et al. 2018, https://arxiv.org/abs/1807.03888 ; Liu et al. 2020, https://arxiv.org/abs/2010.03759 ; Sun et al. 2022, https://arxiv.org/abs/2204.06507 |
| Feature alignment for synthetic-to-real transfer | CORAL aligns second-order statistics without target labels; DANN aligns adversarially | Sun and Saenko 2016, https://arxiv.org/abs/1607.01719 ; Ganin et al. 2016, https://arxiv.org/abs/1505.07818 |
| Texture is a large part of the synthetic-to-real gap; randomising it widens the source domain | Global and local texture randomisation for segmentation | Peng et al. 2021, https://arxiv.org/abs/2108.02376 (as summarised in the dossier, D5) |
| BS-1 is a combination, not a first: generators adapted to real data and synthetic-to-real alignment exist | Meta-Sim fits a scene generator to the real distribution; DROPO and offline domain randomisation fit randomisation ranges to real data; SynSection pretrains a rock-image classifier on rule-based synthetic thin sections, then fine-tunes on real ones | Kar et al. 2019, https://arxiv.org/abs/1904.11621 ; Tiboni et al. 2023, https://doi.org/10.1016/j.robot.2023.104432 ; SynSection 2025, https://doi.org/10.1016/j.marpetgeo.2025.107490 ; prior-art report `wip/corelog/prior-art-bs-2026-12-17.md` |
| BS-2's architecture is known; its use for contacts on core photographs is not | Dilated temporal convolutions with a boundary branch over per-frame features (MS-TCN, ASRF); a sliding-window model over core photographs predicts lithology at centimetre scale and does not predict contacts accurately | Abu Farha and Gall 2019, https://arxiv.org/abs/1903.01945 ; Ishikawa et al. 2021, https://arxiv.org/abs/2007.06866 ; Martin et al. 2021, https://doi.org/10.3389/feart.2021.659611 |
| Calibration is reported and corrected by temperature scaling | Modern networks are overconfident; one temperature fitted on held-out data fixes most of it | Guo et al. 2017, https://arxiv.org/abs/1706.04599 |
| The problem context | 10,659,000 m drilled in Australia in 2025 (up 11.4 percent); Chile's 2025 exploration budget USD 874.7 million, USD 449.3 million in-mine | Geoscience Australia, https://www.ga.gov.au/amer2025/mineral-exploration-expenditure-and-drilling-trends ; Cochilco 2025, https://www.cochilco.cl/web/download/1007/2026/15282/catastro-de-empresas-exploradoras-actualizacion-2025.pdf |

UNVERIFIED: the currency of Geoscience Australia's "3.9 billion" expenditure (the page gives none); a quantified
inter-logger disagreement rate for core lithology and a manual logging cost per metre (no primary source found); the
absence of prior work combining BS-1's three parts on core photographs, and of contact localisation on core-tray
photographs, beyond the sources the prior-art search read (most by abstract; citation indexes failed); the
self-supervised (DINOv2) results on core photographs (none found in peer-reviewed form); the arXiv
record of Peng et al. 2021 (the query of 2026-12-17 returned no entry).

## Sizing and contracts

The boundaries, each a schema with an example and a test on each side (ADR-0080); the catalog is
`docs/contracts/catalog.md`.

- **The split** (`corelog.dcid-splits/v2`, `data/derived/dcid/splits.json`): per variant, class and published side, one
  string per fold over the file indices (`T` train, `E` test, `G` guard, `-` absent). Every training, evaluation and
  notebook reads it; none re-derives a split.
- **The training manifest** (`corelog.train-manifest/v1`, one per run, `data/derived/ladder/runs/<run>.json`): method,
  variant, fold, seed, image counts per class actually used, preprocessing, hyperparameters, software versions, wall time,
  peak GPU memory, the hash of the split file, and the weights' hash (weights live in the models root, never here).
- **The ladder record** (`corelog.ladder/v1`, `data/derived/ladder/results.json`): per method and split, per fold and
  seed, accuracy, macro-F1, per-class recall, the confusion matrix, expected calibration error before and after
  temperature, the label-permutation null, and the out-of-distribution scores; the App, the docs and the report read it,
  never a retyped number (M6, BL-010).
- **The sequence record** (`corelog.sequence/v1`): per sequence, the true and predicted contacts and the interval labels.
- **The browser models** (`*.onnx` in `data/derived/`): fixed input `float32[N,3,224,224]`, outputs `logits[N,C]` and
  `f[N,D]`; the parity record (`corelog.parity/v1`) holds the offline and in-page logits per test crop.
- Existing, unchanged: the case manifests and traces of the synthetic lane, `corelog.real/v1` (the shipped real samples),
  `ood-detector.json`.

Missing data: an image whose archive entry fails its CRC is absent (`-`), never replaced; a run whose manifest lacks a
field fails its contract test; a method with no record shows "not measured" in the App.

## Visualization catalog

| id | question | data contract | kind | interactions | linked views | placement |
|---|---|---|---|---|---|---|
| V1 | Which rock is where along this hole? | case manifest and trace; `corelog.sequence/v1` for real sequences | The system: the core tray, rows in depth order, with the predicted lithology band and the depth strip log beside it | Select a row or a depth; scrub depth; toggle model | V2 crop detail, V4 strip log, V5 window classifier | App tray view, story context step |
| V2 | Why did the model call this crop this rock? | the crop, its logits and feature from the browser model | Component: one crop with its class evidence (the per-class probability and the nearest training crops of the predicted class) | Select a crop; switch model; compare with the nearest training crops | V1 tray, V3 feature space | App crop inspector, story evidence step |
| V3 | Is this crop like anything the model knows? | `ood-detector.json`, the feature `f`, the training class statistics | Domain diagram: the feature space projected to two dimensions with class regions and the out-of-distribution score of the selected crop | Hover a point for its crop; select a class region; threshold the score | V2 crop, V6 comparison | App novelty view, story caution step |
| V4 | Where does the rock change, and how sure is the change? | `corelog.sequence/v1` | Dynamics: lithology probability along depth with predicted and true contacts | Scrub depth; select a contact for its window; toggle the sequence model and the smoothed crop classifier | V1 tray, V5 windows | App strip-log view, story finding step |
| V5 | How does the method turn windows into a log? | the live engine's windows, their logits and the sequence model's states | Method at work: the sliding window over the tray, the per-window class, the run merge or the sequence model's contact decision at the cursor | Step the window; show before and after the merge or the sequence step | V1, V4 | App method view, story method step |
| V6 | Which method should a site use, at what size and cost? | `corelog.ladder/v1`, `corelog.parity/v1` | Decision comparison: macro-F1 on the block split against model size and browser latency, with confidence intervals; the published split shown beside it | Select a method; switch variant (7, 35), split, and test condition (clean, defects, lighting) | V2, V3 | Benchmark page and story decision step |

## Technology and versions

The product runs on the versions below; the training stack runs on the workstation only (ADR-0074). New pins are read
from PyPI on 2026-12-17.

| component | package | version | use | alternative considered |
|---|---|---|---|---|
| training | torch | 2.6.0 (CUDA 12.4 build) | training and evaluation on the GPU | JAX, rejected: the existing pipeline and ONNX export are torch |
| training | torchvision | 0.21.0 | ResNet-50, MobileNetV3, image transforms | none: paired with torch |
| training | timm | 1.0.32 (released 2026-12-08) | ConvNeXt-Tiny, EfficientNet, ViT-S and DINOv2 weights under one interface | hand-loaded weights, rejected: one interface for every family |
| training | peft | 0.22.0 | LoRA on the transformer families | full fine-tuning only, rejected: 8 GB of GPU memory |
| classical | scikit-learn | 1.10.0 | SVM, random forest, logistic heads, metrics | none: the reference implementation |
| classical | scikit-image | 0.26.0 | GLCM (Haralick) and LBP texture features | OpenCV, rejected: no GLCM |
| statistics | scipy | 1.18.1 | tests and bootstrap helpers in the data study | none |
| export | onnx | 1.17.0 | the browser models | none: onnxruntime-web reads it |
| parity | onnxruntime | 1.32.0 | the offline side of the browser parity check | torch outputs, rejected: the parity must run the same file |
| web | onnxruntime-web | 1.27.0 (installed) | the models in the page | none |
| data | pillow | 12.3.0 | decoding | none |
| data | numpy | 2.4.6 | everything | none |

## Resources

Measured on the development workstation (Windows 11, RTX 4070 Laptop GPU 8 GB, driver 617.71) on 2026-12-14 to 2026-12-17,
except where a row says "estimate"; each estimate is replaced by its measurement in the run manifest of the first run.

| stage | memory | disk | time | where it runs |
|---|---|---|---|---|
| bake (the data study: feature pass over 98,000 images, then `study`) | 1.1 GB GPU during the feature pass | 3.82 GB archive in the data root; 0.15 GB of features per 35,000 images in the data root; 0.19 MB committed (`measure.json`, `splits.json`) | about 2,000 images a minute (28 ms per image, CPU-bound); `study` under 5 minutes | workstation, never CI |
| training (the ladder: 5 folds x 3 seeds per method; decoded crops cached at 224 px) | at most 8 GB GPU (batch sized to fit) | 5.3 GB of decoded crops in the training root; weights in the models root | estimate: 3 to 6 hours per fine-tuned family, under 10 minutes per classical method | workstation GPU, never CI |
| tests (pytest, the data study's tests) | under 1 GB | temporary files in the temp root | 11 tests in about 2 s | workstation and CI (the pure tests) |
| build (`npm run build`) | the current build's | the site with the browser models (budget below) | the current build's | workstation and CI web job |
| deploy (GitHub Pages) | none | the site; browser models at most 10 MB in all | one Pages deploy | CI after main |

## Lanes

- Offline: the data study, the ladder and the proposed methods train and evaluate on the workstation GPU from the data
  root; they write records and ONNX models, never raw data, into the repository.
- Replay: the committed records (`ladder/results.json`, `sequence`, `parity`) drive the Benchmark page and the story.
- Live: the browser runs the chosen ONNX model on every window of the selected tray or real crop; its budget is 10 MB of
  models and a median of 30 ms per 224 px window in the reader's browser (measured by the Benchmark page, recorded by the
  parity check).

## Method ladder

Every method is evaluated on the contiguous-block folds of DCID-512-7 and DCID-512-35 (5 folds, 3 seeds for trained
methods), with the published split beside it, and under three test conditions: clean, the defect sets, and the article's
combined lighting change applied at test time. The tier column is internal to this document.

| id | tier | method | acceptance criterion | gate |
|---|---|---|---|---|
| L-1 | classical | Colour moments, GLCM (Haralick) and uniform LBP features with an RBF SVM and a random forest | Recorded for every fold and condition with its confusion matrix; its macro-F1 is the floor every learned method must beat by its confidence interval | `tests/ladder/test_record.py::test_every_method_has_every_fold` |
| L-2 | classical | The shipped browser nearest-centroid colour and texture baseline, on the same folds | Recorded as above, so the shipped baseline is measured on real core | `tests/ladder/test_record.py::test_every_method_has_every_fold` |
| L-3 | sota | ResNet-50 fine-tuned end to end from ImageNet weights | Recorded as above, with the training manifest of every run | `tests/ladder/test_manifest.py::test_manifest_matches_the_split_and_the_record` |
| L-4 | sota | ConvNeXt-Tiny fine-tuned end to end | as L-3 | as L-3 |
| L-5 | sota | DINOv2 ViT-S/14 features: a linear probe, and LoRA fine-tuning | as L-3 | as L-3 |
| L-6 | sota | MobileNetV3-Large and EfficientNet-B0 fine-tuned (the browser candidates) | as L-3, plus size and browser latency | as L-3 and `tests/ladder/test_parity.py` |
| L-7 | sota | The published DCID results (the article's Table 3, its own split, 32 px) as the external reference | Shown beside the ladder, labelled with their split and resolution, never mixed into its statistics | `tests/ladder/test_record.py::test_published_reference_is_labelled` |
| L-8 | sota | Out-of-distribution scores on the best features: Mahalanobis, energy, k-nearest-neighbour distance | AUROC, AUPR and FPR at 95 percent TPR on three families: held-out lithologies (leave-lithology-out on DCID-512-35), the defect sets, and non-core images | `tests/ladder/test_record.py::test_ood_families_are_all_measured` |
| L-9 | classical | Crop classifier plus majority smoothing, and a hidden Markov model decoded by Viterbi, along a sequence (the sequence baselines) | Contact placement error and interval F1 recorded on every sequence set | `tests/ladder/test_sequence.py::test_baselines_recorded` |
| L-10 | beyond | BS-1, defect-calibrated generator pretraining with correlation alignment | The hypotheses of BS-1 below, tested as stated; reported as a negative result if they fail | `tests/ladder/test_record.py::test_bs1_hypotheses_have_their_test` |
| L-11 | beyond | BS-2, contact localisation along the hole from core-tray windows | The hypotheses of BS-2 below, tested as stated; reported as a negative result if they fail | `tests/ladder/test_sequence.py::test_bs2_against_the_baselines` |

Statistics, for every comparison: the mean over folds and seeds with a 95 percent interval over the 15 runs; a paired
bootstrap over test images within each fold for the difference between two methods; a label-permutation null for each
method (accuracy with shuffled training labels); expected calibration error with 15 bins before and after a temperature
fitted on a validation block taken from the training side with its own guard. Hyperparameters are chosen on that
validation block only.

## Cases

The synthetic lane keeps its 8 cases (three lithology suites, three image-quality cases, two closed-form controls;
`docs/cases/README.md`). The real lane adds evaluation sets, not App cases:

- **R-CLEAN**: the test blocks of every fold, DCID-512-7 and DCID-512-35.
- **R-DEFECT**: the defect sets (`noise-512-7`, `noise-512-35`), read against the base split's sides
  (`measure.json`, `nearest_base_image`).
- **R-LIGHT**: the test blocks under the article's combined brightness, contrast, saturation and hue change, fixed seeds.
- **R-UNKNOWN**: leave-lithology-out folds of DCID-512-35: for each of five held-out groups of sub-lithologies, a model
  trained without them must flag them.
- **R-SEQ**: real-texture sequences with exact contacts, built by concatenating, in source order, runs of consecutive
  test-block crops of different classes; contacts are exact by construction, texture is real.
- **S-SEQ**: the generator's trays with their exact contacts, grouped by hole.

## Oracles

- The generator's ground truth for the synthetic lane (exact lithology per pixel and exact contacts).
- The construction of R-SEQ: a contact sits exactly where two runs meet.
- The label-permutation null: a method that beats its own null by less than its interval has learned nothing.
- The browser parity: the in-page logits equal the offline ONNX logits to 1e-4 per crop.
- The split's own test: no training image within the guard of a test image (`tests/test_dcid_study.py`).

None of these is a model judging a model.

## Beyond the state of the art

**BS-1. Defect-calibrated generator pretraining with correlation alignment.** Its parts exist separately (Meta-Sim,
DROPO, SynSection, CORAL); the claim is the combination on core-tray photographs, with each part's share measured:
the generator's appearance ranges are fitted to statistics measured on the target dataset's own crops and defect
images by a recorded procedure, and three ablations isolate the gain (the same generator with wide uncalibrated ranges;
calibration without CORAL; CORAL without calibration). Hypothesis H1a: with at most 100 labelled
real crops per class, a network pretrained on CoreLog's procedural generator, whose appearance (colour moments, blur,
shadow, wetness, marks) is randomised within ranges measured on DCID's own crops and defect sets, and then aligned to
unlabelled real crops of the training side by CORAL, reaches a higher macro-F1 on the block folds than the same network
initialised from ImageNet and fine-tuned with the same labels. H1b: its accuracy under R-LIGHT and R-DEFECT falls less
than that of the best ladder method. Method: the generator's appearance parameters are fitted to the measured statistics
(the measurement is part of the method, recorded); pretraining on generated crops of the seven classes' synthetic
analogues; CORAL loss on penultimate features between generated and real unlabelled crops; fine-tuning with 0, 10, 100
and 1,000 labelled real crops per class. Evaluation: the learning curve with paired bootstrap per fold at each label
count; refuted if no label count shows a gain whose interval excludes zero; each ablation is reported with the same test, so a
gain that the uncalibrated generator also reaches is credited to pretraining, not to calibration.

**BS-2. Contact localisation along the hole from core-tray windows.** The architecture is the action-segmentation family
(MS-TCN with an ASRF boundary branch); the claim is its first use for lithological contacts on core-tray photographs, with
a contact metric and a baseline set the core literature does not report (Martin et al. 2021 predict lithology along
cores and state that contacts are not always predicted accurately). Interval labels give both ends of every interval,
so the training is fully supervised; nothing here is weakly supervised. Hypothesis H2: a one-dimensional model over the
sequence of window embeddings along the hole (a dilated temporal convolution with a contact head) places contacts closer to the truth than the best crop classifier followed by majority smoothing or by a hidden
Markov model, at equal or better interval F1. Method: frozen embeddings from the best ladder backbone; a dilated temporal
convolution predicting the class per position and a contact probability between positions; trained on S-SEQ and on
R-SEQ built from training blocks only. Evaluation: on R-SEQ from test blocks and on held-out-hole S-SEQ, the mean absolute
contact placement error, the two-sided contact distance, the false contacts per 100 windows and interval F1, with paired
bootstrap over sequences; refuted unless the contact distance is lower than both the hidden Markov model's and majority
smoothing's, each interval excluding zero, at an interval F1 not below either (amended on 2026-12-18 before any result,
see "Decisions recorded during the build").

Each proposal gets a manuscript of its own and a level 4 notebook in each language; the technical report covers the
ladder, the study and both proposals. T-BS0, the prior-art search (`wip/corelog/prior-art-bs-2026-12-17.md`), found both INCREMENTAL: neither is called a
new model; each is stated by its difference from the closest work above, and the manuscripts carry that comparison.

## Decisions recorded during the build

Settled on 2026-12-18 while BL-006 and BL-007 were implemented, before any ladder, BS-1 or BS-2 result existed. Each
one fills a detail the sections above leave open; the one amendment of a rule (H2's statistic) is marked as such. The
code review of that day (CAOS_MANAGE `wip/corelog/review-ladder-code-2026-12-18.md`) prompted the entries from
"Selection per split" on.

- **BS-1's network.** Every arm uses MobileNetV3-Large from ImageNet weights (L-6, the browser candidate), on the block
  folds of DCID-512-7, with the learning rate the ladder selected for that family on the same fold. Arms: the ImageNet baseline, BS-1
  (calibrated generator with CORAL) and the three ablations (calibration without CORAL, CORAL without calibration,
  neither). Each pretraining set holds 2,000 analogue crops per class, rendered once by the page's own generator
  (`frontend/src/cv/analogues.ts`); pretraining runs 4 epochs at learning rate 1e-3 with CORAL weight 1.
- **What the calibration reads.** The appearance vectors come from the fold's training side and the defect set's
  published training side. H1b's defect condition is scored on the defect set's published test side, so no scored image
  was measured.
- **Label counts.** k in {0, 10, 100, 1,000, all} per class, the same crops for every arm at a given fold and seed. A
  small k trains for at least 300 steps. "all" is the upper reference and the arm H1b uses. The ImageNet arm is not run
  at k = 0: its head is untrained, so it is at chance by construction.
- **R-SEQ inputs.** BS-2 and the baselines read the seed-0 network of the best ladder family on each block fold of both
  DCID variants.
- **S-SEQ.** The holes:
  - 60 holes, 20 for each of the generator's three lithology suites (porphyry, sedimentary, volcanic). Image quality
    cycles through clean, shadow and wet.
  - Each hole is 3 trays of 4 channels, each channel 224 x 1,792 px. Windows are 224 px squares every 56 px, labelled
    by the generator's lithology at their centre column, so contacts are exact at window resolution.
  - Five folds of holes, balanced by suite: test holes, validation holes from the next fold, training holes from the
    other three.

  The methods:
  - The embeddings come from the best family's seed-0 network on DCID-512-7's published split, a network that never
    saw a generated tray.
  - The generator's six lithologies are not DCID's classes, so the baselines' crop classifier is a logistic regression
    on those embeddings. It is fitted on the training holes, with its regularisation chosen on the validation holes.
  - BS-2 trains on 600 spans of 40 to 120 windows cut from the training holes. Validation and test sequences are whole
    holes, and the record lists every test hole.

- **Selection per split.** Every hyperparameter is chosen on the validation block of the split it is used on: per
  family or method, per variant and per split, seed 0, by validation macro-F1, and the choice is recorded per split in
  `data/derived/ladder/selection/<method>.json`. A single choice on one fold's validation block and reused elsewhere
  would leak: every image is a test image of exactly one block fold, so fold 0's validation block lies on another
  fold's test side (on DCID-512-35, all 2,450 of its images are on fold 4's).
- **H2's statistic (amendment).** H2 is decided by the two-sided contact distance: every true contact's distance to the
  nearest predicted contact plus every predicted contact's distance to the nearest true one, divided by the number of
  true contacts (zero when both sets are empty, the sequence length when only one is). It is divided by the true
  contacts and not by every contact, because the average over every contact let an added predicted contact lower the
  score: a path that flickers across a boundary (contacts at 19, 20 and 21 for a truth at 20) scored 0.5 where a clean
  path one window late scored 1.0 (re-review 2026-12-18, N2); now both score 2.0, and an added predicted contact adds its
  non-negative distance, lowering the score only when it moves closer to a true contact. The one-sided contact error,
  from each true contact to the nearest predicted one, is still
  reported, but it cannot decide H2: a path that places a contact at every window scores zero on it. The same distance
  chooses the majority window, the hidden Markov stay probability and BS-2's contact threshold on the validation
  sequences. H2 now has to beat both baselines, not the hidden Markov model alone, and its interval F1 must not fall
  below either (neither F1 difference's interval lies below zero).
- **Where H2 is judged.** One verdict per lane (R-SEQ on each DCID variant, S-SEQ) and one pooled verdict over every
  test sequence of the three lanes, the latter written only from one run over all three. The per-lane verdicts are the
  primary ones: DCID-512-7 and DCID-512-35 share photographs (8,209 images), so their sequences can hold the same images
  and the pooled interval is not over independent sequences; the pooled record's `scope` says so (re-review N8). Whether H2 is also scored on
  R-SEQ under R-LIGHT is decided after the DCID-512-35 runs and recorded here.
- **H1a's label counts.** H1a is judged at k = 10 and k = 100 per class, the counts its statement names ("at most 100");
  1,000 and "all" are reported on the curve.
- **H1b.** BS-1 with all labels against the ladder method with the highest mean clean macro-F1 on the DCID-512-7 block
  folds, read from the ladder record. The bootstrap is paired: one resample of each fold's test images is applied to both
  methods and to the clean and lit copies of the same images; one resample of the defect test images is applied to both
  methods. H1b holds only when both R-LIGHT and the defect condition hold.
- **Ablation contrasts.** Beside each arm's gain over ImageNet, three paired contrasts at every label count, k = 0
  included (the heads after pretraining alone, where calibration should matter most; there is no ImageNet run at k = 0,
  so the gain table has none), credit each
  part of BS-1: calibrated with CORAL against uncalibrated with CORAL (the calibration, given alignment), calibrated with
  CORAL against calibrated alone (the alignment), calibrated against uncalibrated (the calibration alone).
- **One pretraining per fold and seed.** Each of a pretrained arm's fifteen runs per label count starts from its own
  pretraining (seed 100 times the fold plus the seed), so the interval over the fifteen runs covers the pretraining's
  variation as well as the fine-tuning's. A first version pretrained once per fold, which made the three seeds of a fold
  share one network and the interval narrower than five independent pretrainings justify (draft review, 2026-12-18).
- **The calibration reads clean defects only.** The defect images whose bytes equal a base image are left out of the
  calibration as they are out of R-DEFECT.
- **Comparisons in the ladder record.** Every method is compared with each L-1 baseline (the RBF SVM and the random
  forest) by a paired bootstrap of accuracy and of macro-F1; the best method's row against the others is kept and
  labelled descriptive, since it is picked on the same test sides. The defect set holds the same images in every fold,
  so each image's outcome is averaged over the folds before resampling. The label-permutation null is one run per
  split; its interval counts each null run once, not once per seed.
- **Caches and reuse.** A render cache writes its key after its data: the analogue plan (and S-SEQ's plan) goes to a
  temporary name and is put in place only after the data file is, so a render cut off at any step leaves the old key or
  none, never a new key over old data (re-review N3). A BS-1 pretraining is reused only when its record holds the SHA-256
  of the analogue set's plan and the PRETRAIN settings it was trained with and both equal today's, and a fine-tuned
  output only when its `corelog.bs1-run/v1` manifest records the same learning rate and the same pretraining file and
  weights SHA-256; a record or output without them is stale and redone (re-review N5). `bs1 manifests` completes a
  pretraining record written before those keys existed only when the record's own settings and pretrain seed are
  today's and the analogue set's plan and data are no newer than the weights, marking it `keys_backfilled`; any other
  old record stays stale.
- **Pairing is asserted.** Every paired comparison checks that both sides tested the same items: H1b compares the
  `test_idx` of BS-1 and of the ladder method and BS-1's saved `defect_idx` with the published test side of the defect
  set, and the ladder record's pairs compare the two methods' `test_idx` in every fold (re-review N7, N10). The record
  gates check that an interval is ordered and its resample count recorded, not that it contains its point estimate
  (N9).
- **Out-of-distribution details.** AUPR is computed step-wise over distinct scores, so tied scores cannot change it. A
  fitted temperature within 1 percent of its search bracket (0.05 to 20) is flagged in the record.
- **BS-2 ablation set.** Seven contrasts, scored on the same test sequences in the same order as the full network and
  recorded per lane under `ablation` (`corelog.sequence/v1` 1.1.0, whose record is now 1.2.0 for the contact distance; paired bootstrap, 2,000 resamples, seed 0):
  `argmax_head` (the network read per position by the argmax, no cuts or vote), `fixed_threshold` (threshold 0.5
  instead of chosen on validation), `no_boundary_loss` (boundary weight 0, read as `argmax_head`), `no_smoothing`
  (smoothing weight 0), `one_stage` (no refinement stage), `shallow` (4 layers, a receptive field of 31 windows instead
  of 511) and `probabilities_input` (the crop classifier's class probabilities as the input instead of the embedding).
  Retrained variants use the full model's seed (the fold). The same record version adds what the figures read: per fold
  the validation criterion of every candidate setting and the full model's loss per epoch, per lane the scores of every
  test sequence and three example sequences. On R-SEQ the training crops' probabilities, which the ladder does not
  save, come from the seed-0 network's linear head applied to the stored features.
- **BS-1 run manifests.** Every BS-1 run has a manifest (`corelog.bs1-run/v1`) in `data/derived/ladder/bs1-runs/`,
  written by `run_fold` right after the run's `.npz`: the arm, label count, fold, seed, learning rate, the pretraining
  it started from (weights file, its sha256 and seed), the sha256 of the labelled crop indices, steps, wall time, peak
  GPU memory, software and the sha256 of the outputs. `bs1 manifests` writes one for every `.npz` that has none (peak
  memory null, `written_at_run_time` false), recomputing the labelled crops with the same function the run used.
- **BS-1 feature gap.** `bs1 gap` measures, per fold, seed and arm, the mean gap and the covariance (Bures) gap between the penultimate features of generated and real training-side crops, under that arm's own network in eval mode: at most 300 crops per class from the real training side and from each analogue set, drawn with seed 1000 x fold + seed, the real sample identical for every arm of a fold and seed. It writes `gap-<fold>-s<seed>.json` (reused only while every arm's weights SHA-256 is unchanged; an arm without weights is recorded absent) and `analyse` adds the optional key `feature_gap` (`corelog.bs1/v1` 1.2.0), absent without a gap file. It serves the generator-pretraining manuscript's conjecture on the distance between calibrated crops and real ones and its bound on the Bures term.

## Deploy driver

GitHub Pages (ADR-0054): a static site with committed records and ONNX models, no secret and no server. The models' budget
(10 MB in all) and the browser latency (median 30 ms per window) decide which ladder method ships; a method over budget
is reported, not shipped.

## Risks and kill criteria

- Risk: the block split still shares a long rock interval between sides (Red sandstone and Granite keep similarity past
  500 indices). Kill: the ladder's ranking is reported per class; a method whose gain comes only from those classes is
  stated so.
- Risk: the source order inferred from file indices is wrong for some class. Kill: the alignment share is recorded per
  class; a class at chance level is split by near-duplicate clustering instead, and the change is recorded.
- Risk: the ceiling. DCID-512-7 is near 0.99 under every split (a nearest-neighbour reader reaches 0.990 on the block
  folds, 0.949 on DCID-512-35); Kill: the decision rests on DCID-512-35, R-DEFECT,
  R-LIGHT, R-UNKNOWN and R-SEQ, where methods differ.
- Risk: the licence. The article reads CC BY-NC-ND, the data's own distribution CC BY-NC 4.0; the data's distribution
  licence governs the data and the models (CAOS_MANAGE `conventions/third-party-datasets.md`); the shipped samples stay
  verbatim. Kill: if the publisher states ND for the data, models trained on it are withdrawn from the site.
- Risk: compute. A family that does not fit 8 GB at a useful batch is run with LoRA or gradient accumulation and stated.
- Risk: the product is not on the template and shell. Kill: BL-011 adopts them before the App's new views ship; until
  then `scripts/check_sdd.py` cannot run on this repository.

## ADR fit

| ADR | Rule | Carried by |
|---|---|---|
| ADR-0054 | GitHub Pages for a static product | `deploy/`, the Deploy driver above |
| ADR-0057 | two contracts, named stages, lanes | `data-pipeline/`, the Sizing and contracts section |
| ADR-0069 | method vertical with its acceptance criterion | the Method ladder |
| ADR-0070 | Focus mode for the App | the shell, after BL-011 |
| ADR-0071 | sized containers, one tab row | the shell, after BL-011 |
| ADR-0074 | CI runs cheap checks only; training never in CI | the Resources and Lanes sections |
| ADR-0075 | every requirement names its gate | `docs/design/features/dcid-ladder/requirements.md` |
| ADR-0078 | rules live in the base | template and shell adoption, BL-011 |
| ADR-0080 | contract-first: catalog, one schema per boundary | `docs/contracts/catalog.md`, the contract tests |
| ADR-0082 | V1 to V6 with product-specific contracts; story mode | the Visualization catalog |
