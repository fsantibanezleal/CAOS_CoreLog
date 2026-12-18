# Defect-calibrated generator pretraining, and contact localisation along the hole

CoreLog proposes two methods of its own, each tested against the strongest method of the ladder
([11_model-ladder.md](11_model-ladder.md)) by a rule fixed in the design document before any run
([`docs/design/SDD.md`](../design/SDD.md)). The first asks whether a procedural generator whose appearance is fitted
to measurements of the target dataset can replace labelled real crops. The second asks whether a model over the
sequence of windows along a hole places lithological contacts better than a crop classifier followed by smoothing.
Neither is called a new model: each combines published parts, and each is stated by its difference from the closest
work (Martin et al. 2021, doi:10.3389/feart.2021.659611; Kar et al. 2019, arXiv:1904.11621; Ishikawa et al. 2021,
arXiv:2007.06866). A hypothesis that fails is recorded as refuted, with its interval.

Code: `data-pipeline/pipeline/ladder/bs1_calibrate.py`, `bs1.py`, `sequences.py`, `sseq.py`, `bs2.py`; the generators
run the page's own TypeScript (`frontend/src/cv/analogues.ts`, `frontend/src/cv/tray.ts`) through
`data-pipeline/pipeline/science/gen_analogues.mjs` and `gen_holes.mjs`. Records: `data/derived/ladder/bs1.json` and
`data/derived/ladder/sequence.json`.

## 1. Defect-calibrated generator pretraining

### 1.1 The measurement

Every crop of a fold's training side of DCID-512-7, and every crop of the defect set's (`noise-512-7`) published
training side, gives one appearance vector of ten fields. With luma $`Y = 0.299R + 0.587G + 0.114B`$ over the
$`n \times n`$ crop:

- the mean colour $`(\bar R, \bar G, \bar B)`$ and the contrast $`\sigma_Y`$;
- the correlation length $`\ell`$, the smallest lag at which the radially averaged autocorrelation of
  $`Y - \bar Y`$ falls below one half, computed from the power spectrum (Wiener-Khinchin):

```math
\rho(\mathbf{r}) = \frac{\mathcal{F}^{-1}\{|\mathcal{F}\{Y-\bar Y\}|^2\}(\mathbf{r})}{\mathcal{F}^{-1}\{|\mathcal{F}\{Y-\bar Y\}|^2\}(\mathbf{0})},
\qquad \ell = \min\{\, r : \langle \rho \rangle_{|\mathbf{r}| = r} < \tfrac12 \,\};
```

- the banding strength and direction, from the structure tensor of the luma gradient summed over the crop,
  $`J = \sum (\nabla Y)(\nabla Y)^\top`$ with eigenvalues $`\lambda_1 \ge \lambda_2`$:

```math
c = \frac{\lambda_1 - \lambda_2}{\lambda_1 + \lambda_2}, \qquad
\theta = \tfrac12 \operatorname{atan2}\!\left(2J_{xy},\, J_{xx} - J_{yy}\right);
```

- the sharpness $`s = \operatorname{Var}(\Delta Y) / \operatorname{Var}(Y)`$ with the four-neighbour Laplacian;
- the shading, the gradient magnitude of the least-squares plane $`Y \approx a u + b v + d`$ over the crop's
  normalised coordinates, divided by $`\bar Y`$;
- the marks, the share of pixels darker than the first percentile of the class's clean luma; that percentile is
  taken, per class, over 200 training crops chosen at random with the fold number as the seed.

The measurement is part of the method and is recorded per fold (`calibration-<fold>.json` in the data root). It reads
no test-side image: the clean test blocks and the defect set's published test side, where robustness is scored, stay
out.

### 1.2 The generator

Each analogue crop takes one measured vector of its class, drawn at random, so the generator samples the empirical
joint distribution and keeps the correlations between colour, contrast and texture; a vector comes from the defect
crops with the defect set's share, otherwise from the clean crops. The renderer (`analogues.ts`) builds a texture field
of the class's family (bedded, laminated, massive, granular, vesicular, veined; the article's Table 1 descriptions),
whose octave sum of value noise has a lattice step of $`1.6\,\ell`$ (the step of the lattice, not the field's own
correlation length, which is about the step divided by 1.6) and the measured banding direction and coherence. It adds the planar shading
and, above a share of 0.005, dark marks, then picks the blur whose sharpness is nearest the measured one by bisection
over $`\sigma \in \{0, 0.5, 0.75, 1, 1.5, 2, 3\}`$. Last, it rescales contrast on the unmarked pixels and shifts the
mean back to the measured colour. On 350 calibrated analogues of fold 0 (50 per class), each measured as a real crop is,
the rendered crops' measurements correlate with their target vectors at 1.000 for the mean colour, 0.947 for the
contrast, 0.889 for the correlation length (which saturates above about 15 pixels), 0.879 for the shading, 0.912 for
the dark-mark share and 0.792 for the sharpness, and only 0.18 for the banding coherence: the renderer follows colour,
contrast, shading and marks, and the texture fields only loosely.

The distance that matters for pretraining is in feature space, so `bs1 gap` measures it. For every fold, seed and arm the arm's network (eval mode, no augmentation, bf16) maps one fixed sample of real training-side crops and a sample of each analogue set to the pooled penultimate feature $`\Phi`$, at most 300 crops per class from each source, drawn with seed $`1000\cdot\text{fold}+\text{seed}`$ and the same real sample for every arm. With Gaussian surrogates $`(\mu,\Sigma)`$ of the two feature sets it reports the mean gap $`\lVert\mu_G-\mu_R\rVert^2`$, the Bures term $`d_B^2`$ and their sum, the 2-Wasserstein distance $`W_2^2`$, the CORAL value $`\lVert\Sigma_G-\Sigma_R\rVert_F^2/(4d^2)`$, and whether $`d_B^2\le\lVert\Sigma_G-\Sigma_R\rVert_F^2/(4\lambda_{\min})`$ holds, pooled and per class. The ImageNet arm gives the comparison under one fixed $`\Phi`$; each pretrained arm is measured on its own set and on the other one. `analyse` summarises the files as `feature_gap` in `bs1.json`, over the folds and seeds that have one.

The uncalibrated generator, the ablation, is the same renderer with each vector drawn from wide hand-set ranges
around a colour chosen from the class name alone (`bs1.UNCAL`, `bs1.UNCAL_RANGES`). Each set holds 2,000 crops per
class, rendered once per fold.

### 1.3 Pretraining with correlation alignment

The network is MobileNetV3-Large from ImageNet weights, the browser candidate of the ladder, for every arm. With
penultimate features $`F_s \in \mathbb{R}^{b \times d}`$ of an analogue batch and $`F_t`$ of a batch of unlabelled
real crops from the fold's training side (their labels are never read), the CORAL loss of Sun and Saenko
(arXiv:1607.01719) is the distance between the two feature covariances:

```math
C = \frac{1}{b-1}\,(F - \mathbf{1}\bar F)^\top (F - \mathbf{1}\bar F), \qquad
\mathcal{L}_{\mathrm{CORAL}} = \frac{1}{4d^2}\,\lVert C_s - C_t \rVert_F^2 .
```

Pretraining minimises the analogue cross-entropy plus $`\lambda\,\mathcal{L}_{\mathrm{CORAL}}`$ with
$`\lambda = 1`$, for 4 epochs at learning rate $`10^{-3}`$ (AdamW, weight decay 0.05, linear warm-up over 5 percent
of the steps, then cosine decay), with the ladder's augmentation.

### 1.4 Fine-tuning, the arms and the tests

Five arms share one protocol: the ImageNet baseline; the proposed method (calibrated generator with CORAL); and three
ablations (calibration without CORAL, CORAL without calibration, neither). Each is fine-tuned on $`k`$ labelled real
crops per class from the training side, $`k \in \{0, 10, 100, 1000, \text{all}\}`$, with the same crops for every arm
at a given fold and seed, at the learning rate the ladder selected for the family on that fold's own validation
block. A small $`k`$ trains for at least
300 steps. The ImageNet arm is not run at $`k = 0`$: its head is untrained, so it is at chance by construction. Five
block folds and three seeds give fifteen runs per arm and label count, each pretrained arm's run starting from a
pretraining of its own fold and seed, so the fifteen are independent replicates of the whole arm. Each run is scored on the fold's clean test
blocks, on the same blocks under the article's combined lighting change, and on the defect set's published test side.

**H1a.** At each $`k`$, the macro-F1 difference between an arm and the ImageNet baseline is averaged over folds and
seeds; its 95 percent interval comes from 1,000 bootstrap resamples of the test images within each fold, the same
resample for both arms:

```math
\Delta(k) = \frac{1}{|\mathcal{R}|}\sum_{(f,s)\in\mathcal{R}} \Big[\mathrm{F1}\big(y_f, \hat y^{\,\mathrm{arm}}_{f,s,k}\big) - \mathrm{F1}\big(y_f, \hat y^{\,\mathrm{ImageNet}}_{f,s,k}\big)\Big].
```

H1a is supported when $`k = 10`$ or $`k = 100`$ gives an interval for the proposed arm whose lower end is above zero,
and refuted otherwise. The ablations get the same test against ImageNet, and three paired contrasts at every $`k`$, including $`k = 0`$ (pretraining alone), credit each part of the method: calibrated with CORAL against uncalibrated with CORAL (the calibration, given the
alignment), calibrated with CORAL against calibrated alone (the alignment), calibrated alone against uncalibrated alone
(the calibration without alignment). A gain that the uncalibrated generator also reaches is credited to pretraining,
not to calibration.

**H1b.** The accuracy drop from clean to the lighting change, and from clean to the defect test side, is compared
between the proposed arm with all labels and the best ladder method on the same folds, seed 0 of both methods:
$`D = (\mathrm{acc}_{\mathrm{clean}} - \mathrm{acc}_{\mathrm{cond}})_{\mathrm{ladder}} - (\mathrm{acc}_{\mathrm{clean}} - \mathrm{acc}_{\mathrm{cond}})_{\mathrm{proposed}}`$.
The ladder method is the one with the highest mean clean macro-F1 on the DCID-512-7 block folds, read from the ladder
record. The bootstrap is paired: in each of 1,000 resamples, one resample of each fold's test images is applied to both
methods and to the clean and lit copies of the same images, and one resample of the defect test images is applied to
both methods. H1b is supported for a condition when the interval of $`D`$ lies above zero, and H1b as a whole only when
both conditions are supported.

## 2. Contact localisation along the hole

### 2.1 The sequence sets

**R-SEQ** joins real texture with exact contacts. A sequence is a run of intervals, and each interval is a run of
crops of one class that are consecutive in that class's source order, all from one side of a block fold. Neighbouring
intervals have different classes, so a contact sits exactly where two intervals meet. No crop is used twice within a
set. Training sequences come from the training side, validation sequences from the validation block, and test
sequences from the test blocks (600, 60 and 200 per fold).

**S-SEQ** is built from the page's own tray generator, so its contacts are exact by construction. It has 60 holes:
20 for each of the porphyry, sedimentary and volcanic suites, with image quality cycling through clean, shadow and
wet. Each hole is 3 trays of 4 channels, and each channel is rendered 224 px high and 1,792 px long. Windows are
224 px squares read every 56 px along a channel, 29 per channel and 348 per hole. A window is labelled by the
generator's lithology at its centre column, so the continuous contact lies within half a stride of the window
boundary that the labels place. The holes fall into five folds, balanced by suite: test holes, validation holes from
the next fold, and training holes from the other three. No hole has two roles.

### 2.2 The baselines

Both baselines read a crop classifier's per-window class probabilities $`p_t`$. On R-SEQ this is the best ladder
family's seed-0 network of the fold. On S-SEQ it is a logistic regression on that family's embeddings, fitted on the
training holes, because the generator's six lithologies are not DCID's classes. Majority smoothing gives each
position the most frequent argmax class in a centred window of width $`w \in \{1,3,5,7,9,13\}`$. The hidden Markov
model has one state per class, self-transition $`p \in \{0.8, 0.9, 0.95, 0.98, 0.99\}`$ and the rest spread evenly.
Its emissions are scaled likelihoods $`p_t(c)/\pi(c)`$ with $`\pi`$ the training class prior, and it is decoded by
Viterbi:

```math
\hat c_{1:T} = \arg\max_{c_{1:T}} \Big[\log \pi(c_1) + \sum_{t=1}^{T} \log\frac{p_t(c_t)}{\pi(c_t)} + \sum_{t=2}^{T} \log A_{c_{t-1} c_t}\Big],
\qquad A_{ij} = \begin{cases} p & i = j \\ \frac{1-p}{C-1} & i \ne j. \end{cases}
```

$`w`$ and $`p`$ are chosen on the validation sequences by the contact distance $`D_K`$ of section 2.4.

### 2.3 The model

The model is a multi-stage temporal convolutional network (Abu Farha and Gall 2019, arXiv:1903.01945) with a boundary
branch (Ishikawa et al. 2021, arXiv:2007.06866), over the frozen window embeddings $`x_{1:T}`$. Each stage maps its
input to 64 channels and applies 8 dilated residual layers, with dilation $`2^{l}`$ at layer $`l = 0, \dots, 7`$:

```math
h^{(l+1)}_t = h^{(l)}_t + W_2\,\mathrm{ReLU}\!\Big(\sum_{j=-1}^{1} W_{1,j}\, h^{(l)}_{t + j\,2^{l}}\Big),
```

with dropout 0.3 inside the residual. A second stage refines the softmax of the first. A two-tap convolution on the
first stage's features gives the contact logit $`b_t`$ between positions $`t-1`$ and $`t`$. The loss sums, over
stages, the cross-entropy and the truncated smoothing term of MS-TCN, and adds a class-balanced binary cross-entropy
on the contacts:

```math
\mathcal{L} = \sum_{s}\Big[\mathcal{L}_{\mathrm{CE}}^{(s)} + 0.15\,\frac{1}{N_{\mathrm{tr}}}\sum_{t}\sum_{c}\min\!\big(\Delta_{t,c}^{2}, 16\big)\Big] + \mathcal{L}_{\mathrm{BCE}}\big(b, \mathbb{1}[\text{contact}]\big),
\qquad \Delta_{t,c} = \log \hat p^{(s)}_{t,c} - \log \hat p^{(s)}_{t-1,c},
```

where $`N_{\mathrm{tr}}`$ is the number of valid transitions (positions $`t`$ with a label, over the batch; padding
excluded) and the sum over $`t`$ and $`c`$ is of the clamped squared differences, so the term is divided by the
transitions and not by the classes; the BCE's positive weight is the ratio of non-contacts to contacts, and the previous
position's log-probability is held fixed. Training uses Adam at $`5 \times 10^{-4}`$ for 60 epochs, in batches of 16 sequences.
Inference keeps the local maxima of $`\sigma(b_t)`$ above a threshold chosen on the validation sequences from
$`\{0.3, \dots, 0.7\}`$ by the contact distance, taken greedily and at least 3 positions apart. Each resulting interval takes the class with
the largest summed probability over it (the refinement of the boundary branch).

### 2.4 Metrics and the test

Per sequence, with true contacts $`K`$ and predicted contacts $`\hat K`$:

```math
E = \frac{1}{|K|}\sum_{k \in K} \min_{\hat k \in \hat K} |k - \hat k| \quad (E = T \text{ if } \hat K = \emptyset), \qquad
\mathrm{FC}_{100} = \frac{100}{T}\,\big|\{\hat k : \min_{k\in K} |k - \hat k| > 2\}\big| .
```

$`E`$ is one-sided: a path with a contact at every window has $`E = 0`$. The two-sided contact distance counts the
predicted contacts too, divided by the number of true contacts, and decides H2:

```math
D_K = \frac{\sum_{k \in K} \min_{\hat k \in \hat K} |k - \hat k| + \sum_{\hat k \in \hat K} \min_{k \in K} |k - \hat k|}{|K|},
\qquad D_K = 0 \text{ if } K = \hat K = \emptyset, \qquad D_K = T \text{ if exactly one of them is empty.}
```

Dividing by $`|K|`$ and not by $`|K| + |\hat K|`$ makes every added predicted contact add its non-negative distance: it
lowers $`D_K`$ only by moving closer to a true contact. With a true contact at 20, a path that flickers across the
boundary (contacts at 19, 20, 21) and a clean path one window late (a contact at 21) both score 2.0 and the exact path
0; averaged over every contact, the flickering path scored 0.5 against the late path's 1.0.

Interval F1 is the segmental F1 at IoU 0.5 (Lea et al. 2017, doi:10.1109/CVPR.2017.113): a predicted interval is a
hit when its class equals a true interval's class and their intersection over union is at least one half, and each
true interval is matched once.

**H2.** H2 is refuted unless the contact distance $`D_K`$ is lower than both the hidden Markov model's and majority
smoothing's, each with a paired-bootstrap interval over test sequences (2,000 resamples) whose lower end is above zero,
at an interval F1 not below either (neither F1 difference's interval lies below zero). $`E`$ and $`\mathrm{FC}_{100}`$
are reported with the same bootstrap. The test is run on R-SEQ for each DCID variant and on S-SEQ, where each test hole
is also listed, and once more over the test sequences of the three lanes pooled; the per-lane verdicts are the primary ones, because
DCID-512-7 and DCID-512-35 share photographs, so the pooled interval is not over independent sequences. This rule replaced, before any result,
one judged on $`E`$ against the hidden Markov model alone (SDD, "Decisions recorded during the build").

### 2.5 Ablation

Seven contrasts, each scored on the same test sequences in the same order as the full network, so each is a paired
bootstrap (2,000 resamples, seed 0) of the full model's contact distance, contact error and interval F1 against the
ablation's (`bs2.ABLATIONS`, `bs2.ablation_record`). A variant that is retrained uses the same seed as the full model
(the fold number); an ablation read without cuts has no threshold, and one read with cuts chooses its threshold on the
validation sequences by the same criterion as the full model.

| Ablation | What changes | Question it answers |
|---|---|---|
| `argmax_head` | the full network read per position by the argmax of its last stage: no contact cut, no interval vote | what the boundary cuts and the interval vote add at inference |
| `fixed_threshold` | the full network with the contact threshold fixed at 0.5 instead of chosen on validation | what choosing the threshold on validation adds |
| `no_boundary_loss` | trained with the boundary weight 0 and read as `argmax_head` | whether the boundary loss improves the classes as a training signal (against `argmax_head`) |
| `no_smoothing` | trained with the smoothing weight 0, read with cuts and a chosen threshold | what the truncated smoothing loss adds |
| `one_stage` | one stage: no refinement stage | what the refinement stage adds |
| `shallow` | 4 dilated layers per stage: a receptive field of 31 windows instead of 511 | what the long temporal context adds |
| `probabilities_input` | the input along the sequence is the crop classifier's class probabilities (one channel per class) instead of the embedding | whether the gain comes from the embedding's representation or from the temporal model |

The receptive field of kernel 3 with dilations $`1, 2, \dots, 2^{L-1}`$ is $`2^{L+1} - 1`$ windows. On R-SEQ the
probabilities of the training crops, which the ladder does not save, are the seed-0 network's linear head applied to the
stored features of those crops (recomputed in float32, so close to the logits the network gave under mixed
precision, not identical: a largest difference of 0.56 on fold 0's validation logits). Each contrast is recorded under `ablation` in a lane of the sequence record, where a
positive `ablation_minus_full_contact_distance` (or contact error) and a positive `full_minus_ablation_interval_f1`
mean that the removed part helps; the same record holds the per-sequence scores, the validation curves and the loss
curve that the manuscript's figures read.

## 3. Gates

| Requirement | Gate |
|---|---|
| H1a and H1b tested as stated, a refuted hypothesis recorded as refuted (DL-009) | `tests/ladder/test_record.py::test_bs1_hypotheses_have_their_test` |
| Contact localisation against both baselines on R-SEQ and S-SEQ (DL-010) | `tests/ladder/test_sequence.py::test_bs2_against_the_baselines` |
| The sequence baselines recorded on every set (L-9) | `tests/ladder/test_sequence.py::test_baselines_recorded` |
| S-SEQ in the record shape of R-SEQ, by hole (DL-012) | `tests/ladder/test_record.py::test_synthetic_lane_has_the_same_shape` |
| S-SEQ folds, seeds and window labels | `tests/ladder/test_sseq.py` |
| R-SEQ construction and the contact metrics on planted sequences | `tests/ladder/test_sequences.py` |
