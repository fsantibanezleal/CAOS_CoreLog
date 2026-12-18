# Planned figures and tables of the CoreLog Vision technical report

Status: the figures that do not read results are drawn by `scripts/manuscript_figures.py` (state column); each other one is produced by `make_figs.py` (to be extended) from the records named
below, after the ladder, the pretraining and the sequence runs finish. Tables marked "written" are already in `tex/main.tex`
from committed records or from the design; tables marked "result" are filled from the records when they exist (the matching
`% PLANNED` comments in `tex/main.tex` name the same keys).

Records (paths from the repository root): `data/derived/dcid/measure.json` (data study), `data/derived/ladder/results.json`
(schema corelog.ladder/v1), `data/derived/ladder/ood.json` (corelog.ood/v1), `data/derived/ladder/bs1.json` (corelog.bs1/v1),
`data/derived/ladder/sequence.json` (corelog.sequence/v1), `data/derived/ladder/published.json`, `data/derived/cl-learned.json`,
`data/derived/ood-bench.json`.

## Figures (15 planned; 7 drawn and placed, 6 more read results)

| Label | Content | Data source and keys | State |
|---|---|---|---|
| fig:litho | Shipped network against the nearest-centroid baseline, per-class recall | `cl-learned.json` | exists (`fig-litho.pdf`, in main.tex) |
| fig:ood | Nine novelty detectors, AUPR | `ood-bench.json` detectors[] | exists (`fig-ood.pdf`, in main.tex) |
| fig:dataflow | System data flow, tray photograph to records | architecture (docs/architecture/01..12), no data | drawn in TikZ in `main.tex`, placed in System architecture |
| fig:split-layout | Contiguous-block layout of folds, blocks, guards and validation block along the ordered sequence | `dcid/splits.json` (folds, roles) | drawn (`scripts/manuscript_figures.py split`, `fig-split-dcid-512-7.pdf`), placed in the split section |
| fig:lag-similarity | Cosine similarity of neighbours against lag in the inferred source order | `dcid/measure.json` (lag curves, KS and Mann-Whitney values) | drawn (`manuscript_figures.py lag`, `fig-lag-similarity.pdf`), placed in the leak section |
| fig:nn-reader | Nearest-neighbour reader accuracy on published, random-fold and block splits | `dcid/measure.json` (reader accuracies, `random_folds_same_size`) | drawn (`manuscript_figures.py reader`, `fig-nn-reader.pdf`), placed in the effect section |
| fig:examples | Example crops per class of the 7-class variant and the defect set | DCID archive via the cache (no record) | drawn (`manuscript_figures.py crops`, `fig-crops-conditions.pdf`), placed in the dataset section |
| fig:ladder-macrof1 | Macro-F1 with 95 percent intervals per method, both variants, block split | `results.json` methods[].summary | planned |
| fig:size-latency | Macro-F1 against model size and measured browser latency | `results.json` summary; parity record sizes and latency | planned |
| fig:confusion | Confusion matrix of the best method, 35-class block folds | `results.json` runs[].clean.confusion | planned |
| fig:calibration | Reliability diagram before and after temperature scaling | `results.json` ece, ece_temperature, temperature | planned |
| fig:ood-roc | ROC and precision-recall curves of the three scores, held-out lithology family | `ood.json` families.<family>.<score> | planned |
| fig:bs1-curve | Learning curves of the five pretraining arms, macro-F1 against labelled crops per class | `bs1.json` curve.<arm>.<k> | planned |
| fig:seq-example | One S-SEQ hole: true contacts, hidden Markov model contacts, temporal network contacts | `sequence.json` synthetic test holes | planned |
| fig:seq-distance | Contact distance per test sequence for each method | `sequence.json` per-sequence keys | planned |

## Tables (13 written in main.tex, 14 more planned)

| Label | Content | Data source and keys | State |
|---|---|---|---|
| tab:notation | Symbols, meaning, unit, section | design | written |
| tab:dcid-variants | The four DCID variants and their sizes | `measure.json`, dataset article | written |
| tab:split-sizes | Train, validation and test sizes per fold, both variants | `dcid/splits.json` | written |
| tab:nn-reader | Reader accuracies on the three splits | `measure.json` | written |
| tab:contracts | The contract catalog | `docs/contracts/catalog.md` | written |
| tab:lanes | Execution lanes | architecture docs | written |
| tab:resources | Resource budget of the precompute | architecture docs | written |
| tab:methods | The eleven methods of the study with weights and recipe | `models.py`, `classical.py` | written |
| tab:published | Published reference values | `published.json` | written |
| tab:software | Software versions | environment pins | written |
| tab:acceptance | Acceptance criteria and their checks | requirements DL-001..DL-014 | written |
| tab:ood-shipped | Nine detectors of the shipped application | `ood-bench.json` | written |
| tab:schema-ids | Schema identifiers | `docs/contracts/schemas/*.json` | written |
| tab:ladder-7 | 7-class block folds: accuracy, macro-F1, ECE before and after, per method | `results.json` methods[].summary | result |
| tab:ladder-35 | The same, 35-class block folds | `results.json` | result |
| tab:ladder-published | Published split against block split per method, with the published reference block | `results.json` split key; `published.json` | result |
| tab:conditions | Lighting and defect conditions per method, drop with paired-bootstrap interval | `results.json` runs[].light, .defect; comparisons | result |
| tab:null | Label-permutation null against chance | `results.json` null_accuracy | result |
| tab:perclass | Per-class recall of the best method and the baselines | `results.json` per_class_recall | result |
| tab:ood-ladder | Three scores on three families, per network range | `ood.json` families | result |
| tab:bs1-curve | Macro-F1 against labelled crops per class, five arms, with intervals | `bs1.json` curve | result |
| tab:bs1-gain | Paired-bootstrap gain over the ImageNet initialisation, with the first hypothesis outcome | `bs1.json` macro_f1_gain_over_imagenet and the first-hypothesis keys | result |
| tab:bs1-ablation | Three ablation contrasts and the second hypothesis outcome | `bs1.json` ablation and the second-hypothesis keys | result |
| tab:seq-main | Contact error, distance, false contacts and interval F1 per method and lane | `sequence.json` variants[].mean, synthetic | result |
| tab:seq-contacts | Paired differences against both baselines and the third hypothesis outcome | `sequence.json` variants[] third-hypothesis keys | result |
| tab:runtimes | Training and inference time per method on the stated hardware | training manifests (runtime fields) | result |
| tab:hypotheses | One row per hypothesis: statement, test, outcome, interval | `bs1.json`, `sequence.json` | result |
