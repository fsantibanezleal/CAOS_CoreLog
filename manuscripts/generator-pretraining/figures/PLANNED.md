# Planned figures and tables: defect-calibrated generator pretraining with correlation alignment

Nothing here is drawn or typed by hand. Each item is produced by a committed script of the repository
(`scripts/manuscript_results.py --doc generator-pretraining`) from the records named below. The record of the study is
`data/derived/ladder/bs1.json` (contract `corelog.bs1/v1`, schema `docs/contracts/schemas/bs1.schema.json`), written by
`python -m pipeline.ladder.bs1 analyse` after the runs end (about 2026-12-21). Keys follow `bs1.analyse` in
`data-pipeline/pipeline/ladder/bs1.py`: `curve.<arm>.<k>.<metric>` holds `{n, mean, lo, hi}` (Student 95 percent interval over
runs); `macro_f1_gain_over_imagenet.<arm>.<k>` and `ablation.<contrast>.<k>` hold `{diff, lo, hi, runs, resamples}`;
`h1a` holds `{verdict, label_counts_with_a_gain, rule}`; `h1b` holds `{ladder_method, folds, light, defect, verdict, rule}` with
`light` and `defect` as `{ladder_drop_minus_bs1_drop, lo, hi, resamples, verdict}`. Arms: `imagenet`, `cal_coral` (the proposed
method), `cal`, `uncal_coral`, `uncal`. Label counts `k`: `0`, `10`, `100`, `1000`, `all`. Metrics: `macro_f1`, `accuracy_clean`,
`accuracy_light`, `accuracy_defect`. Contrasts: `cal_coral_minus_uncal_coral`, `cal_coral_minus_cal`, `cal_minus_uncal`.

Roots: `CORELOG_TRAINING` (crop cache and generated sets), `CORELOG_DATA` (`corelog/bs1/`: calibration records, per-run logits),
`CORELOG_MODELS` (`bs1/`: pretrained weights and their loss curves).

## Figures that do not depend on the runs' results

| Label | Content | Data it reads | Keys or fields | State |
|---|---|---|---|---|
| `fig:analogues` | Example generated crops of each class for the uncalibrated generator and for the calibrated generator, beside real crops of the same class | `<training root>/bs1/analogues-cal-<fold>.u8` and `analogues-uncal.u8` with their plan files `analogues-*.json`; the real crops from the crop cache `crops224-DCID-512-7.u8` | plan `items[].cls`, `items[].v` (ten-field vector), `items[].seed`; cache index of the real crop | drawn (`scripts/manuscript_figures.py analogues`, `fig-analogues.pdf`), placed in Calibrated sampling |
| `fig:appearance` | The ten measured appearance fields per class (the real training crops and the defect crops) against the same fields measured on the rendered calibrated and uncalibrated crops: marginal histograms and the contrast-sharpness joint scatter | `<data root>/corelog/bs1/calibration-<fold>.json`; the rendered sets above, measured with `bs1_calibrate.appearance` | `clean.<class>`, `defect.<class>` (rows in the order of `fields`), `defect_share`, `dark_threshold` | drawn (`appearance`, `fig-appearance.pdf` and `.json`), placed in The appearance vector |
| `fig:schedule` | The two training schedules: learning rate against step for pretraining (872 steps, 43 warm-up) and for fine-tuning at each label count, and the alignment weight | constants `PRETRAIN`, `FINETUNE` in `bs1.py` and `RECIPE` in `train.py`, evaluated with `bs1.schedule`; the pretraining loss curves | `loss_curve`, `epochs`, `batch`, `lr`, `coral_weight` of `<models root>/bs1/pretrain-<arm>-<fold>.json` | drawn (`schedule`, `fig-schedule.pdf`), placed in The fine-tuning schedule; the pretraining loss curves are training outputs and are not drawn |
| `fig:renderer-fidelity` | Rendered measurement against target for mean colour, contrast and correlation length on the measured vectors (the check summarised in the text as 0.999, 0.974 and 0.979), one panel per field | the generated sets and the plan files above, measured with `bs1_calibrate.appearance` | plan `items[].v` against the measurement of the rendered crop; this check is not stored in any record today and its script must be committed with the figure | drawn (`fidelity`, `fig-renderer-fidelity.pdf` and `.json`), placed in The analogue renderer |
| `fig:split` | The five contiguous-block folds of the seven-class variant over one class's source sequence: training, test, guard and validation block | `data/derived/dcid/splits.json` (`corelog.dcid-splits/v2`) | per class and side, one string per fold over the file indices (`T`, `E`, `G`, `-`) | drawn (`split`, `fig-split-dcid-512-7.pdf`), placed in Data, folds and the shift |

## Figures that read the runs' results

| Label | Content | Data it reads | Keys | State |
|---|---|---|---|---|
| `fig:curve` | Macro-F1 against labelled crops per class, five arms, 95 percent intervals, `k = 0` on a broken axis | `data/derived/ladder/bs1.json` | `curve.<arm>.<k>.macro_f1.{mean,lo,hi}` | scripted (manuscript_results.py _fig_curve, fig-curve.pdf), placed after the runs |
| `fig:gain` | Macro-F1 gain over the ImageNet arm with its bootstrap interval at `k` in 10, 100, 1000, all, for the four other arms, zero marked | `data/derived/ladder/bs1.json` | `macro_f1_gain_over_imagenet.<arm>.<k>.{diff,lo,hi}`; `h1a.label_counts_with_a_gain` | scripted (manuscript_results.py _fig_gain, fig-gain.pdf), placed after the runs |
| `fig:robust` | Accuracy under clean, lighting and defect conditions of the proposed arm with all labels and of the comparator, and the two differences of drops with their intervals | `data/derived/ladder/bs1.json`; the comparator's run outputs named by `h1b.ladder_method` | `curve.cal_coral.all.accuracy_{clean,light,defect}`, `h1b.light.*`, `h1b.defect.*`, `h1b.ladder_method` | scripted (manuscript_results.py _fig_robust, fig-robust.pdf), placed after the runs |
| `fig:ablation` | The three paired contrasts against `k` with their intervals | `data/derived/ladder/bs1.json` | `ablation.cal_coral_minus_uncal_coral.<k>`, `ablation.cal_coral_minus_cal.<k>`, `ablation.cal_minus_uncal.<k>` fields `diff`, `lo`, `hi` | scripted (manuscript_results.py _fig_ablation_gp, fig-ablation.pdf), placed after the runs |
| `fig:per-class` | Per-class recall of each arm at `k = 100` and `all` | the stored logits `<data root>/corelog/bs1/<arm>__k<k>__block-<fold>__s<seed>.npz` (keys `test_idx`, `clean`, `light`, `defect_idx`, `defect_y`, `defect`, `steps`, `seconds`) and the class labels of the split | recomputed from `clean` against the labels at `test_idx`; per-class recall is not a field of `bs1.json` | scripted (manuscript_results.py _fig_per_class, fig-per-class.pdf), placed after the runs |
| `fig:feature-gap` | The mean gap and the covariance gap between generated and real training-side features (the two terms of the Wasserstein decomposition in the Theory section), per arm and fold | `data/derived/ladder/bs1.json` `feature_gap` (from `python -m pipeline.ladder.bs1 gap`) | `feature_gap.per_arm.<arm>.<set>.pooled.{mean_gap,bures}` (a mean_ci each; `<set>` is `cal` or `uncal`), `feature_gap.cal_closer_than_uncal`, `feature_gap.bound_holds_share` | scripted (manuscript_results.py _fig_feature_gap, fig-feature-gap.pdf), placed after the runs; the share of the calibrated set being closer goes to `fig-feature-gap.caption.tex` as a comment |

## Tables that read the runs' results

| Label | Content | Data it reads | Keys | State |
|---|---|---|---|---|
| `tab:main-curve` | Macro-F1 of the five arms at each label count, mean and 95 percent interval over runs, with `n` | `data/derived/ladder/bs1.json` | `curve.<arm>.<k>.macro_f1.{n,mean,lo,hi}` | scripted (manuscript_results.py _tab_curve, tab-main-curve.tex), placed after the runs |
| `tab:gain` | Gain over the ImageNet arm with its interval, runs and resamples, at each label count | `data/derived/ladder/bs1.json` | `macro_f1_gain_over_imagenet.<arm>.<k>.{diff,lo,hi,runs,resamples}`; `h1a.verdict`, `h1a.rule` | scripted (manuscript_results.py _tab_gain, tab-gain.tex), placed after the runs |
| `tab:robust` | Accuracy under the three conditions for the proposed arm with all labels and for the comparator, and `D_light`, `D_defect` with intervals | `data/derived/ladder/bs1.json`; the ladder record `data/derived/ladder/results.json` for the comparator's clean accuracy | `curve.cal_coral.all.accuracy_*`, `h1b.{light,defect}.{ladder_drop_minus_bs1_drop,lo,hi,verdict}`, `h1b.verdict`, `h1b.rule`; ladder `comparisons.DCID-512-7.clean.best` | scripted (manuscript_results.py _tab_robust, tab-robust.tex), placed after the runs |
| `tab:ablation` | The three contrasts at each label count with intervals | `data/derived/ladder/bs1.json` | `ablation.<contrast>.<k>.{diff,lo,hi,runs,resamples}` | scripted (manuscript_results.py _tab_ablation, tab-ablation.tex), placed after the runs |
| `tab:per-class` | Per-class recall of each arm at `k = 100` and `all` | the stored logits above | recomputed; not a field of `bs1.json` | scripted (manuscript_results.py _tab_per_class, tab-per-class.tex), placed after the runs |
| `tab:cost` | Wall time per pretraining and per fine-tuning run, by arm | `<models root>/bs1/pretrain-<arm>-<fold>.json` and the `seconds` of each run output | `seconds`; `steps` | scripted (manuscript_results.py _tab_cost, tab-cost.tex), placed after the runs |

The tables and figures already in the text (notation, appearance fields, arms, parameters, split accuracy of the nearest-neighbour
reader, fold sizes, ablation contrasts) are definitions and measurements of the data study, typed from `data/derived/dcid/measure.json`
(`block_split`), and the definitions of `bs1.py`; the numbers of the data study should be regenerated from `measure.json` by the
same script before publication (`tab:leak` and `tab:folds` read `block_split.<variant>.nearest_neighbour_reader` and
`block_split.<variant>.images_per_fold`).
