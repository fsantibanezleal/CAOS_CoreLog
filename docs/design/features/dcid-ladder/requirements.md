# Requirements: the DCID study, the model ladder and the proposed methods

EARS (Mavin et al., RE'09, doi:10.1109/RE.2009.9). Every requirement names the gate that fails when it is violated. The
requirements transcribe M1 to M9 of CAOS_MANAGE `plans/corelog/plan.md`; the design is [`../../SDD.md`](../../SDD.md).
A gate under `tests/ladder/` is written in the unit that implements its requirement (BL-006 to BL-010, BL-011 for the
template), test first; until then the requirement is open, and the list below is the work.

| ID | Requirement | Gate |
|---|---|---|
| DL-001 | THE data study SHALL report, recomputed from the downloaded archive, the counts per variant, side and class, the exact and near duplicates within and across sides, the overlap between variants and between each defect set and its base, and the evidence on how the published split was drawn. | `tests/test_dcid_study.py::test_adversarial_the_committed_split_tests_every_image_once_and_keeps_the_guard` and `data/derived/dcid/measure.json` written by `python -m pipeline.science.dcid_study study` |
| DL-002 | THE split SHALL keep every training image farther than the guard from every test image of its fold, test every readable image exactly once, and be committed as id lists for DCID-512-7 and DCID-512-35. | `tests/test_dcid_study.py::test_adversarial_no_training_image_is_within_the_guard_of_a_test_image` |
| DL-003 | IF an archive entry fails its CRC, THEN THE feature pass SHALL leave it out and name it, never replace it. | `tests/test_dcid_study.py::test_adversarial_a_damaged_image_is_left_out_and_named` |
| DL-004 | WHEN a method is trained, THE run SHALL use every training image of its fold and record the counts per class in its manifest, with any subset stated with its reason. | `tests/ladder/test_manifest.py::test_manifest_matches_the_split_and_the_record` |
| DL-005 | THE ladder record SHALL hold every method of the SDD's ladder on every fold, seed, variant and test condition, beside the published split. | `tests/ladder/test_record.py::test_every_method_has_every_fold` |
| DL-006 | THE ladder record SHALL carry, per run, accuracy, macro-F1, per-class recall, the confusion matrix, calibration error before and after temperature, and the label-permutation null. | `tests/ladder/test_record.py::test_every_run_has_every_metric` |
| DL-007 | THE published DCID results SHALL appear beside the ladder labelled with their split and resolution, and SHALL NOT enter its statistics. | `tests/ladder/test_record.py::test_published_reference_is_labelled` |
| DL-008 | THE out-of-distribution scores SHALL be measured on held-out lithologies, the defect sets and non-core images. | `tests/ladder/test_record.py::test_ood_families_are_all_measured` |
| DL-009 | THE record SHALL test BS-1's hypotheses H1a and H1b as the SDD states them, and SHALL report a refuted hypothesis as refuted. | `tests/ladder/test_record.py::test_bs1_hypotheses_have_their_test` |
| DL-010 | THE sequence record SHALL compare BS-2 with the smoothing and hidden Markov baselines on R-SEQ and S-SEQ; the two-sided contact distance decides H2, and contact error, false contacts and interval F1 are reported. | `tests/ladder/test_sequence.py::test_bs2_against_the_baselines` |
| DL-011 | WHEN a model ships to the browser, THE in-page logits SHALL equal the offline ONNX logits to 1e-4 on every parity crop, within 10 MB of models and a median of 30 ms per window. | `tests/ladder/test_parity.py::test_browser_parity_and_budget` |
| DL-012 | THE synthetic lane SHALL be reported with the same record shape, grouped by hole. | `tests/ladder/test_record.py::test_synthetic_lane_has_the_same_shape` |
| DL-013 | THE README, the docs and the App SHALL read every metric from the records, never a retyped number. | `tests/ladder/test_published_numbers.py::test_published_numbers_equal_the_record` |
| DL-014 | THE repository SHALL list every DCID-derived file (samples and models) with the dataset's licence and attribution. | `tests/ladder/test_licences.py::test_every_dcid_file_is_listed` |
