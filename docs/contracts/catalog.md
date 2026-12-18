# Contract catalog: CoreLog Vision

One row per boundary (ADR-0080). A row whose schema file is "to write" gets its schema, an example and a test on each
side in the unit named in its row, before any producer writes it; its version starts at 1.0.0. The design is
[`../design/SDD.md`](../design/SDD.md), section Sizing and contracts.

| id | version | schema file | producer | consumers | missing-data behaviour | unit |
|---|---|---|---|---|---|---|
| `corelog.dcid-splits/v2` | 2.0.0 | [`schemas/dcid-splits.schema.json`](schemas/dcid-splits.schema.json) | `pipeline.science.dcid_analysis.study` | every training and evaluation run; the notebooks | an index the archive does not hold readable is `-`, in neither side | BL-006 (the file and its test exist: `tests/test_dcid_study.py`) |
| `corelog.train-manifest/v1` | 1.0.0 | [`schemas/train-manifest.schema.json`](schemas/train-manifest.schema.json) | each training run (`pipeline/ladder/train.py`, `classical.py`, `ood.py`) | the ladder record; the report | a run without a complete manifest is not recorded | BL-006 |
| `corelog.ladder/v1` | 1.0.0 | [`schemas/ladder.schema.json`](schemas/ladder.schema.json) | the evaluation stage (`pipeline/ladder/record.py`) | the Benchmark page, the docs, the report, BL-010's check | a method with no record is shown as not measured | BL-006 |
| `corelog.sequence/v1` | 1.1.0 | [`schemas/sequence.schema.json`](schemas/sequence.schema.json) | the sequence evaluation (`pipeline/ladder/bs2.py`) | V4, V5, the report | a lane not run is absent, and the pooled H2 verdict is written only from one run over all three lanes; a sequence without a true contact is scored (its contact distance is the sequence length when a contact is predicted); `--ablations none` leaves out the `ablation` key, and a record without `record_version` is a 1.0.0 record without the figures' fields (`curves`, `bs2_loss_curve`, `per_sequence`, `examples`) | BL-007 (`tests/ladder/test_sequence.py`) |
| `corelog.bs1/v1` | 1.0.0 | [`schemas/bs1.schema.json`](schemas/bs1.schema.json) | BS-1's analysis (`pipeline/ladder/bs1.py analyse`) | the report, the BS-1 manuscript | a fold or seed without a run is left out of the curve and counted in `runs`; H1b is absent until the ladder record names its best method | BL-007 (`tests/ladder/test_record.py::test_bs1_hypotheses_have_their_test`) |
| `corelog.bs1-run/v1` | 1.0.0 | [`schemas/bs1-run.schema.json`](schemas/bs1-run.schema.json) | each BS-1 run (`pipeline/ladder/bs1.py run_fold`, written after the run's `.npz`) and `bs1.py manifests` (backfill) | the report, the BS-1 manuscript (Reproducibility) | a run with an `.npz` and no manifest is completed by `bs1 manifests` (`peak_gpu_mb` null, `written_at_run_time` false); a run that already has a manifest is skipped | BL-007 (`tests/ladder/test_bs1_manifest.py`) |
| `corelog.ood-ladder/v1` | 1.0.0 | [`schemas/ood.schema.json`](schemas/ood.schema.json) | L-8 (`pipeline/ladder/ood.py score`), copied into the ladder record | V3, the report | a family whose networks are missing is not scored, and the record has no `ood` key | BL-006 (`tests/ladder/test_record.py::test_ood_families_are_all_measured`) |
| `corelog.parity/v1` | 1.0.0 | to write (`parity.schema.json`) | the parity check | DL-011's gate, the Benchmark page | a model without parity does not ship | BL-008 |
| browser model I/O | 1.0.0 | to write (`onnx-io.schema.json`) | ONNX export | the page, the parity check | an output name or shape that differs fails the export | BL-008 |
| case manifest and trace (synthetic lane) | existing | `docs/architecture/08_data-contracts.md` | the bake | the App | unchanged | none |
| `corelog.real/v1` | existing | `data/derived/real/attribution.json` | the sample export | the Real lane | unchanged | none |
| OOD detector statistics | existing | `data/derived/ood-detector.json` | `science/ood_bench.py` | the App | unchanged until BL-008 replaces it | BL-008 |
