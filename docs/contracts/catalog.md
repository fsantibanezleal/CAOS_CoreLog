# Contract catalog: CoreLog Vision

One row per boundary (ADR-0080). A row whose schema file is "to write" gets its schema, an example and a test on each
side in the unit named in its row, before any producer writes it; its version starts at 1.0.0. The design is
[`../design/SDD.md`](../design/SDD.md), section Sizing and contracts.

| contract | version | schema file | producer | consumers | missing-data behaviour | unit |
|---|---|---|---|---|---|---|
| `corelog.dcid-splits/v2` | 2.0.0 | [`schemas/dcid-splits.schema.json`](schemas/dcid-splits.schema.json) | `pipeline.science.dcid_analysis.study` | every training and evaluation run; the notebooks | an index the archive does not hold readable is `-`, in neither side | BL-006 (the file and its test exist: `tests/test_dcid_study.py`) |
| `corelog.train-manifest/v1` | 1.0.0 | [`schemas/train-manifest.schema.json`](schemas/train-manifest.schema.json) | each training run (`pipeline/ladder/train.py`, `classical.py`, `ood.py`) | the ladder record; the report | a run without a complete manifest is not recorded | BL-006 |
| `corelog.ladder/v1` | 1.0.0 | [`schemas/ladder.schema.json`](schemas/ladder.schema.json) | the evaluation stage (`pipeline/ladder/record.py`) | the Benchmark page, the docs, the report, BL-010's check | a method with no record is shown as not measured | BL-006 |
| `corelog.sequence/v1` | 1.0.0 | to write (`sequence.schema.json`) | the sequence evaluation | V4, V5, the report | a sequence without truth contacts is excluded and counted | BL-007 |
| `corelog.parity/v1` | 1.0.0 | to write (`parity.schema.json`) | the parity check | DL-011's gate, the Benchmark page | a model without parity does not ship | BL-008 |
| browser model I/O | 1.0.0 | to write (`onnx-io.schema.json`) | ONNX export | the page, the parity check | an output name or shape that differs fails the export | BL-008 |
| case manifest and trace (synthetic lane) | existing | `docs/architecture/08_data-contracts.md` | the bake | the App | unchanged | none |
| `corelog.real/v1` | existing | `data/derived/real/attribution.json` | the sample export | the Real lane | unchanged | none |
| OOD detector statistics | existing | `data/derived/ood-detector.json` | `science/ood_bench.py` | the App | unchanged until BL-008 replaces it | BL-008 |
