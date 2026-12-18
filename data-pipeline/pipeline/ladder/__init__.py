"""The model ladder on DCID (BL-006): the crop cache, the split reader, the metrics, the trainers and the records.

The SDD (docs/design/SDD.md, Method ladder) defines every method; the requirements DL-004 to DL-008
(docs/design/features/dcid-ladder/requirements.md) name the gates under tests/ladder/. The modules that only read the
split and compute metrics are numpy-only, so the gates run in CI; training runs on the workstation GPU only.
"""
