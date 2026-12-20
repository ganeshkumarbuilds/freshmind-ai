# Phase 8 supervised forecasting — measured report

## Executive status

The sample experiment completed and was rerun successfully with identical
logical output fingerprints. It generated forecasts for 100 frozen series
across May 9–29 and unlabeled inference for May 30. The full 50,000-series
development run was stopped during fold 2 after its observed process working
set exceeded the configured 2.5 GB ceiling. It did not publish a development
artifact. Phase 8 is therefore **sample-verified, but not
development-complete**.

All work used the pinned training revision
`01a4be637d72261d180f14a96c3c1aec8c0c1e1e`; the training-file SHA-256 is
`6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d`.
`eval.parquet` was not opened, and no outcomes after May 29 were used.

## Initial assessment and defects corrected

The implementation reuses the Phase 5 preprocessing receipt, Phase 6 feature
registry and artifacts, and Phase 7 membership and baseline artifacts. Group
A/B feature ordering, chronological fold boundaries, full-source provenance,
nonnegative predictions, bundle checksums, and bounded target-date reads are
validated before publication.

End-to-end execution exposed defects that unit tests had not exercised:

1. Phase 6 keeps sales labels and stockout eligibility in separate Parquet
   files. The first implementation attempted to read stockout counts from the
   sales-label file. The pipeline now joins the separately validated records
   by the business key before populating both target memmaps.
2. Appended feature batches inferred different Arrow timestamp units, and
   stockout metadata differed between `int8` historical data and `int64`
   generated data. Appended Arrow tables are now safely cast to the first
   batch's schema; incompatible or unsafe casts remain errors.
3. Existing-artifact reuse compared all serialized file hashes, including
   `fit_seconds` values that naturally vary between runs. Reuse now requires
   stable logical table fingerprints and validates every checksum of the
   previously published artifact.
4. The frozen inner-tuning policy specified WAPE, MAE, absolute bias, then
   candidate order, but the implementation skipped the absolute-bias tie-break.
   The frozen policy is now validated and applied, with a synthetic
   regression test.
5. Model-bundle loading now reports a scope mismatch explicitly and verifies
   the pinned dataset revision and feature-schema version before
   deserialization.

## Tests and coverage

Added 29 synthetic unit tests across model contracts, chronological sampling,
artifact integrity, inference validation, target reading, schema consistency,
resource guards, and tuning. Added one training-only real-data integration
test that reruns and verifies the sample artifact.

| Measurement | Before Phase 8 additions | Offline final | Offline plus approved real-data integrations |
|---|---:|---:|---:|
| Tests passed | 153 | 182 | 189 distinct |
| Real-data tests deselected/not run | 8 | 9 | 2 evaluation-boundary tests not run |
| Statement coverage | 95.87% | 84.25% | 95.34% |
| Branch coverage | 87.04% | 74.82% | 84.96% |
| Combined coverage | 93.87% | 82.06% | 92.93% |

The offline run was `python -m pytest --cov --cov-report=term-missing`:
**182 passed, 9 deselected**. The seven separately run training-only
real-data integration tests also passed: preprocessing (1), EDA (1), feature
engineering (2), statistical baselines (2), and the Phase 8 sample pipeline
(1). The two dataset-pipeline integrations were intentionally not run because
they inspect the evaluation split or observations beyond the permitted
cutoff.

The preprocessing package retained **98.87% statement and 95.33% branch
coverage** when offline and approved integration coverage were combined. The
offline coverage decline is largely explained by the new 592-statement
orchestrator: its real sample path is excluded from the default offline test
selection. With the sample integration included, `ml_pipeline.py` measured
91.55% statement, 73.23% branch, and 86.96% combined coverage. Remaining
uncovered branches include failure paths in the full development orchestration
and uncommon input/resource errors; the development model-fit path was not
completed due to the memory ceiling.

## Sample results

Final sample run:

`sample-4060d1e90263-dd7815cc2cfa-86cb4cb49ae4-6706832db892-a82aa51aefb4`

| Artifact output | Rows |
|---|---:|
| Feature and label history plus validation | 6,200 each |
| Validation predictions (4 models × 2 feature sets) | 16,800 |
| May 30 inference features | 100 |
| May 30 inference predictions | 800 |

The sample's leading pooled all-target WAPE results were:

| Candidate | WAPE | MAE | Absolute bias |
|---|---:|---:|---:|
| Random Forest, Group B | 35.5773% | 0.3729 | 0.0211 |
| HistGradientBoosting, Group B | 35.6271% | 0.3735 | 0.0068 |
| Random Forest, Group A | 35.7405% | 0.3746 | 0.0190 |
| Phase 7 MA7 baseline | 36.8467% | 0.3862 | 0.0025 |

This is a retrospective 100-series comparison, not a representative sample of
new series and not evidence of full-development superiority. No latent-demand
reconstruction or inventory-benefit claim is made.

The generated May 30 predictions contain 800 rows for 100 unique series,
cover all eight model/feature-set combinations, and are finite and
nonnegative. The latest stored label date is May 29. All 78 physical
checksums verified. The final artifact includes six deterministic logical
fingerprints; a complete rerun passed the existing-artifact check, proving the
logical outputs matched while allowing runtime and fit-time metadata to vary.

## Resources and development limitation

The completed sample artifact records a runtime of **95.83 seconds**, a
process peak working set of **266,059,776 bytes**, and a peak increase of
**93,474,816 bytes**. At the sample run's start, available memory was
4,337,381,376 bytes and free disk was 13,524,946,944 bytes.

The development attempt began with 4,119,736,320 bytes available memory and
16,108,711,936 bytes free disk. Although this passed the configured initial
gate, the process working set was later observed at **4,279,246,848 bytes**,
above the 2,500,000,000-byte per-process ceiling. The run had reached fold 2
but was stopped before finalization. Its temporary matrix and staging
directories were removed; a check found no complete development artifact.
The observed 4.28 GB is not a completed-run peak measurement.

This establishes that the current preflight threshold is insufficient to
authorize the development fit on this laptop. The 50,000-series run should
remain blocked until fit-time memory is reduced or a larger-memory profile is
validated. No threshold was lowered and no incomplete artifact was published.

## Reproduction and files

```powershell
.\.venv\Scripts\python.exe scripts\train_ml_models.py --scope sample
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\05_machine_learning_forecasting.ipynb --inplace --ExecutePreprocessor.timeout=300
.\.venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
```

The executed notebook contains four successfully executed code cells and
checks the manifest, physical checksums, row counts, target dates, and
nonnegative inference outputs. Source changes include the frozen Phase 8
configuration, model/training/inference pipeline, CLI, synthetic tests, the
sample integration test, and the executed results notebook. Generated data,
model bundles, run manifests, coverage data, and temporary files remain
ignored by Git. No commit or push was made.
## Subsequent Phase 8 verification

The [consolidated Phase 8 report](phase-8-final-report.md) supersedes the earlier sample-only readiness status with the verified development validation benchmark, resource-constrained training policy and subsequent quality verification. Earlier results are retained as historical evidence.
