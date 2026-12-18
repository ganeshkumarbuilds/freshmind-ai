# Reproducing the pinned dataset

FreshMind uses Dingdong-Inc’s FreshRetailNet-50K v1.0, attributed to Wang et al. (2025) under CC BY 4.0. Cite the release and identify the training subset when sharing derived material. The configuration records the exact commit, source paths, byte lengths and publisher LFS SHA-256 digests. [Dataset card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/blob/main/README.md) · [Pinned file metadata](https://huggingface.co/api/datasets/Dingdong-Inc/FreshRetailNet-50K/tree/01a4be637d72261d180f14a96c3c1aec8c0c1e1e/data) · [Technical report](https://arxiv.org/abs/2505.16319) · [License](https://creativecommons.org/licenses/by/4.0/)

## Run from PowerShell

Use the existing virtual environment from the repository root. PyArrow provides the Parquet reader and writer. psutil was already pinned and now supplies the memory measurements. The download uses Python’s HTTPS client.

```powershell
Set-Location 'C:\Projects\AIML\freshmind-ai'
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-dev.lock
& $python -m pip install --no-build-isolation --no-deps -e ".[dev]"
& $python -m pip check
& $python scripts/download_data.py
& $python scripts/download_data.py
& $python scripts/validate_data.py --batch-size 10000 --repeat-sample
& $python -m pytest
& $python -m pytest -m real_data tests/integration
& $python -m pytest --cov --cov-report=term-missing
& $python -m ruff check .
& $python -m ruff format --check .
```

The second download command performs local integrity checks and logs `reused` for valid files. Validation and sampling share one command so sample eligibility always comes from the verified training snapshot. The repeat option selects from reversed series insertion order, rewrites the sample, and compares both membership and SHA-256. Use `--config PATH` on both scripts for different storage roots. Relative paths in the TOML resolve from the working directory. Run with the same revision, seed, batch size and package lock to reproduce the sample bytes. Changing the batch size can change Parquet row groups without changing which series qualify.

## Outputs and checks

| Location under the project | Contents |
| --- | --- |
| `configs/dataset.toml` | Version-controlled source fingerprints, path settings, expected shape, batch size and sample settings |
| `data/raw/freshretailnet-50k/<revision>/` | Original training and evaluation files and local receipts with first download time and latest verification |
| `data/interim/freshretailnet-50k/<revision>/` | Compressed sample named by its checksum, membership JSON with selected IDs, and dataset manifest JSON |
| `reports/data-quality-report.md` | Shareable aggregate report with full training coverage, evaluation metadata, sample checks, measurements and warnings |

**Acquisition.** The downloader reads a bounded buffer at a time into a temporary file on the destination volume. Up to three attempts use a 60-second socket timeout and short backoff. A failed transfer can resume within the invocation if the server honors its byte range. SHA-256 fingerprints the full byte stream and the Parquet footer must open before an atomic hard link publishes a final file. This requires a filesystem supporting hard links, such as NTFS. Reuse verifies the file again. A process killed abruptly can leave an ignored `.part` file, which the downloader never treats as an input.

**Memory.** Parquet stores data by column and row group. Training validation expands the two short hourly arrays for one batch at a time. The date index uses 64-day bit masks per store–product to detect duplicates and gaps across batches, including nonadjacent rows. Its size follows the number of series and occupied date blocks. No temporary SQL index is needed. At 10,000 rows per batch, measured peak resident memory was approximately 300 MiB on this machine. Lower `--batch-size` if memory headroom is tighter. Allow space for the 115 MB raw release, a staged sample and normal filesystem overhead. [Latest measurements](../reports/data-quality-report.md)

**Chronology.** The validator checks all training rows. For evaluation, it verifies file bytes and footer metadata, then explicitly projects `store_id`, `product_id` and `dt`. Shared series support a next-day comparison when evaluation dates follow training dates. Comparing actual date keys catches accidental overlap. Keep evaluation sales and availability sealed.

**Sampling.** Rank structurally eligible, complete training series by SHA-256 of `seed:store_id:product_id` with ID tie-breaking. Keep the lowest 100, and write every date for each member. Date sets, identities and both list lengths are checked again before publication. Warnings such as an unusual discount alone do not discard a series. Binary stock status records availability, while normalized sales omit physical units, discarded quantities and true lost demand. [Data dictionary](data-dictionary.md)

## Troubleshooting

- **Network or TLS failure.** Check outbound HTTPS and the machine’s trusted certificates. After restoring connectivity, rerun the download. Authenticated access and API keys are unnecessary for this public revision.
- **Existing file fails its checksum.** Acquisition stops and preserves it. Inspect the receipt and file size. Move the suspect copy aside before requesting a clean transfer at the pinned revision.
- **Schema, chronology or reconciliation failure.** Inspect the local log and aggregate report. Review counts and source revision before permitting downstream work. Unexpected columns and incompatible types are fatal. Structural row violations are recorded for quarantine. Discount and missing-weather warnings are retained.
- **Interrupted validation.** Rerun with the same configuration. The original files remain readable. The membership manifest identifies the sample by hash. The dataset manifest distinguishes source fingerprints and split dates from timestamps, dependency versions, Git state and runtime measurements.
- **Integration files missing.** Run acquisition and validation before selecting `-m real_data`. Normal offline pytest excludes these tests. Avoid running multiple publishers with different configurations against the same output directory at the same time.
