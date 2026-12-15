# Audio Joiner

CLI tool designed to join overlapping audio files (FLAC or WAV) with precision and memory efficiency. Made to rejoin audio files that have been split into multiple parts due to limitations of baseline WAV's maximum file size (2-4 GB). Recommended for use on production, mezzanine, or edit files; not intended for preservation files unless further verification of data integrity has been performed.

## Features

- **Memory Efficient**: Uses streaming I/O to process large files (multi-gigabyte) with minimal RAM footprint (<100MB).
- **Auto-Overlap Detection**: Calculates the optimal join point using cross-correlation between file segments.
- **Strict Quality Control**: Only joins files if the correlation confidence exceeds **0.999**.
- **Volume Normalization**: Automatically calculates gain ratios and attenuates louder segments to match levels and prevent digital clipping.
- **Smooth Crossfading**: Applies a configurable crossfade at the join point to eliminate pops and clicks.
- **Smart Naming**: Names the joined file by removing the `pNN` part code (e.g., `..._v01f01r01s01p01_em` becomes `..._v01f01r01s01_em`).
- **Preview Clips**: Generates a 5-second sample clip centered on the join point for instant verification.
- **Detailed Logging**: Records every join operation, including timestamps and correlation metrics, in detailed `.log` files.
- **Payload Integrity Verification**: Optional frame-level MD5 checksumming to ensure the joined output matches the original inputs.

## Installation

This project uses [Poetry](https://python-poetry.org/) for dependency management.

```bash
# Clone the repository
git clone <repo_url>
cd join_audio

# Install dependencies
poetry install
```

## Usage

### Basic Join
```bash
poetry run join_parts part1.wav part2.wav
```

### Advanced Usage
```bash
poetry run join_parts part1.flac part2.flac --output joined.flac --format flac --clip-output preview.flac --verify
```

### CLI Arguments
- `file1`, `file2`: Input audio files.
- `--output`, `-o`: Custom output path (defaults to a smart filename).
- `--clip-output`, `-c`: Custom path for the 5-second preview clip. Default is `None` (no clip generated).
- `--format`, `-f`: Output format (`flac` or `wav`).
- `--verify`: Performs frame-level MD5 checksum verification after the join.
- `--match-gain`: Match volume levels between parts (default: True).
- `--no-match-gain`: Disable automatic gain matching.
- `--crossfade`: Crossfade duration in seconds (default: 0.1).
- `--force`: Overwrite the output if it already exists. By default an existing output is left alone and the run reports `skipped`.

### Output defaults
- Without `--output`, the joined file is written **next to the first input**, named by removing the `pNN` part code: `div_id_v01f01r01s01p01_em.flac` + `div_id_v01f01r01s01p02_em.flac` become `div_id_v01f01r01s01_em.flac`. Only a `pNN` code at the end of the code block that starts with `vNN` is removed. If the two names differ in anything other than the part code, the output is `<input1>_joined.<ext>`.
- Files are written to a hidden `.<name>.partial` file and renamed into place only after the join (and verification, if requested) succeeds. A failed or interrupted run never leaves a file at the final path.
- `--verify` requires the untouched parts of the output to be bit-identical to the inputs. When gain matching changes one input's level, that part is reported but not required to match.

### Batch use: exit codes and result line
Each run prints exactly **one JSON line on stdout** (status, paths, overlap, correlation, gain, verification, duration). Progress and errors go to stderr.

| Exit code | Status | Meaning | Action |
|---|---|---|---|
| 0 | `joined` / `skipped` | Joined, or output already existed | none |
| 1 | `error` | Unexpected failure (I/O, disk full, bug) | investigate, retry |
| 2 | — | Bad command-line arguments | fix the command |
| 3 | `bad_input` | Input missing, unreadable, or sample rate/channel mismatch | fix inputs |
| 4 | `no_match` | Overlap confidence below 0.999; nothing written | human review |
| 5 | `verify_failed` | Output did not verify; discarded | investigate |
| 143 | — | Stopped by SIGTERM (`docker stop`); temp files cleaned up | retry |

## Docker

```bash
docker build -t join-audio:0.1.0 .
# Mount the storage at /data; paths are relative to it.
docker run --rm -v /mnt/audio:/data join-audio:0.1.0 \
    collection/tape_p01.wav collection/tape_p02.wav --verify >> results.jsonl
```

The image runs as `nobody:nogroup` (65534:65534) to match the ownership of the NFS share. Override with `--user UID:GID` if needed.

## Batch runs on the VM

`scripts/join-batch.sh` finds every `*_v01...p01[_suffix].flac|wav` under the storage mount, pairs it with its `p02`, and joins each pair in its own container (no network, read-only filesystem, no Linux capabilities).

```bash
sudo mkdir -p /var/log/join-audio && sudo chown "$USER" /var/log/join-audio   # once
scripts/join-batch.sh --mount /mnt/audio --dry-run          # list what would run
scripts/join-batch.sh --mount /mnt/audio --jobs 3           # run (verifies by default)
scripts/join-batch.sh --mount /mnt/audio --scan coll/2026   # only one subfolder
```

- Refuses to run if `--mount` is not a mount point, or if the container cannot write there.
- Only one run at a time (lock file in `/run/lock`).
- Safe to re-run after a failure or interruption: joined pairs are skipped.
- Pairs that cannot be joined are recorded, not dropped: `missing_part2`, `multipart_unsupported` (a `p03` exists), and `container_failed` (the container exited without a result).
- Each run writes `/var/log/join-audio/<timestamp>/` with `run.info`, `results.jsonl`, `failures.jsonl`, and stderr for any pair that failed.
- Exit code: 0 if every pair joined or skipped, 1 if any failed, 2 bad options, 3 pre-flight failure. 

### Quality Assurance
Use `nox` to run the full QA suite (tests, linting, formatting, type checking):

```bash
poetry run nox
```

Individual sessions:
- `poetry run nox -s tests`: Run unit tests with `pytest`.
- `poetry run nox -s mypy`: Run static type checking.
- `poetry run nox -s black`: Check code formatting.
- `poetry run nox -s lint`: Run `flake8` linting.

## Project Structure
- `join_audio/main.py`: CLI entry point, exit codes, and orchestration.
- `join_audio/audio_utils.py`: Core logic for streaming, correlation, and crossfading.
- `join_audio/checksum_utils.py`: MD5 checksumming and verification logic.
- `tests/`: Comprehensive test suite including synthetic audio validation.
