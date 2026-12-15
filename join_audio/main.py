"""CLI tool for joining two overlapping audio files (FLAC/WAV).

Output contract (for batch use):
  * stdout carries exactly one JSON line per run describing the result.
  * stderr carries human-readable progress and error messages.
  * The exit code is one of ``ExitCode`` below.
"""

import argparse
import datetime
import json
import os
import re
import signal
import sys
import time
import traceback
from enum import IntEnum
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import soundfile as sf

from join_audio.audio_utils import (
    extract_clip_from_files,
    find_overlap,
    get_audio_metadata,
    load_audio_segment,
    stream_join_audio,
)
from join_audio.checksum_utils import verify_join_integrity

MIN_CORRELATION = 0.999
MAX_OVERLAP_SEC = 30


class ExitCode(IntEnum):
    """Process exit codes. Kept below 125 to avoid Docker/shell reserved codes."""

    OK = 0  # Joined (and verified if requested), or skipped because output exists.
    ERROR = 1  # Unexpected failure (bug, I/O error, disk full...).
    USAGE = 2  # Bad command-line arguments (emitted by argparse).
    BAD_INPUT = 3  # Missing/unreadable input, or inputs incompatible.
    NO_MATCH = 4  # No overlap found with sufficient confidence; nothing written.
    VERIFY_FAILED = 5  # Join ran but verification failed; output discarded.


STATUS = {
    ExitCode.OK: "joined",
    ExitCode.ERROR: "error",
    ExitCode.BAD_INPUT: "bad_input",
    ExitCode.NO_MATCH: "no_match",
    ExitCode.VERIFY_FAILED: "verify_failed",
}


class JoinFailure(Exception):
    """An expected failure that maps to a specific exit code."""

    def __init__(self, code: ExitCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def log(*args: Any) -> None:
    """Print human-readable progress to stderr (stdout is reserved for JSON)."""
    print(*args, file=sys.stderr, flush=True)


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat()


def _version() -> str:
    try:
        return metadata.version("join-audio")
    except metadata.PackageNotFoundError:
        return "unknown"


def _temp_path(final: Path) -> Path:
    """Hidden sibling path used while writing, renamed into place on success."""
    return final.with_name(f".{final.name}.partial")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Join two audio files with overlap.")
    parser.add_argument("file1", help="First audio file")
    parser.add_argument("file2", help="Second audio file")
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output joined file path (defaults to smart filename from inputs).",
    )
    parser.add_argument(
        "--clip-output",
        "-c",
        default=None,
        help="Output clip file path (extension optional). Default is None (no clip).",
    )
    parser.add_argument(
        "--format",
        "-f",
        choices=["flac", "wav"],
        default=None,
        help="Output format (flac or wav). Defaults to input file format.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Perform frame-level MD5 checksum verification after join.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output if it already exists (default: skip).",
    )
    parser.add_argument(
        "--match-gain",
        action="store_true",
        default=True,
        help="Match volume levels between parts (default: True)",
    )
    parser.add_argument(
        "--no-match-gain",
        action="store_false",
        dest="match_gain",
        help="Disable automatic gain matching",
    )
    parser.add_argument(
        "--crossfade",
        type=float,
        default=0.1,
        help="Crossfade duration in seconds (default: 0.1).",
    )
    return parser


# The version/code block is an underscore-delimited segment that starts with
# "v<digits>", followed by letter+digits codes (f01, r01, s01, ...). The part
# code "p<digits>" is the last code in that block. Only that is removed.
PART_SEGMENT = re.compile(r"(?<=_)(v\d+(?:[a-oq-z]\d+)*)p\d+(?=_|$)")


def strip_part_segment(stem: str) -> str:
    """Remove the part segment from a file stem.

    ``div_id_v01f01r01s01p01_em`` -> ``div_id_v01f01r01s01_em``
    """
    return PART_SEGMENT.sub(r"\1", stem)


def resolve_output_path(
    file1_path: Path, file2_path: Path, output: Optional[str], fmt: str
) -> Path:
    """Determine the joined output path, enforcing the target extension."""
    target_ext = f".{fmt}"
    if output:
        output_file = Path(output)
    else:
        clean1 = strip_part_segment(file1_path.stem)
        clean2 = strip_part_segment(file2_path.stem)
        if clean1 == clean2 and clean1 != file1_path.stem:
            output_file = file1_path.with_name(clean1)
            log(f"Auto-generated output filename: {output_file}")
        else:
            # Derive from input 1 so concurrent jobs never share a fallback name
            # (a shared name would make later jobs "skip" a file they didn't make).
            output_file = file1_path.with_name(f"{file1_path.stem}_joined")

    if output_file.suffix.lower() != target_ext:
        output_file = output_file.with_suffix(target_ext)
    return output_file


def run(args: argparse.Namespace, result: Dict[str, Any]) -> ExitCode:
    """Perform the join. Raises JoinFailure for expected failures."""
    file1_path = Path(args.file1)
    file2_path = Path(args.file2)
    result["input1"] = str(file1_path)
    result["input2"] = str(file2_path)

    log(f"Loading files:\n  1: {file1_path}\n  2: {file2_path}")

    for p in (file1_path, file2_path):
        if not p.is_file():
            raise JoinFailure(ExitCode.BAD_INPUT, f"File '{p}' not found.")

    # Resolve output audio format from the first input when not given.
    if args.format is None:
        ext = file1_path.suffix.lower().lstrip(".")
        args.format = ext if ext in ("wav", "flac") else "flac"
    log(f"Output Format: {args.format}")
    sf_format = "RF64" if args.format == "wav" else "FLAC"

    output_file = resolve_output_path(file1_path, file2_path, args.output, args.format)
    result["output"] = str(output_file)

    clip_output: Optional[Path] = None
    if args.clip_output:
        clip_output = Path(args.clip_output)
        if clip_output.suffix.lower() != f".{args.format}":
            clip_output = clip_output.with_suffix(f".{args.format}")
        result["clip"] = str(clip_output)

    if output_file.exists() and not args.force:
        log(f"Output '{output_file}' already exists; skipping (use --force).")
        result["status"] = "skipped"
        return ExitCode.OK

    # Extract and validate audio metadata.
    try:
        sr1, frames1, ch1 = get_audio_metadata(str(file1_path))
        sr2, frames2, ch2 = get_audio_metadata(str(file2_path))
    except (sf.LibsndfileError, RuntimeError) as e:
        raise JoinFailure(ExitCode.BAD_INPUT, f"Unreadable input: {e}") from e

    if sr1 != sr2:
        raise JoinFailure(
            ExitCode.BAD_INPUT, f"Sample rates differ ({sr1} vs {sr2} Hz)."
        )
    if ch1 != ch2:
        raise JoinFailure(
            ExitCode.BAD_INPUT, f"Channel counts differ ({ch1} vs {ch2})."
        )
    sr = sr1
    result["sample_rate"] = sr
    result["channels"] = ch1

    log(f"Sample Rate: {sr} Hz")
    log(f"Lengths: {frames1/sr:.2f}s, {frames2/sr:.2f}s")

    # Constrain search window to the transition between Input 1 and Input 2.
    overlap_window = int(MAX_OVERLAP_SEC * sr)

    log("Loading segments for overlap detection...")
    start1 = max(0, frames1 - overlap_window)
    seg1, _ = load_audio_segment(str(file1_path), start1, frames1 - start1)
    seg2, _ = load_audio_segment(str(file2_path), 0, min(frames2, overlap_window))

    log("Calculating overlap...")
    overlap_samples, max_corr, gain_ratio = find_overlap(
        seg1, seg2, sr, max_overlap_sec=MAX_OVERLAP_SEC
    )
    overlap_sec = overlap_samples / sr
    gain_db = 20 * np.log10(gain_ratio) if gain_ratio > 0 else 0.0
    result["overlap_samples"] = overlap_samples
    result["overlap_seconds"] = round(overlap_sec, 6)
    result["correlation"] = round(max_corr, 6)
    result["gain_difference_db"] = round(float(gain_db), 4)

    log("Match found!")
    log(f"  Overlap Amount: {overlap_sec:.4f} seconds ({overlap_samples} samples)")
    log(f"  Correlation Confidence: {max_corr:.4f}")
    if args.match_gain:
        log(f"  Detected Gain Difference: {gain_db:.2f} dB")

    if max_corr < MIN_CORRELATION:
        raise JoinFailure(
            ExitCode.NO_MATCH,
            f"Correlation confidence {max_corr:.4f} is too low "
            f"(min {MIN_CORRELATION}). Aborting join.",
        )

    # Write everything to hidden temp files; only rename into place on success.
    temp_output = _temp_path(output_file)
    temp_clip = _temp_path(clip_output) if clip_output else None
    temps: List[Path] = [t for t in (temp_output, temp_clip) if t is not None]
    result["_temps"] = temps

    log("Joining audio (streaming)...")
    active_gain_ratio = gain_ratio if args.match_gain else 1.0
    g1, g2 = stream_join_audio(
        str(file1_path),
        str(file2_path),
        str(temp_output),
        overlap_samples,
        sr,
        subtype="PCM_24",
        gain_ratio=active_gain_ratio,
        crossfade_duration=args.crossfade,
        file_format=sf_format,
    )
    result["gain_applied"] = {"input1": round(g1, 6), "input2": round(g2, 6)}

    if clip_output and temp_clip:
        log("Creating clip...")
        extract_clip_from_files(
            str(file1_path),
            str(file2_path),
            overlap_samples,
            str(temp_clip),
            sr,
            duration=5.0,
            subtype="PCM_24",
            file_format=sf_format,
        )

    verify_lines = ""
    if args.verify:
        log("Verifying integrity (calculating checksums)...")
        match1, match2, mj1, mj2 = verify_join_integrity(
            str(file1_path), str(file2_path), str(temp_output), overlap_samples
        )
        # A part whose gain was changed cannot be bit-identical by design,
        # so only unmodified parts are required to match exactly.
        part1_required = g1 == 1.0
        part2_required = g2 == 1.0
        failures = []
        if part1_required and match1 != 1.0:
            failures.append(f"Part 1 {match1*100:.2f}%")
        if part2_required and match2 != 1.0:
            failures.append(f"Part 2 {match2*100:.2f}%")

        result["verify"] = {
            "passed": not failures,
            "part1_match": match1,
            "part1_checked": part1_required,
            "part2_match": match2,
            "part2_checked": part2_required,
            "join_vs_input1": mj1,
            "join_vs_input2": mj2,
        }
        log("Integrity Check:")
        log(f"  Part 1 (Input 1): {match1*100:.2f}% match")
        log(f"  Part 2 (Input 2): {match2*100:.2f}% match")
        log(f"  Join Region (vs In 1): {mj1*100:.2f}% match")
        log(f"  Join Region (vs In 2): {mj2*100:.2f}% match")
        verify_lines = (
            f"Integrity Part 1: {match1*100:.2f}% match\n"
            f"Integrity Part 2: {match2*100:.2f}% match\n"
            f"Integrity Join (vs In 1): {mj1*100:.2f}% match\n"
            f"Integrity Join (vs In 2): {mj2*100:.2f}% match\n"
        )
        if failures:
            raise JoinFailure(
                ExitCode.VERIFY_FAILED,
                "Verification failed (" + ", ".join(failures) + "); output discarded.",
            )

    # Success: atomically move outputs into place.
    os.replace(temp_output, output_file)
    if clip_output and temp_clip:
        os.replace(temp_clip, clip_output)
        log(f"Saved clip to: {clip_output}")
    log(f"Saved joined file to: {output_file}")

    # Sidecar transaction log next to the output.
    info1 = sf.info(str(file1_path))
    info2 = sf.info(str(file2_path))
    info_out = sf.info(str(output_file))
    log_entry = (
        f"Timestamp: {_now()}\n"
        f"Input 1: {file1_path} (Codec: {info1.subtype})\n"
        f"Input 2: {file2_path} (Codec: {info2.subtype})\n"
        f"Search Window: {MAX_OVERLAP_SEC} seconds\n"
        f"Overlap Found: {overlap_samples} samples ({overlap_sec:.4f} seconds)\n"
        f"Correlation Confidence: {max_corr:.4f}\n"
        f"Output: {output_file} (Codec: {info_out.subtype})\n"
        f"{verify_lines}"
        f"{'-'*40}\n"
    )
    log_file = output_file.with_name(f"{output_file.stem}_join.log")
    with open(log_file, "a") as f:
        f.write(log_entry)
    result["sidecar_log"] = str(log_file)
    log(f"Log updated: {log_file}")
    log("Done.")
    return ExitCode.OK


def _raise_on_sigterm(signum: int, frame: Any) -> None:
    # `docker stop` sends SIGTERM; turn it into an exception so temp files
    # are cleaned up. Exit with the conventional 128 + signal number.
    raise SystemExit(128 + signum)


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    """Run the CLI and return the exit code. Emits one JSON line on stdout."""
    args = build_parser().parse_args(argv)

    try:
        signal.signal(signal.SIGTERM, _raise_on_sigterm)
    except ValueError:
        pass  # Not in the main thread (e.g. some test runners).

    started = time.monotonic()
    result: Dict[str, Any] = {
        "timestamp": _now(),
        "version": _version(),
        "input1": args.file1,
        "input2": args.file2,
    }
    code = ExitCode.ERROR
    try:
        code = run(args, result)
    except JoinFailure as e:
        log(f"ERROR: {e.message}")
        result["message"] = e.message
        code = e.code
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        result["message"] = f"{type(e).__name__}: {e}"
        code = ExitCode.ERROR
    finally:
        # Any temp file still present means we did not finish: remove it.
        for temp in result.pop("_temps", []):
            try:
                temp.unlink(missing_ok=True)
            except OSError as cleanup_err:
                log(f"WARNING: could not remove temp file {temp}: {cleanup_err}")

    result.setdefault("status", STATUS[code])
    result["exit_code"] = int(code)
    result["duration_seconds"] = round(time.monotonic() - started, 3)
    print(json.dumps(result), flush=True)
    return int(code)


def main() -> None:
    """Console-script entry point."""
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
