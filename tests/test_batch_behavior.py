"""Exit codes, atomic writes, skip/--force, and the JSON result line."""

import json
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from join_audio.main import ExitCode, run_cli

SR = 48000


@pytest.fixture
def pair(tmp_path):
    """Two overlapping parts with a 0.5 s overlap, named for smart naming."""
    rng = np.random.default_rng(0)
    data = rng.uniform(-0.5, 0.5, (2 * SR, 2))
    f1 = tmp_path / "tape_p01.wav"
    f2 = tmp_path / "tape_p02.wav"
    sf.write(str(f1), data[: int(1.25 * SR)], SR, subtype="PCM_24")
    sf.write(str(f2), data[int(0.75 * SR) :], SR, subtype="PCM_24")
    return f1, f2


def _result(capsys):
    out_lines = capsys.readouterr().out.strip().splitlines()
    assert len(out_lines) == 1, out_lines  # exactly one line on stdout
    return json.loads(out_lines[0])


def _no_temps(directory):
    return not list(directory.glob(".*.partial"))


def test_success_json_and_output_next_to_inputs(pair, capsys):
    f1, f2 = pair
    code = run_cli([str(f1), str(f2), "--verify", "-c", str(f1.parent / "clip")])

    assert code == ExitCode.OK
    res = _result(capsys)
    assert res["status"] == "joined"
    assert res["exit_code"] == 0
    assert res["verify"]["passed"] is True
    out = f1.parent / "tape_.wav"
    assert res["output"] == str(out)
    assert out.exists()
    assert (f1.parent / "clip.wav").exists()
    assert (f1.parent / "tape__join.log").exists()
    assert _no_temps(f1.parent)


def test_skip_when_output_exists(pair, capsys):
    f1, f2 = pair
    out = f1.parent / "existing.wav"
    out.write_bytes(b"sentinel")

    code = run_cli([str(f1), str(f2), "-o", str(out)])

    assert code == ExitCode.OK
    assert _result(capsys)["status"] == "skipped"
    assert out.read_bytes() == b"sentinel"


def test_force_overwrites(pair, capsys):
    f1, f2 = pair
    out = f1.parent / "existing.wav"
    out.write_bytes(b"sentinel")

    code = run_cli([str(f1), str(f2), "-o", str(out), "--force"])

    assert code == ExitCode.OK
    assert _result(capsys)["status"] == "joined"
    assert sf.info(str(out)).frames > 0


def test_fallback_names_are_unique_per_input(tmp_path, capsys):
    rng = np.random.default_rng(1)
    data = rng.uniform(-0.5, 0.5, 2 * SR)
    for name in ("alpha", "beta"):
        sf.write(str(tmp_path / f"{name}_a.wav"), data[: int(1.25 * SR)], SR)
        sf.write(str(tmp_path / f"{name}_b.wav"), data[int(0.75 * SR) :], SR)
        a, b = tmp_path / f"{name}_a.wav", tmp_path / f"{name}_b.wav"
        code = run_cli([str(a), str(b)])
        assert code == ExitCode.OK
        assert _result(capsys)["status"] == "joined"
    assert (tmp_path / "alpha_a_joined.wav").exists()
    assert (tmp_path / "beta_a_joined.wav").exists()


def test_sample_rate_mismatch(tmp_path, capsys):
    sf.write(str(tmp_path / "a.wav"), np.zeros(SR), SR)
    sf.write(str(tmp_path / "b.wav"), np.zeros(44100), 44100)

    code = run_cli([str(tmp_path / "a.wav"), str(tmp_path / "b.wav")])

    assert code == ExitCode.BAD_INPUT
    assert _result(capsys)["status"] == "bad_input"


def test_channel_mismatch(tmp_path, capsys):
    sf.write(str(tmp_path / "a.wav"), np.zeros(SR), SR)
    sf.write(str(tmp_path / "b.wav"), np.zeros((SR, 2)), SR)

    code = run_cli([str(tmp_path / "a.wav"), str(tmp_path / "b.wav")])

    assert code == ExitCode.BAD_INPUT


def test_unreadable_input(tmp_path, capsys):
    (tmp_path / "a.wav").write_bytes(b"not audio")
    (tmp_path / "b.wav").write_bytes(b"not audio")

    code = run_cli([str(tmp_path / "a.wav"), str(tmp_path / "b.wav")])

    assert code == ExitCode.BAD_INPUT
    assert "Unreadable input" in _result(capsys)["message"]


def test_verify_failure_discards_output(pair, capsys):
    f1, f2 = pair
    out = f1.parent / "out.wav"
    with patch(
        "join_audio.main.verify_join_integrity", return_value=(0.5, 1.0, 1.0, 1.0)
    ):
        code = run_cli(
            [
                str(f1),
                str(f2),
                "-o",
                str(out),
                "--verify",
                "-c",
                str(f1.parent / "clip"),
            ]
        )

    assert code == ExitCode.VERIFY_FAILED
    res = _result(capsys)
    assert res["status"] == "verify_failed"
    assert res["verify"]["passed"] is False
    assert not out.exists()
    assert not (f1.parent / "out_join.log").exists()
    assert _no_temps(f1.parent)


def test_verify_ignores_gain_adjusted_part(tmp_path, capsys):
    """Gain-adjusted input can't be bit-identical; only the other part must match."""
    rng = np.random.default_rng(2)
    data = rng.uniform(-0.4, 0.4, 2 * SR)
    p1 = data[: int(1.25 * SR)].copy()
    p2 = data[int(0.75 * SR) :] * 0.5  # Input 2 is 6 dB quieter
    sf.write(str(tmp_path / "a.wav"), p1, SR, subtype="PCM_24")
    sf.write(str(tmp_path / "b.wav"), p2, SR, subtype="PCM_24")

    code = run_cli(
        [
            str(tmp_path / "a.wav"),
            str(tmp_path / "b.wav"),
            "-o",
            str(tmp_path / "o.wav"),
            "--verify",
        ]
    )

    res = _result(capsys)
    assert code == ExitCode.OK, res
    assert res["verify"]["part1_checked"] != res["verify"]["part2_checked"]


def test_unexpected_error_cleans_temp(pair, capsys):
    f1, f2 = pair
    out = f1.parent / "out.wav"

    def boom(*args, **kwargs):
        # Simulate a crash partway through writing the temp file.
        with open(args[2], "wb") as fh:
            fh.write(b"partial")
        raise OSError("disk full")

    with patch("join_audio.main.stream_join_audio", side_effect=boom):
        code = run_cli([str(f1), str(f2), "-o", str(out)])

    assert code == ExitCode.ERROR
    res = _result(capsys)
    assert res["status"] == "error"
    assert "disk full" in res["message"]
    assert not out.exists()
    assert _no_temps(f1.parent)
