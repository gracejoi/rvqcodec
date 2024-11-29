import numpy as np

from rvqcodec.cli import main
from rvqcodec.io.wav import write_wav


def _write_tone(path: str, sr: int = 16000, seconds: float = 0.5, freq: float = 220.0) -> None:
    t = np.arange(int(sr * seconds)) / sr
    write_wav(path, (0.4 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr)


def test_full_cli_pipeline(tmp_path, capsys) -> None:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    for i, freq in enumerate((196.0, 262.0, 330.0)):
        _write_tone(str(audio_dir / f"tone{i}.wav"), freq=freq)

    codec_path = str(tmp_path / "codec.npz")
    stream_path = str(tmp_path / "clip.rvq")
    out_wav = str(tmp_path / "out.wav")
    in_wav = str(audio_dir / "tone0.wav")

    assert (
        main(
            [
                "train",
                "--input",
                str(audio_dir),
                "--output",
                codec_path,
                "--n-quantizers",
                "4",
                "--codebook-size",
                "64",
                "--iters",
                "10",
            ]
        )
        == 0
    )
    assert main(["encode", "--codec", codec_path, "--input", in_wav, "--output", stream_path]) == 0
    assert main(["decode", "--codec", codec_path, "--input", stream_path, "--output", out_wav]) == 0

    capsys.readouterr()
    assert main(["info", stream_path]) == 0
    out = capsys.readouterr().out
    assert "bitrate" in out
    assert "quantizers" in out


def test_no_args_prints_help(capsys) -> None:
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_encode_missing_input_returns_error(tmp_path, capsys) -> None:
    codec_path = str(tmp_path / "c.npz")
    missing = str(tmp_path / "nope.wav")
    assert main(["encode", "--codec", codec_path, "--input", missing, "--output", "x.rvq"]) == 1
    assert "not found" in capsys.readouterr().out
