from pathlib import Path
import subprocess
import wave

import imageio_ffmpeg
import pytest

from app.audio.chunker import split_audio
from app.audio.converter import AudioConversionError, convert_to_wav
from tests.test_chunker import create_silent_wav


def create_mp3(source_wav: Path, output_mp3: Path) -> None:
    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source_wav),
            str(output_mp3),
        ],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")


def test_mp3_can_be_converted_and_chunked(tmp_path: Path) -> None:
    source_wav = tmp_path / "source.wav"
    source_mp3 = tmp_path / "source.mp3"
    normalized_wav = tmp_path / "normalized.wav"
    create_silent_wav(source_wav, 6.0)
    create_mp3(source_wav, source_mp3)

    convert_to_wav(source_mp3, normalized_wav)
    chunks = split_audio(normalized_wav, tmp_path / "chunks")

    assert len(chunks) == 2
    assert chunks[0]["start_time"] == 0.0
    assert chunks[0]["end_time"] == 5.0
    assert chunks[1]["start_time"] == 5.0
    assert chunks[1]["end_time"] == pytest.approx(6.0, abs=0.05)
    with wave.open(str(normalized_wav), "rb") as converted:
        assert converted.getnframes() > 0


def test_invalid_file_is_rejected(tmp_path: Path) -> None:
    invalid_file = tmp_path / "not-audio.txt"
    invalid_file.write_text("not audio", encoding="utf-8")

    with pytest.raises(AudioConversionError):
        convert_to_wav(invalid_file, tmp_path / "output.wav")
