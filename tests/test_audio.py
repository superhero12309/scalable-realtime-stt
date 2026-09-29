from pathlib import Path
import subprocess
import wave

import imageio_ffmpeg
import pytest

from app.audio import (
    AudioConversionError,
    convert_to_wav,
    split_audio,
    transcribe_chunks,
)


SAMPLE_RATE = 1_000
SAMPLE_WIDTH = 2


def create_silent_wav(path: Path, duration_seconds: float) -> None:
    frame_count = round(SAMPLE_RATE * duration_seconds)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(SAMPLE_WIDTH)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(b"\x00" * frame_count * SAMPLE_WIDTH)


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


@pytest.mark.parametrize(
    ("duration_seconds", "expected_count", "expected_final_duration"),
    [(2.0, 1, 2.0), (5.0, 1, 5.0), (13.2, 3, 3.2)],
)
def test_chunk_count_and_final_duration(
    tmp_path: Path,
    duration_seconds: float,
    expected_count: int,
    expected_final_duration: float,
) -> None:
    input_path = tmp_path / "input.wav"
    create_silent_wav(input_path, duration_seconds)

    chunks = split_audio(input_path, tmp_path / "chunks")

    assert len(chunks) == expected_count
    assert chunks[-1]["end_time"] == pytest.approx(duration_seconds)
    assert chunks[-1]["duration"] == pytest.approx(expected_final_duration)


def test_chunk_times_are_consecutive_and_do_not_overlap(tmp_path: Path) -> None:
    input_path = tmp_path / "input.wav"
    create_silent_wav(input_path, 13.0)

    chunks = split_audio(input_path, tmp_path / "chunks")

    assert [(chunk["start_time"], chunk["end_time"]) for chunk in chunks] == [
        (0.0, 5.0),
        (5.0, 10.0),
        (10.0, 13.0),
    ]
    assert [chunk["filename"] for chunk in chunks] == [
        "chunk_000.wav",
        "chunk_001.wav",
        "chunk_002.wav",
    ]
    for current_chunk, next_chunk in zip(chunks, chunks[1:]):
        assert current_chunk["end_time"] == next_chunk["start_time"]


def test_non_positive_chunk_duration_is_rejected(tmp_path: Path) -> None:
    input_path = tmp_path / "input.wav"
    create_silent_wav(input_path, 1.0)

    with pytest.raises(ValueError, match="greater than zero"):
        split_audio(input_path, tmp_path / "chunks", chunk_duration_seconds=0)


def test_mp3_can_be_converted_and_chunked(tmp_path: Path) -> None:
    source_wav = tmp_path / "source.wav"
    source_mp3 = tmp_path / "source.mp3"
    normalized_wav = tmp_path / "normalized.wav"
    create_silent_wav(source_wav, 6.0)
    create_mp3(source_wav, source_mp3)

    convert_to_wav(source_mp3, normalized_wav)
    chunks = split_audio(normalized_wav, tmp_path / "chunks")

    assert len(chunks) == 2
    assert chunks[0]["end_time"] == chunks[1]["start_time"] == 5.0
    assert chunks[1]["end_time"] == pytest.approx(6.0, abs=0.05)


def test_invalid_audio_is_rejected(tmp_path: Path) -> None:
    invalid_file = tmp_path / "not-audio.txt"
    invalid_file.write_text("not audio", encoding="utf-8")

    with pytest.raises(AudioConversionError):
        convert_to_wav(invalid_file, tmp_path / "output.wav")


def test_each_chunk_is_transcribed_in_order(tmp_path: Path) -> None:
    input_path = tmp_path / "input.wav"
    chunk_dir = tmp_path / "chunks"
    create_silent_wav(input_path, 6.0)
    chunks = split_audio(input_path, chunk_dir)
    visited_paths: list[Path] = []

    def fake_transcriber(chunk_path: Path) -> str:
        visited_paths.append(chunk_path)
        return f"Text from {chunk_path.stem}"

    transcribe_chunks(chunks, chunk_dir, transcriber=fake_transcriber)

    assert visited_paths == [
        chunk_dir / "chunk_000.wav",
        chunk_dir / "chunk_001.wav",
    ]
    assert [chunk["text"] for chunk in chunks] == [
        "Text from chunk_000",
        "Text from chunk_001",
    ]
