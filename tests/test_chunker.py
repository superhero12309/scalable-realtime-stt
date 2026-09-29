from pathlib import Path
import wave

import pytest

from app.audio.chunker import split_audio


SAMPLE_RATE = 1_000
SAMPLE_WIDTH = 2


def create_silent_wav(path: Path, duration_seconds: float) -> None:
    frame_count = round(SAMPLE_RATE * duration_seconds)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(SAMPLE_WIDTH)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(b"\x00" * frame_count * SAMPLE_WIDTH)


@pytest.mark.parametrize(
    ("duration_seconds", "expected_count", "expected_final_duration"),
    [
        (2.0, 1, 2.0),
        (5.0, 1, 5.0),
        (13.2, 3, 3.2),
    ],
)
def test_split_audio_chunk_counts_and_final_duration(
    tmp_path: Path,
    duration_seconds: float,
    expected_count: int,
    expected_final_duration: float,
) -> None:
    input_path = tmp_path / "input.wav"
    output_dir = tmp_path / "chunks"
    create_silent_wav(input_path, duration_seconds)

    chunks = split_audio(input_path, output_dir)

    assert len(chunks) == expected_count
    assert chunks[-1]["end_time"] == pytest.approx(duration_seconds)
    assert chunks[-1]["duration"] == pytest.approx(expected_final_duration)
    assert len(list(output_dir.glob("*.wav"))) == expected_count


def test_split_audio_has_correct_times_and_zero_overlap(tmp_path: Path) -> None:
    input_path = tmp_path / "input.wav"
    output_dir = tmp_path / "chunks"
    create_silent_wav(input_path, 13.0)

    chunks = split_audio(input_path, output_dir)

    assert chunks == [
        {
            "chunk_id": 0,
            "start_time": 0.0,
            "end_time": 5.0,
            "duration": 5.0,
            "filename": "chunk_000.wav",
        },
        {
            "chunk_id": 1,
            "start_time": 5.0,
            "end_time": 10.0,
            "duration": 5.0,
            "filename": "chunk_001.wav",
        },
        {
            "chunk_id": 2,
            "start_time": 10.0,
            "end_time": 13.0,
            "duration": 3.0,
            "filename": "chunk_002.wav",
        },
    ]

    for current_chunk, next_chunk in zip(chunks, chunks[1:]):
        assert current_chunk["end_time"] == next_chunk["start_time"]


def test_split_audio_rejects_non_positive_chunk_duration(tmp_path: Path) -> None:
    input_path = tmp_path / "input.wav"
    create_silent_wav(input_path, 1.0)

    with pytest.raises(ValueError, match="greater than zero"):
        split_audio(input_path, tmp_path / "chunks", chunk_duration_seconds=0)
