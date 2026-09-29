"""Utilities for splitting WAV audio into consecutive chunks."""

from pathlib import Path
import wave


def split_audio(
    input_path: str | Path,
    output_dir: str | Path,
    chunk_duration_seconds: float = 5,
) -> list[dict[str, int | float | str]]:
    """Split a WAV file into fixed-size, non-overlapping WAV chunks."""
    if chunk_duration_seconds <= 0:
        raise ValueError("chunk_duration_seconds must be greater than zero")

    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[dict[str, int | float | str]] = []

    with wave.open(str(input_path), "rb") as source:
        frame_rate = source.getframerate()
        if frame_rate <= 0:
            raise ValueError("WAV file must have a positive frame rate")

        frames_per_chunk = max(1, round(frame_rate * chunk_duration_seconds))
        total_frames = source.getnframes()
        frame_offset = 0
        chunk_id = 0

        while frame_offset < total_frames:
            frame_count = min(frames_per_chunk, total_frames - frame_offset)
            audio_frames = source.readframes(frame_count)
            filename = f"chunk_{chunk_id:03d}.wav"

            with wave.open(str(output_dir / filename), "wb") as chunk_file:
                chunk_file.setparams(source.getparams())
                chunk_file.writeframes(audio_frames)

            start_time = frame_offset / frame_rate
            frame_offset += frame_count
            end_time = frame_offset / frame_rate
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "start_time": start_time,
                    "end_time": end_time,
                    "duration": end_time - start_time,
                    "filename": filename,
                }
            )
            chunk_id += 1

    return chunks
