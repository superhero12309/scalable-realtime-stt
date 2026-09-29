"""Convert uploaded audio and split it into consecutive WAV chunks."""

from pathlib import Path
import subprocess
import wave

import imageio_ffmpeg


class AudioConversionError(ValueError):
    """Raised when an uploaded file cannot be decoded as audio."""


def convert_to_wav(input_path: str | Path, output_path: str | Path) -> Path:
    """Convert the first audio stream in a media file to PCM WAV."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(input_path),
            "-map",
            "0:a:0",
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-f",
            "wav",
            str(output_path),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            check=False,
            timeout=300,
        )
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        raise AudioConversionError("Audio conversion failed.") from error

    if result.returncode != 0 or not output_path.is_file():
        raise AudioConversionError("The uploaded file is not a supported audio file.")

    return output_path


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
