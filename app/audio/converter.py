"""Convert uploaded audio into a WAV format the chunker can read."""

from pathlib import Path
import subprocess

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
