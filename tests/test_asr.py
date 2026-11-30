"""Audio correctness tests; no model download or fake inference required."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from asr import load_audio


class AudioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "audio.wav"

    def test_stereo_downmix_and_resample(self) -> None:
        time = np.arange(48_000) / 48_000
        tone = np.sin(2 * np.pi * 440 * time).astype(np.float32)
        sf.write(self.path, np.column_stack([tone, tone * 0.5]), 48_000, subtype="FLOAT")
        audio, duration = load_audio(self.path)
        self.assertEqual(audio.shape, (16_000,))
        self.assertEqual(duration, 1.0)
        self.assertEqual(audio.dtype, np.float32)
        expected = 0.75 * np.sin(2 * np.pi * 440 * np.arange(16_000) / 16_000)
        np.testing.assert_allclose(audio[100:-100], expected[100:-100], atol=0.002)

    def test_silence_is_valid_audio(self) -> None:
        sf.write(self.path, np.zeros(8_000, dtype=np.float32), 16_000)
        audio, duration = load_audio(self.path)
        self.assertEqual(duration, 0.5)
        np.testing.assert_array_equal(audio, 0)

    def test_reject_empty_audio(self) -> None:
        sf.write(self.path, np.zeros(0, dtype=np.float32), 16_000)
        with self.assertRaisesRegex(ValueError, "empty"):
            load_audio(self.path)

    def test_reject_nonfinite_audio(self) -> None:
        sf.write(self.path, np.array([0, np.nan], dtype=np.float32), 16_000, subtype="FLOAT")
        with self.assertRaisesRegex(ValueError, "NaN"):
            load_audio(self.path)


if __name__ == "__main__":
    unittest.main()
