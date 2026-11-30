"""Opt-in real-model tests: STT_TEST_MODEL=1 python -m unittest discover -s tests -v."""

import os
from pathlib import Path
import unittest

import numpy as np

from asr import SAMPLE_RATE, StreamingTranscriber, load_audio


@unittest.skipUnless(os.getenv("STT_TEST_MODEL") == "1", "set STT_TEST_MODEL=1 for real CUDA model tests")
class StreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = StreamingTranscriber(device="cuda")

    def test_features_match_contiguous_preprocessing(self) -> None:
        import torch

        audio = np.random.default_rng(7).normal(0, 0.1, 38_257).astype(np.float32)
        state = self.engine.new_stream(SAMPLE_RATE)
        chunks = []
        for start in range(0, len(audio), 1301):
            part = self.engine.extract_features(state, audio[start : start + 1301])
            if part is not None:
                chunks.append(part)
            self.assertLess(len(state.waveform), 1024)
        chunks.append(self.engine.extract_features(state, np.empty(0, dtype=np.float32), final=True))
        signal = torch.from_numpy(audio).unsqueeze(0).cuda()
        with torch.inference_mode():
            expected, lengths = self.engine.preprocessor(
                input_signal=signal, length=torch.tensor([len(audio)], device="cuda")
            )
        actual = torch.cat([chunk for chunk in chunks if chunk is not None], dim=-1)
        torch.testing.assert_close(actual, expected[:, :, : lengths[0]], rtol=1e-5, atol=1e-5)

    def test_silence_stop_and_new_session(self) -> None:
        for _ in range(2):
            state = self.engine.new_stream(SAMPLE_RATE)
            for _ in range(20):
                self.engine.push_audio(state, np.zeros(1600, dtype=np.float32))
            updates = self.engine.push_audio(state, np.empty(0, dtype=np.float32), final=True)
            self.assertEqual(updates[-1]["type"], "final")
            self.assertEqual(updates[-1]["text"], "")
            with self.assertRaisesRegex(ValueError, "stopped"):
                self.engine.push_audio(state, np.empty(0, dtype=np.float32))

    def test_long_audio_retains_bounded_buffers(self) -> None:
        state = self.engine.new_stream(SAMPLE_RATE)
        # Four minutes of audio, accelerated: correctness check, not a benchmark.
        for _ in range(2400):
            self.engine.push_audio(state, np.zeros(1600, dtype=np.float32))
            self.assertLess(len(state.waveform), 1024)
            self.assertLess(state.features.shape[-1], max(self.engine.streaming_cfg.chunk_size))
            if state.feature_history is not None:
                self.assertLessEqual(state.feature_history.shape[-1], self.engine.streaming_cfg.pre_encode_cache_size[1])
        self.engine.push_audio(state, np.empty(0, dtype=np.float32), final=True)
        self.assertGreater(state.steps, 100)
        self.assertEqual(state.total_samples, 240 * SAMPLE_RATE)
        self.assertEqual(state.transcript, "")

    def test_speech_spans_chunks_and_preserves_hypothesis(self) -> None:
        sample = Path("results/jfk.flac")
        self.assertTrue(sample.is_file(), "download the documented English test sample first")
        audio, _ = load_audio(sample)
        state = self.engine.new_stream(SAMPLE_RATE)
        partials = []
        for start in range(0, len(audio), 1600):
            partials.extend(self.engine.push_audio(state, audio[start : start + 1600]))
            self.assertLess(state.features.shape[-1], max(self.engine.streaming_cfg.chunk_size))
        updates = self.engine.push_audio(state, np.empty(0, dtype=np.float32), final=True)
        self.assertGreater(len(partials), 20)
        self.assertIn("fellow americans", updates[-1]["text"].lower())
        self.assertIn("your country", updates[-1]["text"].lower())
        self.assertGreater(state.encoder_cache[2].item(), 0)
        self.assertIsNotNone(state.hypotheses[0].dec_state)

    def test_true_batch_matches_independent_decoding(self) -> None:
        audio, _ = load_audio(Path("results/jfk.flac"))
        recordings = [audio, np.zeros_like(audio), audio[48_000:], np.zeros(42_157, dtype=np.float32)]
        references = []
        for recording in recordings:
            state = self.engine.new_stream(SAMPLE_RATE)
            for start in range(0, len(recording), 1600):
                self.engine.push_audio(state, recording[start : start + 1600], final=start + 1600 >= len(recording))
            references.append(state.transcript)
        for count in (2, 4):
            states = [self.engine.new_stream(SAMPLE_RATE) for _ in range(count)]
            calls_before = self.engine.model_calls
            observed_sizes = []
            # Join 0.8 s apart: packed caches and decoder histories have different
            # ages, while the same recordings must still decode identically.
            delay_samples = self.engine.streaming_cfg.chunk_size[1] * self.engine.hop * 5
            delays = [index * delay_samples for index in range(count)]
            end = max(len(recording) + delay for recording, delay in zip(recordings[:count], delays))
            for tick in range(0, end, 1600):
                requests = []
                for state, recording, delay in zip(states, recordings[:count], delays):
                    start = tick - delay
                    if 0 <= start < len(recording):
                        requests.append((state, recording[start : start + 1600], start + 1600 >= len(recording)))
                for updates in self.engine.push_batch(requests):
                    observed_sizes.extend(update["batch_size"] for update in updates if update["type"] == "partial")
            self.assertEqual([state.transcript for state in states], references[:count])
            self.assertIn(count, observed_sizes)
            self.assertLess(self.engine.model_calls - calls_before, sum(state.steps for state in states))
            self.assertEqual(len({state.encoder_cache[0].data_ptr() for state in states}), count)


if __name__ == "__main__":
    unittest.main()
