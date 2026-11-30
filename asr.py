"""NeMo RNN-T file inference, bounded live features, and native streaming caches."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.metadata
import json
import math
import os
import re
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
DEFAULT_MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"
SAMPLE_RATE = 16_000


def check_environment() -> dict[str, Any]:
    """Report installed versions without requiring NeMo to import successfully."""
    report: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "executable": sys.executable,
    }
    for package in ("torch", "torchaudio", "nemo_toolkit", "numpy", "scipy", "soundfile", "cuda-python"):
        try:
            report[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report[package] = None
    try:
        import torch

        report["torch_cuda"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if report["cuda_available"]:
            report["gpu"] = torch.cuda.get_device_name(0)
            report["gpu_total_mib"] = torch.cuda.get_device_properties(0).total_memory / 2**20
    except (ImportError, OSError, RuntimeError) as error:
        report["torch_error"] = str(error)
    return report


def load_audio(path: Path) -> tuple[Any, float]:
    """Read supported audio, average channels, and resample once to 16 kHz."""
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[0] == 0:
        raise ValueError("Audio file is empty.")
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite samples.")
    duration = audio.shape[0] / sample_rate
    mono = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        divisor = math.gcd(sample_rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, sample_rate // divisor)
    return np.ascontiguousarray(mono, dtype=np.float32), duration


class FileTranscriber:
    """Own one shared model; this file API does not implement live streaming."""

    def __init__(self, checkpoint: str = DEFAULT_MODEL, device: str = "auto") -> None:
        import torch
        from nemo.collections.asr.models import ASRModel

        torch.set_num_threads(int(os.getenv("STT_CPU_THREADS", "4")))
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable to this Python. Run --check-env first.")
        self.device = torch.device(device)
        self.checkpoint = checkpoint
        self.model = ASRModel.from_pretrained(model_name=checkpoint, map_location=self.device)
        self.model = self.model.to(self.device).eval()
        # Hybrid checkpoints also expose CTC. Select RNN-T explicitly.
        if hasattr(self.model, "cur_decoder"):
            self.model.change_decoding_strategy(decoder_type="rnnt", verbose=False)
        else:
            self.model.change_decoding_strategy(self.model.cfg.decoding, verbose=False)
        if int(self.model.cfg.preprocessor.sample_rate) != SAMPLE_RATE:
            raise ValueError("This application requires a checkpoint with 16 kHz input.")

    def _synchronize(self) -> None:
        """CUDA kernels are asynchronous; synchronize for honest wall-clock timing."""
        if self.device.type == "cuda":
            import torch

            torch.cuda.synchronize(self.device)

    def transcribe(self, path: Path, warmup: bool = False, language: str = "en-US") -> dict[str, Any]:
        """Measure file inference, excluding model loading and audio conversion."""
        import torch
        import soundfile as sf

        audio, duration = load_audio(path)
        prompt = {"target_lang": language} if hasattr(self.model, "set_inference_prompt") else {}
        # A temporary normalized WAV uses the documented file API and is removed
        # on every exit, including inference failures. FLOAT avoids requantization.
        with tempfile.TemporaryDirectory(prefix="nemo-stt-") as directory:
            normalized = Path(directory) / "input.wav"
            sf.write(normalized, audio, SAMPLE_RATE, subtype="FLOAT")
            model_input = normalized
            if prompt:
                # NeMo 3.0's Lhotse path reads language from the manifest,
                # not just target_lang. Force langID instead of randomized prompts.
                model_input = Path(directory) / "input.jsonl"
                model_input.write_text(json.dumps({"audio_filepath": str(normalized), "duration": duration,
                                                  "text": "", "lang": language, "prompt_mode": "langID"}) + "\n",
                                       encoding="utf-8")
            with torch.inference_mode():
                if warmup:
                    self.model.transcribe(audio=[str(model_input)], batch_size=1, verbose=False, **prompt)
                self._synchronize()
                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.device)
                started = time.perf_counter()
                outputs = self.model.transcribe(
                    audio=[str(model_input)], batch_size=1, return_hypotheses=True, verbose=False, **prompt
                )
                self._synchronize()
                elapsed = time.perf_counter() - started
        # Fail loudly if a future NeMo version changes the return contract.
        if not isinstance(outputs, list) or len(outputs) != 1:
            raise RuntimeError(f"Unexpected NeMo transcription output: {type(outputs).__name__}")
        transcript = outputs[0].text
        if not isinstance(transcript, str):
            raise RuntimeError("NeMo did not return a decoded text hypothesis.")
        result: dict[str, Any] = {
            "input": str(path.resolve()),
            "model": self.checkpoint,
            "decoder": "rnnt",
            "device": str(self.device),
            "audio_duration_s": duration,
            "inference_time_s": elapsed,
            "rtf": elapsed / duration,
            "transcript": transcript,
            "warmup": warmup,
            "timing_scope": "transcribe wall time; excludes model load and audio conversion",
        }
        if self.device.type == "cuda":
            result["peak_allocated_mib"] = torch.cuda.max_memory_allocated(self.device) / 2**20
            result["peak_reserved_mib"] = torch.cuda.max_memory_reserved(self.device) / 2**20
        return result


@dataclass
class StreamState:
    """Audio and native NeMo state belonging to exactly one recording."""

    waveform: Any
    waveform_start: int = 0
    total_samples: int = 0
    next_frame: int = 0
    features: Any = None
    feature_history: Any = None
    encoder_cache: tuple[Any, ...] = ()
    hypotheses: Any = None
    steps: int = 0
    transcript: str = ""
    stopped: bool = False
    resampler: Any = None
    encoded_frames: int = 0
    language: str = "en-US"
    detected_language: str | None = None


@dataclass
class ReadyChunk:
    state: StreamState
    signal: Any
    consumed: int
    first: bool
    final: bool


class StreamingTranscriber(FileTranscriber):
    """Bounded feature windows plus native encoder and RNN-T caches."""

    def __init__(self, checkpoint: str = DEFAULT_MODEL, device: str = "auto", lookahead: int | None = None) -> None:
        super().__init__(checkpoint, device)
        import copy

        from translation import LANGUAGES

        prompts = self.model.cfg.model_defaults.get("prompt_dictionary", {}) if hasattr(self.model, "set_inference_prompt") else {}
        self.languages = {key: value[0] for key, value in LANGUAGES.items() if key in prompts or (not prompts and key == "en-US")}
        if "auto" in prompts:
            self.languages = {"auto": "Tự phát hiện", **self.languages}
        left_context = 56 if prompts else 70
        if lookahead is None:
            lookahead = 3 if prompts else 1
        self.model.encoder.set_default_att_context_size([left_context, lookahead])
        self.model.encoder.setup_streaming_params()
        self.streaming_cfg = self.model.encoder.streaming_cfg
        self.preprocessor = copy.deepcopy(self.model.preprocessor).eval()
        featurizer = self.preprocessor.featurizer
        # Global normalization cannot be reproduced from a bounded live buffer.
        if featurizer.normalize not in (None, "NA", "None"):
            raise ValueError("Live input currently requires an unnormalized streaming checkpoint (normalize=NA).")
        if featurizer.exact_pad or featurizer.frame_splicing != 1:
            raise ValueError("Live feature extraction requires centered STFT and frame_splicing=1.")
        self.hop = featurizer.hop_length
        self.half_fft = featurizer.n_fft // 2
        self.left_margin = math.ceil((self.half_fft + 1) / self.hop) * self.hop
        self.model_calls = 0
        self.model_items = 0
        self.max_model_batch = 0
        self.batch_histogram: dict[int, int] = {}
        self.gpu_time_ms = 0.0
        self.processed_audio_s = 0.0

    def metrics(self, reset: bool = False) -> dict[str, Any]:
        """Return actual model-call counters and PyTorch allocator measurements."""
        import torch

        if reset:
            self.model_calls = self.model_items = self.max_model_batch = 0
            self.batch_histogram = {}
            self.gpu_time_ms = self.processed_audio_s = 0.0
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
        result = {"model_calls": self.model_calls, "model_items": self.model_items,
                  "max_model_batch": self.max_model_batch, "batch_histogram": dict(self.batch_histogram),
                  "gpu_time_ms": self.gpu_time_ms, "processed_audio_s": self.processed_audio_s}
        decoder = getattr(self.model.decoding, "decoding", None)
        computer = getattr(decoder, "decoding_computer", None)
        graph_mode = getattr(computer, "cuda_graphs_mode", None)
        result["decoder_cuda_graphs"] = str(graph_mode) if graph_mode is not None else "disabled"
        if self.device.type == "cuda":
            result.update({"allocated_mib": torch.cuda.memory_allocated(self.device) / 2**20,
                           "reserved_mib": torch.cuda.memory_reserved(self.device) / 2**20,
                           "peak_allocated_mib": torch.cuda.max_memory_allocated(self.device) / 2**20,
                           "peak_reserved_mib": torch.cuda.max_memory_reserved(self.device) / 2**20,
                           "total_gpu_mib": torch.cuda.get_device_properties(self.device).total_memory / 2**20})
        return result

    def new_stream(self, sample_rate: int, language: str = "en-US") -> StreamState:
        """Reset caches only at the start of a genuinely new recording."""
        import numpy as np
        import soxr

        if not 8_000 <= sample_rate <= 192_000:
            raise ValueError("Input sample rate must be between 8000 and 192000 Hz.")
        if language not in self.languages:
            raise ValueError(f"Unsupported ASR language: {language}")
        state = StreamState(waveform=np.empty(0, dtype=np.float32), language=language,
                            detected_language=language if language != "auto" else None)
        state.encoder_cache = self.model.encoder.get_initial_cache_state(batch_size=1)
        if sample_rate != SAMPLE_RATE:
            state.resampler = soxr.ResampleStream(sample_rate, SAMPLE_RATE, 1, dtype="float32")
        return state

    def extract_features(self, state: StreamState, audio: Any, final: bool = False) -> Any:
        """Emit each feature once; retain only STFT overlap and preemphasis context."""
        import numpy as np
        import torch

        state.waveform = np.concatenate((state.waveform, audio))
        state.total_samples += len(audio)
        if final:
            end_frame = state.total_samples // self.hop
        else:
            # Do not emit frames that still need unseen right-side FFT samples.
            end_frame = min(
                state.total_samples // self.hop,
                max(0, (state.total_samples - self.half_fft) // self.hop + 1),
            )
        if end_frame <= state.next_frame:
            return None
        signal = torch.from_numpy(state.waveform).unsqueeze(0).to(self.device)
        length = torch.tensor([signal.shape[-1]], device=self.device, dtype=torch.long)
        with torch.inference_mode():
            features, _ = self.preprocessor(input_signal=signal, length=length)
        offset = state.waveform_start // self.hop
        emitted = features[:, :, state.next_frame - offset : end_frame - offset].clone()
        state.next_frame = end_frame
        retain_start = max(0, state.next_frame * self.hop - self.left_margin)
        drop = retain_start - state.waveform_start
        state.waveform = state.waveform[drop:].copy()
        state.waveform_start = retain_start
        return emitted

    def push_audio(self, state: StreamState, audio: Any, final: bool = False) -> list[dict[str, Any]]:
        """Use the same inference path with one session, without claiming batching."""
        return self.push_batch([(state, audio, final)])[0]

    def push_batch(self, requests: list[tuple[StreamState, Any, bool]]) -> list[list[dict[str, Any]]]:
        """Preprocess sessions, then execute compatible chunks in one model call."""
        import numpy as np
        import torch

        if len({id(state) for state, _, _ in requests}) != len(requests):
            raise ValueError("A model batch cannot contain the same session twice.")
        outputs: list[list[dict[str, Any]]] = [[] for _ in requests]
        for state, audio, final in requests:
            if state.stopped:
                raise ValueError("This recording has already stopped.")
            if audio.ndim != 1 or not np.isfinite(audio).all():
                raise ValueError("Expected finite mono PCM samples.")
            if state.resampler is not None:
                audio = state.resampler.resample_chunk(audio, last=final)
            emitted = self.extract_features(state, audio, final)
            if emitted is not None:
                state.features = emitted if state.features is None else torch.cat((state.features, emitted), dim=-1)
        with torch.inference_mode():
            while True:
                groups: dict[tuple[bool, bool, str], list[tuple[int, ReadyChunk]]] = {}
                for index, (state, _, final) in enumerate(requests):
                    chunk = self._next_chunk(state, final)
                    if chunk is not None:
                        groups.setdefault((chunk.first, chunk.final, state.language), []).append((index, chunk))
                if not groups:
                    break
                # NeMo's drop/keep flags apply to the entire call. First and
                # final chunks must therefore be grouped separately.
                for group in groups.values():
                    updates = self._infer_chunks([chunk for _, chunk in group])
                    for (index, _), update in zip(group, updates):
                        outputs[index].append(update)
        for index, (state, _, final) in enumerate(requests):
            if final:
                state.stopped = True
                outputs[index].append({"type": "final", "text": state.transcript, "step": state.steps,
                                       "detected_language": state.detected_language,
                                       "audio_processed_s": state.encoded_frames * self.hop / SAMPLE_RATE})
        return outputs

    def _next_chunk(self, state: StreamState, final: bool) -> ReadyChunk | None:
        """Attach only the pre-encoder feature context required by the model."""
        import torch

        if state.features is None or state.features.shape[-1] == 0:
            return None
        first = state.steps == 0
        index = 0 if first else 1
        chunk_size = self.streaming_cfg.chunk_size[index]
        if state.features.shape[-1] < chunk_size and not final:
            return None
        chunk = state.features[:, :, :chunk_size]
        consumed = chunk.shape[-1]
        sampling = self.model.encoder.pre_encode.get_sampling_frames()[index]
        if consumed < sampling:
            chunk = torch.nn.functional.pad(chunk, (0, sampling - consumed))
        context = self.streaming_cfg.pre_encode_cache_size[index]
        if context:
            history = state.feature_history[:, :, -context:]
            history = torch.nn.functional.pad(history, (context - history.shape[-1], 0))
            chunk = torch.cat((history, chunk), dim=-1)
        return ReadyChunk(state, chunk, consumed, first, final and consumed == state.features.shape[-1])

    def _infer_chunks(self, chunks: list[ReadyChunk]) -> list[dict[str, Any]]:
        """Pack caches on their batch axes; one encoder + RNN-T call per group."""
        import torch
        from translation import detect_language_tag

        lengths = torch.tensor([chunk.signal.shape[-1] for chunk in chunks], device=self.device, dtype=torch.long)
        max_length = int(lengths.max().item())
        signals = torch.cat([torch.nn.functional.pad(chunk.signal, (0, max_length - chunk.signal.shape[-1])) for chunk in chunks])
        channel = torch.cat([chunk.state.encoder_cache[0] for chunk in chunks], dim=1)
        temporal = torch.cat([chunk.state.encoder_cache[1] for chunk in chunks], dim=1)
        cache_lengths = torch.cat([chunk.state.encoder_cache[2] for chunk in chunks])
        hypotheses = None if chunks[0].first else [chunk.state.hypotheses[0] for chunk in chunks]
        if hasattr(self.model, "set_inference_prompt"):
            # NeMo's prompt is model-global, so each GPU call is homogeneous
            # by source language and all prompt changes stay on this worker.
            language = chunks[0].state.language
            if getattr(self, "_current_language", None) != language:
                self.model.set_inference_prompt(language)
                self._current_language = language
        self._synchronize()
        started = time.perf_counter()
        gpu_start = torch.cuda.Event(enable_timing=True) if self.device.type == "cuda" else None
        gpu_end = torch.cuda.Event(enable_timing=True) if self.device.type == "cuda" else None
        if gpu_start is not None:
            gpu_start.record()
        _, _, channel, temporal, cache_lengths, hypotheses = self.model.conformer_stream_step(
            processed_signal=signals, processed_signal_length=lengths,
            cache_last_channel=channel, cache_last_time=temporal, cache_last_channel_len=cache_lengths,
            previous_hypotheses=hypotheses, keep_all_outputs=chunks[0].final,
            drop_extra_pre_encoded=0 if chunks[0].first else self.streaming_cfg.drop_extra_pre_encoded,
            return_transcription=True,
        )
        if gpu_end is not None:
            gpu_end.record()
        self._synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000
        gpu_ms = gpu_start.elapsed_time(gpu_end) if gpu_start is not None else None
        self.model_calls += 1
        self.model_items += len(chunks)
        self.max_model_batch = max(self.max_model_batch, len(chunks))
        self.batch_histogram[len(chunks)] = self.batch_histogram.get(len(chunks), 0) + 1
        self.gpu_time_ms += gpu_ms or 0
        updates = []
        for index, chunk in enumerate(chunks):
            state = chunk.state
            state.encoder_cache = (channel[:, index : index + 1].clone(), temporal[:, index : index + 1].clone(), cache_lengths[index : index + 1].clone())
            state.hypotheses = [hypotheses[index]]
            if state.detected_language is None:
                state.detected_language = detect_language_tag(hypotheses[index].text)
            state.transcript = re.sub(r"<[a-z]{2,3}-[A-Z]{2}>", "", hypotheses[index].text).strip()
            taken = state.features[:, :, :chunk.consumed]
            history = taken if state.feature_history is None else torch.cat((state.feature_history, taken), dim=-1)
            state.feature_history = history[:, :, -self.streaming_cfg.pre_encode_cache_size[1] :].clone()
            state.features = state.features[:, :, chunk.consumed:].clone()
            state.steps += 1
            state.encoded_frames += chunk.consumed
            self.processed_audio_s += chunk.consumed * self.hop / SAMPLE_RATE
            updates.append({"type": "partial", "text": state.transcript, "inference_ms": elapsed_ms,
                            "detected_language": state.detected_language,
                            "gpu_ms": gpu_ms, "batch_size": len(chunks), "step": state.steps,
                            "audio_processed_s": state.encoded_frames * self.hop / SAMPLE_RATE})
        return updates


def main() -> int:
    """Run diagnostics or transcribe a single local recording."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="?", help="Local WAV/FLAC or libsndfile-supported file")
    parser.add_argument("--check-env", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--warmup", action="store_true", help="Run one unmeasured pass before timing")
    parser.add_argument("--language", default="en-US", help="Source locale, e.g. vi-VN, en-US or ja-JP")
    parser.add_argument("--output", type=Path, help="Write measured results and environment as JSON")
    args = parser.parse_args()
    if args.check_env:
        print(json.dumps(check_environment(), indent=2, ensure_ascii=False))
        return 0
    if args.audio is None:
        parser.error("provide an audio path or --check-env")
    if not args.audio.is_file():
        parser.error(f"audio file not found: {args.audio}")
    try:
        transcriber = FileTranscriber(args.model, args.device)
        result = transcriber.transcribe(args.audio, args.warmup, args.language)
        print(f"Input: {result['input']}")
        print(f"Audio duration: {result['audio_duration_s']:.3f} s")
        print(f"Inference time: {result['inference_time_s']:.3f} s")
        print(f"RTF: {result['rtf']:.4f}")
        print(f"Transcript: {result['transcript']}")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            result["environment"] = check_environment()
            args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Inference failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
