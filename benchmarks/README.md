# Measured concurrency — 2026-12-01

Hardware: RTX 4060 Laptop 8187.5 MiB, Ubuntu WSL2, Python 3.12.3,
PyTorch 2.7.1 CUDA 12.8, NeMo 3.0.0. ASR: Nemotron 3.5 Streaming 0.6B
FP32; batch limit 4, batch deadline 30 ms. Translation: NLLB-200 distilled
600M, CPU FP32 or CUDA FP16 as identified in each report.

Clients send the public Whisper JFK speech fixture at real playback speed,
80 ms frames. The same 11-second clip is repeated three or six times.
These measurements cover homogeneous English streams, not a language mix,
independent speakers, WER, word-level latency, or production guarantees.

- [ASR, 1–16 clients, 33 s/client](2026-12-01-asr-short.json).
- [ASR, 8/16/32 clients, 66 s/client](2026-12-01-asr-long.json).
- [ASR plus CPU translation, 1/2/4/8 clients](2026-12-01-translation-cpu.json).
- [ASR plus GPU translation, 1/4/8 clients](2026-12-01-translation-gpu.json).
- [Full YouTube URL pipeline verification, 19-minute video](2026-12-01-youtube.json).
- [Vietnamese Shorts stall regression, before/after](2026-12-01-shorts-regression.json).

The short ASR run sampled cleanup too early after a WebSocket close and
stopped at 16. The harness now polls for up to 5 seconds. The longer run
confirmed clean shutdown at 8 and 16; 32 overloaded and hit keepalive
timeouts. The server was restarted after that stress run.

The original CPU translation run contained empty `TimeoutError` messages
for all eight clients at level 8. Its level summary omitted those failures.
The published CPU summary corrects the error count from the original client
fields and explains the correction. `benchmark.py` now preserves the
exception type when its message is empty; a regression test covers this.
The GPU translation run used the corrected harness and completed at all
tested levels; all clients received translations before Stop.

These JSON summaries retain measured aggregate distributions, model batch
histograms, allocator metrics, per-client outcomes and environment versions.
Per-update arrays and transcript text are omitted. Original full reports
and logs are kept locally in ignored `results/`; these files are summaries,
not a replacement for the raw timing samples.
