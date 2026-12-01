"""Real-time paced WebSocket load test; all reported values come from measurements."""

import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import statistics
import time
from typing import Any
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np
from websockets.asyncio.client import connect

from asr import SAMPLE_RATE, load_audio


def http_json(server: str, path: str, method: str = "GET") -> dict:
    with urlopen(Request(server + path, method=method), timeout=10) as response:
        return json.load(response)


def distribution(values: list[float]) -> dict:
    """Use the measured sample distribution, keeping empty data explicit."""
    return {"mean": statistics.mean(values) if values else None,
            "p95": float(np.percentile(values, 95)) if values else None}


async def open_session(server: str, language="en-US", translate=False, target_language="vi-VN"):
    websocket_url = server.replace("http://", "ws://", 1).replace("https://", "wss://", 1) + "/ws"
    socket = await connect(websocket_url, max_size=1_048_576)
    try:
        await socket.send(json.dumps({"type": "start", "sample_rate": SAMPLE_RATE, "channels": 1,
                                      "language": language, "translate": translate, "target_language": target_language}))
        ready = json.loads(await asyncio.wait_for(socket.recv(), timeout=15))
        if ready["type"] != "ready":
            raise RuntimeError(ready.get("message", str(ready)))
        return socket, ready["session_id"]
    except Exception:
        await socket.close()
        raise


async def stream_audio(socket: Any, session_id: str, audio: np.ndarray, frame_samples: int,
                       started: float, drain_timeout: float) -> dict:
    """Send after each frame's capture time, while concurrently receiving updates."""
    result: dict[str, Any] = {"session_id": session_id, "updates": [], "error": None,
                              "final_text": "", "processed_audio_s": 0.0, "max_send_lateness_ms": 0.0,
                              "translation_updates": 0, "first_translation_s": None, "last_translation_s": None,
                              "translation_error": None}

    async def receive() -> None:
        async for raw in socket:
            update = json.loads(raw)
            if update["type"] == "error":
                raise RuntimeError(update["message"])
            if update.get("session_id") != session_id:
                raise RuntimeError("Transcript/session mapping mismatch.")
            received = time.perf_counter()
            if update["type"] == "translation" and update.get("text"):
                result["translation_updates"] += 1
                result["last_translation_s"] = received - started
                if result["first_translation_s"] is None:
                    result["first_translation_s"] = received - started
            elif update["type"] == "translation_error":
                result["translation_error"] = update["message"]
            watermark = update.get("audio_processed_s", 0)
            result["processed_audio_s"] = max(result["processed_audio_s"], watermark)
            if update["type"] == "partial":
                result["updates"].append({
                    "inference_ms": update["inference_ms"], "gpu_ms": update["gpu_ms"],
                    "queue_wait_ms": update["queue_wait_ms"],
                    "processing_ms": update["processing_ms"],
                    "chunk_latency_ms": update["queue_wait_ms"] + update["processing_ms"],
                    "transcript_latency_ms": (received - started - watermark) * 1000,
                    "batch_size": update["batch_size"],
                })
            if update["type"] == "final":
                result["final_text"] = update["text"]
                result["processed_audio_s"] = watermark
                result["elapsed_s"] = received - started

    receiver = asyncio.create_task(receive())
    try:
        for offset in range(0, len(audio), frame_samples):
            frame = audio[offset : offset + frame_samples]
            deadline = started + (offset + len(frame)) / SAMPLE_RATE
            await asyncio.sleep(max(0, deadline - time.perf_counter()))
            await socket.send(frame.astype("<f4", copy=False).tobytes())
            result["max_send_lateness_ms"] = max(result["max_send_lateness_ms"], (time.perf_counter() - deadline) * 1000)
            if receiver.done():
                await receiver
                raise RuntimeError("Server closed the session before all audio was sent.")
        await socket.send(json.dumps({"type": "stop"}))
        await asyncio.wait_for(receiver, timeout=drain_timeout)
        if "elapsed_s" not in result:
            raise RuntimeError("No final transcript received.")
    except Exception as error:
        result["error"] = str(error) or type(error).__name__
        result["elapsed_s"] = time.perf_counter() - started
    finally:
        receiver.cancel()
        await asyncio.gather(receiver, return_exceptions=True)
        await socket.close()
    return result


async def run_level(server: str, audio: np.ndarray, users: int, frame_samples: int,
                    drain_timeout: float, language="en-US", translate=False, target_language="vi-VN") -> dict:
    await asyncio.to_thread(http_json, server, "/metrics/reset", "POST")
    opened = await asyncio.gather(*(open_session(server, language, translate, target_language) for _ in range(users)), return_exceptions=True)
    failures = [str(item) for item in opened if isinstance(item, BaseException)]
    sessions = [item for item in opened if not isinstance(item, BaseException)]
    health = await asyncio.to_thread(http_json, server, "/health")
    started = time.perf_counter()
    clients = await asyncio.gather(*(stream_audio(socket, session_id, audio, frame_samples, started, drain_timeout)
                                     for socket, session_id in sessions))
    elapsed = time.perf_counter() - started
    # A WebSocket close handshake can precede the endpoint's finally block.
    # Poll boundedly instead of mistaking that short cleanup race for a leak.
    for _ in range(50):
        after = await asyncio.to_thread(http_json, server, "/health")
        if not after["active_sessions"] and not after["pending_jobs"]:
            break
        await asyncio.sleep(.1)
    updates = [update for client in clients for update in client["updates"]]
    processed = sum(client["processed_audio_s"] for client in clients)
    rates = [client["processed_audio_s"] / client["elapsed_s"] for client in clients]
    fairness = sum(rates) ** 2 / (users * sum(rate * rate for rate in rates)) if any(rates) else 0.0
    errors = failures + [client["error"] for client in clients if client["error"]]
    if translate:
        errors += [client["translation_error"] or "No translation received" for client in clients
                   if client["translation_error"] or not client["translation_updates"]]
    metrics = after["metrics"]
    return {
        "users": users, "active_users_at_start": health["active_sessions"],
        "audio_per_user_s": len(audio) / SAMPLE_RATE, "wall_s": elapsed,
        "processed_audio_s": processed, "throughput_audio_s_per_wall_s": processed / elapsed,
        "wall_rtf": elapsed / processed if processed else None,
        "gpu_compute_rtf": metrics["gpu_time_ms"] / 1000 / processed if processed else None,
        "inference_ms": distribution([update["inference_ms"] for update in updates]),
        "gpu_ms": distribution([update["gpu_ms"] for update in updates if update["gpu_ms"] is not None]),
        "chunk_latency_ms": distribution([update["chunk_latency_ms"] for update in updates]),
        "queue_wait_ms": distribution([update["queue_wait_ms"] for update in updates]),
        "transcript_latency_ms": distribution([update["transcript_latency_ms"] for update in updates]),
        "jain_fairness": fairness, "overloaded_sessions": len(errors), "errors": errors,
        "first_translation_s": distribution([c["first_translation_s"] for c in clients if c["first_translation_s"] is not None]),
        "translation_tail_s": distribution([max(0, c["last_translation_s"] - len(audio) / SAMPLE_RATE)
                                             for c in clients if c["last_translation_s"] is not None]),
        "clients_translated_before_stop": sum(c["first_translation_s"] is not None and c["first_translation_s"] < len(audio) / SAMPLE_RATE for c in clients),
        "dropped_audio_chunks": 0 if not errors else None,
        "unprocessed_audio_s": max(0, users * len(audio) / SAMPLE_RATE - processed),
        "max_send_lateness_ms": max((client["max_send_lateness_ms"] for client in clients), default=0),
        "server_after": after, "clients": clients,
    }


def markdown_table(levels: list[dict]) -> str:
    rows = ["| Users | Chunk mean/P95 ms | Queue mean/P95 ms | Transcript mean/P95 ms | Audio s/wall s | GPU RTF | Peak allocated MiB | Fairness | Errors |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for level in levels:
        def pair(key):
            value = level[key]
            return f"{value['mean']:.1f}/{value['p95']:.1f}" if value["mean"] is not None else "N/A"
        rtf = level["gpu_compute_rtf"]
        memory = level["server_after"]["metrics"].get("peak_allocated_mib")
        rows.append(f"| {level['users']} | {pair('chunk_latency_ms')} | {pair('queue_wait_ms')} | {pair('transcript_latency_ms')} | "
                    f"{level['throughput_audio_s_per_wall_s']:.2f} | {rtf:.4f} | {memory:.1f} | {level['jain_fairness']:.4f} | {len(level['errors'])} |"
                    if rtf is not None and memory is not None else f"| {level['users']} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | {len(level['errors'])} |")
    return "\n".join(rows) + "\n"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--users", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--language", default="en-US")
    parser.add_argument("--translate", action="store_true")
    parser.add_argument("--target-language", default="vi-VN")
    parser.add_argument("--frame-ms", type=int, default=80)
    parser.add_argument("--stop-p95-ms", type=float, default=1000)
    parser.add_argument("--drain-timeout", type=float, default=30)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.json"))
    args = parser.parse_args()
    if args.users != sorted(set(args.users)) or min(args.users) < 1 or args.repeat < 1 or not 20 <= args.frame_ms <= 500:
        parser.error("Use ascending unique positive user counts, repeat >=1, and frame-ms between 20 and 500.")
    server = args.server.rstrip("/")
    health = await asyncio.to_thread(http_json, server, "/health")
    if health["active_sessions"]:
        raise RuntimeError("Stop existing recordings before benchmarking.")
    audio, _ = load_audio(args.audio)
    audio = np.tile(audio, args.repeat)
    report = {"measured_at": datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(),
              "audio": str(args.audio), "repeat": args.repeat, "frame_ms": args.frame_ms,
              "language": args.language, "translate": args.translate, "target_language": args.target_language,
              "server_config": health, "levels": [], "stopped_reason": None}
    # A short real-time silence pass warms model kernels; counters reset per level.
    socket, session_id = await open_session(server)
    warmup = await stream_audio(socket, session_id, np.zeros(SAMPLE_RATE, dtype=np.float32),
                                args.frame_ms * SAMPLE_RATE // 1000, time.perf_counter(), args.drain_timeout)
    if warmup["error"]:
        raise RuntimeError(f"Warmup failed: {warmup['error']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for users in args.users:
        if users > health["max_sessions"]:
            report["stopped_reason"] = f"Next level {users} exceeds configured STT_MAX_SESSIONS={health['max_sessions']}."
            break
        print(f"Measuring {users} real-time stream(s)…", flush=True)
        level = await run_level(server, audio, users, args.frame_ms * SAMPLE_RATE // 1000, args.drain_timeout,
                                args.language, args.translate, args.target_language)
        report["levels"].append(level)
        metrics = level["server_after"]["metrics"]
        p95 = level["transcript_latency_ms"]["p95"]
        if level["errors"] or level["server_after"]["active_sessions"]:
            report["stopped_reason"] = "Session errors or incomplete cleanup; inspect raw JSON before increasing load."
        elif p95 is not None and p95 > args.stop_p95_ms:
            report["stopped_reason"] = f"Transcript P95 {p95:.1f} ms exceeded {args.stop_p95_ms:.1f} ms."
        elif metrics.get("peak_reserved_mib", 0) > 0.9 * metrics.get("total_gpu_mib", float("inf")):
            report["stopped_reason"] = "PyTorch peak reserved memory exceeded 90% of GPU capacity."
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        args.output.with_suffix(".md").write_text(markdown_table(report["levels"]), encoding="utf-8")
        print(markdown_table([level]), flush=True)
        if report["stopped_reason"]:
            break
    # Also save a stop caused by the configured admission limit.
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if report["stopped_reason"]:
        print("Stopped: " + report["stopped_reason"], flush=True)


if __name__ == "__main__":
    asyncio.run(main())
