"""Single-process FastAPI server with one shared model and isolated live sessions."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
import json
import os
from pathlib import Path
import uuid

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

from asr import DEFAULT_MODEL, StreamingTranscriber
from scheduler import FairScheduler

ROOT = Path(__file__).resolve().parent
MAX_FRAME_SECONDS = float(os.getenv("STT_MAX_FRAME_SECONDS", "0.5"))
IDLE_TIMEOUT = float(os.getenv("STT_IDLE_TIMEOUT", "120"))
MAX_SESSIONS = int(os.getenv("STT_MAX_SESSIONS", "4"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load once, and run all model operations on a dedicated GPU worker thread."""
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
    app.state.worker = worker
    app.state.active = set()
    try:
        app.state.engine = await asyncio.get_running_loop().run_in_executor(
            worker,
            partial(
                StreamingTranscriber,
                checkpoint=os.getenv("STT_MODEL", DEFAULT_MODEL),
                device=os.getenv("STT_DEVICE", "auto"),
                lookahead=int(os.getenv("STT_LOOKAHEAD", "1")),
            ),
        )
        # Phase 3 starts in sequential mode. A batch of one is not GPU batching.
        app.state.scheduler = FairScheduler(
            lambda jobs: [app.state.engine.push_audio(*jobs[0])], worker,
            max_batch_size=1, max_wait_ms=0, max_pending=MAX_SESSIONS,
        )
        app.state.scheduler.start()
        yield
    finally:
        if hasattr(app.state, "scheduler"):
            await app.state.scheduler.close()
        worker.shutdown(wait=True, cancel_futures=True)


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    return {"ready": True, "active_sessions": len(app.state.active), "max_sessions": MAX_SESSIONS,
            "model": app.state.engine.checkpoint, "device": str(app.state.engine.device),
            "batching": False, "pending_jobs": len(app.state.scheduler.outstanding),
            "rejected_jobs": app.state.scheduler.rejected}


@app.websocket("/ws")
async def transcribe(websocket: WebSocket) -> None:
    """Receive bounded interleaved float32 PCM and send cumulative hypotheses."""
    await websocket.accept()
    if len(app.state.active) >= MAX_SESSIONS:
        await websocket.send_json({"type": "error", "message": "Server session limit reached. Try again after another recording stops."})
        await websocket.close(code=1013)
        return
    session_id = uuid.uuid4().hex
    app.state.active.add(session_id)
    stream = None
    loop = asyncio.get_running_loop()
    try:
        config = await asyncio.wait_for(websocket.receive_json(), timeout=10)
        if config.get("type") != "start":
            raise ValueError("First message must be a start configuration.")
        sample_rate = config.get("sample_rate")
        channels = config.get("channels", 1)
        if type(sample_rate) is not int or type(channels) is not int or channels not in (1, 2):
            raise ValueError("Provide integer sample_rate and channels (1 or 2).")
        stream = await loop.run_in_executor(app.state.worker, app.state.engine.new_stream, sample_rate)
        await websocket.send_json({"type": "ready", "session_id": session_id, "sample_rate": sample_rate})
        while True:
            message = await asyncio.wait_for(websocket.receive(), timeout=IDLE_TIMEOUT)
            if message["type"] == "websocket.disconnect":
                break
            final = False
            if message.get("bytes") is not None:
                pcm = message["bytes"]
                if len(pcm) % (4 * channels) or len(pcm) > sample_rate * channels * 4 * MAX_FRAME_SECONDS:
                    raise ValueError("Invalid PCM frame size or frame exceeds the configured limit.")
                audio = np.frombuffer(pcm, dtype="<f4").reshape(-1, channels).mean(axis=1)
            else:
                command = json.loads(message.get("text") or "{}")
                if command.get("type") != "stop":
                    raise ValueError("Expected float32 PCM or a stop message.")
                audio = np.empty(0, dtype=np.float32)
                final = True
            result = await app.state.scheduler.submit(session_id, (stream, audio, final))
            for update in result["updates"]:
                update["queue_wait_ms"] = result["queue_wait_ms"]
                update["processing_ms"] = result["processing_ms"]
                update["session_id"] = session_id
                await asyncio.wait_for(websocket.send_json(update), timeout=5)
            if final:
                await websocket.close(code=1000)
                break
    except WebSocketDisconnect:
        pass
    except (ValueError, TypeError, asyncio.TimeoutError, RuntimeError) as error:
        try:
            await asyncio.wait_for(websocket.send_json({"type": "error", "message": str(error)}), timeout=5)
            await websocket.close(code=1008)
        except (WebSocketDisconnect, RuntimeError, asyncio.TimeoutError):
            pass
    finally:
        app.state.scheduler.cancel(session_id)
        app.state.active.discard(session_id)
        # Dropping the only session reference releases waveform, caches and decoder state.
        stream = None


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("STT_HOST", "127.0.0.1"),
                port=int(os.getenv("STT_PORT", "8000")), ws_max_size=1_048_576, ws_max_queue=8)
