"""Single-process FastAPI server with one shared model and isolated live sessions."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
import json
import os
from pathlib import Path
import tempfile
import uuid

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException
from starlette.requests import Request
from starlette.responses import StreamingResponse
import numpy as np

from asr import DEFAULT_MODEL, StreamingTranscriber, check_environment
from scheduler import FairScheduler
from translation import LANGUAGES, Translator, TranslationSession, resolve_language
from media import (BODY_LIMIT_MESSAGE, MAX_MEDIA_BYTES, MAX_MEDIA_SECONDS, MediaBodyLimit,
                   download_media, extract_audio, ndjson, transcribe_audio)

ROOT = Path(__file__).resolve().parent
MAX_FRAME_SECONDS = float(os.getenv("STT_MAX_FRAME_SECONDS", "0.5"))
IDLE_TIMEOUT = float(os.getenv("STT_IDLE_TIMEOUT", "120"))
MAX_SESSIONS = int(os.getenv("STT_MAX_SESSIONS", "8"))
MAX_MEDIA_JOBS = int(os.getenv("STT_MAX_MEDIA_JOBS", "2"))
BATCHING = os.getenv("STT_BATCHING", "1") == "1"
MAX_BATCH_SIZE = int(os.getenv("STT_MAX_BATCH_SIZE", "4"))
MAX_WAIT_MS = float(os.getenv("STT_MAX_WAIT_MS", "30"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load once, and run all model operations on a dedicated GPU worker thread."""
    if MAX_SESSIONS < 1 or MAX_MEDIA_JOBS < 1 or MAX_FRAME_SECONDS <= 0 or IDLE_TIMEOUT <= 0:
        raise ValueError("Session, frame and timeout limits must be positive.")
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
    app.state.worker = worker
    app.state.active = set()
    app.state.rejected_sessions = 0
    app.state.translator = Translator()
    app.state.media_jobs = set()
    try:
        app.state.engine = await asyncio.get_running_loop().run_in_executor(
            worker,
            partial(
                StreamingTranscriber,
                checkpoint=os.getenv("STT_MODEL", DEFAULT_MODEL),
                device=os.getenv("STT_DEVICE", "auto"),
                lookahead=int(os.environ["STT_LOOKAHEAD"]) if "STT_LOOKAHEAD" in os.environ else None,
            ),
        )
        app.state.scheduler = FairScheduler(
            app.state.engine.push_batch if BATCHING else lambda jobs: [app.state.engine.push_audio(*jobs[0])], worker,
            max_batch_size=MAX_BATCH_SIZE if BATCHING else 1,
            max_wait_ms=MAX_WAIT_MS if BATCHING else 0, max_pending=MAX_SESSIONS,
        )
        app.state.scheduler.start()
        app.state.environment = check_environment()
        yield
    finally:
        if hasattr(app.state, "scheduler"):
            await app.state.scheduler.close()
        worker.shutdown(wait=True, cancel_futures=True)
        await asyncio.to_thread(app.state.translator.close)


app = FastAPI(lifespan=lifespan)
app.add_middleware(MediaBodyLimit)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    return {"ready": True, "active_sessions": len(app.state.active), "max_sessions": MAX_SESSIONS,
            "active_media_jobs": len(app.state.media_jobs), "max_media_jobs": MAX_MEDIA_JOBS,
            "translation_device": app.state.translator.device,
            "translation_loaded": app.state.translator.model is not None,
            "model": app.state.engine.checkpoint, "device": str(app.state.engine.device),
            "batching": BATCHING, "max_batch_size": app.state.scheduler.max_batch_size,
            "max_wait_ms": app.state.scheduler.max_wait_ms,
            "pending_jobs": len(app.state.scheduler.outstanding),
            "rejected_jobs": app.state.scheduler.rejected, "rejected_sessions": app.state.rejected_sessions,
            "metrics": app.state.engine.metrics(), "environment": app.state.environment}


@app.post("/metrics/reset")
async def reset_metrics() -> dict:
    if app.state.active or app.state.scheduler.outstanding:
        raise HTTPException(status_code=409, detail="Stop all sessions before resetting metrics.")
    await asyncio.get_running_loop().run_in_executor(app.state.worker, app.state.engine.metrics, True)
    app.state.scheduler.rejected = app.state.scheduler.dispatched = 0
    app.state.rejected_sessions = 0
    return {"reset": True}


@app.get("/languages")
def languages() -> dict:
    return {"sources": app.state.engine.languages,
            "targets": {key: value[0] for key, value in LANGUAGES.items()},
            "default_source": "auto" if "auto" in app.state.engine.languages else "en-US",
            "default_target": "en-US", "media_max_mb": MAX_MEDIA_BYTES // 1024**2,
            "media_max_minutes": MAX_MEDIA_SECONDS / 60}


@app.post("/media/transcribe")
async def transcribe_media(request: Request) -> StreamingResponse:
    """Accept one upload or public media URL, streaming progress and final text."""
    if len(app.state.media_jobs) >= MAX_MEDIA_JOBS or len(app.state.active) >= MAX_SESSIONS:
        app.state.rejected_sessions += 1
        raise HTTPException(status_code=503, detail="Server đã đủ phiên xử lý. Hãy thử lại sau.", headers={"Retry-After": "5"})
    session_id = "media-" + uuid.uuid4().hex
    app.state.media_jobs.add(session_id)
    app.state.active.add(session_id)
    directory = None
    form = None

    async def cleanup() -> None:
        app.state.scheduler.cancel(session_id)
        app.state.active.discard(session_id)
        app.state.media_jobs.discard(session_id)
        if directory is not None:
            await asyncio.to_thread(directory.cleanup)

    try:
        directory = tempfile.TemporaryDirectory(prefix="stt-media-")
        source = Path(directory.name) / "input.media"
        form = await request.form(max_files=1, max_fields=5)
        file = form.get("file")
        url = form.get("url", "")
        language = form.get("language", "auto")
        target = form.get("target_language", "en-US")
        enabled = form.get("translate", "false")
        if not all(isinstance(value, str) for value in (url, language, target, enabled)):
            raise HTTPException(status_code=400, detail="Tham số không hợp lệ.")
        url = url.strip()
        has_file = isinstance(file, UploadFile) and bool(file.filename)
        if has_file == bool(url):
            raise HTTPException(status_code=400, detail="Chọn một file hoặc nhập một URL, không dùng cả hai.")
        if language not in app.state.engine.languages or target not in LANGUAGES or enabled not in ("true", "false"):
            raise HTTPException(status_code=400, detail="Ngôn ngữ hoặc tùy chọn dịch không hợp lệ.")
        if has_file:
            total = 0
            with source.open("wb") as output:
                while block := await file.read(64 * 1024):
                    total += len(block)
                    if total > MAX_MEDIA_BYTES:
                        raise HTTPException(status_code=413, detail="File vượt giới hạn dung lượng.")
                    output.write(block)
            if total == 0:
                raise HTTPException(status_code=400, detail="File tải lên rỗng.")
    except BaseException as error:
        await cleanup()
        if isinstance(error, MultiPartException) or (
            isinstance(error, StarletteHTTPException) and error.detail == BODY_LIMIT_MESSAGE
        ):
            raise HTTPException(status_code=413, detail="File vượt giới hạn dung lượng.") from error
        if isinstance(error, OSError):
            raise HTTPException(status_code=503, detail="Không thể tạo/lưu file tạm; hãy kiểm tra dung lượng ổ đĩa.") from error
        raise
    finally:
        if form is not None:
            await form.close()

    async def generate():
        producer = None
        translation = None
        try:
            if url:
                yield ndjson({"type": "status", "stage": "download"})
                await download_media(url, source)
            yield ndjson({"type": "status", "stage": "extract"})
            audio_path = Path(directory.name) / "audio.wav"
            await extract_audio(source, audio_path)
            queue = asyncio.Queue(maxsize=8)
            latest = {"text": None, "error": None}

            async def send_translation(update):
                if update["type"] == "translation":
                    latest["text"] = update["text"]
                    latest["error"] = None
                elif update["type"] == "translation_error":
                    latest["error"] = update["message"]
                await queue.put(update)

            translation = TranslationSession(app.state.translator, language, send_translation)
            translation.configure(enabled == "true", target)

            async def produce():
                try:
                    transcript = None
                    async for update in transcribe_audio(audio_path, language, session_id, app.state.engine,
                                                         app.state.scheduler, app.state.worker):
                        if update["type"] == "transcript":
                            transcript = update
                        await queue.put(update)
                        translation.set_source(update.get("language"))
                        translation.update(update.get("text", ""))
                    result = {**transcript, "type": "result", "translation": None, "target_language": target}
                    try:
                        await translation.flush(timeout=60)
                    except (ValueError, asyncio.TimeoutError) as error:
                        latest["error"] = str(error) or "Dịch quá thời gian chờ. Bản gốc vẫn đầy đủ."
                    if latest["error"]:
                        result["translation_error"] = latest["error"]
                    elif enabled == "true":
                        result["translation"] = latest["text"]
                    await queue.put(result)
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    await queue.put({"type": "error", "message": str(error) or "Không xử lý được media."})
                await queue.put(None)

            producer = asyncio.create_task(produce())
            while True:
                update = await queue.get()
                if update is None:
                    break
                yield ndjson(update)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            yield ndjson({"type": "error", "message": str(error) or "Không xử lý được video/audio."})
        finally:
            if producer is not None:
                producer.cancel()
                await asyncio.gather(producer, return_exceptions=True)
            if translation is not None:
                await translation.close()
            await cleanup()

    return StreamingResponse(generate(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"},
                             background=BackgroundTask(cleanup))


@app.websocket("/ws")
async def transcribe(websocket: WebSocket) -> None:
    """Receive bounded interleaved float32 PCM and send cumulative hypotheses."""
    await websocket.accept()
    if len(app.state.active) >= MAX_SESSIONS:
        app.state.rejected_sessions += 1
        await websocket.send_json({"type": "error", "message": "Server session limit reached. Try again after another recording stops."})
        await websocket.close(code=1013)
        return
    session_id = uuid.uuid4().hex
    app.state.active.add(session_id)
    stream = None
    translation = None
    send_lock = asyncio.Lock()

    async def send_update(update: dict) -> None:
        update["session_id"] = session_id
        async with send_lock:
            await asyncio.wait_for(websocket.send_json(update), timeout=5)
    loop = asyncio.get_running_loop()
    try:
        config = await asyncio.wait_for(websocket.receive_json(), timeout=10)
        if not isinstance(config, dict) or config.get("type") != "start":
            raise ValueError("First message must be a start configuration.")
        sample_rate = config.get("sample_rate")
        channels = config.get("channels", 1)
        language = config.get("language", "en-US")
        if type(sample_rate) is not int or type(channels) is not int or channels not in (1, 2):
            raise ValueError("Provide integer sample_rate and channels (1 or 2).")
        stream = await loop.run_in_executor(app.state.worker, app.state.engine.new_stream, sample_rate, language)
        translation = TranslationSession(app.state.translator, language, send_update)
        translation.configure(config.get("translate", False), config.get("target_language", "en-US"))
        await send_update({"type": "ready", "sample_rate": sample_rate, "language": language})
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
                if not np.isfinite(audio).all() or (audio.size and np.max(np.abs(audio)) > 1.05):
                    raise ValueError("PCM must contain finite samples in the range [-1, 1].")
            else:
                command = json.loads(message.get("text") or "{}")
                if isinstance(command, dict) and command.get("type") == "translation":
                    translation.configure(command.get("enabled"), command.get("target_language", "en-US"))
                    await send_update({"type": "translation_status", "enabled": translation.enabled,
                                       "target_language": translation.target})
                    continue
                if not isinstance(command, dict) or command.get("type") != "stop":
                    raise ValueError("Expected float32 PCM or a stop message.")
                audio = np.empty(0, dtype=np.float32)
                final = True
            result = await app.state.scheduler.submit(session_id, (stream, audio, final))
            for update in result["updates"]:
                if update["type"] == "final":
                    detected, method = await resolve_language(language, update.get("detected_language"), update["text"])
                    update["detected_language"] = detected
                    update["language_detection"] = method
                update["queue_wait_ms"] = result["queue_wait_ms"]
                update["processing_ms"] = result["processing_ms"]
                await send_update(update)
                translation.set_source(update.get("detected_language"))
                translation.update(update["text"])
            if final:
                try:
                    await translation.flush()
                except (asyncio.TimeoutError, ValueError) as error:
                    await send_update({"type": "translation_error", "message": str(error) or "Translation timeout; original transcript is complete."})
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
        if translation is not None:
            await translation.close()
        app.state.scheduler.cancel(session_id)
        app.state.active.discard(session_id)
        # Dropping the only session reference releases waveform, caches and decoder state.
        stream = None


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("STT_HOST", "127.0.0.1"),
                port=int(os.getenv("STT_PORT", "8000")), ws_max_size=1_048_576, ws_max_queue=8)
