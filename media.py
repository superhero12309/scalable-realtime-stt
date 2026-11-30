"""Bounded media downloads, local FFmpeg decoding, and shared-worker transcription."""

import asyncio
import ipaddress
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
from urllib.parse import urljoin, urlsplit

import httpx
import soundfile as sf
from starlette.formparsers import MultiPartException
from starlette.responses import JSONResponse
from translation import resolve_language

MAX_MEDIA_BYTES = int(os.getenv("STT_MAX_MEDIA_MB", "500")) * 1024**2
MAX_MEDIA_SECONDS = float(os.getenv("STT_MAX_MEDIA_SECONDS", "3600"))
DOWNLOAD_TIMEOUT = float(os.getenv("STT_DOWNLOAD_TIMEOUT", "180"))
DECODE_TIMEOUT = float(os.getenv("STT_DECODE_TIMEOUT", "300"))
BODY_LIMIT_MESSAGE = "Media request exceeds byte limit."


class MediaBodyLimit:
    """Limit multipart bytes before Starlette spools uploaded files to disk."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") != "/media/transcribe":
            await self.app(scope, receive, send)
            return
        limit = MAX_MEDIA_BYTES + 64 * 1024
        headers = dict(scope.get("headers", []))
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
            return
        if declared > limit:
            await JSONResponse({"detail": "File vượt giới hạn dung lượng."}, status_code=413)(scope, receive, send)
            return
        total = 0

        async def bounded_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > limit:
                # Starlette closes partial upload files on MultiPartException.
                raise MultiPartException(BODY_LIMIT_MESSAGE)
            return message

        await self.app(scope, bounded_receive, send)


async def validate_public_url(url: str) -> None:
    """Allow public HTTP(S) media; reject private hosts on every redirect."""
    try:
        parsed = urlsplit(url)
        if len(url) > 8192 or parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Dùng URL HTTP(S) trỏ trực tiếp tới file video/audio.")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("URL không được chứa tài khoản hoặc mật khẩu.")
        records = await asyncio.get_running_loop().getaddrinfo(
            parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM
        )
    except socket.gaierror as error:
        raise ValueError("Không tìm thấy máy chủ của URL.") from error
    if not records or any(not ipaddress.ip_address(record[4][0]).is_global for record in records):
        raise ValueError("URL phải trỏ tới máy chủ công khai; không hỗ trợ localhost hoặc địa chỉ mạng nội bộ.")


async def download_media(url: str, destination: Path) -> None:
    """Stream a direct media file with byte, time, and redirect limits."""
    async with asyncio.timeout(DOWNLOAD_TIMEOUT):
        async with httpx.AsyncClient(follow_redirects=False, timeout=30, trust_env=False) as client:
            for _ in range(6):
                await validate_public_url(url)
                async with client.stream("GET", url, headers={"Accept-Encoding": "identity"}) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("location")
                        if not location:
                            raise ValueError("URL chuyển hướng không hợp lệ.")
                        url = urljoin(url, location)
                        continue
                    if response.status_code != 200:
                        raise ValueError(f"Không tải được file từ URL (HTTP {response.status_code}).")
                    content_type = response.headers.get("content-type", "").lower()
                    if "text/html" in content_type or "application/xhtml" in content_type or "application/json" in content_type:
                        raise ValueError("Đây là link trang/API, không phải file media trực tiếp. Hãy upload file hoặc dùng URL MP4/audio.")
                    if int(response.headers.get("content-length", "0")) > MAX_MEDIA_BYTES:
                        raise ValueError("File tại URL vượt giới hạn dung lượng.")
                    total = 0
                    with destination.open("wb") as output:
                        async for block in response.aiter_bytes(64 * 1024):
                            total += len(block)
                            if total > MAX_MEDIA_BYTES:
                                raise ValueError("File tại URL vượt giới hạn dung lượng.")
                            output.write(block)
                    if total == 0:
                        raise ValueError("File tải về rỗng.")
                    return
            raise ValueError("URL chuyển hướng quá nhiều lần.")


async def extract_audio(source: Path, destination: Path) -> float:
    """Decode only the first audio track to mono 16 kHz; forbid network demuxing."""
    try:
        process = await asyncio.create_subprocess_exec(
            os.getenv("STT_FFMPEG", "ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror", "-y",
            "-protocol_whitelist", "file,pipe", "-format_whitelist",
            "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mp3,wav,flac,ogg,aac,asf,mpeg,mpegts",
            "-i", str(source), "-map", "0:a:0", "-vn", "-t", str(MAX_MEDIA_SECONDS + 1),
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(destination),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as error:
        raise ValueError("Chưa cài FFmpeg. Cài ffmpeg trong Ubuntu rồi khởi động lại server.") from error
    try:
        _, stderr = await asyncio.wait_for(process.communicate(), timeout=DECODE_TIMEOUT)
    except BaseException:
        if process.returncode is None:
            process.kill()
        await process.wait()
        raise
    if process.returncode != 0:
        logging.warning("FFmpeg failed: %s", stderr.decode(errors="replace")[-1000:])
        raise ValueError("Không đọc được audio: file có thể không có âm thanh, bị hỏng hoặc thuộc định dạng không hỗ trợ.")
    info = sf.info(destination)
    if info.frames == 0:
        raise ValueError("File không có dữ liệu âm thanh.")
    if info.duration > MAX_MEDIA_SECONDS:
        raise ValueError(f"Video/audio vượt giới hạn {MAX_MEDIA_SECONDS / 60:g} phút.")
    return info.duration


async def transcribe_audio(path: Path, language: str, session_id: str, engine, scheduler, worker):
    """Feed bounded blocks through the existing fair GPU worker, without reloading weights."""
    state = await asyncio.get_running_loop().run_in_executor(worker, engine.new_stream, 16000, language)
    try:
        with sf.SoundFile(path) as audio:
            block_samples = engine.streaming_cfg.shift_size[1] * engine.hop
            duration = audio.frames / audio.samplerate
            last_progress = -1.0
            while True:
                block = audio.read(block_samples, dtype="float32")
                final = len(block) == 0
                await scheduler.submit(session_id, (state, block, final))
                processed = min(state.total_samples / 16000, duration)
                if final:
                    detected, method = await resolve_language(language, state.detected_language, state.transcript)
                    yield {"type": "transcript", "text": state.transcript, "language": detected, "language_detection": method,
                           "duration_seconds": duration}
                    break
                if processed - last_progress >= 1:
                    last_progress = processed
                    yield {"type": "progress", "processed_seconds": processed, "duration_seconds": duration,
                           "text": state.transcript, "preview": state.transcript[-600:], "language": state.detected_language}
    finally:
        scheduler.cancel(session_id)
        state = None


def ndjson(message: dict) -> str:
    return json.dumps(message, ensure_ascii=False) + "\n"
