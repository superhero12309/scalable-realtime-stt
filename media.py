"""Bounded media downloads, local FFmpeg decoding, and shared-worker transcription."""

import asyncio
from difflib import SequenceMatcher
import ipaddress
import json
import logging
import os
import re
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx
import soundfile as sf
from starlette.formparsers import MultiPartException
from starlette.responses import JSONResponse
from translation import resolve_language

MAX_MEDIA_BYTES = int(os.getenv("STT_MAX_MEDIA_MB", "500")) * 1024**2
MAX_MEDIA_SECONDS = float(os.getenv("STT_MAX_MEDIA_SECONDS", "3600"))
DOWNLOAD_TIMEOUT = float(os.getenv("STT_DOWNLOAD_TIMEOUT", "180"))
DECODE_TIMEOUT = float(os.getenv("STT_DECODE_TIMEOUT", "300"))
MEDIA_WINDOW_SECONDS = 12
MEDIA_OVERLAP_SECONDS = 2
MEDIA_TEXT_UNITS = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]|\w+")
YOUTUBE_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/153.0.0.0 Safari/537.36"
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


def youtube_url(url: str) -> str | None:
    """Canonical single-video URL; timestamps do not trim the transcript."""
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if host not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtube-nocookie.com"}:
        return None
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password or parsed.port not in {None, 80, 443}:
        raise ValueError("Link YouTube không hợp lệ.")
    parts = parsed.path.strip("/").split("/")
    video = parts[0] if host == "youtu.be" else (
        parse_qs(parsed.query).get("v", [""])[0] if parsed.path == "/watch" else
        parts[1] if len(parts) == 2 and parts[0] in {"shorts", "embed", "live"} else "")
    if len(video) != 11 or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in video):
        raise ValueError("Hãy nhập link một video YouTube, không dùng playlist hoặc kênh.")
    return "https://www.youtube.com/watch?v=" + video


async def resolve_youtube(url: str) -> tuple[str, dict]:
    """Resolve one public audio stream in a cancellable, isolated extractor process."""
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-plugin-dirs", "--no-playlist",
        "--no-progress", "--skip-download", "--dump-single-json", "--socket-timeout", "20", "--retries", "1",
        "--user-agent", YOUTUBE_USER_AGENT,
        "--js-runtimes", os.getenv("STT_YTDLP_JS_RUNTIME", "deno:" + str(Path.home() / ".deno/bin/deno")),
        "-f", "bestaudio[protocol=https]/best[protocol=https]", "--", url,
        stdin=subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), DOWNLOAD_TIMEOUT)
    except BaseException:
        if process.returncode is None:
            process.kill()
        await process.wait()
        raise
    if process.returncode:
        logging.warning("YouTube extractor: %s", stderr.decode(errors="replace")[-2000:])
        raise ValueError("Không lấy được audio YouTube. Video có thể bị giới hạn, yêu cầu đăng nhập, hoặc YouTube chặn truy cập từ máy chủ. Hãy thử video công khai khác hoặc upload file.")
    info = json.loads(stdout)
    if info.get("is_live") or info.get("live_status") == "is_live":
        raise ValueError("Chưa hỗ trợ livestream đang phát; hãy dùng video đã hoàn tất.")
    if not info.get("duration") or info["duration"] > MAX_MEDIA_SECONDS:
        raise ValueError(f"Video vượt giới hạn {MAX_MEDIA_SECONDS / 60:g} phút hoặc chưa rõ thời lượng.")
    if (info.get("filesize") or 0) > MAX_MEDIA_BYTES:
        raise ValueError("Audio YouTube vượt giới hạn dung lượng.")
    stream = info.get("url", "")
    await validate_public_url(stream)
    # YouTube CDN checks the extractor's user agent. Never forward cookies.
    headers = {key: value for key, value in info.get("http_headers", {}).items()
               if key.lower() in {"user-agent", "accept", "accept-language", "referer", "sec-fetch-mode"}}
    # Match yt-dlp's required availability delay; freshly issued CDN URLs can
    # return 403 until this timestamp, even when their signatures are valid.
    available_at = max(item.get("available_at") or 0 for item in [info, *info.get("requested_downloads", [])])
    delay = max(0, available_at - time.time())
    if delay > DOWNLOAD_TIMEOUT:
        raise ValueError("YouTube yêu cầu chờ quá lâu trước khi tải; hãy thử lại sau.")
    if delay:
        await asyncio.sleep(delay + 1)
    return stream, headers


async def download_media(url: str, destination: Path) -> None:
    """Support YouTube pages and direct media through the same bounded downloader."""
    async with asyncio.timeout(DOWNLOAD_TIMEOUT):
        canonical = youtube_url(url)
        headers = None
        if canonical:
            url, headers = await resolve_youtube(canonical)
        await download_direct_media(url, destination, headers=headers, chunked=bool(canonical))


async def download_direct_media(url: str, destination: Path, headers: dict | None = None, chunked: bool = False) -> None:
    """Stream a direct media file with byte, time, and redirect limits."""
    async with asyncio.timeout(DOWNLOAD_TIMEOUT):
        async with httpx.AsyncClient(follow_redirects=False, timeout=30, trust_env=False) as client:
            total, redirects = 0, 0
            while True:
                await validate_public_url(url)
                request_headers = {**(headers or {}), "Accept-Encoding": "identity"}
                if chunked:
                    # Small range requests avoid YouTube's whole-file throttling.
                    request_headers["Range"] = f"bytes={total}-{total + 1024 * 1024 - 1}"
                async with client.stream("GET", url, headers=request_headers) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        redirects += 1
                        if redirects > 5:
                            raise ValueError("URL chuyển hướng quá nhiều lần.")
                        location = response.headers.get("location")
                        if not location:
                            raise ValueError("URL chuyển hướng không hợp lệ.")
                        url = urljoin(url, location)
                        continue
                    if response.status_code != 200 and not (chunked and response.status_code == 206):
                        raise ValueError(f"Không tải được file từ URL (HTTP {response.status_code}).")
                    if total and response.status_code == 200:
                        raise ValueError("Máy chủ không tiếp tục tải theo byte range.")
                    expected_end = resource_size = None
                    if response.status_code == 206:
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("content-range", ""))
                        if not match:
                            raise ValueError("Máy chủ trả Content-Range không hợp lệ.")
                        start, expected_end, resource_size = map(int, match.groups())
                        if start != total or expected_end < start or expected_end >= resource_size or resource_size > MAX_MEDIA_BYTES:
                            raise ValueError("Khoảng byte hoặc dung lượng media không hợp lệ.")
                    content_type = response.headers.get("content-type", "").lower()
                    if "text/html" in content_type or "application/xhtml" in content_type or "application/json" in content_type:
                        raise ValueError("Đây là link trang/API, không phải file media trực tiếp. Hãy upload file hoặc dùng URL MP4/audio.")
                    if int(response.headers.get("content-length", "0")) > MAX_MEDIA_BYTES:
                        raise ValueError("File tại URL vượt giới hạn dung lượng.")
                    with destination.open("ab" if total else "wb") as output:
                        async for block in response.aiter_bytes(64 * 1024):
                            total += len(block)
                            if total > MAX_MEDIA_BYTES:
                                raise ValueError("File tại URL vượt giới hạn dung lượng.")
                            output.write(block)
                    if expected_end is not None:
                        if total != expected_end + 1:
                            raise ValueError("Audio tải về chưa đầy đủ.")
                        if total < resource_size:
                            continue
                    if total == 0:
                        raise ValueError("File tải về rỗng.")
                    return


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


def merge_media_text(previous: str, current: str, tail_start: int = 0) -> str:
    """Replace the overlapping tail using shared words; preserve unmatched text."""
    if not previous or not current:
        return previous or current
    # CJK characters are separate alignment units; other scripts use words.
    left = list(MEDIA_TEXT_UNITS.finditer(previous, tail_start))[-24:]
    right = list(MEDIA_TEXT_UNITS.finditer(current))[:24]
    matcher = SequenceMatcher(None, [word.group().casefold() for word in left],
                              [word.group().casefold() for word in right], autojunk=False)
    matches = [block for block in matcher.get_matching_blocks() if block.size >= 3 and block.b <= 8]
    if matches:
        anchor = max(matches, key=lambda block: (block.size, block.a))
        return (previous[:left[anchor.a].start()] + current[right[anchor.b].start():]).strip()
    return previous.rstrip() + " " + current.lstrip()


async def transcribe_audio(path: Path, language: str, session_id: str, engine, scheduler, worker):
    """Decode bounded overlapping file utterances through the shared GPU worker.

    Some continuous speech makes the RNNT predictor fall into blank-only output,
    even with full-file inference. Independent file windows bound that context;
    each window still uses native streaming caches. Live sessions are unchanged.
    """
    state = None
    try:
        with sf.SoundFile(path) as audio:
            block_samples = engine.streaming_cfg.shift_size[1] * engine.hop
            duration = audio.frames / audio.samplerate
            last_progress = -1.0
            committed, detected = "", None
            start, processed, tail_start = 0, 0.0, 0
            while start < audio.frames:
                end = min(start + MEDIA_WINDOW_SECONDS * 16000, audio.frames)
                audio.seek(start)
                next_tail_start = tail_start
                state = await asyncio.get_running_loop().run_in_executor(worker, engine.new_stream, 16000, language)
                while True:
                    remaining = end - audio.tell()
                    block = audio.read(min(block_samples, remaining), dtype="float32")
                    final = remaining == 0
                    await scheduler.submit(session_id, (state, block, final))
                    detected = detected or state.detected_language
                    processed = max(processed, min((start + state.total_samples) / 16000, duration))
                    text = merge_media_text(committed, state.transcript, tail_start)
                    if audio.tell() <= end - MEDIA_OVERLAP_SECONDS * 16000:
                        # Anchor only in the previous window's actual audio
                        # overlap (plus three words for decoder delay). Matching
                        # older words can wrongly erase a repeated sentence.
                        units = list(MEDIA_TEXT_UNITS.finditer(text))
                        next_tail_start = units[max(0, len(units) - 3)].start() if units else len(text)
                    if final:
                        committed = text
                        break
                    # Wait until the new window has consumed its overlap before
                    # publishing it; otherwise a short partial rewinds old text.
                    overlap_ready = start == 0 or state.total_samples >= MEDIA_OVERLAP_SECONDS * 16000
                    if overlap_ready and processed - last_progress >= 1:
                        last_progress = processed
                        yield {"type": "progress", "processed_seconds": processed, "duration_seconds": duration,
                               "text": text, "preview": text[-600:], "language": detected}
                if end == audio.frames:
                    break
                start = end - MEDIA_OVERLAP_SECONDS * 16000
                tail_start = next_tail_start
            detected, method = await resolve_language(language, detected, committed)
            yield {"type": "transcript", "text": committed, "language": detected, "language_detection": method,
                   "duration_seconds": duration}
    finally:
        scheduler.cancel(session_id)
        state = None


def ndjson(message: dict) -> str:
    return json.dumps(message, ensure_ascii=False) + "\n"
