"""Media limits and preprocessing tests; no ASR weights or external network."""

import asyncio
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace

import httpx
import numpy as np
import soundfile as sf
from starlette.formparsers import MultiPartException

from media import MediaBodyLimit, download_media, download_direct_media, extract_audio, validate_public_url, youtube_url, resolve_youtube, merge_media_text, transcribe_audio


class MediaTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.source = Path(self.directory.name) / "input.wav"
        self.output = Path(self.directory.name) / "output.wav"

    async def test_rejects_local_private_and_non_http_urls(self):
        for url in ("file:///etc/passwd", "ftp://example.com/a", "http://127.0.0.1/a", "http://[::1]/a",
                    "http://192.168.1.1/a", "https://user:password@example.com/a"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                await validate_public_url(url)

    async def test_download_checks_redirect_before_following(self):
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(302, headers={"location": "http://127.0.0.1/private"})))
        validator = AsyncMock(side_effect=[None, ValueError("private host")])
        with patch("media.httpx.AsyncClient", return_value=client), patch("media.validate_public_url", validator):
            with self.assertRaisesRegex(ValueError, "private host"):
                await download_media("https://example.com/a", self.output)
        self.assertEqual(validator.await_count, 2)
        self.assertFalse(self.output.exists())

    async def test_download_rejects_html_and_oversized_body(self):
        for content_type, body in (("text/html", b"<html>page</html>"), ("video/mp4", b"12345")):
            client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, headers={"content-type": content_type}, content=body)))
            with patch("media.httpx.AsyncClient", return_value=client), patch("media.validate_public_url", AsyncMock()), patch("media.MAX_MEDIA_BYTES", 4):
                with self.assertRaises(ValueError):
                    await download_media("https://example.com/a", self.output)

    async def test_download_preserves_bytes(self):
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, headers={"content-type": "video/mp4"}, content=b"media bytes")))
        with patch("media.httpx.AsyncClient", return_value=client), patch("media.validate_public_url", AsyncMock()):
            await download_media("https://example.com/a", self.output)
        self.assertEqual(self.output.read_bytes(), b"media bytes")

    def test_merge_overlapping_words_preserves_tail_and_new_speech(self):
        self.assertEqual(merge_media_text("Đầu tiên, giao dịch với Hải quân.", "giao dịch với hải quân để đổi lấy tiền."),
                         "Đầu tiên, giao dịch với hải quân để đổi lấy tiền.")
        self.assertEqual(merge_media_text("First sentence.", "New content."), "First sentence. New content.")
        self.assertEqual(merge_media_text("", "Hello"), "Hello")
        self.assertEqual(merge_media_text("Hello", ""), "Hello")
        self.assertEqual(merge_media_text("你好世界朋友", "世界朋友再见"), "你好世界朋友再见")
        previous = "One two three. Four five six. One two"
        current = "One two three. Four five six."
        merged = merge_media_text(previous, current, previous.rfind("One two"))
        self.assertEqual(merged.lower().count("one two three"), 2)

    async def test_file_windows_cover_tail_with_bounded_context_and_monotonic_progress(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import Mock

        sf.write(self.source, np.zeros(9 * 16000, dtype=np.float32), 16000)
        states = []
        def new_stream(*args):
            state = SimpleNamespace(total_samples=0, detected_language="en-US", transcript="")
            states.append(state)
            return state
        async def submit(session_id, request):
            state, block, final = request
            state.total_samples += len(block)
            state.transcript = "one two three"
        scheduler = SimpleNamespace(submit=submit, cancel=Mock())
        engine = SimpleNamespace(new_stream=new_stream, streaming_cfg=SimpleNamespace(shift_size=[32, 32]), hop=160)
        with ThreadPoolExecutor(max_workers=1) as worker, patch("media.MEDIA_WINDOW_SECONDS", 4), patch("media.MEDIA_OVERLAP_SECONDS", 1):
            updates = [update async for update in transcribe_audio(self.source, "en-US", "test", engine, scheduler, worker)]
        self.assertEqual([state.total_samples for state in states], [64000, 64000, 48000])
        progress = [update["processed_seconds"] for update in updates if update["type"] == "progress"]
        self.assertEqual(progress, sorted(set(progress)))
        self.assertEqual(updates[-1]["duration_seconds"], 9)
        self.assertEqual(updates[-1]["type"], "transcript")
        scheduler.cancel.assert_called_once_with("test")

    async def test_youtube_routes_only_single_videos_and_preserves_bounded_download(self):
        canonical = "https://www.youtube.com/watch?v=5MuIMqhT8DM"
        for url in (canonical + "&t=131s", "https://youtu.be/5MuIMqhT8DM", "https://www.youtube.com/shorts/5MuIMqhT8DM"):
            self.assertEqual(youtube_url(url), canonical)
        self.assertIsNone(youtube_url("https://youtube.com.example.com/a.mp4"))
        for url in ("https://www.youtube.com/playlist?list=test", "https://youtu.be/invalid", "https://user@youtube.com/watch?v=5MuIMqhT8DM"):
            with self.assertRaises(ValueError):
                youtube_url(url)
        with patch("media.resolve_youtube", AsyncMock(return_value=("https://cdn.example.com/a.m4a", {"User-Agent": "test"}))), \
             patch("media.download_direct_media", AsyncMock()) as download:
            await download_media(canonical, self.output)
        download.assert_awaited_once_with("https://cdn.example.com/a.m4a", self.output, headers={"User-Agent": "test"}, chunked=True)

    async def test_youtube_rejects_live_overlong_and_private_streams(self):
        import json
        for info in ({"is_live": True}, {"duration": 999999}, {"duration": 10, "url": "http://127.0.0.1/a"}):
            process = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(json.dumps(info).encode(), b"")))
            with patch("media.asyncio.create_subprocess_exec", AsyncMock(return_value=process)), self.assertRaises(ValueError):
                await resolve_youtube("https://www.youtube.com/watch?v=5MuIMqhT8DM")

    async def test_youtube_cancellation_kills_extractor(self):
        from unittest.mock import Mock
        process = SimpleNamespace(returncode=None, communicate=AsyncMock(side_effect=asyncio.CancelledError), kill=Mock(), wait=AsyncMock())
        with patch("media.asyncio.create_subprocess_exec", AsyncMock(return_value=process)), self.assertRaises(asyncio.CancelledError):
            await resolve_youtube("https://www.youtube.com/watch?v=5MuIMqhT8DM")
        process.kill.assert_called_once()
        process.wait.assert_awaited_once()

    async def test_youtube_honors_stream_availability_before_download(self):
        import json
        info = {"duration": 10, "url": "https://cdn.example.com/audio", "available_at": 115,
                "http_headers": {"User-Agent": "extractor-agent", "Cookie": "never-forward"}}
        process = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(json.dumps(info).encode(), b"")))
        with patch("media.asyncio.create_subprocess_exec", AsyncMock(return_value=process)), \
             patch("media.validate_public_url", AsyncMock()), patch("media.time.time", return_value=100), \
             patch("media.asyncio.sleep", AsyncMock()) as sleep:
            url, headers = await resolve_youtube("https://www.youtube.com/watch?v=5MuIMqhT8DM")
        sleep.assert_awaited_once_with(16)
        self.assertEqual(headers, {"User-Agent": "extractor-agent"})
        self.assertEqual(url, info["url"])

    async def test_media_admission_rejects_without_allocating_files(self):
        from app import app, MAX_MEDIA_JOBS
        with patch.object(app.state, "media_jobs", set(range(MAX_MEDIA_JOBS)), create=True), \
             patch.object(app.state, "active", set(), create=True), \
             patch.object(app.state, "rejected_sessions", 0, create=True), \
             patch("app.tempfile.TemporaryDirectory") as directory:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/media/transcribe", data={"url": "https://example.com/a.mp4"})
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.headers["retry-after"], "5")
            self.assertEqual(app.state.rejected_sessions, 1)
            directory.assert_not_called()

    async def test_body_limit_counts_chunked_requests(self):
        async def app(scope, receive, send):
            await receive()

        receive = AsyncMock(return_value={"type": "http.request", "body": b"x" * 65541})
        with patch("media.MAX_MEDIA_BYTES", 4), self.assertRaises(MultiPartException):
            await MediaBodyLimit(app)({"type": "http", "path": "/media/transcribe", "headers": []}, receive, AsyncMock())

    async def test_range_download_assembles_bytes_and_rejects_wrong_offsets(self):
        for wrong_offset in (False, True):
            def respond(request):
                if request.headers["range"].startswith("bytes=0-"):
                    return httpx.Response(206, headers={"content-range": "bytes 0-2/5"}, content=b"abc")
                return httpx.Response(206, headers={"content-range": f"bytes {0 if wrong_offset else 3}-4/5"}, content=b"de")
            client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            with patch("media.httpx.AsyncClient", return_value=client), patch("media.validate_public_url", AsyncMock()):
                if wrong_offset:
                    with self.assertRaises(ValueError):
                        await download_direct_media("https://example.com/a", self.output, chunked=True)
                else:
                    await download_direct_media("https://example.com/a", self.output, chunked=True)
                    self.assertEqual(self.output.read_bytes(), b"abcde")

    async def test_disk_error_releases_admission_slot(self):
        from app import app
        from unittest.mock import Mock

        active = set()
        with patch.object(app.state, "media_jobs", set(), create=True), patch.object(app.state, "active", active, create=True), \
             patch.object(app.state, "scheduler", SimpleNamespace(cancel=Mock()), create=True), \
             patch("app.tempfile.TemporaryDirectory", side_effect=OSError("disk full")):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/media/transcribe", data={"url": "https://example.com/a.mp4"})
            self.assertEqual(response.status_code, 503)
            self.assertFalse(app.state.media_jobs)
            self.assertFalse(active)

    @unittest.skipUnless(shutil.which("ffmpeg"), "install ffmpeg to test actual decoding")
    async def test_ffmpeg_downmixes_and_resamples(self):
        sf.write(self.source, np.zeros((9600, 2), dtype=np.float32), 48000)
        duration = await extract_audio(self.source, self.output)
        info = sf.info(self.output)
        self.assertEqual(info.samplerate, 16000)
        self.assertEqual(info.channels, 1)
        self.assertAlmostEqual(duration, 0.2, places=2)

    @unittest.skipUnless(shutil.which("ffmpeg"), "install ffmpeg to test actual decoding")
    async def test_ffmpeg_rejects_corrupt_input_and_duration_overflow(self):
        self.source.write_bytes(b"not a media file")
        with self.assertRaises(ValueError):
            await extract_audio(self.source, self.output)
        sf.write(self.source, np.zeros(3200, dtype=np.float32), 16000)
        with patch("media.MAX_MEDIA_SECONDS", 0.1), self.assertRaisesRegex(ValueError, "giới hạn"):
            await extract_audio(self.source, self.output)


if __name__ == "__main__":
    unittest.main()
