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

from media import MediaBodyLimit, download_media, extract_audio, validate_public_url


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

    async def test_body_limit_counts_chunked_requests(self):
        async def app(scope, receive, send):
            await receive()

        receive = AsyncMock(return_value={"type": "http.request", "body": b"x" * 65541})
        with patch("media.MAX_MEDIA_BYTES", 4), self.assertRaises(MultiPartException):
            await MediaBodyLimit(app)({"type": "http", "path": "/media/transcribe", "headers": []}, receive, AsyncMock())

    async def test_disk_error_releases_admission_slot(self):
        from app import app
        from unittest.mock import Mock

        active = set()
        with patch.object(app.state, "media_job", None, create=True), patch.object(app.state, "active", active, create=True), \
             patch.object(app.state, "scheduler", SimpleNamespace(cancel=Mock()), create=True), \
             patch("app.tempfile.TemporaryDirectory", side_effect=OSError("disk full")):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/media/transcribe", data={"url": "https://example.com/a.mp4"})
            self.assertEqual(response.status_code, 503)
            self.assertIsNone(app.state.media_job)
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
