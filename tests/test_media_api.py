"""Opt-in real-model media API tests: STT_TEST_MEDIA=1 with app.py running."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from urllib.request import urlopen

import httpx


@unittest.skipUnless(os.getenv("STT_TEST_MEDIA") == "1", "set STT_TEST_MEDIA=1 for real video/URL inference")
class MediaAPITests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        if not Path("results/jfk.flac").is_file():
            raise unittest.SkipTest("Download the documented JFK speech sample first")
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.video = Path(cls.directory.name) / "speech.mp4"
        cls.silent = Path(cls.directory.name) / "no-audio.mp4"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=navy:s=160x90:r=5",
                        "-i", "results/jfk.flac", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.video)], check=True)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=160x90:r=5",
                        "-t", "1", "-c:v", "libx264", "-an", str(cls.silent)], check=True)
        deadline = time.monotonic() + 60
        while True:
            try:
                with urlopen("http://127.0.0.1:8000/health", timeout=1) as response:
                    if json.load(response)["ready"]:
                        break
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError("Start app.py and wait for model startup before running media API tests.")
            time.sleep(.5)

    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(base_url="http://127.0.0.1:8000", timeout=120)

    async def asyncTearDown(self):
        await self.client.aclose()

    async def messages(self, data, file=None):
        if file:
            with file.open("rb") as audio:
                response = await self.client.post("/media/transcribe", data=data, files={"file": (file.name, audio, "video/mp4")})
        else:
            response = await self.client.post("/media/transcribe", data=data)
        response.raise_for_status()
        return [json.loads(line) for line in response.text.splitlines() if line]

    async def assert_clean(self):
        for _ in range(30):
            health = (await self.client.get("/health")).json()
            if health["active_sessions"] == 0 and health["pending_jobs"] == 0:
                return
            await asyncio.sleep(.1)
        self.fail(f"Media session was not cleaned up: {health}")

    async def test_auto_upload_with_real_translation(self):
        messages = await self.messages({"language": "auto", "translate": "true", "target_language": "vi-VN"}, self.video)
        self.assertFalse(any(message["type"] == "error" for message in messages), messages)
        result = messages[-1]
        self.assertEqual(result["type"], "result")
        self.assertEqual(result["language"], "en-US")
        self.assertIn("fellow americans", result["text"].lower())
        self.assertTrue(result["translation"], result)
        self.assertNotIn("translation_error", result)
        self.assertTrue(any(message["type"] == "progress" for message in messages))
        await self.assert_clean()

    async def test_direct_public_audio_url(self):
        messages = await self.messages({"url": "https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac", "language": "auto"})
        result = messages[-1]
        self.assertEqual(result["type"], "result", messages)
        self.assertEqual(result["language"], "en-US")
        self.assertIn("fellow americans", result["text"].lower())
        await self.assert_clean()

    async def test_two_videos_and_live_session_share_model(self):
        from asr import load_audio, SAMPLE_RATE
        from benchmark import open_session, stream_audio

        async def upload():
            return await self.messages({"language": "en-US"}, self.video)

        socket, session_id = await open_session("http://127.0.0.1:8000")
        audio, _ = load_audio(Path("results/jfk.flac"))
        live = asyncio.create_task(stream_audio(socket, session_id, audio, SAMPLE_RATE * 80 // 1000, time.perf_counter(), 30))
        uploads = [asyncio.create_task(upload()) for _ in range(2)]
        peak = 0
        while not all(task.done() for task in uploads):
            health = (await self.client.get("/health")).json()
            peak = max(peak, health["active_sessions"])
            await asyncio.sleep(.05)
        results = await asyncio.gather(*uploads)
        original = await live
        self.assertGreaterEqual(peak, 3)
        for messages in results:
            self.assertEqual(messages[-1]["type"], "result", messages)
            self.assertIn("fellow americans", messages[-1]["text"].lower())
        self.assertIsNone(original["error"], original)
        self.assertIn("fellow americans", original["final_text"].lower())
        await self.assert_clean()

    async def test_repeated_english_speech_survives_file_window_boundaries(self):
        import numpy as np
        import soundfile as sf
        from asr import load_audio

        audio, _ = load_audio(Path("results/jfk.flac"))
        repeated = Path(self.directory.name) / "repeated.wav"
        sf.write(repeated, np.tile(audio, 2), 16000)
        messages = await self.messages({"language": "en-US"}, repeated)
        result = messages[-1]
        self.assertEqual(result["type"], "result", messages)
        self.assertEqual(result["text"].lower().count("fellow americans"), 2, result)
        self.assertTrue(result["text"].lower().rstrip(". ").endswith("for your country"), result)
        await self.assert_clean()

    async def test_no_audio_and_private_url_fail_without_leaking_session(self):
        messages = await self.messages({}, self.silent)
        self.assertEqual(messages[-1]["type"], "error")
        await self.assert_clean()
        messages = await self.messages({"url": "http://127.0.0.1:8000/health"})
        self.assertEqual(messages[-1]["type"], "error")
        self.assertIn("công khai", messages[-1]["message"])
        await self.assert_clean()

    async def test_invalid_form_cleans_admission_slot(self):
        response = await self.client.post("/media/transcribe", data={"language": "auto"})
        self.assertEqual(response.status_code, 400)
        await self.assert_clean()

    async def test_cancel_and_then_submit_again(self):
        with self.video.open("rb") as audio:
            async with self.client.stream("POST", "/media/transcribe", data={"language": "auto"},
                                          files={"file": ("speech.mp4", audio, "video/mp4")}) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line:
                        break
        await self.assert_clean()
        response = await self.client.post("/media/transcribe", data={})
        self.assertEqual(response.status_code, 400, response.text)

    @unittest.skipUnless(os.getenv("STT_VI_AUDIO"), "set STT_VI_AUDIO to a Vietnamese audio fixture")
    async def test_vietnamese_auto_video_translation(self):
        video = Path(self.directory.name) / "vietnamese.mp4"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=navy:s=160x90:r=5",
                        "-i", os.environ["STT_VI_AUDIO"], "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video)], check=True)
        messages = await self.messages({"language": "auto", "translate": "true", "target_language": "en-US"}, video)
        result = messages[-1]
        self.assertEqual(result["type"], "result", messages)
        self.assertEqual(result["language"], "vi-VN", result)
        self.assertTrue(result["translation"], result)
        self.assertNotIn("translation_error", result)
        await self.assert_clean()

    @unittest.skipUnless(os.getenv("STT_SHORTS_AUDIO"), "set STT_SHORTS_AUDIO to the 57s Vietnamese stall regression fixture")
    async def test_continuous_vietnamese_keeps_transcribing_past_18_seconds(self):
        messages = await self.messages({"language": "auto"}, Path(os.environ["STT_SHORTS_AUDIO"]))
        result = messages[-1]
        self.assertEqual(result["type"], "result", messages)
        self.assertGreater(result["duration_seconds"], 54)
        self.assertEqual(result["language"], "vi-VN")
        self.assertGreater(len(result["text"]), 1000)
        self.assertIn("cuối cùng", result["text"].lower())
        self.assertIn("chia sẻ", result["text"].lower())
        progress = [message for message in messages if message["type"] == "progress"]
        at_20 = next(message for message in progress if message["processed_seconds"] >= 20)
        at_45 = next(message for message in progress if message["processed_seconds"] >= 45)
        self.assertGreater(len(at_45["text"]), len(at_20["text"]) + 200)
        self.assertEqual([m["processed_seconds"] for m in progress], sorted(m["processed_seconds"] for m in progress))
        await self.assert_clean()


if __name__ == "__main__":
    unittest.main()
