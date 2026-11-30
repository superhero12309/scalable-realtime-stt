"""Opt-in network tests against a running real-model app (STT_TEST_SERVER=1)."""

import asyncio
import json
import os
from pathlib import Path
import unittest
from urllib.request import urlopen

import numpy as np

from asr import load_audio


@unittest.skipUnless(os.getenv("STT_TEST_SERVER") == "1", "set STT_TEST_SERVER=1 with app.py running")
class WebSocketTests(unittest.IsolatedAsyncioTestCase):
    async def connect(self, sample_rate: int = 16_000, channels: int = 1, **settings):
        from websockets.asyncio.client import connect

        socket = await connect("ws://127.0.0.1:8000/ws")
        await socket.send(json.dumps({"type": "start", "sample_rate": sample_rate, "channels": channels, **settings}))
        ready = json.loads(await socket.recv())
        self.assertEqual(ready["type"], "ready", ready)
        return socket, ready["session_id"]

    async def test_realtime_speech_and_final(self) -> None:
        audio, _ = load_audio(Path("results/jfk.flac"))
        socket, session_id = await self.connect()
        updates = []

        async def receive():
            async for message in socket:
                update = json.loads(message)
                self.assertNotEqual(update["type"], "error", update)
                self.assertEqual(update["session_id"], session_id)
                updates.append(update)

        receiver = asyncio.create_task(receive())
        try:
            started = asyncio.get_running_loop().time()
            for start in range(0, len(audio), 1600):
                await socket.send(audio[start : start + 1600].astype("<f4").tobytes())
                await asyncio.sleep(max(0, started + (start + 1600) / 16_000 - asyncio.get_running_loop().time()))
            await socket.send(json.dumps({"type": "stop"}))
            await asyncio.wait_for(receiver, timeout=10)
        finally:
            receiver.cancel()
            await socket.close()
        self.assertEqual(updates[-1]["type"], "final")
        self.assertIn("fellow americans", updates[-1]["text"].lower())
        self.assertGreater(len(updates), 20)

    async def test_session_limit_and_reconnect_after_disconnect(self) -> None:
        from websockets.asyncio.client import connect

        with urlopen("http://127.0.0.1:8000/health") as response:
            limit = json.load(response)["max_sessions"]
        sockets = []
        first_id = None
        try:
            for _ in range(limit):
                socket, first_id = await self.connect()
                sockets.append(socket)
            async with connect("ws://127.0.0.1:8000/ws") as second:
                error = json.loads(await second.recv())
                self.assertEqual(error["type"], "error")
        finally:
            for socket in sockets:
                await socket.close()
        # The close handshake completes before reconnect; server cleanup is on
        # the same event loop and does not depend on an arbitrary cache reset.
        next_socket, next_id = await self.connect()
        self.assertNotEqual(first_id, next_id)
        await next_socket.send(json.dumps({"type": "stop"}))
        self.assertEqual(json.loads(await next_socket.recv())["type"], "final")
        await next_socket.close()

    async def test_independent_two_then_four_users(self) -> None:
        audio, _ = load_audio(Path("results/jfk.flac"))

        async def run_user(speech: bool):
            socket, session_id = await self.connect()
            updates = []

            async def receive():
                async for message in socket:
                    update = json.loads(message)
                    self.assertNotEqual(update["type"], "error", update)
                    self.assertEqual(update["session_id"], session_id)
                    updates.append(update)

            receiver = asyncio.create_task(receive())
            try:
                started = asyncio.get_running_loop().time()
                for start in range(0, len(audio), 1600):
                    samples = audio[start : start + 1600] if speech else np.zeros(1600, dtype=np.float32)
                    await socket.send(samples.astype("<f4").tobytes())
                    await asyncio.sleep(max(0, started + (start + 1600) / 16_000 - asyncio.get_running_loop().time()))
                await socket.send(json.dumps({"type": "stop"}))
                await asyncio.wait_for(receiver, timeout=20)
            finally:
                receiver.cancel()
                await socket.close()
            text = updates[-1]["text"].lower()
            if speech:
                self.assertIn("fellow americans", text)
            else:
                self.assertEqual(text, "", "another user's speech leaked into a silence session")
            return session_id

        for count in (2, 4):
            session_ids = await asyncio.gather(*(run_user(index % 2 == 0) for index in range(count)))
            self.assertEqual(len(set(session_ids)), count)
        with urlopen("http://127.0.0.1:8000/health") as response:
            health = json.load(response)
        if health["batching"]:
            self.assertGreater(health["metrics"]["max_model_batch"], 1, "scheduler never executed an actual model batch")

    async def test_stereo_resampling_and_repeat_silence_sessions(self) -> None:
        for _ in range(2):
            socket, _ = await self.connect(sample_rate=48_000, channels=2)
            try:
                frame = np.zeros((4800, 2), dtype="<f4").tobytes()
                for _ in range(5):
                    await socket.send(frame)
                await socket.send(json.dumps({"type": "stop"}))
                updates = [json.loads(message) async for message in socket]
                self.assertEqual(updates[-1]["type"], "final")
                self.assertEqual(updates[-1]["text"], "")
            finally:
                await socket.close()

    async def test_oversized_frame_is_rejected(self) -> None:
        socket, _ = await self.connect()
        try:
            await socket.send(np.zeros(16_000, dtype="<f4").tobytes())
            error = json.loads(await socket.recv())
            self.assertEqual(error["type"], "error")
            self.assertIn("limit", error["message"])
        finally:
            await socket.close()

    async def test_invalid_pcm_does_not_break_another_session(self) -> None:
        bad_socket, _ = await self.connect()
        good_socket, _ = await self.connect()
        try:
            await bad_socket.send(np.full(1600, np.nan, dtype="<f4").tobytes())
            error = json.loads(await bad_socket.recv())
            self.assertEqual(error["type"], "error")
            await good_socket.send(np.zeros(1600, dtype="<f4").tobytes())
            await good_socket.send(json.dumps({"type": "stop"}))
            updates = [json.loads(message) async for message in good_socket]
            self.assertEqual(updates[-1]["type"], "final")
            self.assertEqual(updates[-1]["text"], "")
        finally:
            await bad_socket.close()
            await good_socket.close()

    async def test_invalid_start_configuration_is_rejected(self) -> None:
        from websockets.asyncio.client import connect

        async with connect("ws://127.0.0.1:8000/ws") as socket:
            await socket.send("[]")
            error = json.loads(await socket.recv())
            self.assertEqual(error["type"], "error")

    @unittest.skipUnless(os.getenv("STT_TEST_TRANSLATION") == "1", "set STT_TEST_TRANSLATION=1 for real NLLB inference")
    async def test_real_translation_alongside_original(self) -> None:
        audio, _ = load_audio(Path("results/jfk.flac"))
        socket, session_id = await self.connect(language="auto", translate=True, target_language="vi-VN")
        updates = []

        async def receive():
            async for raw in socket:
                update = json.loads(raw)
                self.assertEqual(update["session_id"], session_id)
                self.assertNotIn(update["type"], ("error", "translation_error"), update)
                updates.append(update)

        receiver = asyncio.create_task(receive())
        try:
            for start in range(0, len(audio), 1600):
                await socket.send(audio[start : start + 1600].astype("<f4").tobytes())
                await asyncio.sleep(0.1)
            await socket.send(json.dumps({"type": "stop"}))
            await asyncio.wait_for(receiver, timeout=40)
        finally:
            receiver.cancel()
            await socket.close()
        original = [update for update in updates if update["type"] == "final"][-1]
        translated = [update for update in updates if update["type"] == "translation"][-1]
        self.assertIn("fellow americans", original["text"].lower())
        self.assertEqual(original["detected_language"], "en-US")
        self.assertEqual(translated["target_language"], "vi-VN")
        self.assertTrue(any(ord(character) > 127 for character in translated["text"]))

    @unittest.skipUnless(os.getenv("STT_TEST_TRANSLATION") == "1", "set STT_TEST_TRANSLATION=1 for real NLLB inference")
    async def test_live_translation_arrives_before_stop(self) -> None:
        audio, _ = load_audio(Path("results/jfk.flac"))
        audio = np.tile(audio, 3)
        socket, _ = await self.connect(language="auto", translate=True, target_language="vi-VN")
        translated = asyncio.Event()

        async def receive():
            async for raw in socket:
                update = json.loads(raw)
                self.assertNotIn(update["type"], ("error", "translation_error"), update)
                if update["type"] == "translation" and update["text"]:
                    translated.set()

        receiver = asyncio.create_task(receive())
        try:
            for offset in range(0, len(audio), 1600):
                await socket.send(audio[offset:offset + 1600].astype("<f4").tobytes())
                await asyncio.sleep(.1)
                if translated.is_set():
                    break
            self.assertTrue(translated.is_set(), "No translation arrived while recording; Stop was never sent")
            await socket.send(json.dumps({"type": "stop"}))
            await asyncio.wait_for(receiver, timeout=40)
        finally:
            receiver.cancel()
            await socket.close()


if __name__ == "__main__":
    unittest.main()
