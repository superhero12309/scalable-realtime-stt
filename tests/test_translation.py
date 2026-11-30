"""Queue, revision and text-boundary tests; real MT is checked separately."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import unittest

from translation import TranslationSession, detect_language_tag, detect_text_language, resolve_language, split_text


class FakeTranslator:
    def __init__(self):
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def translate(self, text, source, target):
        self.calls.append((text, target))
        self.started.set()
        self.release.wait(timeout=2)
        return f"{target}:{text}"


class TranslationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = FakeTranslator()
        self.messages = []

        async def send(message):
            self.messages.append(message)

        self.session = TranslationSession(self.engine, "vi-VN", send)
        self.session.interval = 0

    async def asyncTearDown(self):
        self.engine.release.set()
        await self.session.close()
        self.engine.worker.shutdown(wait=True)

    async def test_disabled_translation_does_not_run_model(self):
        self.session.update("Xin chào.")
        await asyncio.wait_for(self.session.finished.wait(), 1)
        self.assertEqual(self.engine.calls, [])

    async def test_reuses_completed_sentence(self):
        self.session.configure(True, "en-US")
        self.session.update("Hello. One")
        await self.session.flush(timeout=2)
        self.session.update("Hello. One more.")
        await self.session.flush(timeout=2)
        self.assertEqual(self.engine.calls.count(("Hello.", "en-US")), 1)
        self.assertIn("One more.", self.messages[-1]["text"])

    async def test_switch_target_suppresses_inflight_old_language(self):
        self.engine.release.clear()
        self.session.configure(True, "en-US")
        self.session.update("Xin chào.")
        await asyncio.wait_for(asyncio.to_thread(self.engine.started.wait), 1)
        self.session.configure(True, "ja-JP")
        self.engine.release.set()
        await self.session.flush(timeout=2)
        self.assertTrue(self.messages)
        self.assertTrue(all(message["target_language"] == "ja-JP" for message in self.messages))

    async def test_new_asr_partial_does_not_starve_translation(self):
        self.engine.release.clear()
        self.session.configure(True, "en-US")
        self.session.update("First")
        await asyncio.wait_for(asyncio.to_thread(self.engine.started.wait), 1)
        self.session.update("First second")
        self.engine.release.set()
        await self.session.flush(timeout=2)
        self.assertEqual(self.messages[0]["text"], "en-US:First")
        self.assertEqual(self.messages[-1]["text"], "en-US:First second")

    async def test_disable_suppresses_inflight_result(self):
        self.engine.release.clear()
        self.session.configure(True, "en-US")
        self.session.update("Xin chào.")
        await asyncio.wait_for(asyncio.to_thread(self.engine.started.wait), 1)
        self.session.configure(False, "en-US")
        self.engine.release.set()
        await asyncio.wait_for(self.session.finished.wait(), 2)
        self.assertEqual(self.messages, [])

    def test_long_text_is_split_without_losing_content(self):
        text = "中文" * 400
        parts = split_text(text)
        self.assertTrue(all(len(part) <= 300 for part in parts))
        self.assertEqual("".join(parts), text)

    def test_language_detection_uses_tags_and_normalizes_locales(self):
        self.assertEqual(detect_language_tag("Hello. <en-GB>"), "en-US")
        self.assertEqual(detect_language_tag("Xin chào. <vi-VN>"), "vi-VN")
        self.assertEqual(detect_language_tag("Hello. <en-US> Xin chào. <vi-VN>"), "en-US")
        self.assertIsNone(detect_language_tag("Xin chào, without a model tag"))

    async def test_auto_waits_for_detection_before_translation(self):
        self.session.source = "auto"
        self.session.configure(True, "en-US")
        self.session.update("Xin chào.")
        await asyncio.wait_for(self.session.finished.wait(), 1)
        self.assertEqual(self.engine.calls, [])
        with self.assertRaisesRegex(ValueError, "Chưa phát hiện"):
            await self.session.flush()
        self.session.set_source("vi-VN")
        await self.session.flush(timeout=2)
        self.assertTrue(self.engine.calls)

    def test_text_language_model_handles_missing_tags_without_guessing_short_text(self):
        self.assertIsNone(detect_text_language("Hello"))
        self.assertIsNone(detect_text_language("1234 ..."))
        self.assertEqual(detect_text_language("Hôm nay chúng ta kiểm tra khả năng nhận dạng ngôn ngữ tiếng Việt trong video."), "vi-VN")
        self.assertEqual(detect_text_language("This is an English sentence with enough words to identify the language reliably."), "en-US")

    async def test_model_tag_has_priority_over_text_fallback(self):
        language, method = await resolve_language("auto", "vi-VN", "This is an English sentence with enough words to identify its language.")
        self.assertEqual((language, method), ("vi-VN", "asr_tag"))

    async def test_auto_translates_partial_without_waiting_for_stop(self):
        self.session.source = "auto"
        self.session.configure(True, "en-US")
        self.session.update("Hôm nay chúng ta kiểm tra bản dịch cập nhật trực tiếp trong khi người nói vẫn tiếp tục nói.")
        await self.session.flush(timeout=5)
        self.assertEqual(self.session.source, "vi-VN")
        self.assertTrue(any(message["type"] == "translation" for message in self.messages))


if __name__ == "__main__":
    unittest.main()
