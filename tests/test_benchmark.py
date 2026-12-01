"""Check load-test failures remain visible even for empty TimeoutError messages."""

import asyncio
import time
import unittest
from unittest.mock import AsyncMock

import numpy as np

from benchmark import stream_audio


class BenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_receive_timeout_is_reported_as_nonempty_error(self):
        class Socket:
            send = AsyncMock()
            close = AsyncMock()

            def __aiter__(self):
                return self

            async def __anext__(self):
                await asyncio.Future()

        result = await stream_audio(Socket(), "test", np.zeros(0, dtype=np.float32), 1280, time.perf_counter(), .01)
        self.assertEqual(result["error"], "TimeoutError")
