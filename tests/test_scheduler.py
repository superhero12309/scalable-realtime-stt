"""Scheduler correctness tests use a fake worker, never fake ASR transcripts."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import unittest
import weakref

from scheduler import FairScheduler, OverloadedError


class SchedulerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.calls = []

        def process(items):
            self.calls.append(items)
            return [[item] for item in items]

        self.scheduler = FairScheduler(process, self.executor, max_batch_size=4, max_wait_ms=30, max_pending=4)
        self.scheduler.start()

    async def asyncTearDown(self) -> None:
        await self.scheduler.close()
        self.executor.shutdown(wait=True)

    async def test_four_distinct_users_form_one_batch_and_map_results(self) -> None:
        results = await asyncio.gather(*(self.scheduler.submit(str(index), index) for index in range(4)))
        self.assertEqual(self.calls, [[0, 1, 2, 3]])
        self.assertEqual([result["updates"] for result in results], [[0], [1], [2], [3]])

    async def test_deadline_dispatches_underfilled_batch(self) -> None:
        result = await asyncio.wait_for(self.scheduler.submit("one", 1), timeout=1)
        self.assertEqual(self.calls, [[1]])
        self.assertGreaterEqual(result["queue_wait_ms"], 20)
        self.assertLess(result["queue_wait_ms"], 500)

    async def test_one_outstanding_job_per_user_and_queue_overflow(self) -> None:
        # Enqueue before starting dispatch so overload behavior is deterministic.
        await self.scheduler.close()
        self.scheduler = FairScheduler(lambda items: [[x] for x in items], self.executor, max_pending=1)
        first = asyncio.create_task(self.scheduler.submit("a", 1))
        await asyncio.sleep(0)
        with self.assertRaises(OverloadedError):
            await self.scheduler.submit("a", 2)
        with self.assertRaises(OverloadedError):
            await self.scheduler.submit("b", 3)
        self.scheduler.cancel("a")
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertFalse(self.scheduler.outstanding)
        self.scheduler.start()

    async def test_fifo_rotation_prevents_starvation(self) -> None:
        self.scheduler.max_batch_size = 1
        self.scheduler.max_wait_ms = 0

        async def user(name):
            for step in range(3):
                await self.scheduler.submit(name, (name, step))

        await asyncio.gather(*(user(name) for name in ("a", "b", "c")))
        self.assertEqual([batch[0][0] for batch in self.calls], ["a", "b", "c"] * 3)

    async def test_worker_error_does_not_leave_user_blocked(self) -> None:
        def broken(items):
            raise ValueError("worker failed")

        self.scheduler.process_batch = broken
        with self.assertLogs(level="ERROR"):
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                await asyncio.wait_for(self.scheduler.submit("a", 1), timeout=1)
        self.assertFalse(self.scheduler.outstanding)

    async def test_idle_worker_releases_completed_session_payload(self) -> None:
        class Payload:
            pass

        self.scheduler.process_batch = lambda items: [[] for _ in items]
        payload = Payload()
        reference = weakref.ref(payload)
        await self.scheduler.submit("a", payload)
        del payload
        await asyncio.sleep(0)
        gc.collect()
        self.assertIsNone(reference(), "idle scheduler retained a completed session")


if __name__ == "__main__":
    unittest.main()
