"""Bounded FIFO rotation: one outstanding job per user, one shared GPU worker."""

import asyncio
from collections import deque
from concurrent.futures import Executor
from dataclasses import dataclass
import time
import logging
from typing import Any, Callable


class OverloadedError(RuntimeError):
    """The caller must stop or retry; no accepted audio is silently discarded."""


@dataclass
class Job:
    session_id: str
    payload: Any
    future: asyncio.Future
    enqueued: float


class FairScheduler:
    """Collect distinct users until full or oldest job's deadline, then dispatch."""

    def __init__(self, process_batch: Callable, executor: Executor, max_batch_size: int = 4,
                 max_wait_ms: float = 30, max_pending: int = 32) -> None:
        if max_batch_size < 1 or max_wait_ms < 0 or max_pending < 1:
            raise ValueError("Invalid scheduler limits.")
        self.process_batch = process_batch
        self.executor = executor
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.max_pending = max_pending
        self.ready: deque[Job] = deque()
        self.outstanding: set[str] = set()
        self.wakeup = asyncio.Event()
        self.closed = False
        self.dispatched = 0
        self.rejected = 0
        self.task: asyncio.Task | None = None

    def start(self) -> None:
        self.task = asyncio.create_task(self.run())

    async def submit(self, session_id: str, payload: Any) -> Any:
        """Apply per-user and global backpressure before accepting work."""
        if self.closed:
            raise RuntimeError("Scheduler is closed.")
        if session_id in self.outstanding or len(self.outstanding) >= self.max_pending:
            self.rejected += 1
            raise OverloadedError("GPU queue is full or this session already has pending work.")
        future = asyncio.get_running_loop().create_future()
        self.outstanding.add(session_id)
        self.ready.append(Job(session_id, payload, future, time.perf_counter()))
        self.wakeup.set()
        return await future

    def cancel(self, session_id: str) -> None:
        """Remove queued work when a client disconnects; in-flight work finishes safely."""
        retained = deque()
        for job in self.ready:
            if job.session_id == session_id:
                job.future.cancel()
                self.outstanding.discard(session_id)
            else:
                retained.append(job)
        self.ready = retained
        self.wakeup.set()

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while not self.closed:
            self.wakeup.clear()
            if not self.ready:
                await self.wakeup.wait()
                continue
            deadline = self.ready[0].enqueued + self.max_wait_ms / 1000
            while len(self.ready) < self.max_batch_size and not self.closed:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                self.wakeup.clear()
                try:
                    await asyncio.wait_for(self.wakeup.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    break
            if self.closed:
                break
            jobs = [self.ready.popleft() for _ in range(min(len(self.ready), self.max_batch_size))]
            if not jobs:
                continue
            dispatched = time.perf_counter()
            try:
                results = await loop.run_in_executor(self.executor, self.process_batch, [job.payload for job in jobs])
                if len(results) != len(jobs):
                    raise RuntimeError("Batch result count does not match job count.")
                processing_ms = (time.perf_counter() - dispatched) * 1000
                for job, result in zip(jobs, results):
                    if not job.future.done():
                        job.future.set_result({"updates": result, "queue_wait_ms": (dispatched - job.enqueued) * 1000,
                                               "processing_ms": processing_ms})
                self.dispatched += len(jobs)
            except Exception as error:
                logging.exception("GPU worker failed")
                for job in jobs:
                    if not job.future.done():
                        # Do not share a traceback referencing this live coroutine
                        # with callers that may clear exception traceback frames.
                        job.future.set_exception(RuntimeError(f"GPU worker failed: {error}"))
            finally:
                for job in jobs:
                    self.outstanding.discard(job.session_id)
                # An idle coroutine retains its local variables across await.
                # Release the last batch so disconnected sessions can be freed.
                jobs.clear()
                del job
                results = None
        while self.ready:
            job = self.ready.popleft()
            self.outstanding.discard(job.session_id)
            if not job.future.done():
                job.future.set_exception(RuntimeError("Scheduler shut down before dispatch."))

    async def close(self) -> None:
        self.closed = True
        self.wakeup.set()
        if self.task is not None:
            await self.task
