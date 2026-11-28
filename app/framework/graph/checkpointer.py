"""Async checkpointer lifecycle with a bounded in-memory backend."""

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver


class CheckpointerFactory:
    def __init__(self, db_url: str | None = None, *, test_runtime: bool = False, max_threads: int = 500):
        self._db_url = None if test_runtime else db_url
        self._max_threads = max(1, max_threads)
        self._saver: BaseCheckpointSaver | None = None
        self._resources = AsyncExitStack()
        self._lock = asyncio.Lock()
        self._active: dict[str, int] = {}
        self._thread_locks: dict[str, asyncio.Lock] = {}
        self._recent: OrderedDict[str, None] = OrderedDict()

    async def startup(self) -> BaseCheckpointSaver:
        async with self._lock:
            if self._saver is None:
                if self._db_url:
                    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

                    async with AsyncExitStack() as resources:
                        saver = await resources.enter_async_context(
                            AsyncPostgresSaver.from_conn_string(self._db_url)
                        )
                        await saver.setup()
                        self._resources = resources.pop_all()
                        self._saver = saver
                else:
                    self._saver = MemorySaver()
            return self._saver

    @asynccontextmanager
    async def thread(self, thread_id: str, *, ephemeral: bool = False) -> AsyncIterator[BaseCheckpointSaver]:
        saver = await self.startup()
        async with self._lock:
            self._active[thread_id] = self._active.get(thread_id, 0) + 1
            thread_lock = self._thread_locks.setdefault(thread_id, asyncio.Lock())
        try:
            async with thread_lock:
                yield saver
        finally:
            async with self._lock:
                self._active[thread_id] -= 1
                if not self._active[thread_id]:
                    del self._active[thread_id]
                    del self._thread_locks[thread_id]
                    if ephemeral:
                        await saver.adelete_thread(thread_id)
                    elif isinstance(saver, MemorySaver):
                        self._recent[thread_id] = None
                        self._recent.move_to_end(thread_id)
                        for candidate in tuple(self._recent):
                            if len(self._recent) <= self._max_threads:
                                break
                            if candidate not in self._active:
                                await saver.adelete_thread(candidate)
                                del self._recent[candidate]

    async def shutdown(self) -> None:
        async with self._lock:
            try:
                await self._resources.aclose()
            finally:
                self._saver = None
                self._recent.clear()
