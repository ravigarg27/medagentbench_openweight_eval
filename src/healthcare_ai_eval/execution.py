"""Run a synchronous entry point with a private event loop and scoped HTTP pools."""

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import TypeVar

T = TypeVar("T")


def run_sync(operation: Awaitable[T], *, close: Callable[[], Awaitable[None]]) -> T:
    """Close resources on the same loop, including when a notebook owns the calling loop."""

    async def execute() -> T:
        try:
            return await operation
        finally:
            await close()

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(execute())
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(copy_context().run, asyncio.run, execute()).result()
