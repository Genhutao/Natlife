"""Optional real-time telemetry for the N1 inference worker."""

import asyncio
from contextvars import ContextVar

from fastapi.concurrency import run_in_threadpool

_active = ContextVar("n1_activity", default=None)


def notify_parallel():
    report = _active.get()
    if report is not None:
        report("parallel")


def pending_plan(c):
    focus = getattr(getattr(c, "acquired", None), "attention", None)
    return (
        any(getattr(c, k, None) is not None for k in ("subject", "suspended", "delayed"))
        or getattr(focus, "candidate", None) is not None
    )


async def traced(infer, c, text, day, report):
    """Use one serial sender. A worker cannot write on a socket after a tab closes."""
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    def run():
        token = _active.set(lambda phase: loop.call_soon_threadsafe(queue.put_nowait, phase))
        try:
            return infer(c, text, day)
        finally:
            _active.reset(token)

    task = asyncio.create_task(run_in_threadpool(run))
    task.add_done_callback(lambda _: queue.put_nowait(None))
    try:
        while True:
            value = await queue.get()
            if value is None:
                break
            await report(value)
    finally:
        result = await task
    return result
