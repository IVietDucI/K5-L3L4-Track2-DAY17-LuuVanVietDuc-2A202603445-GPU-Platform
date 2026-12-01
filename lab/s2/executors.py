"""Section 2 · ways to run N tasks.  YOU EDIT THIS FILE.

Every runner takes the same arguments and returns the list of results in task order:
    run_xxx(fn, tasks, n) -> list
where `tasks` is a list of tuples of ints and `fn(*task)` does one unit of work.

Status:
    run_sequential   given
    run_threads      given
    run_processes    fixed (module-level _apply is picklable under spawn)
    run_async        implemented with asyncio.Semaphore to bound concurrency
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def _apply(fn, task):
    """Module-level unpack helper so ProcessPoolExecutor can pickle work under spawn."""
    return fn(*task)


def run_sequential(fn, tasks, n=1):
    return [fn(*t) for t in tasks]


def run_threads(fn, tasks, n):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(_apply, [fn] * len(tasks), tasks))


def run_processes(fn, tasks, n):
    with ProcessPoolExecutor(max_workers=n) as ex:
        return list(ex.map(_apply, [fn] * len(tasks), tasks))


async def run_async(afn, tasks, n):
    """Run `afn(*task)` coroutines with at most n in flight. Return results in task order."""
    sem = asyncio.Semaphore(max(1, n))

    async def one(t):
        async with sem:
            return await afn(*t)

    return list(await asyncio.gather(*(one(t) for t in tasks)))


RUNNERS = {"sequential": run_sequential, "threads": run_threads, "processes": run_processes}
