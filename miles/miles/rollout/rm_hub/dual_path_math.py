"""Dual-path math_verify scorer aligned with CRISP's evaluation grader.

Matches ``workspace/src/rewards/dual_path_math_verify.py``:
  1. Primary path: extract the last ``Answer: X`` line -> wrap as ``\\boxed{X}`` -> ``math_verify``.
  2. Fallback path: ``math_verify`` on the full response (catches ``\\boxed{...}`` answers).

``async_dual_path_score`` runs ``dual_path_score`` in a small pool of persistent lightweight
subprocesses (``python3 -u dual_path_math.py --worker``) that import only stdlib + ``math_verify``
(never ``torch``/``miles`` and never re-executing the caller's ``__main__``). Each worker executes
``math_verify`` on its own main thread so ``SIGALRM`` timeouts work safely under asyncio/Ray.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import re
import subprocess
import sys
import threading
import weakref

_ANSWER_RE = re.compile(r"(?i)Answer\s*:\s*([^\n]+)")
_VERIFY_FUNC = None
_WORKER_CALL_TIMEOUT_SECS = 30.0
_MAX_WORKERS = min(8, max(1, os.cpu_count() or 1))


def _verify_func():
    global _VERIFY_FUNC
    if _VERIFY_FUNC is None:
        from math_verify.metric import math_metric
        from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

        _VERIFY_FUNC = math_metric(
            gold_extraction_target=(LatexExtractionConfig(),),
            pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
        )
    return _VERIFY_FUNC


def _verify(pred_text: str, gold: str, timeout_score: float = 0.0) -> float:
    if not pred_text or not pred_text.strip():
        return 0.0
    from math_verify.errors import TimeoutException

    try:
        gold_boxed = "\\boxed{" + str(gold) + "}"
        score, _ = _verify_func()([gold_boxed], [pred_text])
        return float(score)
    except TimeoutException:
        return timeout_score
    except Exception:
        return 0.0


def _extract_answer_field(response: str) -> str | None:
    matches = _ANSWER_RE.findall(response)
    if not matches:
        return None
    candidate = matches[-1].strip()
    # Keep '!' so factorials like "5!" are not stripped to "5".
    candidate = candidate.rstrip(".,;:?\"' \t")
    return candidate if candidate else None


def dual_path_score(model_output: str, ground_truth: str, timeout_score: float = 0.0) -> float:
    """Return 1.0 if either the ``Answer:`` line or full-response ``\\boxed{}`` path matches, else 0.0."""
    answer_payload = _extract_answer_field(model_output)
    score_answer = 0.0
    if answer_payload is not None:
        score_answer = _verify("\\boxed{" + answer_payload + "}", ground_truth, timeout_score)
    score_boxed = _verify(model_output, ground_truth, timeout_score)
    return 1.0 if (score_answer > 0 or score_boxed > 0) else 0.0


_LIVE_PROCS: set[subprocess.Popen] = set()
_IDLE_WORKERS: list[_SubprocessWorker] = []
_PROCS_LOCK = threading.Lock()


def _kill_all_workers() -> None:
    with _PROCS_LOCK:
        procs = list(_LIVE_PROCS)
        _LIVE_PROCS.clear()
        _IDLE_WORKERS.clear()
    for proc in procs:
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass


atexit.register(_kill_all_workers)


def _pop_idle_worker() -> _SubprocessWorker | None:
    with _PROCS_LOCK:
        while _IDLE_WORKERS:
            worker = _IDLE_WORKERS.pop()
            if worker.proc.poll() is None:
                return worker
    return None


def _return_idle_worker(worker: _SubprocessWorker) -> None:
    with _PROCS_LOCK:
        if len(_IDLE_WORKERS) < _MAX_WORKERS and worker.proc.poll() is None:
            _IDLE_WORKERS.append(worker)
            return
    worker.close()


class _SubprocessWorker:
    """One persistent lightweight Python worker running ``dual_path_math.py --worker``."""

    def __init__(self, proc: subprocess.Popen):
        self.proc = proc

    @classmethod
    async def spawn(cls) -> _SubprocessWorker:
        def _start() -> subprocess.Popen:
            proc = subprocess.Popen(
                [sys.executable, "-u", os.path.abspath(__file__), "--worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            with _PROCS_LOCK:
                _LIVE_PROCS.add(proc)
            return proc

        return cls(await asyncio.to_thread(_start))

    def _call_sync(self, payload: str) -> float:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise EOFError("dual_path_math worker exited unexpectedly")
        return float(json.loads(line)["score"])

    async def score(self, model_output: str, ground_truth: str, timeout_score: float) -> float:
        payload = json.dumps({"pred": model_output, "gold": ground_truth, "timeout_score": timeout_score}) + "\n"
        return await asyncio.wait_for(asyncio.to_thread(self._call_sync, payload), timeout=_WORKER_CALL_TIMEOUT_SECS)

    def close(self) -> None:
        with _PROCS_LOCK:
            _LIVE_PROCS.discard(self.proc)
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=2)
        except Exception:
            pass


class _WorkerPool:
    def __init__(self, max_workers: int):
        self._sem = asyncio.Semaphore(max_workers)

    async def score(self, model_output: str, ground_truth: str, timeout_score: float) -> float:
        async with self._sem:
            for attempt in range(2):
                worker = _pop_idle_worker() or await _SubprocessWorker.spawn()
                try:
                    result = await worker.score(model_output, ground_truth, timeout_score)
                    _return_idle_worker(worker)
                    return result
                except TimeoutError:
                    worker.close()
                    return timeout_score
                except Exception:
                    worker.close()
                    if attempt == 1:
                        raise
            return timeout_score


_LOOP_POOLS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _WorkerPool] = weakref.WeakKeyDictionary()


def _get_loop_pool() -> _WorkerPool:
    loop = asyncio.get_running_loop()
    pool = _LOOP_POOLS.get(loop)
    if pool is None:
        pool = _WorkerPool(_MAX_WORKERS)
        _LOOP_POOLS[loop] = pool
    return pool


async def async_dual_path_score(model_output: str, ground_truth: str, timeout_score: float = 0.0) -> float:
    """Async entry point safe under Ray/asyncio/multi-threaded callers."""
    return await _get_loop_pool().score(model_output, str(ground_truth), timeout_score)


def _worker_main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        score = dual_path_score(req["pred"], req["gold"], float(req.get("timeout_score", 0.0)))
        sys.stdout.write(json.dumps({"score": score}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
