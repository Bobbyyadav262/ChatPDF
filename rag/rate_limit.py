"""In-process sliding-window rate limiter.

Used to cap how many questions can be answered with the app owner's API key. It is
per process: with several replicas, each enforces its own limit (use Redis or an API
gateway for a shared limit).
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable


class SlidingWindowLimiter:
    _SWEEP_AT = 10_000  # drop expired keys (e.g. ended sessions) once this many are tracked

    def __init__(self, max_events: int, window_seconds: float, clock: Callable[[], float] = time.monotonic):
        self.max_events = max_events
        self.window_seconds = window_seconds
        self._clock = clock
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def try_acquire(self, key: str) -> bool:
        """Record an event for `key` and return True, or return False if `key` is over the limit."""
        now = self._clock()
        with self._lock:
            if len(self._events) > self._SWEEP_AT:
                self._sweep(now)
            events = self._events[key]
            while events and now - events[0] >= self.window_seconds:
                events.popleft()
            if len(events) >= self.max_events:
                if not events:
                    del self._events[key]  # keep the dict from growing with blocked keys
                return False
            events.append(now)
            return True

    def _sweep(self, now: float) -> None:
        stale = [k for k, ev in self._events.items() if not ev or now - ev[-1] >= self.window_seconds]
        for k in stale:
            del self._events[k]
