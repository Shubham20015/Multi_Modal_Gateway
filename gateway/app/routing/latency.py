"""Rolling latency statistics for the ``lowest_latency`` routing strategy.

``RollingLatencyStats`` implements the synchronous
:class:`~app.core.interfaces.LatencyStats` Protocol with one bounded deque per
model. Percentiles use nearest-rank selection over the current window, so a
single very slow call ages out without permanently distorting the estimate.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import TYPE_CHECKING

from app.core.interfaces import LatencyStats

__all__ = ["RollingLatencyStats"]


class RollingLatencyStats:
    """Per-model rolling p50/p95 over the last ``window_size`` samples.

    Args:
        window_size: maximum samples retained per model.
    """

    def __init__(self, window_size: int = 100) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self._window_size = window_size
        self._samples: dict[str, deque[int]] = {}
        self._lock = threading.Lock()

    def record(self, model: str, latency_ms: int) -> None:
        """Record one observed latency."""
        if latency_ms < 0:
            raise ValueError("latency_ms must be non-negative")
        with self._lock:
            samples = self._samples.get(model)
            if samples is None:
                samples = deque(maxlen=self._window_size)
                self._samples[model] = samples
            samples.append(latency_ms)

    def p50(self, model: str) -> float | None:
        """Return the rolling median, or ``None`` without data."""
        return self._percentile(model, 50)

    def p95(self, model: str) -> float | None:
        """Return the rolling 95th percentile, or ``None`` without data."""
        return self._percentile(model, 95)

    def _percentile(self, model: str, percentile: int) -> float | None:
        with self._lock:
            samples = self._samples.get(model)
            if not samples:
                return None
            ordered = sorted(samples)

        # Nearest-rank percentile: the smallest sample at or above p.
        index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
        return float(ordered[index])


if TYPE_CHECKING:
    _stats: LatencyStats = RollingLatencyStats()
