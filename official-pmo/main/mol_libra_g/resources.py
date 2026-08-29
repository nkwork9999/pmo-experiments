"""Low-overhead wall-time, RSS and swap monitoring."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import psutil


class ResourceMonitor:
    def __init__(self, output_path: str | Path, interval_seconds: float = 1.0):
        self.output_path = Path(output_path)
        self.interval_seconds = float(interval_seconds)
        self.process = psutil.Process()
        self.started_wall = 0.0
        self.started_cpu = 0.0
        self.started_swap = 0
        self.peak_rss = 0
        self.peak_swap = 0
        self.peak_swap_delta = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        while not self._stop.is_set():
            try:
                self.peak_rss = max(
                    self.peak_rss, int(self.process.memory_info().rss)
                )
                self.peak_swap = max(
                    self.peak_swap, int(psutil.swap_memory().used)
                )
                self.peak_swap_delta = max(
                    self.peak_swap_delta,
                    max(0, int(psutil.swap_memory().used) - self.started_swap),
                )
                self.samples += 1
            except (psutil.Error, OSError):
                pass
            self._stop.wait(self.interval_seconds)

    def start(self) -> "ResourceMonitor":
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.started_wall = time.perf_counter()
        self.started_cpu = time.process_time()
        self.started_swap = int(psutil.swap_memory().used)
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def snapshot(self) -> dict[str, float | int]:
        current_swap = int(psutil.swap_memory().used)
        return {
            "wall_seconds": time.perf_counter() - self.started_wall,
            "cpu_seconds": time.process_time() - self.started_cpu,
            "current_rss_bytes": int(self.process.memory_info().rss),
            "peak_rss_bytes": int(self.peak_rss),
            "initial_system_swap_bytes": int(self.started_swap),
            "current_system_swap_bytes": current_swap,
            "current_system_swap_delta_bytes": current_swap - self.started_swap,
            "peak_system_swap_bytes": int(self.peak_swap),
            "peak_system_swap_delta_bytes": int(self.peak_swap_delta),
            "monitor_samples": int(self.samples),
        }

    def stop(self, extra: dict | None = None) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        payload = self.snapshot()
        if extra:
            payload.update(extra)
        temporary = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.output_path)
        return payload
