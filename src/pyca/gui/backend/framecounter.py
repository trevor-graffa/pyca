"""Frame rate counter for animations."""

import time


class FrameCounter:
    """Tracks frame count and calculates FPS over intervals."""

    def __init__(self, on_fps_update, fps_interval=3):
        """
        Args:
            on_fps_update: Callback function(fps) called when FPS is calculated
            fps_interval: Seconds between FPS updates
        """
        self._on_fps_update = on_fps_update
        self._fps_interval = fps_interval
        self._count = 0
        self._interval_count = 0
        self._start_time = 0
        self._interval_start_time = 0
        self._last_time = 0

    @property
    def count(self):
        return self._count

    @property
    def fps_interval(self):
        return self._fps_interval

    def start(self):
        """Start or reset the counter."""
        self._count = 0
        self._interval_count = 0
        self._start_time = time.time()
        self._interval_start_time = self._start_time

    def new_frame(self):
        """Record a new frame. Triggers FPS callback if interval elapsed."""
        self._count += 1
        self._interval_count += 1
        self._last_time = time.time()

        if self._last_time >= self._interval_start_time + self._fps_interval:
            elapsed = self._last_time - self._interval_start_time
            fps = self._interval_count / elapsed
            self._on_fps_update(fps)
            self._interval_start_time = self._last_time
            self._interval_count = 0
