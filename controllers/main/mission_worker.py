"""Run model inference away from Webots' time-stepped control thread."""

from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty
from threading import Lock


class MissionWorker:
    def __init__(self, planner):
        self._planner = planner
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rover-ai")
        self._results = Queue()
        self._lock = Lock()
        self._generation = 0
        self._closed = False

    def submit(self, kind, *args, **kwargs):
        with self._lock:
            if self._closed:
                raise RuntimeError("mission worker is closed")
            self._generation += 1
            generation = self._generation
        function = getattr(self._planner, "interpret_mission" if kind == "interpret" else "plan")

        def run():
            try:
                result = function(*args, **kwargs)
                self._results.put((generation, kind, result, None))
            except Exception as error:  # surfaced on the control thread
                self._results.put((generation, kind, None, error))

        self._executor.submit(run)
        return generation

    def cancel_pending(self):
        """Make an in-flight result stale; it cannot restart a stopped rover."""
        with self._lock:
            if self._closed:
                return
            self._generation += 1

    def poll(self):
        try:
            generation, kind, result, error = self._results.get_nowait()
        except Empty:
            return None
        with self._lock:
            if generation != self._generation:
                return None
        return kind, result, error

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
        # Join inference before Webots tears down native torch/OpenCV state.
        self._executor.shutdown(wait=True, cancel_futures=True)
