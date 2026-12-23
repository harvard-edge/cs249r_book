"""
Watch who waits for and who holds a ``safe_io.locked`` lock, so concurrency
tests can be deterministic instead of timing-based.

Every tito writer takes its lock through ``safe_io.locked``. The probe wraps
it and records, per thread name, "<name> waits" immediately before the thread
tries to acquire, then "<name> holds" and "<name> releases". A test can wait
for ``probe.waiting(name)`` (the contender is about to block) before it lets
the holder go, then assert the order in ``probe.log``.
"""

import threading
from contextlib import contextmanager

from tito.core import safe_io


class LockProbe:
    def __init__(self):
        self.log = []
        self._real = safe_io.locked
        self._waiting = {}
        self._holding = set()
        self._guard = threading.Lock()

    def waiting(self, name: str) -> threading.Event:
        """Set the moment thread ``name`` is about to try for the lock."""
        with self._guard:
            return self._waiting.setdefault(name, threading.Event())

    def holds(self) -> bool:
        """Does the calling thread hold a probed lock right now?"""
        return threading.current_thread().name in self._holding

    @contextmanager
    def locked(self, path):
        name = threading.current_thread().name
        self.log.append(f"{name} waits")
        self.waiting(name).set()
        with self._real(path):
            self.log.append(f"{name} holds")
            self._holding.add(name)
            try:
                yield
            finally:
                self._holding.discard(name)
                self.log.append(f"{name} releases")

    def install(self, monkeypatch, *modules):
        """Route safe_io.locked, and any module that imported it by name, through the probe."""
        monkeypatch.setattr(safe_io, "locked", self.locked)
        for module in modules:
            monkeypatch.setattr(module, "locked", self.locked)
        return self


def run_in_thread(name, target, *args):
    """Start a daemon thread (a deadlock can't keep the test run alive)."""
    thread = threading.Thread(name=name, target=target, args=args, daemon=True)
    thread.start()
    return thread


def finish(*threads, timeout=15):
    for thread in threads:
        thread.join(timeout)
        assert not thread.is_alive(), f"{thread.name} did not finish"
