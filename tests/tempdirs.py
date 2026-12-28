"""Temporary test fixtures on filesystems with delayed Windows handle release."""
import tempfile
import time


class TemporaryDirectory(tempfile.TemporaryDirectory):
    def cleanup(self):
        for attempt in range(6):
            try:
                return super().cleanup()
            except OSError as exc:
                if getattr(exc, "winerror", None) != 145 or attempt == 5:
                    raise
                time.sleep(0.02 * 2**attempt)
