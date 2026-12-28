"""Local image and atomic output helpers for corpus preparation."""
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from PIL import Image, ImageOps


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


@contextmanager
def atomic_output(path):
    # Private sibling files keep concurrent writers from truncating another shard's output.
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        yield tmp
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.01 * 2**attempt)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_text(path, text):
    with atomic_output(path) as tmp:
        Path(tmp).write_text(text, encoding="utf-8", newline="\n")


def check_failures(done, failed, *, final=False):
    if failed > max(10, .01 * (done + failed)) or (final and failed and not done):
        raise SystemExit(f"aborting: {failed} failures against {done} newly cached examples")
