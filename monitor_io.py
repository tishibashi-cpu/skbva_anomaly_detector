"""Local POSIX coordination for detector, publisher and label queue."""

import contextlib
import fcntl
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "runtime_ccg"


def prepare_data():
    DATA.mkdir(exist_ok=True)
    for pattern in ("*.sh", "*.h5", "sms_*.txt", "ALL_SDM_*", "No_*.png"):
        for src in (ROOT / "legacy").glob(pattern):
            dst = DATA / src.name
            if not dst.exists():
                try:
                    dst.symlink_to(src)
                except FileExistsError:
                    if not dst.exists():
                        raise
    return DATA


@contextlib.contextmanager
def locked(path):
    with open(str(path) + ".lock", "a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


@contextlib.contextmanager
def atomic(path, binary=False):
    with tempfile.NamedTemporaryFile(
        mode="wb" if binary else "w",
        encoding=None if binary else "utf-8",
        dir=Path(path).parent,
        delete=False,
    ) as stream:
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(stream.name, path)
        finally:
            if os.path.exists(stream.name):
                os.unlink(stream.name)


def publish(path, obj, default=None):
    with atomic(path) as stream:
        json.dump(
            obj, stream, ensure_ascii=False, indent=1, allow_nan=False, default=default
        )


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
