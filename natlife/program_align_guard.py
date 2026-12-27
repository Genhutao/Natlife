"""Small resource guard, intentionally independent of PyTorch and the courses."""

import ctypes
import os


def available_mib():
    if os.name != "nt":
        return None

    class Status(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            ("physical", ctypes.c_ulonglong),
            ("free_physical", ctypes.c_ulonglong),
            ("commit", ctypes.c_ulonglong),
            ("free_commit", ctypes.c_ulonglong),
            ("virtual", ctypes.c_ulonglong),
            ("free_virtual", ctypes.c_ulonglong),
            ("extended", ctypes.c_ulonglong),
        ]

    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status.free_commit // (1024 * 1024)


def guard(extra=192):
    """Keep an additional cushion above the 8 GiB Windows commitment reserve."""
    free = available_mib()
    if free is not None and free < 8192 + extra:
        raise MemoryError(
            f"free commit {free} MiB, reserve plus headroom {8192 + extra} MiB"
        )
    return free


def configure():
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    guard(1152)
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
