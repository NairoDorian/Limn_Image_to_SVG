"""This process's system memory (RAM), for the metrics: what the worker costs the machine besides VRAM.

Windows: GetProcessMemoryInfo (working set now and at its peak, private commit). Linux and macOS:
getrusage's peak resident set. Standard library only.
"""

from __future__ import annotations

import sys

GIB = 2**30


def snapshot() -> dict[str, float]:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE  # 64-bit pseudo-handle, not a C int
        kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return {}
        return {
            "ram_now_gib": round(counters.WorkingSetSize / GIB, 3),
            "ram_peak_gib": round(counters.PeakWorkingSetSize / GIB, 3),
            "ram_private_gib": round(counters.PrivateUsage / GIB, 3),
            "ram_private_peak_gib": round(counters.PeakPagefileUsage / GIB, 3),
        }
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"ram_peak_gib": round(peak / (GIB if sys.platform == "darwin" else GIB / 1024), 3)}
