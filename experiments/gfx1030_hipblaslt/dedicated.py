"""Sample Windows dedicated GPU memory for a child process via PDH."""

import ctypes as c
from ctypes import wintypes as w


class Value(c.Structure):
    _fields_ = [("status", w.DWORD), ("large", c.c_int64)]


class Item(c.Structure):
    _fields_ = [("name", w.LPWSTR), ("value", Value)]


class DedicatedMemory:
    def __init__(self, pid):
        self.prefixes = (f"pid_{pid}_",)
        self.query, self.counter = w.HANDLE(), w.HANDLE()
        self.pdh = c.WinDLL("pdh")
        if self.pdh.PdhOpenQueryW(None, 0, c.byref(self.query)):
            raise OSError("PdhOpenQueryW failed")
        path = r"\GPU Process Memory(*)\Dedicated Usage"
        if self.pdh.PdhAddEnglishCounterW(self.query, path, 0, c.byref(self.counter)):
            self.close()
            raise OSError("GPU Process Memory counter unavailable")

    def set_pids(self, *pids):
        self.prefixes = tuple(f"pid_{p}_" for p in dict.fromkeys(pids))

    def close(self):
        self.pdh.PdhCloseQuery(self.query)

    def read(self):
        if self.pdh.PdhCollectQueryData(self.query):
            return None
        size, count = w.DWORD(), w.DWORD()
        read = self.pdh.PdhGetFormattedCounterArrayW
        args = self.counter, 0x400, c.byref(size), c.byref(count)
        read(*args, None)
        if not size.value:
            return None
        buf = c.create_string_buffer(size.value)
        if read(*args, buf):
            return None
        data = c.cast(buf, c.POINTER(Item))
        values = [data[i].value.large for i in range(count.value)
                  if data[i].name.startswith(self.prefixes) and data[i].value.status in (0, 1)]
        return sum(values) if values else None
