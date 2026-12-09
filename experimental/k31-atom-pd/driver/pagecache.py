#!/usr/bin/env python3
"""pagecache.py <dir> [glob]: bytes of the matching files resident in this host's page cache (mincore)."""

import ctypes
import glob
import mmap
import os
import sys

libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
PAGE = os.sysconf("SC_PAGE_SIZE")
resident = total = 0
for path in sorted(glob.glob(os.path.join(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "*.safetensors"))):
    size = os.path.getsize(path)
    total += size
    if not size:
        continue
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, ctypes.c_size_t(size), mmap.PROT_READ, mmap.MAP_SHARED, fd, ctypes.c_long(0))
        pages = (size + PAGE - 1) // PAGE
        vec = (ctypes.c_ubyte * pages)()
        if libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec) != 0:
            sys.exit(f"mincore failed: {os.strerror(ctypes.get_errno())}")
        resident += bytes(vec).count(b"\x01") * PAGE
        libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))
    finally:
        os.close(fd)
print(f"{os.uname().nodename}: {resident / 1e9:.0f} / {total / 1e9:.0f} GB resident")
