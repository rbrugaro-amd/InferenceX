# alloc_pol.py <mode bind|affinity> <node> <alloc.py args...>: apply a per-process NUMA policy, then run alloc.py.
import ctypes, os, runpy, sys
mode, node = sys.argv[1], int(sys.argv[2])
cpus = set()
for part in open(f"/sys/devices/system/node/node{node}/cpulist").read().strip().split(","):
    a, _, b = part.partition("-"); cpus.update(range(int(a), int(b or a) + 1))
if mode == "affinity":
    os.sched_setaffinity(0, cpus)
elif mode == "bind":
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    mask = ctypes.c_ulong(1 << node); MPOL_BIND = 2
    if libc.syscall(238, MPOL_BIND, ctypes.byref(mask), 64) != 0:  # SYS_set_mempolicy (x86_64)
        print("set_mempolicy failed errno", ctypes.get_errno())
sys.argv = ["alloc.py"] + sys.argv[3:]
runpy.run_path(os.path.join(os.path.dirname(__file__), "alloc.py"), run_name="__main__")
