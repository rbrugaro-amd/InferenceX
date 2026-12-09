# Build aiter JIT tune modules in one process (full CPU budget); the tuner's pool workers get ninja -j1.
import sys, time
from aiter.jit.core import get_args_of_build, build_module
for md in sys.argv[1:]:
    t = time.time(); d = get_args_of_build(md)
    build_module(md, d["srcs"], d["flags_extra_cc"], d["flags_extra_hip"], d["blob_gen_cmd"], d["extra_include"],
                 d["extra_ldflags"], d["verbose"], d["is_python_module"], d["is_standalone"], d["torch_exclude"],
                 d.get("third_party", []), d.get("hipify", False),
                 flags_extra_hip_per_source=d.get("flags_extra_hip_per_source", {}))
    print("built", md, round(time.time() - t), "s", flush=True)
