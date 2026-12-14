import os
import sys

from aiter.jit import core

for md in sys.argv[1:]:
    so = os.path.join(os.path.dirname(core.__file__), f"{md}.so")
    if os.path.exists(so):
        os.remove(so)
    a = core.get_args_of_build(md)
    core.build_module(
        md_name=md,
        srcs=a["srcs"],
        flags_extra_cc=list(a["flags_extra_cc"]) + ["-DPREBUILD_KERNELS=1"],
        flags_extra_hip=list(a["flags_extra_hip"]) + ["-DPREBUILD_KERNELS=1"],
        flags_extra_hip_per_source=a.get("flags_extra_hip_per_source", {}),
        blob_gen_cmd=a["blob_gen_cmd"],
        extra_include=a["extra_include"],
        extra_ldflags=a.get("extra_ldflags"),
        verbose=False,
        is_python_module=True,
        is_standalone=False,
        torch_exclude=a.get("torch_exclude", False),
        third_party=a["third_party"],
    )
    assert os.path.exists(so), f"{so} was not built"
    print("prebuilt", so)
