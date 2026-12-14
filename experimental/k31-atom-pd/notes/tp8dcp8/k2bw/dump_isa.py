"""dump_isa.py <out_dir> <rows...>: compile K2 builds (w8, nb 2, the env's K2 options) and write each code object's
disassembly (llvm-objdump) to <out_dir>/k2_s<rows>.s. Run in the nightly image with the tree over /app/ATOM/atom."""
import os, subprocess, sys
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
from atom.models.kimi_k3.mono.kernels import layer as k2
try:
    from atom.models.kimi_k3.mono.build_plan import k2_options
except ImportError:  # a tree without the options (r2c)
    k2_options = dict
from atom.mono.runtime import kernels
from atom.mono.runtime.code_objects import launcher_code_objects
from atom.mono.runtime.compile import compile_kernels, kernel_resources
for s in [int(x) for x in sys.argv[2:]]:
    key = k2.K2Build(tokens=s, nblocks=2, w8=True, **k2_options())
    launcher = kernels.launcher(key)
    compile_kernels([(launcher, kernels.abi(key))])
    for i, elf in enumerate(launcher_code_objects(launcher)):
        p = f"{out}/k2_s{s}_{i}.co"; open(p, "wb").write(elf)
        dis = subprocess.run(["/opt/rocm/llvm/bin/llvm-objdump", "-d", "--mcpu=gfx950", p], capture_output=True, text=True).stdout
        open(f"{out}/k2_s{s}_{i}.s", "w").write(dis)
        import hashlib
        print(s, i, kernel_resources(elf), len(dis.splitlines()), "lines", "sha256", hashlib.sha256(elf).hexdigest()[:16])
