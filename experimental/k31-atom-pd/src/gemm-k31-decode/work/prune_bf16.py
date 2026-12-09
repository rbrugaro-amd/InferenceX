# prune_bf16.py: write gemm_a16w16_tune_pruned.py next to the stock tuner with the FlyDSL bf16 catalog filtered to the
# kernel names in $FLYDSL_ALLOW (one per line): the full catalog is 7k-48k kernels per shape (days of JIT compiles).
import re
src = "/app/aiter-test/csrc/gemm_a16w16/gemm_a16w16_tune.py"
s = open(src).read()
anchor = "    catalog = [\n        (idx, name, dict(kernels[name])) for idx, name in enumerate(sorted(kernels))\n    ]\n"
assert anchor in s
s = s.replace(anchor, anchor + "    _allow = os.environ.get('FLYDSL_ALLOW')\n    if _allow:\n        _names = set(l.strip() for l in open(_allow) if l.strip())\n        catalog = [c for c in catalog if c[1] in _names]\n")
open(src.replace(".py", "_pruned.py"), "w").write(s); print("ok")
w = open("/app/aiter-test/csrc/gemm_a16w16/gemm_tuner.py").read()
assert "from gemm_a16w16_tune import" in w
open("/app/aiter-test/csrc/gemm_a16w16/gemm_tuner_pruned.py", "w").write(w.replace("gemm_a16w16_tune.py", "gemm_a16w16_tune_pruned.py").replace("from gemm_a16w16_tune import", "from gemm_a16w16_tune_pruned import")); print("wrapper ok")
