"""ppbench_plan.py <pd_plan.json> <out.json> <partition|default>: the P/D plan's PP8 prefill as one standalone server
(no KV connector, no prefix caching) for prefill_bench.py; partition sets VLLM_PP_LAYER_PARTITION."""
import json, sys
p = json.load(open(sys.argv[1])); part = sys.argv[3]
n = next(x for x in p["nodes"] if x["role"] == "prefill"); a = list(n["argv"])
def drop(flag):
    if flag in a:
        i = a.index(flag); del a[i:i + (2 if i + 1 < len(a) and not a[i + 1].startswith("--") else 1)]
drop("--kv-transfer-config"); drop("--enable_prefix_caching"); a += ["--no-enable_prefix_caching"]
env = dict(n["env"])
for k in [k for k in env if k.startswith(("LMCACHE_", "OFFLOAD_", "MC_", "MOONCAKE"))]: env.pop(k)
if part != "default": env["VLLM_PP_LAYER_PARTITION"] = part
q = {**p, "recipe": p["recipe"] + "-ppbench-" + part.replace(",", "_"), "router": [], "nodes": [{**n, "name": "prefill0", "argv": a, "env": env}]}
json.dump(q, open(sys.argv[2], "w"), indent=1); print("plan", sys.argv[2], part)
