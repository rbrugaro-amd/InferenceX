#!/usr/bin/env python3
"""Turn a rendered P/D plan's prefill node into one aggregated single-node server (no Mooncake).

Used to reproduce prefill-side offload behaviour on one node: the prefill's env, quantization, drafter and
LMCache tier stay as rendered; the KV connector becomes lmcache_offload alone and decode runs on the same
engine, so CUDA graphs replace eager mode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def set_arg(argv: list[str], flag: str, value: str | None) -> list[str]:
    """Replace ``flag``'s value (``None`` drops the flag, and a value-less flag when ``value`` is "")."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] == flag:
            takes_value = i + 1 < len(argv) and not argv[i + 1].startswith("--")
            i += 2 if takes_value else 1
            continue
        out.append(argv[i])
        i += 1
    if value is None:
        return out
    return out + ([flag] if value == "" else [flag, value])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--conc", required=True, type=int)
    p.add_argument("--spec", required=True, choices=("on", "off"))
    p.add_argument("--lmcache-gib", required=True)
    p.add_argument("--numa-mode", required=True, help="LMCACHE_NUMA_MODE value, or 'unset'")
    p.add_argument("--prefix-cache", required=True, choices=("on", "off"))
    p.add_argument("--extra-inputs", required=True, help="AIPERF_EXTRA_INPUTS JSON, or 'none'")
    p.add_argument("--duration", required=True, help="AgentX profiling seconds")
    a = p.parse_args()

    plan = json.loads(a.plan.read_text())
    node = next(n for n in plan["nodes"] if n["role"] == "prefill")
    argv = set_arg(node["argv"], "--kv-transfer-config", '{"kv_connector":"lmcache_offload","kv_role":"offload"}')
    argv = set_arg(argv, "--enforce-eager", None)
    argv = set_arg(argv, "--max-num-seqs", str(a.conc))
    argv = set_arg(argv, "--level", "3")
    argv = set_arg(argv, "--cudagraph-mode", "FULL")
    argv = set_arg(argv, "--cudagraph-capture-sizes", "[" + ",".join(str(i) for i in range(1, a.conc + 1)) + "]")
    if a.prefix_cache == "off":
        argv = set_arg(argv, "--enable_prefix_caching", None)
        argv = set_arg(argv, "--no-enable_prefix_caching", "")
    if a.spec == "off":
        for flag in ("--method", "--draft-model", "--num-speculative-tokens"):
            argv = set_arg(argv, flag, None)

    env = dict(node["env"])
    env["LMCACHE_MAX_LOCAL_CPU_SIZE"] = a.lmcache_gib
    env.pop("LMCACHE_NUMA_MODE", None)
    if a.numa_mode != "unset":
        env["LMCACHE_NUMA_MODE"] = a.numa_mode

    port = argv[argv.index("--server-port") + 1]
    client = dict(plan["client_env"])
    for key in [k for k in client if k.startswith(("PREFILL_", "DECODE_"))]:
        del client[key]
    spec_on = "--method" in argv
    client.update(
        IS_MULTINODE="false", TP="8", PP_SIZE="1", DCP_SIZE="8", PCP_SIZE="1", EP_SIZE="1", GPU_COUNT="8",
        DP_ATTENTION="false", ROUTER_METADATA="", KV_P2P_TRANSFER="",
        SPEC_DECODING=client["SPEC_DECODING"] if spec_on else "none",
        DURATION=a.duration,
        CONC=str(a.conc),
        CONC_LIST=str(a.conc),
        DISAGG="false",
        AIPERF_SERVER_URL=f"http://localhost:{port}",
        AIPERF_SERVER_METRICS_URLS=f"http://localhost:{port}/metrics",
    )
    client.pop("AIPERF_EXTRA_INPUTS", None)
    if a.extra_inputs != "none":
        client["AIPERF_EXTRA_INPUTS"] = a.extra_inputs
    tag = f"-pc{a.prefix_cache}" + ("" if a.extra_inputs == "none" else "-xin")
    solo = {**plan, "recipe": f"{plan['recipe']}-solo-c{a.conc}-spec{a.spec}-lmc{a.lmcache_gib}-numa{a.numa_mode}{tag}",
            "conc": a.conc, "router": [], "client_env": client,
            "nodes": [{**node, "name": "solo0", "argv": argv, "env": env}],
            "solo": {"front": "solo0", "host": "localhost", "spec": a.spec, "lmcache_gib": a.lmcache_gib, "numa_mode": a.numa_mode, "port": port}}
    a.out.write_text(json.dumps(solo, indent=1) + "\n")
    print(f"solo plan -> {a.out}: {solo['recipe']}")


if __name__ == "__main__":
    main()
