#!/usr/bin/env python3
"""Turn a rendered P/D plan's multi-node DP decode into a standalone server (no P/D connector).

Used to validate the DP-attention + EP decode stack on its own: same image, overlays, env and engine args as the
decode in the plan, minus the Mooncake consumer; rank 0 serves HTTP and does its own prefill.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from solo_plan import set_arg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--conc", required=True, type=int)
    a = p.parse_args()

    plan = json.loads(a.plan.read_text())
    nodes = []
    for node in (n for n in plan["nodes"] if n["role"] == "decode"):
        env = dict(node["env"])
        # A standalone instance prefills its own prompts (the P/D decode turns this off as it only receives KV).
        env["ATOM_USE_FLYDSL_FP8_PREFILL_ATTN"] = "1"
        nodes.append({**node, "argv": set_arg(node["argv"], "--kv-transfer-config", None), "env": env})
    front = nodes[0]
    port = front["argv"][front["argv"].index("--server-port") + 1]
    client = {k: v for k, v in plan["client_env"].items() if not k.startswith(("PREFILL_", "DECODE_"))}
    client.update(
        IS_MULTINODE="false", TP="16", PP_SIZE="1", DCP_SIZE="1", PCP_SIZE="1", EP_SIZE="16", GPU_COUNT="16",
        DP_ATTENTION="true", ROUTER_METADATA="", KV_P2P_TRANSFER="", KV_OFFLOADING="none", KV_OFFLOAD_BACKEND="",
        KV_OFFLOAD_BACKEND_METADATA="", SPEC_DECODING=client["SPEC_DECODING"] if "--method" in front["argv"] else "none",
        CONC=str(a.conc), CONC_LIST=str(a.conc), DISAGG="false",
        AIPERF_SERVER_URL=f"http://{front['ip']}:{port}", AIPERF_SERVER_METRICS_URLS=f"http://{front['ip']}:{port}/metrics",
    )
    out = {**plan, "recipe": f"{plan['recipe']}-dpsolo-c{a.conc}", "conc": a.conc, "router": [], "client_env": client,
           "nodes": nodes, "solo": {"front": front["name"], "host": front["ip"], "port": port}}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"dp-solo plan -> {a.out}: {out['recipe']} on {[n['ip'] for n in nodes]}")


if __name__ == "__main__":
    main()
