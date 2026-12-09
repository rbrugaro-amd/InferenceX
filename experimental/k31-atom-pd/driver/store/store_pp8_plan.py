#!/usr/bin/env python3
"""store_pp8_plan.py: single-node PP8 x TP1 + DSpark + Mooncake Store plan.json from a rendered P/D plan's prefill.

Takes the endpoints-dspark prefill node of a P/D plan (PP8 x TP1, DSpark drafter, Mooncake producer, no LMCache) and
makes it one aggregated server on one node, as solo_plan.py does, with the mooncake_store offload connector over
per-NIC pools (one master + one owner per ionic NIC, as store_plan.py / store_run.sh). PP stage i runs on GPU i and
its Store client uses ionic_i, so each stage reads and writes its own pool.

--pd-producer keeps the Mooncake P/D producer beside the Store (multi[mooncake kv_producer, mooncake_store offload]),
the production prefill shape. With no decode attached this only checks that both connectors come up together; leave
it off for the serving/AgentX test.
"""
import argparse
import json
from pathlib import Path

# LMCache knobs have no reader on the Store; the rest stay as the P/D prefill ran them.
DROP_ENV = ("LMCACHE_", "OFFLOAD_STATE_CPU_SIZE", "OFFLOAD_GPU_STAGING_CHUNKS")


def set_arg(argv, flag, value):
    """Replace ``flag``'s value (None drops it; "" makes it value-less)."""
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True, type=Path, help="rendered endpoints-dspark P/D plan.json")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ip", required=True)
    p.add_argument("--port", default="8040")
    p.add_argument("--conc", type=int, default=24)
    p.add_argument("--duration", default="1200")
    p.add_argument("--owner-gib", type=int, default=100)
    p.add_argument("--gmu", default=None, help="override --gpu-memory-utilization (default: the prefill's)")
    p.add_argument("--eager", choices=("on", "off"), default="on",
                   help="keep --enforce-eager (default; PP8 aggregated decode has not run with graphs here)")
    p.add_argument("--pd-producer", action="store_true")
    p.add_argument("--chunk-tokens", type=int, default=None, help="mooncake_store.chunk_tokens (default 256)")
    p.add_argument("--client-ref", type=Path, help="plan whose client_env is the template (default --plan)")
    a = p.parse_args()

    plan = json.loads(a.plan.read_text())
    if plan.get("image_profile") != "endpoints-dspark":
        raise SystemExit(f"store_pp8_plan.py: {a.plan} is image_profile {plan.get('image_profile')!r}, want endpoints-dspark")
    node = next(n for n in plan["nodes"] if n["role"] == "prefill")
    argv = list(node["argv"])
    pp = int(argv[argv.index("--pipeline-parallel-size") + 1])
    if pp != 8 or argv[argv.index("-tp") + 1] != "1":
        raise SystemExit("store_pp8_plan.py: the prefill is not PP8 x TP1")
    if "--decode-context-parallel-size" in argv:
        raise SystemExit("store_pp8_plan.py: the Store refuses DCP > 1")
    old_kvc = json.loads(argv[argv.index("--kv-transfer-config") + 1])
    if old_kvc["kv_connector"] != "mooncake":
        raise SystemExit(f"store_pp8_plan.py: prefill connector is {old_kvc['kv_connector']}, want the bare mooncake producer")

    pools = {f"ionic_{i}": {"master": f"{a.ip}:{26051 + 100 * i}", "metadata": f"http://{a.ip}:{26080 + 100 * i}/metadata"}
             for i in range(8)}
    extra = {
        "mooncake_store.protocol": "rdma",
        "mooncake_store.local_hostname": a.ip,
        "mooncake_store.pools": pools,
        "mooncake_store.rdma_devices": ",".join(f"ionic_{i}" for i in range(8)),
    }
    if a.chunk_tokens:
        extra["mooncake_store.chunk_tokens"] = a.chunk_tokens
    store = {"kv_connector": "mooncake_store", "kv_role": "offload", "kv_connector_extra_config": extra}
    if a.pd_producer:
        producer = dict(old_kvc, proxy_ip=a.ip)
        kvc = {"kv_connector": "multi", "connectors": [producer, store]}
    else:
        kvc = store
    argv = set_arg(argv, "--kv-transfer-config", json.dumps(kvc, separators=(",", ":")))
    argv = set_arg(argv, "--server-port", a.port)
    argv = set_arg(argv, "--max-num-seqs", str(a.conc))
    if a.gmu:
        argv = set_arg(argv, "--gpu-memory-utilization", a.gmu)
    if a.eager == "off":
        argv = set_arg(argv, "--enforce-eager", None)
        argv = set_arg(argv, "--level", "3")
        argv = set_arg(argv, "--cudagraph-mode", "FULL")
        argv = set_arg(argv, "--cudagraph-capture-sizes", "[" + ",".join(str(i) for i in range(1, a.conc + 1)) + "]")
    for need in ("--method", "--draft-model", "--enable_prefix_caching", "--index-cache-dtype"):
        if need not in argv:
            raise SystemExit(f"store_pp8_plan.py: the prefill has no {need}")

    env = {k: v for k, v in node["env"].items() if not k.startswith(DROP_ENV)}
    env.update(
        # The Store client refuses any other QP count (`_require_rdma_environment`); it is process-wide, so the
        # P/D producer's engine (when on) runs with one QP per endpoint too.
        MC_NUM_QP_PER_EP="1", MC_MAX_MR_SIZE="1073741824", MC_TCP_BIND_ADDRESS=a.ip, MC_GID_INDEX="1",
        MOONCAKE_DISABLE_HIP_DMABUF="0", OFFLOAD_LOAD_WORKERS="1",
        # Parity with the LMCache prefill: a drafter's own paged pool stays out of the tier. The DSpark window ring
        # is per-request state and rides the KDA checkpoint images either way.
        OFFLOAD_SKIP_DRAFT_PAGES="1",
    )

    client = dict(json.loads(a.client_ref.read_text())["client_env"] if a.client_ref else plan["client_env"])
    for key in [k for k in client if k.startswith(("PREFILL_", "DECODE_"))]:
        del client[key]
    client.update(CONC=str(a.conc), CONC_LIST=str(a.conc), DURATION=a.duration, TP="1", PP_SIZE="8", DCP_SIZE="1",
                  PCP_SIZE="1", EP_SIZE="1", GPU_COUNT="8", DP_ATTENTION="false", IS_MULTINODE="false", DISAGG="false",
                  RUNNER_TYPE="spur-mi355x", ROUTER_METADATA="", KV_P2P_TRANSFER="",
                  KV_OFFLOADING="dram", KV_OFFLOAD_BACKEND="mooncake", KV_OFFLOAD_BACKEND_METADATA='{"name":"mooncake"}',
                  AIPERF_SERVER_URL=f"http://localhost:{a.port}", AIPERF_SERVER_METRICS_URLS=f"http://localhost:{a.port}/metrics")
    tag = "-pdprod" if a.pd_producer else ""
    out = {
        "image_profile": "endpoints-dspark-store", "conc": a.conc, "served_model_name": plan["served_model_name"],
        "recipe": f"kimik3.1-fp4-mi355x-atom-agentx-solo-pp8tp1-c{a.conc}-dspark-mcstore{8 * a.owner_gib}{tag}",
        "nodes": [{"name": "solo0", "role": "agg", "ip": a.ip, "ready": "ready to accept", "env": env, "argv": argv}],
        "store": {"owner_gib": a.owner_gib, "pools": pools,
                  "owners": [{"nic": f"ionic_{i}", "numa": 0 if i < 4 else 1, "port": 26052 + i, "pool": i} for i in range(8)]},
        "client_env": client, "port": a.port, "source_plan": str(a.plan),
    }
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"plan -> {a.out}: {out['recipe']}")


if __name__ == "__main__":
    main()
