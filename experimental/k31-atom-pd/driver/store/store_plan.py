#!/usr/bin/env python3
"""store_plan.py: build a single-node Mooncake Store plan.json from the LMCache solo plan.

Same engine flags as the solo LMCache run, minus the LMCache connector and its env, minus the drafter, with DCP1
(the Store refuses DCP>1) and the mooncake_store offload connector over per-NIC pools (one master + one owner per
ionic NIC; each TP rank's Store client uses its GPU's NIC, ionic_<gpu>).
"""
import argparse
import json
from pathlib import Path

DROP_ENV = ("LMCACHE_", "OFFLOAD_STATE_CPU_SIZE", "OFFLOAD_GPU_STAGING_CHUNKS", "OFFLOAD_LOOKUP_DEFER_S",
            "ATOM_KV_HIP_GEM_POOL", "ATOM_MOONCAKE_IB_DEVICE_FMT", "ATOM_MOONCAKE_MATCHED_RAILS",
            "ATOM_SPEC_LOSSLESS_SAMPLING", "ATOM_STATE_CHECKPOINT_REFRESH_FIRST_RESTORE", "ATOM_AUTO_NUMA_BIND", "MC_PROTOCOL")


def set_arg(argv, flag, value):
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
    p.add_argument("--ref", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ip", required=True)
    p.add_argument("--port", default="8040")
    p.add_argument("--gmu", default="0.95")
    p.add_argument("--conc", type=int, default=24)
    p.add_argument("--duration", default="1200")
    p.add_argument("--owner-gib", type=int, default=100)
    p.add_argument("--image", required=True)
    p.add_argument("--image-id", required=True)
    p.add_argument("--client-ref", type=Path, help="plan whose client_env is the template (default --ref)")
    a = p.parse_args()

    ref = json.loads(a.ref.read_text())
    node = ref["nodes"][0]
    pools = {f"ionic_{i}": {"master": f"{a.ip}:{26051 + 100 * i}", "metadata": f"http://{a.ip}:{26080 + 100 * i}/metadata"}
             for i in range(8)}
    kvt = {"kv_connector": "mooncake_store", "kv_role": "offload", "kv_connector_extra_config": {
        "mooncake_store.protocol": "rdma",
        "mooncake_store.local_hostname": a.ip,
        "mooncake_store.pools": pools,
        "mooncake_store.rdma_devices": ",".join(f"ionic_{i}" for i in range(8)),
    }}
    argv = list(node["argv"])
    for flag in ("--method", "--draft-model", "--num-speculative-tokens", "--decode-context-parallel-size"):
        argv = set_arg(argv, flag, None)
    argv = set_arg(argv, "--kv-transfer-config", json.dumps(kvt, separators=(",", ":")))
    argv = set_arg(argv, "--server-port", a.port)
    argv = set_arg(argv, "--gpu-memory-utilization", a.gmu)
    argv = set_arg(argv, "--max-num-seqs", str(a.conc))
    argv = set_arg(argv, "--cudagraph-capture-sizes", "[" + ",".join(str(i) for i in range(1, a.conc + 1)) + "]")

    env = {k: v for k, v in node["env"].items() if not k.startswith(DROP_ENV)}
    env.update(MC_NUM_QP_PER_EP="1", MC_MAX_MR_SIZE="1073741824", MC_TCP_BIND_ADDRESS=a.ip, MC_GID_INDEX="1",
               OFFLOAD_LOAD_WORKERS="1",
               # The image defaults to 1 (amdgpu peermem), which these VMs lack: HBM must register through dma-buf.
               MOONCAKE_DISABLE_HIP_DMABUF="0")

    client = dict(json.loads(a.client_ref.read_text())["client_env"] if a.client_ref else ref["client_env"])
    client.update(CONC=str(a.conc), CONC_LIST=str(a.conc), DURATION=a.duration, TP="8", PP_SIZE="1", DCP_SIZE="1", PCP_SIZE="1",
                  EP_SIZE="1", GPU_COUNT="8", DP_ATTENTION="false", IS_MULTINODE="false", DISAGG="false", SPEC_DECODING="none",
                  IMAGE=a.image, RUNNER_TYPE="spur-mi355x", ROUTER_METADATA="", KV_P2P_TRANSFER="",
                  KV_OFFLOADING="dram", KV_OFFLOAD_BACKEND="mooncake", KV_OFFLOAD_BACKEND_METADATA='{"name":"mooncake"}',
                  AIPERF_SERVER_URL=f"http://localhost:{a.port}", AIPERF_SERVER_METRICS_URLS=f"http://localhost:{a.port}/metrics")
    plan = {
        "image": a.image, "image_id": a.image_id, "conc": a.conc, "served_model_name": ref["served_model_name"],
        "recipe": f"kimik3.1-fp4-mi355x-atom-agentx-solo-tp8dcp1-c{a.conc}-specoff-mcstore{8 * a.owner_gib}",
        "nodes": [{"name": "solo0", "role": "agg", "ip": a.ip, "ready": "ready to accept", "env": env, "argv": argv}],
        "store": {"owner_gib": a.owner_gib, "pools": pools,
                  "owners": [{"nic": f"ionic_{i}", "numa": 0 if i < 4 else 1, "port": 26052 + i, "pool": i} for i in range(8)]},
        "client_env": client, "port": a.port,
    }
    a.out.write_text(json.dumps(plan, indent=1) + "\n")
    print(f"plan -> {a.out}")


if __name__ == "__main__":
    main()
