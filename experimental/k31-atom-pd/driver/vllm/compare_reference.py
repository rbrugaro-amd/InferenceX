#!/usr/bin/env python3
"""compare_reference.py <plan.json> <reference_dir> [out.md]: every arg and env var the reference run (id 448908)
actually launched, against what the rendered Spur plan launches. Reference values come from srtctl's own log
(sweep_55945.log "Env:" / "Command:" lines per worker and the vllm-router start line) and the resolved config.yaml
(UMBP services). The reference files are untrusted downloaded text: they are only parsed, never executed.

Status column: same | spur (site substitution: IPs, NIC/RDMA names, paths) | kit (addition for profiling) |
DIFF (anything else; must be explained in the setup note) | missing (in the reference, not in the kit) | extra.
"""

import json
import re
import shlex
import sys
from pathlib import Path

import yaml

plan = json.loads(Path(sys.argv[1]).read_text())
ref = Path(sys.argv[2])
out = Path(sys.argv[3]) if len(sys.argv) > 3 else None
log = (ref / "sweep_55945.log").read_text(errors="replace").splitlines()

SPUR_KEYS = {"GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA", "HEAD_NODE_IP", "IBDEVICES", "UMBP_MASTER_ADDRESS",
             "UMBP_NODE_ID", "UMBP_NODE_ADDRESS", "UMBP_IO_ENGINE_HOST", "MORI_RDMA_DEVICES", "MORI_IB_GID_INDEX"}
KIT_KEYS = {"VLLM_TORCH_PROFILER_DIR", "--profiler-config"}
# Declared deviations (override YAML comments explain why); reported, not refused.
DEVIATION_KEYS = {"UMBP_DRAM_CAPACITY", "UMBP_DRAM_NUMA_NODE"}


def workers():
    """(role index, env dict, argv list) for each 'Starting <role> worker' block, in log order."""
    found = []
    for i, line in enumerate(log):
        m = re.search(r"Starting (prefill|decode) worker (\d+) on", line)
        if not m:
            continue
        env_line = next(l for l in log[i + 1:i + 4] if "[INFO] Env: " in l)
        cmd_line = next(l for l in log[i + 1:i + 4] if "[INFO] Command: " in l)
        env = dict(kv.split("=", 1) for kv in env_line.split("[INFO] Env: ", 1)[1].split(" ") if "=" in kv)
        argv = shlex.split(cmd_line.split("[INFO] Command: ", 1)[1])
        found.append((f"{m.group(1)}{m.group(2)}", env, argv))
    return found


def args_of(argv):
    """--flag value pairs (bare flags -> True) after 'vllm serve <model>'."""
    out, i = {"<model>": argv[2]}, 3
    while i < len(argv):
        key = argv[i]
        if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            out[key] = argv[i + 1]; i += 2
        else:
            out[key] = True; i += 1
    return out


def norm(key, value):
    """Compare JSON payloads structurally; mask the fields that are site facts."""
    if isinstance(value, str) and value[:1] in "{[":
        try:
            value = json.loads(value)
        except ValueError:
            return value
    if key == "--kv-transfer-config":
        for c in value["kv_connector_extra_config"]["connectors"]:
            for f in ("proxy_ip", "host_ip"):
                c["kv_connector_extra_config"].pop(f, None)
    if key == "--speculative-config":
        value = dict(value, model="<draft>")
    return value


rows = []


def row(section, key, rv, kv):
    if rv == kv:
        status = "same"
    elif key in SPUR_KEYS:
        status = "spur"
    elif key in DEVIATION_KEYS:
        status = "DEVIATION"
    elif key in KIT_KEYS:
        status = "kit"
    elif rv is None:
        status = "extra"
    elif kv is None:
        status = "missing"
    elif key in SPUR_KEYS or key in ("<model>", "--speculative-config", "--kv-transfer-config"):
        status = "spur" if norm(key, rv) == norm(key, kv) or key in SPUR_KEYS or key == "<model>" else "DIFF"
    else:
        status = "DIFF"
    rows.append((section, key, rv, kv, status))


plan_nodes = {n["name"]: n for n in plan["nodes"]}
# srtctl starts decode workers on the head's log order: prefill0, decode0, decode1.
for name, renv, rargv in workers():
    node = plan_nodes[name]
    kargs, rargs = args_of(node["argv"]), args_of(rargv)
    for key in sorted(set(rargs) | set(kargs)):
        row(f"{name} arg", key, rargs.get(key), kargs.get(key))
    for key in sorted(set(renv) | set(node["env"])):
        row(f"{name} env", key, renv.get(key), node["env"].get(key))

router_line = next(l for l in log if "Starting vllm-router 0 on" in l)
rr = shlex.split(router_line.split(": ", 1)[1])
row("router", "argv", " ".join(rr), " ".join(plan["router"]["argv"]))

cfg = yaml.safe_load((ref / "config.yaml").read_text())
for svc in cfg["services"]:
    mine = [s for s in plan["services"] if s["name"] == svc["name"]][0]
    row(svc["name"], "command", " ".join(svc["command"]), " ".join(mine["argv"]))
    for key in sorted(set(svc["env"]) | set(mine["env"])):
        rv = svc["env"].get(key)
        rv = None if rv is None else str(rv)
        kv = mine["env"].get(key)
        if rv is not None and "{" in rv and kv is not None:
            rows.append((svc["name"] + " env", key, rv, kv, "spur"))
        else:
            row(svc["name"] + " env", key, rv, kv)

def short(v):
    s = json.dumps(v) if not isinstance(v, str) else v
    return (s[:117] + "...") if len(s) > 120 else s

lines = ["| where | key | reference (448908) | Spur kit | status |", "|---|---|---|---|---|"]
for section, key, rv, kv, status in rows:
    lines.append(f"| {section} | `{key}` | `{short(rv)}` | `{short(kv)}` | {status} |".replace("``", "-"))
counts = {}
for r in rows:
    counts[r[4]] = counts.get(r[4], 0) + 1
lines.append("")
lines.append("Totals: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
text = "\n".join(lines) + "\n"
if out:
    out.write_text(text)
print("\n".join(l for l in lines if not l.endswith("| same |")))
