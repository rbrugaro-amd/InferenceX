#!/usr/bin/env python3
"""solo_prefill_plan.py: a rendered TP8/DCP8 P/D plan's prefill as the profile's "solo-graphs" server.

Same recipe as runs/20261210T0420Z_k31-tp8dcp8-solo-graphs-profile (notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md
section 0): prefill0's argv/env without the KV connector and without --enforce-eager, plus the decode's graph settings
(--cudagraph-capture-sizes [1..16] --cudagraph-mode FULL --level 3), --max-num-seqs 16, HSA_NO_SCRATCH_RECLAIM=1.
Adds the `solo` block driver/solo_arm.sh reads, so the stock arm (stall gate, GSM8K, no client) drives it.

--real-al drops --spec-decode-acceptance-length (real DSpark acceptance, for the GSM8K gates); --env K=V and
--arg FLAG[=VALUE] add server env / argv (an empty VALUE adds a value-less flag); --profile-dir sets
ATOM_TORCH_PROFILER_DIR (inside the container) for prefill_profile_bench.py's profile phase.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/shared_nfs/rbrugaro/infx_k31_atom/driver")
from solo_plan import set_arg

GRAPH_SIZES = "[" + ",".join(str(i) for i in range(1, 17)) + "]"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True, type=Path, help="rendered P/D plan.json")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--real-al", action="store_true")
    p.add_argument("--env", action="append", default=[], metavar="K=V")
    p.add_argument("--arg", action="append", default=[], metavar="FLAG[=VALUE]")
    p.add_argument("--profile-dir", default=None)
    a = p.parse_args()

    plan = json.loads(a.plan.read_text())
    node = next(n for n in plan["nodes"] if n["role"] == "prefill")
    argv = set_arg(node["argv"], "--kv-transfer-config", None)
    argv = set_arg(argv, "--enforce-eager", None)
    argv = set_arg(argv, "--max-num-seqs", "16")
    argv = set_arg(argv, "--cudagraph-capture-sizes", GRAPH_SIZES)
    argv = set_arg(argv, "--cudagraph-mode", "FULL")
    argv = set_arg(argv, "--level", "3")
    if a.real_al:
        argv = set_arg(argv, "--spec-decode-acceptance-length", None)
    for item in a.arg:
        flag, _, value = item.partition("=")
        argv = set_arg(argv, flag, value)
    env = dict(node["env"], HSA_NO_SCRATCH_RECLAIM="1")
    if a.profile_dir:
        env["ATOM_TORCH_PROFILER_DIR"] = a.profile_dir
    for item in a.env:
        k, _, v = item.partition("=")
        env[k] = v
    port = argv[argv.index("--server-port") + 1]
    tag = "-realal" if a.real_al else ""
    out = {
        **plan,
        "recipe": f"{plan['recipe']}-solo-prefill{tag}",
        "synthetic_al": "off" if a.real_al else plan.get("synthetic_al"),
        "router": [],
        "nodes": [{**node, "name": "solo0", "argv": argv, "env": env}],
        "solo": {"front": "solo0", "host": "localhost", "port": port},
    }
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"solo prefill plan -> {a.out}: {out['recipe']} on {node['ip']}")


if __name__ == "__main__":
    main()
