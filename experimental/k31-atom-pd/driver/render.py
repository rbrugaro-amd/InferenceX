#!/usr/bin/env python3
"""Render one InferenceX ATOM disagg recipe point into the per-node launch plan the Spur driver runs.

Engine flags follow srtctl's ATOM backend (utils/srt-slurm/src/srtctl/backends/atom.py): recipe keys become
``--key`` verbatim, ``true`` becomes a bare flag, ``false``/``null`` are dropped, and Mooncake is the first KV
connector ahead of the role's ``extra-kv-connectors``. The DP16 decode spans two nodes, which srtctl does not
launch, so each decode node gets its own DP rank arguments here.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import yaml


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def cli(config: dict) -> list[str]:
    args: list[str] = []
    for key, value in sorted(config.items()):
        flag = f"--{key}"
        if value is True:
            args.append(flag)
        elif value is False or value is None:
            continue
        elif isinstance(value, list):
            args += [flag, *(str(v) for v in value)]
        else:
            args += [flag, str(value)]
    return args


def kv_config(role: str, ip: str, port: int, extras: list[dict]) -> str:
    mooncake = {
        "kv_connector": "mooncake",
        "protocol": "rdma",
        "proxy_ip": ip,
        "handshake_port": port,
        "kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
    }
    connectors = [mooncake, *extras]
    payload = connectors[0] if len(connectors) == 1 else {"kv_connector": "multi", "connectors": connectors}
    return json.dumps(payload, separators=(",", ":"))


def envs(env: dict) -> dict:
    """A role's env with keys an override set to null removed."""
    return {k: str(v) for k, v in env.items() if v is not None}


def need(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"render.py: {name} is required")
    return value


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config-key", required=True)
    p.add_argument("--srt-recipe", required=True, help="the search-space point's recipe override, e.g. override_1p3d_tp8_c48")
    p.add_argument("--prefill-ips", required=True, help="space-separated, one per prefill worker")
    p.add_argument("--decode-ips", required=True, help="space-separated: rank0 node then rank1 node")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--synthetic-al", required=True, choices=("golden", "off"),
                   help="golden: pin acceptance to InferenceX's golden AL, as AgentX throughput runs do; off: real verification")
    p.add_argument("--image-profile", required=True, choices=("endpoints", "endpoints-dspark", "nightly1204"))
    p.add_argument("--local-override", required=True, help="workspace YAML merged over the recipe point, or 'none'")
    a = p.parse_args()

    repo = Path(need("INFX_REPO"))
    master = yaml.safe_load((repo / "configs/amd-master.yaml").read_text())[a.config_key]
    space = master["scenarios"]["agentic-coding"][0]["search-space"]
    points = [pt for pt in space if pt["srt-recipe"].split(":")[1] == a.srt_recipe]
    if len(points) != 1 or len(points[0]["conc-list"]) != 1:
        sys.exit(f"render.py: expected one search-space point with one concurrency for {a.srt_recipe}")
    point = points[0]
    conc = point["conc-list"][0]
    recipe_file, override = point["srt-recipe"].split(":")
    recipe_doc = yaml.safe_load((repo / "benchmarks/multi_node/srt-slurm-recipes" / master["srt-recipe-dir"] / recipe_file).read_text())
    recipe = merge(recipe_doc["base"], recipe_doc[override])
    local = None
    duration = "3600"
    if a.local_override != "none":
        local = yaml.safe_load(Path(a.local_override).read_text())
        # A local override may change the client concurrency (`conc: 64`); the search-space point's is the default.
        conc = local.pop("conc", conc)
        duration = str(local.pop("duration", 3600))
        # ... and the CPU tier the client metadata names (`kv-offload-backend: {name: mooncake}`).
        point = {**point, "kv-offload-backend": local.pop("kv-offload-backend", point.get("kv-offload-backend"))}
        recipe = merge(recipe, local)

    model_map = dict(kv.split("=", 1) for kv in need("MODEL_MAP").split())
    prefill_ips, decode_ips = a.prefill_ips.split(), a.decode_ips.split()
    roles = recipe["roles"]
    # The same selection as infx/srt_slurm/synthetic_acceptance.py for engine "atom".
    synthetic_al = None
    spec_args = roles["decode"]["args"]
    if a.synthetic_al == "golden" and spec_args.get("method"):
        sys.path.insert(0, str(repo))
        from infx.golden_al_distribution import golden_length

        spec = {"method": str(spec_args["method"]).lower(), "num_speculative_tokens": spec_args["num-speculative-tokens"],
                "model": spec_args.get("draft-model", "")}
        if spec["method"] == "dspark":
            spec["draft_sample_method"] = "probabilistic"
        synthetic_al = golden_length(master["model-prefix"], spec, "thinking_on")
        for role in ("prefill", "decode"):
            roles[role]["args"]["spec-decode-acceptance-length"] = synthetic_al
            # ATOM refuses lossless sampling with synthetic acceptance: the forced acceptance replaces the verify.
            roles[role].get("env", {}).pop("ATOM_SPEC_LOSSLESS_SAMPLING", None)
    if len(prefill_ips) != roles["prefill"]["nodes"] or (local is None and len(prefill_ips) != point["prefill"]["num-worker"]):
        sys.exit("render.py: prefill IP count does not match the recipe")
    if len(decode_ips) != roles["decode"]["nodes"]:
        sys.exit("render.py: decode IP count does not match the recipe")
    # A DP-attention decode with data-parallel-size N is one instance over N nodes; otherwise each node is a worker.
    dp_nodes = int(roles["decode"]["args"].get("data-parallel-size") or 1)
    if dp_nodes > 1 and len(decode_ips) != dp_nodes:
        sys.exit("render.py: a multi-node DP decode needs one node per data-parallel rank group")
    decode_fronts = decode_ips[:1] if dp_nodes > 1 else decode_ips

    hs = int(need("HANDSHAKE_PORT"))
    nodes = []
    for i, ip in enumerate(prefill_ips):
        cfg = copy.deepcopy(roles["prefill"]["args"])
        extras = cfg.pop("extra-kv-connectors", [])
        if cfg.get("draft-model"):
            cfg["draft-model"] = model_map[cfg["draft-model"]]
        stages = int(cfg.get("pipeline-parallel-size") or 1)
        argv = ["--model", need("MODEL_PATH"), "--host", "0.0.0.0", "--server-port", need("PREFILL_PORT"),
                "-tp", str(8 // stages), "--kv-transfer-config", kv_config("prefill", ip, hs, extras), *cli(cfg)]
        nodes.append({"name": f"prefill{i}", "role": "prefill", "ip": ip, "ready": "ready to accept",
                      "env": envs(roles["prefill"]["env"]), "argv": argv})
    for rank, ip in enumerate(decode_ips):
        cfg = copy.deepcopy(roles["decode"]["args"])
        extras = cfg.pop("extra-kv-connectors", [])
        if cfg.get("draft-model"):
            cfg["draft-model"] = model_map[cfg["draft-model"]]
        argv = ["--model", need("MODEL_PATH"), "--host", "0.0.0.0", "--server-port", need("DECODE_PORT"),
                "-tp", "8", "--kv-transfer-config", kv_config("decode", ip, hs, extras)]
        ready = "ready to accept"
        if dp_nodes > 1:
            argv += ["--data-parallel-rank", str(rank), "--data-parallel-master-ip", decode_ips[0],
                     "--data-parallel-master-port", need("DP_MASTER_PORT"), "--data-parallel-base-port", need("DP_BASE_PORT")]
            if rank > 0:
                ready = "worker node for global DP ranks"
        argv += cli(cfg)
        nodes.append({"name": f"decode{rank}", "role": "decode", "ip": ip, "ready": ready,
                      "env": envs(roles["decode"]["env"]), "argv": argv})

    router = ["atomesh", "launch", "--host", "0.0.0.0", "--port", need("ROUTER_PORT"), "--pd-disaggregation"]
    for ip in prefill_ips:
        router += ["--prefill", f"http://{ip}:{need('PREFILL_PORT')}"]
    for ip in decode_fronts:
        router += ["--decode", f"http://{ip}:{need('DECODE_PORT')}"]
    router += ["--backend", "atom",
               "--tokenizer-path", need("MODEL_PATH"), "--model-path", need("MODEL_PATH"), *cli(recipe["frontend"]["args"])]

    metrics = [f"http://{ip}:{need('PREFILL_PORT')}/metrics" for ip in prefill_ips] + [f"http://{ip}:{need('DECODE_PORT')}/metrics" for ip in decode_fronts]
    served = roles["prefill"]["args"]["served-model-name"]
    client = {
        **{k: str(v) for k, v in recipe["benchmark"]["env"].items()},
        "MODEL": master["model"], "MODEL_PREFIX": master["model-prefix"], "FRAMEWORK": master["framework"],
        "PRECISION": master["precision"], "SERVED_MODEL_NAME": served, "TOKENIZER": need("MODEL_PATH"),
        "CONC": str(conc), "CONC_LIST": str(conc), "DURATION": duration, "EVAL_ONLY": "false", "IS_MULTINODE": "true",
        "IS_AGENTIC": "1", "SCENARIO_TYPE": "agentic-coding", "DISAGG": "true",
        "KV_OFFLOADING": point["kv-offloading"], "KV_OFFLOAD_BACKEND": point["kv-offload-backend"]["name"],
        "AIPERF_EXPERIMENTAL_FAST": "0", "AIPERF_SERVER_URL": f"http://localhost:{need('ROUTER_PORT')}",
        "AIPERF_SERVER_METRICS_URLS": ",".join(metrics),
        "ENABLE_AGENTX_POWER": "0", "REQUIRE_POWER": "0",
    }
    # The matrix point's fields the workflow exports (benchmark-multinode-tmpl.yml); counts are the deployed ones.
    pre, dec = point["prefill"], point["decode"]
    prefill_args, decode_args = roles["prefill"]["args"], roles["decode"]["args"]
    offload = bool(prefill_args.get("extra-kv-connectors"))
    client.update({
        "IMAGE": need("IMAGE_LABEL"), "RUNNER_TYPE": need("RUNNER_LABEL"),
        "SPEC_DECODING": point["spec-decoding"] if prefill_args.get("method") else "none",
        "KV_OFFLOADING": point["kv-offloading"] if offload else "none",
        "KV_OFFLOAD_BACKEND": point["kv-offload-backend"]["name"] if offload else "",
        "KV_OFFLOAD_BACKEND_METADATA": json.dumps(point["kv-offload-backend"]) if offload else "",
        "ROUTER_METADATA": json.dumps(master["router"]), "KV_P2P_TRANSFER": master["kv-p2p-transfer"],
        "PREFILL_NUM_WORKERS": str(len(prefill_ips)), "PREFILL_GPUS_PER_WORKER": str(pre["gpus-per-worker"]),
        "PREFILL_TP": str(pre["tp"]), "PREFILL_PP_SIZE": str(pre.get("pp", 1)), "PREFILL_DCP_SIZE": str(pre.get("dcp-size", 1)),
        "PREFILL_EP": str(pre["ep"]), "PREFILL_DP_ATTN": str(pre["dp-attn"]).lower(),
        "DECODE_NUM_WORKERS": str(len(decode_fronts)), "DECODE_GPUS_PER_WORKER": str(dec["gpus-per-worker"]),
        "DECODE_TP": str(dec["tp"]), "DECODE_PP_SIZE": str(dec.get("pp", 1)), "DECODE_DCP_SIZE": str(dec.get("dcp-size", 1)),
        "DECODE_EP": str(dec["ep"]), "DECODE_DP_ATTN": str(dec["dp-attn"]).lower(),
    })
    for line in (repo / "benchmarks/runtime_settings.sh").read_text().splitlines():
        if line.startswith("export "):
            key, _, value = line[len("export "):].partition("=")
            client.setdefault(key, value.strip("'\""))

    if local is not None and "name_suffix" in local:
        recipe["name"] += local["name_suffix"]
    plan = {"synthetic_al": synthetic_al, "config_key": a.config_key, "image_profile": a.image_profile, "local_override": a.local_override, "recipe": recipe["name"], "conc": conc, "served_model_name": served,
            "nodes": nodes, "router": router, "client_env": client}
    a.out.write_text(json.dumps(plan, indent=1) + "\n")
    print(f"plan -> {a.out}: {recipe['name']} C{conc}, prefills {prefill_ips}, decode {decode_ips}")


if __name__ == "__main__":
    main()
