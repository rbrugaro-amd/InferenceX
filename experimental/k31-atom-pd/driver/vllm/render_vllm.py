#!/usr/bin/env python3
"""Render the vLLM Kimi-K3.1 1P2D C=64 recipe point into the per-node plan the Spur vLLM driver runs.

Reproduces what srtctl (InferenceX 95e548ee4, srt-slurm 26d75be9) launched for override_1p2d_c64 in InferenceX run
47059382670 attempt 2 (benchmark id 448908):

* recipe ``base`` merged with ``override_1p2d_c64`` (deep merge, override wins), ``@fabric.*`` resolved for Spur;
* synthetic acceptance injected into each role's ``speculative-config`` the way
  ``infx/srt_slurm/synthetic_acceptance.py`` does for engine ``vllm`` (``rejection_sample_method: synthetic``,
  ``synthetic_acceptance_length: <golden>``, the JSON re-dumped with ``json.dumps``);
* ``vllm serve <model> --host 0.0.0.0 --port 6100 --device-ids 0..7`` + the role args through srtctl's
  ``_config_to_cli_args`` (sorted keys, ``true`` = bare flag);
* the MoRI-IO discovery fields srtctl adds to the MoRIIOConnector's ``kv_connector_extra_config`` (``proxy_ip``,
  ``proxy_ping_port``, ``http_port``, ``host_ip``, ``handshake_port``, ``notify_port``, all strings);
* per-process env = role env + the recipe's ``environment`` block + ``HEAD_NODE_IP`` + ``DYN_VLLM_KV_EVENT_PORT``;
* the router command srtctl's VLLMRouterFrontend builds, and the two UMBP services with ``{head_ip}``, ``{node}``,
  ``{node_ip}`` filled in.

Spur-only changes come from the local override YAML (model paths, profiler config, extra env) and are listed in the
plan's ``deviations`` so the setup note's recipe-vs-kit table can be regenerated from it.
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
    """srtctl backends/vllm.py _config_to_cli_args."""
    args: list[str] = []
    for key, value in sorted(config.items()):
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(f"--{flag}")
        elif isinstance(value, list):
            args.append(f"--{flag}")
            args.extend(str(v) for v in value)
        elif value is not None:
            args.extend([f"--{flag}", str(value)])
    return args


def need(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"render_vllm.py: {name} is required")
    return value


def resolve_fabric(env: dict) -> dict:
    fabric = {
        "@fabric.rdma-devices": need("FABRIC_RDMA_DEVICES"),
        "@fabric.socket-ifname": need("FABRIC_SOCKET_IFNAME"),
        "@fabric.rdma-tc": need("FABRIC_RDMA_TC"),
    }
    return {k: fabric.get(str(v), str(v)) for k, v in env.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prefill", required=True, help="runner:ip of the prefill (head) node")
    p.add_argument("--decodes", required=True, help="space-separated runner:ip, one per decode worker")
    p.add_argument("--solo", choices=("prefill", "decode"),
                   help="single-node smoke: only this role's worker, on --prefill's node, with its own UMBP master and router")
    p.add_argument("--override", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()

    master_doc = yaml.safe_load(Path(need("VLLM_MASTER")).read_text())
    master = master_doc[need("VLLM_CONFIG_KEY")]
    space = master["scenarios"]["agentic-coding"][0]["search-space"]
    point = [pt for pt in space if pt["srt-recipe"].split(":")[1] == need("VLLM_OVERRIDE_KEY")]
    if len(point) != 1:
        sys.exit("render_vllm.py: expected one search-space point")
    point = point[0]
    doc = yaml.safe_load(Path(need("VLLM_RECIPE")).read_text())
    recipe = merge(doc["base"], doc[need("VLLM_OVERRIDE_KEY")])
    local = yaml.safe_load(a.override.read_text())

    conc = int(local.get("conc", point["conc-list"][0]))
    duration = str(local.get("duration", 3600))
    model_path = local["paths"]["model"]
    draft_path = local["paths"]["draft"]
    roles = recipe["roles"]
    prefill_rn, prefill_ip = a.prefill.split(":")
    decodes = [d.split(":") for d in a.decodes.split()]
    if not a.solo and (roles["prefill"]["nodes"] != 1 or roles["decode"]["nodes"] != len(decodes)):
        sys.exit("render_vllm.py: topology does not match the recipe (1 prefill node, decode nodes = workers)")
    head_ip = prefill_ip
    deviations: list[dict] = []

    # Synthetic acceptance (golden AL), as synthetic_acceptance.py does for engine vllm.
    golden = None
    if local.get("synthetic_al", "golden") == "golden":
        sys.path.insert(0, need("INFX_REPO"))
        from infx.golden_al_distribution import golden_length

        spec0 = json.loads(roles["decode"]["args"]["speculative-config"])
        golden = golden_length(master["model-prefix"], spec0, "thinking_on")
        want = local.get("expect_golden_al")
        if want is not None and abs(float(golden) - float(want)) > 1e-9:
            sys.exit(f"render_vllm.py: golden AL {golden} != expected {want}")

    def role_args(role: str) -> dict:
        args = copy.deepcopy(roles[role]["args"])
        spec = json.loads(args["speculative-config"])
        if golden is not None:
            spec.update(rejection_sample_method="synthetic", synthetic_acceptance_length=golden)
        if spec.get("model") != draft_path:
            deviations.append({"what": f"{role} speculative-config.model", "recipe": spec.get("model"), "kit": draft_path,
                               "why": "HF id -> local NFS copy of the same revision (no HF cache on Spur)"})
            spec["model"] = draft_path
        args["speculative-config"] = json.dumps(spec)
        for key, value in (local.get("extra_args", {}).get(role) or {}).items():
            deviations.append({"what": f"{role} --{key}", "recipe": args.get(key), "kit": value, "why": "kit addition"})
            args[key] = value
        return args

    def role_env(role: str) -> dict:
        env = resolve_fabric(roles[role]["env"])
        env.update({k: str(v) for k, v in recipe.get("environment", {}).items()})
        env["HEAD_NODE_IP"] = head_ip
        for key, value in (local.get("extra_env", {}).get(role) or {}).items():
            deviations.append({"what": f"{role} env {key}", "recipe": env.get(key), "kit": value, "why": "kit addition"})
            if value is None:
                env.pop(key, None)
            else:
                env[key] = str(value)
        return env

    def kv_config(raw: str, ip: str, index: int) -> str:
        payload = json.loads(raw)
        rows = payload["kv_connector_extra_config"]["connectors"] if payload["kv_connector"] == "MultiConnector" else [payload]
        mori = [r for r in rows if r["kv_connector"] == "MoRIIOConnector"]
        if len(mori) != 1:
            sys.exit("render_vllm.py: expected one MoRIIOConnector")
        mori[0]["kv_connector_extra_config"].update({
            "proxy_ip": head_ip, "proxy_ping_port": need("VLLM_DISCOVERY_PORT"), "http_port": need("VLLM_HTTP_PORT"),
            "host_ip": ip, "handshake_port": str(int(need("VLLM_MORIIO_HANDSHAKE_BASE")) + 8 * index),
            "notify_port": str(int(need("VLLM_MORIIO_NOTIFY_BASE")) + 8 * index)})
        return json.dumps(payload)

    nodes = []
    workers = [("prefill0", "prefill", prefill_rn, prefill_ip)] + [
        (f"decode{i}", "decode", rn, ip) for i, (rn, ip) in enumerate(decodes)]
    if a.solo:
        workers = [(f"{a.solo}0", a.solo, prefill_rn, prefill_ip)]
    for index, (name, role, runner, ip) in enumerate(workers):
        args = role_args(role)
        args["kv-transfer-config"] = kv_config(args["kv-transfer-config"], ip, index)
        env = role_env(role)
        env["DYN_VLLM_KV_EVENT_PORT"] = str(int(need("VLLM_KV_EVENT_BASE")) + index)
        argv = ["vllm", "serve", model_path, "--host", "0.0.0.0", "--port", need("VLLM_HTTP_PORT"),
                "--device-ids", "0,1,2,3,4,5,6,7", *cli(args)]
        nodes.append({"name": name, "role": role, "runner": runner, "ip": ip, "env": env, "argv": argv,
                      "ready": "Application startup complete."})

    router_args = {k: v for k, v in recipe["frontend"]["args"].items()}
    timeout = recipe["health_check"]["max_attempts"] * recipe["health_check"]["interval_seconds"]
    router = ["vllm-router", "--vllm-pd-disaggregation", "--kv-connector", recipe["engine"]["connector"].lower(),
              "--vllm-discovery-address", f"0.0.0.0:{need('VLLM_DISCOVERY_PORT')}", "--host", "0.0.0.0",
              "--port", need("VLLM_ROUTER_PORT"), "--worker-startup-timeout-secs", str(timeout)]
    for key, value in router_args.items():  # srtctl keeps the recipe's order for frontend args
        router += [f"--{key}"] if value is True else [f"--{key}", str(value)]
    router_env = {k: str(v) for k, v in recipe["frontend"].get("env", {}).items()}

    services = []
    for svc in recipe.get("services", []):
        targets = [("head", prefill_rn, prefill_ip)] if svc["placement"]["node"] == "head" else \
            [(w[0], w[2], w[3]) for w in workers]
        for node, runner, ip in targets:
            env = {}
            for k, v in resolve_fabric(svc.get("env", {})).items():
                env[k] = v.replace("{head_ip}", head_ip).replace("{node}", node).replace("{node_ip}", ip)
            for k, v in (local.get("extra_env", {}).get(svc["name"]) or {}).items():
                deviations.append({"what": f"{svc['name']} env {k}", "recipe": env.get(k), "kit": v, "why": "kit addition"})
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = str(v)
            ready = svc["readiness"]
            services.append({"name": svc["name"], "node": node, "runner": runner, "ip": ip, "argv": svc["command"],
                             "env": env, "ready_port": ready.get("port"),
                             "ready_log": (ready.get("log") or {}).get("pattern")})

    if a.solo:
        decodes = decodes[:0]
    metrics = [f"http://{w[3]}:{need('VLLM_HTTP_PORT')}/metrics" for w in workers]
    client = {
        **{k: str(v) for k, v in recipe["benchmark"]["env"].items()},
        "MODEL": master["model"], "MODEL_PREFIX": master["model-prefix"], "FRAMEWORK": master["framework"],
        "PRECISION": master["precision"], "SERVED_MODEL_NAME": roles["prefill"]["args"]["served-model-name"],
        "TOKENIZER": model_path, "CONC": str(conc), "CONC_LIST": str(conc), "DURATION": duration, "EVAL_ONLY": "false",
        "IS_MULTINODE": "true", "IS_AGENTIC": "1", "SCENARIO_TYPE": "agentic-coding", "DISAGG": "true",
        "AIPERF_SERVER_URL": f"http://localhost:{need('VLLM_ROUTER_PORT')}", "AIPERF_SERVER_METRICS_URLS": ",".join(metrics),
        "ENABLE_AGENTX_POWER": "0", "REQUIRE_POWER": "0",
        "IMAGE": need("VLLM_IMG_REF"), "RUNNER_TYPE": need("RUNNER_LABEL"), "SPEC_DECODING": point["spec-decoding"],
        "SPEC_ALGORITHM": "dspark", "SPEC_DRAFT_MODEL": "Inferact/Kimi-K3.1-Pro-DSpark",
        "KV_OFFLOADING": point["kv-offloading"], "KV_OFFLOAD_BACKEND": point["kv-offload-backend"]["name"],
        "KV_OFFLOAD_BACKEND_METADATA": json.dumps(point["kv-offload-backend"]),
        "ROUTER_METADATA": json.dumps(master["router"]), "KV_P2P_TRANSFER": master["kv-p2p-transfer"],
        "TOTAL_CPU_DRAM_GB": str(recipe["environment"]["TOTAL_CPU_DRAM_GB"]),
        "DECODE_CPU_DRAM_GB": str(recipe["environment"]["DECODE_CPU_DRAM_GB"]),
    }
    pre, dec = point["prefill"], point["decode"]
    client.update({
        "PREFILL_NUM_WORKERS": "1", "PREFILL_GPUS_PER_WORKER": str(pre["gpus-per-worker"]), "PREFILL_TP": str(pre["tp"]),
        "PREFILL_PP_SIZE": "1", "PREFILL_DCP_SIZE": str(pre["dcp-size"]), "PREFILL_EP": str(pre["ep"]),
        "PREFILL_DP_ATTN": str(pre["dp-attn"]).lower(), "DECODE_NUM_WORKERS": str(len(decodes)),
        "DECODE_GPUS_PER_WORKER": str(dec["gpus-per-worker"]), "DECODE_TP": str(dec["tp"]), "DECODE_PP_SIZE": "1",
        "DECODE_DCP_SIZE": str(dec["dcp-size"]), "DECODE_EP": str(dec["ep"]), "DECODE_DP_ATTN": str(dec["dp-attn"]).lower(),
    })
    for line in (Path(need("INFX_REPO")) / "benchmarks/runtime_settings.sh").read_text().splitlines():
        if line.startswith("export "):
            key, _, value = line[len("export "):].partition("=")
            client.setdefault(key, value.strip("'\""))

    name = recipe["name"] + local.get("name_suffix", "")
    plan = {"solo": a.solo, "recipe": name, "config_key": need("VLLM_CONFIG_KEY"), "override_key": need("VLLM_OVERRIDE_KEY"),
            "image": need("VLLM_IMG_REF"), "synthetic_al": golden, "conc": conc, "duration": duration,
            "served_model_name": client["SERVED_MODEL_NAME"], "head_ip": head_ip, "nodes": nodes, "services": services,
            "router": {"runner": prefill_rn, "ip": prefill_ip, "argv": router, "env": router_env},
            "client_env": client, "profile": local.get("profile", {}),
            "deviations": list({(d["what"], str(d["kit"])): d for d in deviations}.values())}
    a.out.write_text(json.dumps(plan, indent=1) + "\n")
    print(f"plan -> {a.out}: {name} C{conc} {duration}s, prefill {prefill_ip}, decodes {[d[1] for d in decodes]}, "
          f"synthetic AL {golden}")


if __name__ == "__main__":
    main()
