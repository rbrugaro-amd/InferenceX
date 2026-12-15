#!/usr/bin/env python3
"""decode_plan.py: the standalone decode step-time bench's plan helpers (stdlib only).

  decode_plan.py matrix <matrix file>
      One normalized line per arm: name, atom_src, env, bs, prof_bs, tab-separated ("-" for empty). Matrix lines are
      "name | atom_src | env | bs | prof_bs" (or tab-separated), "#" comments; atom_src "image" = the image's ATOM;
      env "K=V K2=" (K2= unsets K2; "@connector=keep|drop" and "@mount=<host>:<ctr>[:ro]" are bench directives);
      bs / prof_bs space-separated batch sizes, "-" = the run default / none.

  decode_plan.py plan --pd-plan <render.py plan.json> --out <plan.json> --name <arm> --atom-src <dir|image>
                      --env "<env field>" --connector drop|keep --max-num-seqs N --mnbt N --step-profile 0|1
      The recipe's decode0 (a TP8/DCP8 P/D decode) as one aggregated single-node server named dbench0:
        argv: --max-num-seqs N (graphs 1..N must already be captured by the recipe), --max-num-batched-tokens N (the
              server prefills its own 100-140K prompts; the P/D decode's 256 would take ~470 chunks a prompt);
              connector drop: no --kv-transfer-config; keep: the rendered Mooncake consumer stays (built, moves no
              KV: requests without kv_transfer_params prefill locally), as v1's KEEP_CONNECTOR=1 bench.
        env:  connector drop also removes the P/D transport env (MC_*, MOONCAKE*, ATOM_MOONCAKE_*, ATOM_KV_HIP_GEM_POOL,
              ATOM_PD_*, LMCACHE_*, OFFLOAD_*); then the bench defaults (ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=1 as v1's
              dp_solo_plan.py: it prefills its own prompts; ATOM_STEP_PROFILE; ATOM_TORCH_PROFILER_DIR, inert until
              /start_profile); then the arm's env.
      Prints the argv/env diff against the P/D decode.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PD_ENV_PREFIXES = ("MC_", "MOONCAKE", "ATOM_MOONCAKE_", "ATOM_PD_", "LMCACHE_", "OFFLOAD_")
PD_ENV_KEYS = ("ATOM_KV_HIP_GEM_POOL",)
BENCH_ENV = {"ATOM_USE_FLYDSL_FP8_PREFILL_ATTN": "1", "ATOM_TORCH_PROFILER_DIR": "/logs/torch_prof"}


def set_arg(argv: list[str], flag: str, value: str | None) -> list[str]:
    """Replace ``flag``'s value in place (``None`` drops it), as v1's solo_plan.set_arg but keeping the position."""
    out, i, done = [], 0, False
    while i < len(argv):
        if argv[i] == flag:
            takes_value = i + 1 < len(argv) and not argv[i + 1].startswith("--")
            i += 2 if takes_value else 1
            if value is not None and not done:
                out += [flag] + ([value] if value != "" else [])
                done = True
            continue
        out.append(argv[i])
        i += 1
    if value is not None and not done:
        out += [flag] + ([value] if value != "" else [])
    return out


def arg(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else None


def parse_matrix(path: Path) -> list[dict]:
    arms = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = [c.strip() for c in (line.split("\t") if "\t" in line else line.split("|"))]
        cols += ["-"] * (5 - len(cols))
        if len(cols) > 5 or not re.fullmatch(r"[A-Za-z0-9_.-]+", cols[0]):
            sys.exit(f"{path}:{n}: want 'name | atom_src | env | bs | prof_bs' with a [A-Za-z0-9_.-] name: {line!r}")
        name, src, env, bs, prof = (c if c else "-" for c in cols)
        for field in (bs, prof):
            if field != "-" and not re.fullmatch(r"[0-9 ]+", field):
                sys.exit(f"{path}:{n}: batch sizes must be space-separated integers: {field!r}")
        arms.append({"name": name, "atom_src": src, "env": env, "bs": bs, "prof_bs": prof})
    names = [a["name"] for a in arms]
    if len(set(names)) != len(names):
        sys.exit(f"{path}: duplicate arm names {names}")
    return arms


def parse_env(field: str) -> tuple[dict, list[str], dict]:
    """(set, unset, directives) from "K=V K2= @connector=keep @mount=a:b:ro"."""
    sets, unsets, directives = {}, [], {"mount": [], "arg": []}
    if field in ("-", ""):
        return sets, unsets, directives
    for tok in field.split():
        if "=" not in tok:
            sys.exit(f"decode_plan.py: env token without '=': {tok!r}")
        k, v = tok.split("=", 1)
        if k.startswith("@"):
            if k == "@mount":
                directives["mount"].append(v)
            elif k == "@arg":  # @arg=--flag:value (value "" = a bare flag, "-" drops the flag)
                directives["arg"].append(v)
            elif k == "@connector" and v in ("keep", "drop"):
                directives["connector"] = v
            else:
                sys.exit(f"decode_plan.py: unknown directive {tok!r}")
        elif v == "":
            unsets.append(k)
        else:
            sets[k] = v
    return sets, unsets, directives


def diff(a: dict, b: dict) -> list[str]:
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in b:
            out.append(f"  - {k}={a[k]}")
        elif k not in a:
            out.append(f"  + {k}={b[k]}")
        elif a[k] != b[k]:
            out.append(f"  ~ {k}: {a[k]} -> {b[k]}")
    return out


def argv_map(argv: list[str]) -> dict:
    m, i = {}, 0
    while i < len(argv):
        if argv[i].startswith("-") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            m[argv[i]] = argv[i + 1]
            i += 2
        else:
            m[argv[i]] = ""
            i += 1
    return m


def plan(a) -> None:
    pd = json.loads(Path(a.pd_plan).read_text())
    node = next(n for n in pd["nodes"] if n["name"] == "decode0")
    sets, unsets, directives = parse_env(a.env)
    connector = directives.get("connector", a.connector)

    argv = list(node["argv"])
    if connector == "drop":
        argv = set_arg(argv, "--kv-transfer-config", None)
    argv = set_arg(argv, "--max-num-seqs", str(a.max_num_seqs))
    argv = set_arg(argv, "--max-num-batched-tokens", str(a.mnbt))
    for spec in directives["arg"]:
        flag, _, val = spec.partition(":")
        argv = set_arg(argv, flag, None if val == "-" else val)
    graphs = json.loads(arg(argv, "--cudagraph-capture-sizes") or "[]")
    missing = [b for b in range(1, a.max_num_seqs + 1) if b not in graphs]
    if missing:
        sys.exit(f"decode_plan.py: the recipe captures no graph for B={missing} (--cudagraph-capture-sizes {graphs})")

    env = dict(node["env"])
    dropped = []
    if connector == "drop":
        dropped = sorted(k for k in env if k.startswith(PD_ENV_PREFIXES) or k in PD_ENV_KEYS)
        for k in dropped:
            del env[k]
    env.update(BENCH_ENV)
    if a.step_profile == "1":
        env["ATOM_STEP_PROFILE"] = "1"
    env.update(sets)
    for k in unsets:
        env.pop(k, None)

    mounts = []
    if a.atom_src != "image":
        src = Path(a.atom_src)
        if not (src / "atom" / "__init__.py").is_file():
            sys.exit(f"decode_plan.py: {src}/atom is not an ATOM package")
        mounts.append(f"{src}/atom:/app/ATOM/atom:ro")
    mounts += directives["mount"]
    port = arg(argv, "--server-port")
    k = int(arg(argv, "--num-speculative-tokens") or 0)
    out = {**{key: pd[key] for key in ("config_key", "image", "synthetic_al", "served_model_name")},
           "recipe": f"{pd['recipe']}-dbench-{a.name}",
           "nodes": [{**node, "name": "dbench0", "argv": argv, "env": env}],
           "bench": {"arm": a.name, "atom_src": a.atom_src, "arm_env": a.env, "connector": connector, "mounts": mounts,
                     "host": node["ip"], "port": port, "num_speculative_tokens": k, "max_num_seqs": a.max_num_seqs,
                     "pd_dropped_env": dropped}}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")

    print(f"arm {a.name}: connector {connector}, atom {a.atom_src}, mounts {mounts or 'none'}")
    print("argv vs the P/D decode:")
    print("\n".join(diff(argv_map(node["argv"]), argv_map(argv))) or "  (same)")
    print("env vs the P/D decode:")
    print("\n".join(diff(node["env"], env)) or "  (same)")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("matrix")
    m.add_argument("file", type=Path)
    q = sub.add_parser("plan")
    q.add_argument("--pd-plan", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--name", required=True)
    q.add_argument("--atom-src", required=True)
    q.add_argument("--env", required=True)
    q.add_argument("--connector", required=True, choices=("drop", "keep"))
    q.add_argument("--max-num-seqs", required=True, type=int)
    q.add_argument("--mnbt", required=True, type=int)
    q.add_argument("--step-profile", required=True, choices=("0", "1"))
    a = p.parse_args()
    if a.cmd == "matrix":
        for arm in parse_matrix(a.file):
            print("\t".join(arm[k] for k in ("name", "atom_src", "env", "bs", "prof_bs")))
    else:
        plan(a)


if __name__ == "__main__":
    main()
